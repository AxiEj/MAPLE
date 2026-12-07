# -*- coding: utf-8 -*-
"""Persistent single-process multi-job worker & batch runner for MAPLE.

Eliminates per-job Python interpreter startup, AnySolv 51-file SHA256
re-verification, gas-checkpoint SHA256 re-hashing, and repeated GPU model
reloads across `task.sh`-style loops, while preserving exact per-job outputs,
provenance banners, timing tables, and strict cross-job state isolation.
"""
from __future__ import annotations

import os
import shlex
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, TextIO, Tuple, Union

from maple.function.calculator.set_calculator import (
    clear_calculator_cache,
    get_calculator_cache_stats,
    set_calculator_cache_size,
)
from maple.function.engine import engine
from maple.function.timer import timer


@dataclass
class JobResult:
    input_file: str
    output_file: str
    ok: bool
    elapsed_s: float
    error: Optional[str] = None


JobSpec = Union[str, Tuple[str, Optional[str]]]


def parse_job_line(line: str) -> Optional[Tuple[str, Optional[str]]]:
    """Parse one `input.inp [output.out]` job line (ignoring blank lines and `#` comments)."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = shlex.split(stripped)
    if not parts:
        return None
    if len(parts) == 1:
        return (parts[0], None)
    if len(parts) == 2:
        return (parts[0], parts[1])
    raise ValueError(f"Expected 'input.inp [output.out]', got {len(parts)} tokens: {stripped!r}")


def load_job_list(list_file: str) -> List[Tuple[str, Optional[str]]]:
    """Load job specs from a text file (one `input.inp [output.out]` per line)."""
    jobs: List[Tuple[str, Optional[str]]] = []
    with open(list_file, "r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            try:
                spec = parse_job_line(raw)
            except ValueError as exc:
                raise ValueError(f"{list_file}:{lineno}: {exc}") from exc
            if spec is not None:
                jobs.append(spec)
    return jobs


class MapleWorker:
    """Single-process persistent MAPLE job runner with safe calculator reuse."""

    def __init__(self, cache_calculators: bool = True, max_cached_calculators: int = 4):
        self.cache_calculators = bool(cache_calculators)
        self.max_cached_calculators = max(1, int(max_cached_calculators))
        if self.cache_calculators:
            set_calculator_cache_size(self.max_cached_calculators)

    @staticmethod
    def _normalize_spec(spec: JobSpec) -> Tuple[str, Optional[str]]:
        if isinstance(spec, str):
            return (spec, None)
        if isinstance(spec, tuple) and len(spec) == 2:
            return (str(spec[0]), None if spec[1] is None else str(spec[1]))
        raise TypeError(f"Unsupported job spec: {spec!r}")

    def run_job(
        self,
        input_file: str,
        output_file: Optional[str] = None,
        *,
        raise_on_error: bool = False,
    ) -> JobResult:
        """Execute one MAPLE input file in-process with isolated timer and calculator state."""
        out_path = engine._default_output_path(input_file, output_file)
        t0 = time.perf_counter()
        try:
            if not os.path.isfile(input_file):
                msg = f"Input file '{input_file}' not found"
                with open(out_path, "a", encoding="utf-8") as handle:
                    handle.write(f"ERROR: {msg}\n")
                raise FileNotFoundError(msg)
            eng = engine()
            eng(input_file, output_file, reuse_calculator=self.cache_calculators)
            elapsed = time.perf_counter() - t0
            return JobResult(
                input_file=os.path.abspath(input_file),
                output_file=eng.output or out_path,
                ok=True,
                elapsed_s=elapsed,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            if raise_on_error:
                raise
            return JobResult(
                input_file=os.path.abspath(input_file),
                output_file=out_path,
                ok=False,
                elapsed_s=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            timer.reset()

    def run_batch(
        self,
        jobs: Sequence[JobSpec],
        *,
        fail_fast: bool = False,
        stream: Optional[TextIO] = None,
    ) -> List[JobResult]:
        """Run a sequence of jobs in one process, keeping models resident across jobs."""
        out = sys.stdout if stream is None else stream
        results: List[JobResult] = []
        total = len(jobs)
        t_all = time.perf_counter()
        for idx, spec in enumerate(jobs, start=1):
            inp, out_path = self._normalize_spec(spec)
            res = self.run_job(inp, out_path)
            results.append(res)
            status = "OK" if res.ok else f"FAIL ({res.error})"
            if out is not None:
                out.write(f"[{idx}/{total}] {status}  {inp} -> {res.output_file}  ({res.elapsed_s:.3f}s)\n")
                out.flush()
            if not res.ok and fail_fast:
                break
        if out is not None:
            n_ok = sum(1 for r in results if r.ok)
            n_fail = len(results) - n_ok
            stats = get_calculator_cache_stats()
            out.write(
                f"Batch complete: {n_ok}/{total} succeeded, {n_fail} failed "
                f"in {time.perf_counter() - t_all:.3f}s "
                f"(calculator cache: {stats['hits']} hits, {stats['misses']} misses)\n"
            )
            out.flush()
        return results

    def serve_stream(
        self,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> int:
        """Persistent stdin/stdout worker loop for external job queues and shell scripts.

        Protocol (one command per line):
          - `<input.inp>` or `<input.inp> <output.out>` -> `OK <sec> <out>` or `ERR <sec> <out> <msg>`
          - `PING` -> `PONG`
          - `CLEAR_CACHE` -> `CLEARED`
          - `STATS` -> `STATS size=<n> hits=<h> misses=<m>`
          - `QUIT` / `EXIT` / EOF -> clean exit (returns 0 if all jobs succeeded, else 1)
        """
        inp_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout
        any_failed = False

        for raw in inp_stream:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            upper = stripped.upper()
            if upper in ("QUIT", "EXIT"):
                out_stream.write("BYE\n")
                out_stream.flush()
                break
            if upper == "PING":
                out_stream.write("PONG\n")
                out_stream.flush()
                continue
            if upper == "CLEAR_CACHE":
                clear_calculator_cache()
                out_stream.write("CLEARED\n")
                out_stream.flush()
                continue
            if upper == "STATS":
                st = get_calculator_cache_stats()
                out_stream.write(f"STATS size={st['size']} hits={st['hits']} misses={st['misses']}\n")
                out_stream.flush()
                continue
            try:
                parsed = parse_job_line(stripped)
            except ValueError as exc:
                any_failed = True
                out_stream.write(f"ERR 0.000 - {exc}\n")
                out_stream.flush()
                continue
            if parsed is None:
                continue
            res = self.run_job(parsed[0], parsed[1])
            if res.ok:
                out_stream.write(f"OK {res.elapsed_s:.3f} {res.output_file}\n")
            else:
                any_failed = True
                err_one_line = (res.error or "unknown error").replace("\n", " ")
                out_stream.write(f"ERR {res.elapsed_s:.3f} {res.output_file} {err_one_line}\n")
            out_stream.flush()

        return 1 if any_failed else 0

    def close(self) -> None:
        clear_calculator_cache()
