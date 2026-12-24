# -*- coding: utf-8 -*-
"""Hierarchical ORCA-style timer for MAPLE."""
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class TimingNode:
    """A single timing node in the hierarchy tree."""
    name: str
    level: int
    time: float = 0.0
    count: int = 0
    children: List["TimingNode"] = field(default_factory=list)


class HierarchicalTimer:
    """Hierarchical timer with automatic parent-child tracking via call stack."""

    def __init__(self):
        self.root = TimingNode("Total", level=0)
        self.stack: List[TimingNode] = [self.root]
        self.flat_timings: Dict[str, TimingNode] = {}
        self._start_times: Dict[str, float] = {}
        self._global_start: Optional[float] = None
        self._cpu_start: Optional[float] = None
        self._datetime_start: Optional[datetime] = None
        self._datetime_end: Optional[datetime] = None

    def reset(self):
        self.__init__()

    def start_total(self):
        self._global_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self._datetime_start = datetime.now()

    @contextmanager
    def __call__(self, name: str):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)

    def start(self, name: str):
        if name in self._start_times:
            raise RuntimeError(f"Timer '{name}' already started (missing stop call?)")
        self._start_times[name] = time.perf_counter()
        parent = self.stack[-1]
        child = next((c for c in parent.children if c.name == name), None)
        if child is None:
            child = TimingNode(name, level=parent.level + 1)
            parent.children.append(child)
            self.flat_timings[self._get_full_path(child)] = child
        self.stack.append(child)

    def stop(self, name: str):
        if name not in self._start_times:
            raise RuntimeError(f"Timer '{name}' was not started")
        elapsed = time.perf_counter() - self._start_times.pop(name)
        node = self.stack.pop()
        if node.name != name:
            raise RuntimeError(
                f"Timer mismatch: expected '{node.name}', got '{name}'. "
                "Check for missing stop() calls in nested timers."
            )
        node.time += elapsed
        node.count += 1

    def _get_full_path(self, node: TimingNode) -> str:
        return " > ".join([item.name for item in self.stack[1:]] + [node.name])

    def print_summary(self, output_file: str):
        self._datetime_end = datetime.now()
        if self._global_start is not None:
            total_wall_time = time.perf_counter() - self._global_start
            self.root.time = total_wall_time
        else:
            total_wall_time = self.root.time
        total_cpu_time = (time.process_time() - self._cpu_start) if self._cpu_start is not None else 0.0

        lines: List[str] = []
        if self._datetime_start:
            lines += [f"\n\n\nProgram started: {self._datetime_start.strftime('%Y-%m-%d %H:%M:%S')}", ""]
        lines += ["=" * 70, "                      TIMING SUMMARY", "=" * 70]
        for child in self.root.children:
            self._print_node(child, lines, total_wall_time, parent_time=total_wall_time)
        lines += [
            "=" * 70,
            f"Total wall time: {total_wall_time:.3f} s",
            f"Total CPU time: {total_cpu_time:.3f} s",
            "=" * 70,
            "",
        ]
        if self._datetime_end:
            lines.append(f"Program ended: {self._datetime_end.strftime('%Y-%m-%d %H:%M:%S')}")

        total_ms = int(total_wall_time * 1000)
        days, rem = divmod(total_ms, 86_400_000)
        hours, rem = divmod(rem, 3_600_000)
        minutes, rem = divmod(rem, 60_000)
        seconds, msec = divmod(rem, 1_000)
        lines += [
            f"TOTAL RUN TIME: {days} days {hours} hours {minutes} minutes {seconds} seconds {msec} msec",
            "",
        ]
        with open(output_file, "a") as f:
            f.write("\n".join(lines))

    def _print_node(self, node: TimingNode, lines: List[str], total_time: float, parent_time: float):
        pct = (node.time / parent_time * 100.0) if parent_time > 0 else 0.0
        indent = "  " * (node.level - 1)
        name_part = f"{indent}{node.name} (×{node.count})" if node.count > 1 else f"{indent}{node.name}"
        time_col = 52 + (node.level - 1) * 2
        dots = "." * (time_col - len(name_part)) if len(name_part) < time_col else " "
        lines.append(f"{name_part}{dots} {node.time:7.3f} s  ({pct:6.1f} %)")
        for child in node.children:
            self._print_node(child, lines, total_time, parent_time=node.time)

    def get_dict(self) -> Dict:
        return {"total_time": self.root.time, "breakdown": self._node_to_dict(self.root)}

    def _node_to_dict(self, node: TimingNode) -> Dict:
        result: Dict = {"time": node.time, "count": node.count}
        if node.children:
            result["children"] = {c.name: self._node_to_dict(c) for c in node.children}
        return result


timer = HierarchicalTimer()


def timed(name: Optional[str] = None):
    """Decorator to time a function using the global HierarchicalTimer."""
    def decorator(func):
        label = func.__name__ if name is None else name
        def wrapper(*args, **kwargs):
            with timer(label):
                return func(*args, **kwargs)
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        return wrapper
    return decorator
