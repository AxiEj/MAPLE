"""Packaged, source-bound OBC-II/mbondi2 profile.

This module deliberately verifies shipped data rather than inspecting an
installed OpenMM distribution.  OpenMM remains the attributed upstream source
and an optional validation oracle, never a runtime dependency of this path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from importlib import resources
from threading import local
from typing import Any

from .common import canonical_json_bytes

OBC2_FORMULA_MANIFEST_ID = "openmm-8.5.2-obc2-mbondi2-v1"
OPENMM_CUSTOMGBFORCES_SHA256 = (
    "f96a49a9e9ef0528e937481b1c1331b43ad03e6ec3018b478c642b301f07391a"
)
OBC2_CANONICAL_PAYLOAD_SHA256 = (
    "6387f1a16e10569d91ea8dc03a90c56035cf4a52888df54c18a1bd5a4bf8c30f"
)
OPENMM_CUSTOMGBFORCES_LICENSE_SHA256 = (
    "fd9a41c274520658277e570f2347afaf95868bc93299d8e9d453d6671387b33d"
)
_DATA_PACKAGE = f"{__package__}.data"
_construction = local()


def _resource_text(name: str) -> str:
    return resources.files(_DATA_PACKAGE).joinpath(name).read_text(encoding="utf-8")


def load_obc2_profile_manifest() -> dict[str, Any]:
    """Return an ownership-independent copy of the packaged source manifest."""
    value = json.loads(_resource_text("obc2_profile_manifest.json"))
    if not isinstance(value, dict):
        raise ValueError("Packaged OBC-II source manifest must be a JSON object.")
    return value


def load_obc2_profile_license() -> str:
    """Return the verbatim permission notice shipped with the derived code."""
    return _resource_text("OPENMM_CUSTOMGBFORCES_LICENSE.txt")


def verify_obc2_profile_manifest(
    *,
    manifest: Mapping[str, Any] | None = None,
    license_text: str | None = None,
) -> dict[str, Any]:
    """Fail closed if packaged rules, source identity, or license drift.

    Optional values exist solely for developer/tests to exercise the verifier;
    production calls read the package resources directly.
    """
    profile = (
        _verified_obc2_profile()
        if manifest is None and license_text is None
        else _read_verified_obc2_profile(manifest=manifest, license_text=license_text)
    )
    return dict(profile[0])


def _read_verified_obc2_profile(
    *,
    manifest: Mapping[str, Any] | None = None,
    license_text: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read and verify one ownership-independent profile snapshot."""
    candidate = load_obc2_profile_manifest() if manifest is None else deepcopy(dict(manifest))
    notice = load_obc2_profile_license() if license_text is None else license_text
    if candidate.get("schema_version") != 1:
        raise ValueError("Unsupported OBC-II source-manifest schema.")
    if candidate.get("manifest_id") != OBC2_FORMULA_MANIFEST_ID:
        raise ValueError("OBC-II formula/source manifest identity changed.")
    upstream = candidate.get("upstream")
    if not isinstance(upstream, Mapping):
        raise ValueError("OBC-II source manifest is missing upstream provenance.")
    if (
        upstream.get("project") != "OpenMM"
        or upstream.get("version") != "8.5.2"
        or upstream.get("source_sha256") != OPENMM_CUSTOMGBFORCES_SHA256
    ):
        raise ValueError("OBC-II upstream source identity changed.")
    if candidate.get("runtime_dependency_on_openmm") is not False:
        raise ValueError("Independent OBC-II manifest must not require runtime OpenMM.")
    if candidate.get("supported_scalar_nonpolar_selectors") != ["ace", "none"]:
        raise ValueError("OBC-II scalar selectors must remain exactly ace and none.")

    payload = candidate.get("canonical_payload")
    if not isinstance(payload, Mapping):
        raise ValueError("OBC-II source manifest is missing its canonical payload.")
    payload_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if (
        payload_sha != OBC2_CANONICAL_PAYLOAD_SHA256
        or candidate.get("canonical_payload_sha256") != payload_sha
    ):
        raise ValueError("OBC-II canonical payload SHA256 mismatch.")
    if payload.get("formula_source_profile") != OBC2_FORMULA_MANIFEST_ID:
        raise ValueError("OBC-II canonical payload profile identity changed.")

    license_record = candidate.get("license")
    if not isinstance(license_record, Mapping):
        raise ValueError("OBC-II source manifest is missing the license record.")
    license_sha = hashlib.sha256(notice.encode("utf-8")).hexdigest()
    if (
        license_sha != OPENMM_CUSTOMGBFORCES_LICENSE_SHA256
        or license_record.get("sha256") != license_sha
    ):
        raise ValueError("OBC-II packaged license SHA256 mismatch.")
    compatibility = {
        "manifest_id": OBC2_FORMULA_MANIFEST_ID,
        "canonical_payload_sha256": payload_sha,
        "source_sha256": OPENMM_CUSTOMGBFORCES_SHA256,
        "license_sha256": license_sha,
        "upstream_project": "OpenMM",
        "upstream_version": "8.5.2",
        "runtime_openmm_required": False,
    }
    return compatibility, dict(payload)


def _verified_obc2_profile() -> tuple[dict[str, Any], dict[str, Any]]:
    current = getattr(_construction, "snapshot", None)
    return _read_verified_obc2_profile() if current is None else current


@contextmanager
def _verified_obc2_profile_scope() -> Iterator[None]:
    """Only synchronous setup shares data; neither threads nor copied async contexts inherit it."""
    previous = getattr(_construction, "snapshot", None)
    _construction.snapshot = _read_verified_obc2_profile()
    try:
        yield
    finally:
        _construction.snapshot = previous


def obc2_profile_payload() -> dict[str, Any]:
    """Return verified local constants/rules as a fresh mutable mapping."""
    return deepcopy(_verified_obc2_profile()[1])
