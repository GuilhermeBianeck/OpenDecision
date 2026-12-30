"""CI OSI license, SHA-pin, memory-budget, and deprecation gates (zero optional deps)."""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import pytest

from opendecision import memory, registry
from opendecision.backends.catalog import MODEL_SPECS, VERIFIED_DATE
from opendecision.errors import BackendError
from opendecision.registry import (
    _resolve_name,
    create_backend,
    default_model,
    list_models,
    pull_model,
)
from opendecision.routing import profiles

OSI_LICENSES = frozenset({"Apache-2.0", "MIT"})
DEPRECATED_LFM_ENTRIES = frozenset({"lfm25", "lfm25_26b"})
REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_LICENSES_DOC = REPO_ROOT / "docs" / "model-licenses.md"


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def test_active_catalog_entries_enforce_osi_licenses():
    deprecated = {name for name, spec in MODEL_SPECS.items() if spec.get("deprecated")}
    assert deprecated == DEPRECATED_LFM_ENTRIES
    active = {name: spec for name, spec in MODEL_SPECS.items() if not spec.get("deprecated")}
    assert active, "catalog must contain active models"
    for name, spec in active.items():
        assert spec["license"] in OSI_LICENSES, (
            f"Active catalog model {name!r} has non-OSI license {spec['license']!r}; "
            f"allowed: {sorted(OSI_LICENSES)}"
        )


def test_every_catalog_entry_pins_immutable_sha_weights_and_measured_memory():
    for name, spec in MODEL_SPECS.items():
        assert spec["name"] == name
        assert isinstance(spec.get("model_id"), str) and "/" in spec["model_id"], name
        assert re.fullmatch(r"[0-9a-f]{40}", str(spec.get("revision", ""))), (
            f"{name} revision must be a 40-char lowercase hex SHA, got {spec.get('revision')!r}"
        )
        assert _is_positive_int(spec.get("weights_bytes")), f"{name} missing positive weights_bytes"
        assert _is_positive_int(spec.get("parameters")), f"{name} missing positive parameters"
        assert _is_positive_int(spec.get("context_limit")), f"{name} missing positive context_limit"
        if not spec.get("deprecated"):
            assert _is_positive_int(spec.get("memory_bytes")), (
                f"Active catalog model {name!r} must declare measured positive int memory_bytes"
            )
            # Tier-2 >16 GB checkpoints (e.g. Strands 26B-A4B) remain deferred to M10.
            assert spec["weights_bytes"] < 16_000_000_000, name
            assert spec["memory_bytes"] <= 16_000_000_000, name


@pytest.mark.parametrize("alias", ["lfm25", "lfm", "lfm25_26b"])
def test_deprecated_lfm_aliases_emit_deprecation_warning(monkeypatch, alias):
    with pytest.warns(DeprecationWarning, match=r"(saif|lightning)") as record:
        resolved = _resolve_name(alias)
    assert resolved in DEPRECATED_LFM_ENTRIES
    assert any("Apache-2.0" in str(w.message) for w in record)

    with pytest.warns(DeprecationWarning, match=r"saif.*lightning|lightning.*saif"):
        backend = create_backend(alias)
    assert backend.name in DEPRECATED_LFM_ENTRIES

    # pull_model also emits DeprecationWarning before attempting any Hub download.
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with (
        pytest.warns(DeprecationWarning, match=r"saif"),
        pytest.raises(BackendError, match="Install download/inference support"),
    ):
        pull_model(alias)


def test_active_catalog_entries_emit_no_deprecation_warning():
    active_names = [name for name, spec in MODEL_SPECS.items() if not spec.get("deprecated")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        for name in active_names:
            _resolve_name(name)
            create_backend(name)
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []


def test_verified_date_and_lightning_vision_probe_budget_refresh():
    assert VERIFIED_DATE == "2026-12-30"
    assert list_models()[0]["license_verified_at"] == "2026-12-30"
    vision = MODEL_SPECS["lightning_vision"]
    assert vision["memory_bytes"] == 4_081_000_000
    assert "8 images" in vision["description"]
    assert "assets" in vision["description"]
    assert "0.80" in vision["description"] and "3.28 MP" in vision["description"]


def test_default_model_and_routing_never_recommend_deprecated_or_non_osi_models(monkeypatch):
    active_osi = {
        name
        for name, spec in MODEL_SPECS.items()
        if not spec.get("deprecated") and spec["license"] in OSI_LICENSES
    }

    host_profiles = [
        ("Darwin", "arm64", False, ("auto", "mps", "cpu")),
        ("Linux", "x86_64", False, ("auto", "cpu")),
        ("Linux", "x86_64", True, ("auto", "cuda", "cuda:1", "cpu")),
        ("Windows", "AMD64", False, ("auto", "cpu")),
        ("Windows", "AMD64", True, ("auto", "cuda", "cpu")),
    ]
    budgets: tuple[int | None, ...] = (
        0,
        1,
        500_000_000,
        1_500_000_000,
        2_600_000_000,
        4_500_000_000,
        6_000_000_000,
        10_000_000_000,
        64_000_000_000,
        None,
    )

    for system, machine, cuda_on, devices in host_profiles:
        monkeypatch.setattr(registry.platform, "system", lambda s=system: s)
        monkeypatch.setattr(registry.platform, "machine", lambda m=machine: m)
        monkeypatch.setattr(registry, "_cuda_available", lambda c=cuda_on: c)
        for avail in budgets:
            monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="auto", a=avail: a)
            monkeypatch.setattr(memory, "available_bytes", lambda a=avail: a)
            for skip in ("0", "1"):
                if skip == "1":
                    monkeypatch.setenv("OPENDECISION_SKIP_MEMORY_CHECK", "1")
                else:
                    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
                for dev in devices:
                    chosen = default_model(dev)
                    assert chosen in active_osi, (
                        f"default_model({dev!r}) on {system}/{machine} (cuda={cuda_on}, "
                        f"avail={avail}, skip={skip}) returned non-active/non-OSI {chosen!r}"
                    )

    for profile in profiles():
        assert profile.backend in active_osi, profile.task
        assert profile.portable_backend in active_osi, profile.task
        if profile.portable is not None:
            assert profile.portable in active_osi, profile.task
        for runner in profile.runners_up:
            assert runner in active_osi, (profile.task, runner)
        for deprecated_name in DEPRECATED_LFM_ENTRIES:
            assert deprecated_name not in profile.evidence, (profile.task, deprecated_name)
            assert deprecated_name not in profile.describe(), (profile.task, deprecated_name)


def test_every_catalog_entry_is_documented_in_model_licenses_md():
    assert MODEL_LICENSES_DOC.is_file(), f"Missing {MODEL_LICENSES_DOC}"
    doc = MODEL_LICENSES_DOC.read_text(encoding="utf-8")
    for name, spec in MODEL_SPECS.items():
        assert f"`{name}`" in doc or re.search(rf"^{re.escape(name)}\s+", doc, re.M), (
            f"Catalog alias {name!r} is missing from docs/model-licenses.md"
        )
        assert spec["model_id"] in doc, (
            f"Model ID {spec['model_id']!r} for {name!r} is missing from docs/model-licenses.md"
        )
        assert spec["revision"] in doc and spec["revision"][:12] in doc, (
            f"Revision {spec['revision']!r} for {name!r} is missing from docs/model-licenses.md"
        )
