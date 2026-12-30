"""Shipped calibration profiles apply only where their identity matches."""

from __future__ import annotations

import pytest

from opendecision import DecisionModel
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.calibration import BUNDLED_PROFILES, CalibrationProfile
from opendecision.cli import _profile


def _assert_decoupled_guarded_profile(profile: CalibrationProfile) -> None:
    assert profile.statement_temperature is not None
    assert profile.score_temperature is not None
    assert profile.diagnostics is not None
    assert profile.diagnostics["bootstrap_replicates"] >= 200
    assert profile.diagnostics["guard_ece"] is True
    for prim_name in ("choice", "statement", "score"):
        prim = profile.diagnostics["primitives"][prim_name]
        val = prim["validation"]
        assert val is not None
        assert val["ece_selected"] <= val["ece_baseline"] + 1e-12
    by_count = profile.diagnostics["primitives"]["choice"].get("by_count") or {}
    for bucket in by_count.values():
        val = bucket["validation"]
        if val is not None:
            assert val["ece_selected"] <= val["ece_baseline"] + 1e-12
    assert profile.ltt_certificate is None
    assert profile.certified_cutoff() is None
    assert profile.empirical_cutoffs is not None
    assert set(profile.empirical_cutoffs) == {"2", "4", "12", "pooled"}
    for key, expected_n in (("2", 234), ("4", 52), ("12", 78), ("pooled", 364)):
        cutoff = profile.empirical_cutoff(key)
        assert cutoff is not None
        assert cutoff["certified"] is False
        assert "target_risk" not in cutoff
        assert cutoff["sample_count"] == expected_n
        assert 0.0 <= cutoff["abstain_threshold"] <= 1.0
        assert 0.0 <= cutoff["margin_threshold"] <= 1.0
        assert 0.0 <= cutoff["selective_error"] <= 1.0
        assert 0.0 < cutoff["coverage"] <= 1.0
    assert profile.empirical_cutoff(7) is None
    assert profile.empirical_cutoff(7, fallback_pooled=True) == profile.empirical_cutoff("pooled")


def test_base_ships_mps_and_cpu_profiles_and_uses_them_by_default():
    mps_profile = CalibrationProfile.load(BUNDLED_PROFILES / "base.json")
    cpu_profile = CalibrationProfile.load(BUNDLED_PROFILES / "base-float32.json")
    spec = MODEL_SPECS["base"]
    for profile, expected_precision in ((mps_profile, "bfloat16"), (cpu_profile, "float32")):
        assert profile.backend == "base"
        assert profile.model == spec["model_id"]
        assert profile.revision == spec["revision"]
        assert profile.max_length == 2048
        assert profile.precision == expected_precision
        assert profile.statement_temperature == pytest.approx(1.0)
        _assert_decoupled_guarded_profile(profile)
    mps_model = DecisionModel("base", device="mps")
    assert mps_model.calibration is not None
    assert mps_model.calibration.temperatures == mps_profile.temperatures
    cpu_model = DecisionModel("base", device="cpu")
    assert cpu_model.calibration is not None
    assert cpu_model.calibration.temperatures == cpu_profile.temperatures
    assert DecisionModel("base", device="mps", max_length=512).calibration is None
    assert DecisionModel("base", device="mps", calibration=False).calibration is None


def test_lightning_ships_a_profile_and_uses_it_by_default():
    profile = CalibrationProfile.load(BUNDLED_PROFILES / "lightning.json")
    assert profile.backend == "lightning"
    _assert_decoupled_guarded_profile(profile)
    model = DecisionModel("lightning")
    assert model.calibration is not None
    assert model.calibration.temperatures == profile.temperatures
    assert model.calibration.statement_temperature == profile.statement_temperature
    assert model.calibration.score_temperature == profile.score_temperature


def test_saif_ships_a_profile_and_uses_it_by_default():
    profile = CalibrationProfile.load(BUNDLED_PROFILES / "saif.json")
    spec = MODEL_SPECS["saif"]
    assert profile.backend == "saif"
    assert profile.model == spec["model_id"]
    assert profile.revision == spec["revision"]
    assert profile.max_length == 8192
    assert profile.precision == "q4"
    _assert_decoupled_guarded_profile(profile)
    model = DecisionModel("saif")
    assert model.calibration is not None
    assert model.calibration.temperatures == profile.temperatures
    assert DecisionModel("saif", max_length=2048).calibration is None
    assert DecisionModel("saif", calibration=False).calibration is None


def test_largha_ships_a_cpu_profile_and_uses_it_by_default():
    profile = CalibrationProfile.load(BUNDLED_PROFILES / "largha.json")
    spec = MODEL_SPECS["largha"]
    assert profile.backend == "largha"
    assert profile.model == spec["model_id"]
    assert profile.revision == spec["revision"]
    assert profile.max_length == 2048
    assert profile.precision == "float32"
    _assert_decoupled_guarded_profile(profile)
    model = DecisionModel("largha", device="cpu")
    assert model.calibration is not None
    assert model.calibration.temperatures == profile.temperatures
    assert DecisionModel("largha", device="cpu", max_length=512).calibration is None
    assert DecisionModel("largha", device="cpu", calibration=False).calibration is None


def test_a_different_context_or_an_explicit_opt_out_runs_uncalibrated():
    assert DecisionModel("lightning", max_length=2048).calibration is None
    assert DecisionModel("lightning", calibration=False).calibration is None


def test_backends_without_a_shipped_profile_are_unchanged():
    assert DecisionModel("demo").calibration is None


def test_cli_profile_values():
    assert _profile(None) is None
    assert _profile("none") is False


def test_no_bundled_or_repo_profile_claims_target_risk_or_certified_ltt():
    """Bundled core.jsonl profiles must never claim finite-sample target_risk / LTT guarantees."""
    import json
    from pathlib import Path

    repo_calibration_dir = Path(__file__).resolve().parents[1] / "calibration"
    bundled_files = sorted(BUNDLED_PROFILES.glob("*.json"))
    repo_files = sorted(repo_calibration_dir.glob("*.json"))
    assert len(bundled_files) >= 5

    for path in [*bundled_files, *repo_files]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        profile = CalibrationProfile.load(path)
        assert profile.ltt_certificate is None, f"{path} unexpectedly carries an LTT certificate"
        assert profile.certified_cutoff() is None
        assert profile.certified_cutoff(2) is None
        assert raw.get("ltt_certificate") is None
        assert "target_risk" not in raw
        assert "certified_cutoffs" not in raw
        for key, entry in (profile.empirical_cutoffs or {}).items():
            assert entry["certified"] is False, (
                f"{path} empirical_cutoffs[{key}] is marked certified"
            )
            assert "target_risk" not in entry

    for mirrored in ("base.json", "base-float32.json"):
        assert CalibrationProfile.load(repo_calibration_dir / mirrored) == CalibrationProfile.load(
            BUNDLED_PROFILES / mirrored
        )
