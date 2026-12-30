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
