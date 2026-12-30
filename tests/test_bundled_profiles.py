"""Shipped calibration profiles apply only where their identity matches."""

from __future__ import annotations

import pytest

from opendecision import DecisionModel
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.backends.deberta import DebertaBackend
from opendecision.calibration import BUNDLED_PROFILES, CalibrationError, CalibrationProfile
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
    for k, bucket in by_count.items():
        val = bucket["validation"]
        if val is not None:
            assert val["ece_selected"] <= val["ece_baseline"] + 1e-12
        if profile.temperatures is not None and k in profile.temperatures:
            assert bucket["selected_temperature"] == pytest.approx(profile.temperatures[k])
            if profile.diagnostics["primitives"]["choice"].get("per_count_combined_rejected"):
                assert bucket["rejected"] is True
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
    auto_model = DecisionModel("base")
    assert auto_model.calibration is not None
    assert auto_model.backend._model is None
    assert DebertaBackend().precision is None
    assert DecisionModel("base", device="mps", max_length=512).calibration is None
    assert DecisionModel("base", device="mps", calibration=False).calibration is None


def test_lightning_ships_a_profile_and_uses_it_by_default():
    profile = CalibrationProfile.load(BUNDLED_PROFILES / "lightning.json")
    assert profile.backend == "lightning"
    _assert_decoupled_guarded_profile(profile)
    model = DecisionModel("lightning", device="mps")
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
    model = DecisionModel("saif", device="mps")
    assert model.calibration is not None
    assert model.calibration.temperatures == profile.temperatures
    assert DecisionModel("saif", device="mps", max_length=2048).calibration is None
    assert DecisionModel("saif", device="mps", calibration=False).calibration is None


def test_largha_ships_profiles_across_devices_without_t2_collapse():
    cpu_profile = CalibrationProfile.load(BUNDLED_PROFILES / "largha.json")
    bf16_profile = CalibrationProfile.load(BUNDLED_PROFILES / "largha-bfloat16.json")
    spec = MODEL_SPECS["largha"]
    for profile, expected_precision in ((cpu_profile, "float32"), (bf16_profile, "bfloat16")):
        assert profile.backend == "largha"
        assert profile.model == spec["model_id"]
        assert profile.revision == spec["revision"]
        assert profile.max_length == 2048
        assert profile.precision == expected_precision
        assert profile.temperature_for(2) == pytest.approx(1.0)
        assert profile.transform([4.0, -4.0])[0] > 0.999
        _assert_decoupled_guarded_profile(profile)
    for dev, expected_prec in (("cpu", "float32"), ("mps", "bfloat16"), ("cuda", "bfloat16")):
        model = DecisionModel("largha", device=dev)
        assert model.calibration is not None
        assert model.calibration.precision == expected_prec
        assert model.calibration.temperature_for(2) == pytest.approx(1.0)
    auto_largha = DecisionModel("largha")
    assert auto_largha.calibration is not None
    assert auto_largha.backend._model is None
    assert DecisionModel("largha", device="cpu", max_length=512).calibration is None
    assert DecisionModel("largha", device="cpu", calibration=False).calibration is None


def test_bundled_profile_no_torch_fallback_and_decoder_option_guards(monkeypatch):
    import sys

    # 1. Without torch installed, device="auto" falls back cleanly to float32 bundled profile offline.
    monkeypatch.setitem(sys.modules, "torch", None)
    base_no_torch = DecisionModel("base")
    assert base_no_torch.calibration is not None
    assert base_no_torch.calibration.precision == "float32"
    assert base_no_torch.backend._model is None

    # If backend.precision resolves to bfloat16 on first load, _refresh_bundled_calibration_if_needed re-binds!
    base_no_torch.backend.precision = "bfloat16"
    base_no_torch._refresh_bundled_calibration_if_needed()
    assert base_no_torch.calibration is not None
    assert base_no_torch.calibration.precision == "bfloat16"

    # 2. Non-default two_way, prompt_format, or reread_below skips the shipped bundled profile.
    assert DecisionModel("lightning", device="mps", two_way=False).calibration is None
    assert (
        DecisionModel(
            "lightning", device="mps", prompt_format="record-question-options-v1"
        ).calibration
        is None
    )
    assert DecisionModel("lightning", device="mps", reread_below=0.80).calibration is None

    # 3. Explicit calibration=... profile rejects mismatched fixed multi-order permutations.
    lightning_path = BUNDLED_PROFILES / "lightning.json"
    with pytest.raises(CalibrationError, match="permutations"):
        DecisionModel("lightning", device="mps", permutations=2, calibration=lightning_path)
    assert (
        DecisionModel(
            "lightning", device="mps", permutations="auto", calibration=lightning_path
        ).calibration
        is not None
    )


def test_a_different_context_or_an_explicit_opt_out_runs_uncalibrated():
    assert DecisionModel("lightning", device="mps", max_length=2048).calibration is None
    assert DecisionModel("lightning", device="mps", calibration=False).calibration is None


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
