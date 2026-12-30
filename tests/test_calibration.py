import pytest
from pydantic import ValidationError
from test_core import FixedBackend, StatementBackend

import opendecision
import opendecision.calibration as calibration_mod
from opendecision import CalibrationProfile, DecisionModel, fit_temperature
from opendecision.confidence import softmax
from opendecision.errors import CalibrationError


def fit(**kwargs):
    kwargs.setdefault("per_choice_count", False)
    return fit_temperature(
        [[5, 0], [0, 5], [5, 0], [0, 5]],
        [0, 1, 1, 0],
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
        **kwargs,
    )


def mixed_rows(binary=40, quad=40):
    """Overconfident binary rows and underconfident four-way rows in one dataset."""
    rows, labels = [], []
    for index in range(binary):
        rows.append([9.0, 0.0] if index % 2 == 0 else [0.0, 9.0])
        # A third of the confident binary rows are wrong, so they need smoothing.
        labels.append((index % 2) if index % 3 else (1 - index % 2))
    for index in range(quad):
        target = index % 4
        row = [0.0] * 4
        row[target] = 0.4
        rows.append(row)
        labels.append(target)
    return rows, labels


def test_scaling_improves_overconfident_calibration_set_and_roundtrips(tmp_path):
    profile = fit()
    assert profile.temperature > 1
    assert profile.nll_after < profile.nll_before
    assert sum(profile.transform([5, 0])) == pytest.approx(1)
    profile.save(tmp_path / "profile.json")
    assert CalibrationProfile.load(tmp_path / "profile.json") == profile


def test_calibration_is_explicit_and_preserves_normalized_scores():
    model = DecisionModel(backend=FixedBackend(), calibration=fit())
    result = model.choose(state="", question="?", choices=["a", "b"])
    assert result.calibrated_probabilities == result.probabilities
    assert result.normalized_probabilities["a"] > result.probabilities["a"]
    assert result.metadata["calibrated"]


def test_per_count_temperatures_beat_one_pooled_temperature():
    rows, labels = mixed_rows()
    shared = dict(backend="fixture", model="fixture-v1", revision="abc123")
    pooled = fit_temperature(rows, labels, per_choice_count=False, **shared)
    per_count = fit_temperature(rows, labels, **shared)
    assert pooled.temperatures is None
    assert set(per_count.temperatures) == {"2", "4"}
    # Confident-but-wrong binary rows need smoothing; flat four-way rows need sharpening.
    assert per_count.temperature_for(2) > 1 > per_count.temperature_for(4)
    assert per_count.nll_after < pooled.nll_after < pooled.nll_before
    assert per_count.covers(2) and per_count.covers(4)
    assert per_count.covers(3) is False
    # An unfitted count still gets the pooled fallback rather than an error.
    assert per_count.temperature_for(3) == pytest.approx(per_count.temperature)


def test_counts_below_the_minimum_fall_back_to_pooled():
    rows, labels = mixed_rows(binary=40, quad=6)
    profile = fit_temperature(
        rows, labels, backend="f", model="f", revision="r", min_rows_per_count=25
    )
    assert set(profile.temperatures) == {"2"}
    assert profile.temperature_for(4) == pytest.approx(profile.temperature)
    assert profile.covers(4) is False
    with pytest.raises(CalibrationError, match="min_rows_per_count"):
        fit_temperature(rows, labels, backend="f", model="f", revision="r", min_rows_per_count=1)


def test_transform_and_results_use_the_count_specific_temperature():
    rows, labels = mixed_rows()
    profile = fit_temperature(
        rows, labels, backend="fixture", model="fixture-v1", revision="abc123"
    )
    binary = profile.transform([1.0, 0.0])
    quad = profile.transform([1.0, 0.0, 0.0, 0.0])
    assert binary == pytest.approx(softmax([1.0, 0.0], profile.temperature_for(2)))
    assert quad == pytest.approx(softmax([1.0, 0.0, 0.0, 0.0], profile.temperature_for(4)))
    model = DecisionModel(backend=FixedBackend([1.0, 0.0]), calibration=profile)
    result = model.choose(state="", question="?", choices=["a", "b"])
    assert result.metadata["calibration_temperature"] == pytest.approx(profile.temperature_for(2))
    assert result.metadata["calibration_covers_choice_count"] is True
    plain = DecisionModel(backend=FixedBackend()).choose(state="", question="?", choices=["a", "b"])
    assert plain.metadata["calibration_temperature"] is None


@pytest.mark.parametrize("temperatures", [{"1": 2.0}, {"a": 2.0}, {"2": 0.0}, {"2": -1.0}])
def test_invalid_temperature_maps_are_rejected(temperatures):
    with pytest.raises(ValidationError):
        fit().model_copy(update={"temperatures": temperatures}).model_validate(
            {**fit().model_dump(), "temperatures": temperatures}
        )


def test_profile_records_fitted_choice_counts_and_flags_unseen_sizes():
    profile = fit()
    assert (profile.choice_count_min, profile.choice_count_max) == (2, 2)
    assert profile.covers(2) is True
    assert profile.covers(3) is False
    legacy = profile.model_copy(update={"choice_count_min": None, "choice_count_max": None})
    assert legacy.covers(2) is None
    model = DecisionModel(backend=FixedBackend([3.0, 1.0, 0.5]), calibration=profile)
    inside = DecisionModel(backend=FixedBackend(), calibration=profile)
    assert inside.choose(state="", question="?", choices=["a", "b"]).metadata[
        "calibration_covers_choice_count"
    ]
    outside = model.choose(state="", question="?", choices=["a", "b", "c"])
    assert outside.metadata["calibration_covers_choice_count"] is False
    assert outside.metadata["calibrated"]
    uncalibrated = DecisionModel(backend=FixedBackend()).choose(
        state="", question="?", choices=["a", "b"]
    )
    assert uncalibrated.metadata["calibration_covers_choice_count"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "wrong"),
        ("revision", "wrong"),
        ("template", "short"),
        ("max_length", 256),
        ("precision", "float16"),
    ],
)
def test_profile_identity_must_match(field, value):
    with pytest.raises(CalibrationError, match=field):
        DecisionModel(backend=FixedBackend(), calibration=fit().model_copy(update={field: value}))


@pytest.mark.parametrize(
    "rows,labels",
    [([], []), ([[1, 0]], []), ([[1, 0]], [2]), ([[1, 0]], [True]), ([[float("nan"), 0]], [0])],
)
def test_bad_calibration_data(rows, labels):
    with pytest.raises(CalibrationError):
        fit_temperature(rows, labels, backend="x", model="x", revision="x")


def test_missing_profile_is_actionable(tmp_path):
    with pytest.raises(CalibrationError, match="Cannot load"):
        CalibrationProfile.load(tmp_path / "missing.json")


def test_statement_calibration_is_decoupled_from_binary_choice_t2():
    """Sharp NLI statement logits must never be crushed by 2-choice T_2 = 9.12."""
    profile = fit(per_choice_count=False).model_copy(
        update={
            "temperature": 2.273,
            "temperatures": {"2": 9.123, "4": 0.392, "12": 0.306},
            "statement_temperature": None,
            "score_temperature": None,
        }
    )
    sharp_nli = [4.2, -0.4, -3.9]
    sharp_decoder = [1.8, -1e4, -2.2]

    # When statement_temperature is None, transform_statement defaults to T = 1.0 (never T_2 = 9.123).
    assert profile.transform_statement(sharp_nli) == pytest.approx(softmax([4.2, -3.9], 1.0))
    assert profile.transform_statement([4.2, -3.9]) == pytest.approx(softmax([4.2, -3.9], 1.0))
    assert profile.transform_statement(sharp_decoder) == pytest.approx(softmax([1.8, -2.2], 1.0))

    stmt_model = DecisionModel(backend=StatementBackend(sharp_nli), calibration=profile)
    stmt_res = stmt_model.boolean(state="invoice paid", question="The invoice is paid.")
    assert stmt_res.probability == pytest.approx(softmax([4.2, -3.9], 1.0)[0])
    assert stmt_res.probability > 0.999
    assert stmt_res.unsupported == pytest.approx(softmax(sharp_nli)[1])
    assert stmt_res.decision.metadata["calibration_temperature"] == pytest.approx(1.0)
    assert stmt_res.decision.metadata["calibration_covers_choice_count"] is False

    # Meanwhile 2-way choice on the exact same model still uses T_choice["2"] = 9.123.
    choice_backend = StatementBackend(sharp_nli)
    choice_backend.scores = [4.2, -3.9]
    choice_model = DecisionModel(backend=choice_backend, calibration=profile)
    choice_res = choice_model.choose(
        state="invoice paid", question="Status?", choices=["yes", "no"]
    )
    assert choice_res.probabilities["yes"] == pytest.approx(softmax([4.2, -3.9], 9.123)[0])
    assert choice_res.metadata["calibration_temperature"] == pytest.approx(9.123)

    # Explicit statement_temperature scales statements (including binary-choice boolean fallback).
    tuned = profile.model_copy(update={"statement_temperature": 0.5})
    tuned_stmt = DecisionModel(backend=StatementBackend(sharp_nli), calibration=tuned).boolean(
        state="invoice paid", question="The invoice is paid."
    )
    assert tuned_stmt.probability == pytest.approx(softmax([4.2, -3.9], 0.5)[0])
    assert tuned_stmt.decision.metadata["calibration_temperature"] == pytest.approx(0.5)
    assert tuned_stmt.decision.metadata["calibration_covers_choice_count"] is True

    fallback_bool = DecisionModel(backend=FixedBackend([2.0, 0.0]), calibration=tuned).boolean(
        state="s", question="claim"
    )
    assert fallback_bool.method == "binary_choice"
    assert fallback_bool.probability == pytest.approx(softmax([2.0, 0.0], 0.5)[0])
    assert fallback_bool.decision.metadata["calibration_temperature"] == pytest.approx(0.5)


def test_score_uses_single_pooled_temperature_across_k3_and_k4_rubrics():
    """Ordinal score uses one pooled T_score across all K, never T_choice[K]."""
    ord_rows = []
    ord_labels = []
    # Underconfident K=4 calibration rubrics and K=3 rubrics pooled together.
    for idx in range(24):
        target4 = idx % 4
        r4 = [0.0] * 4
        r4[target4] = 0.6
        ord_rows.append(r4)
        ord_labels.append(target4)
        target3 = idx % 3
        r3 = [0.0] * 3
        r3[target3] = 0.6
        ord_rows.append(r3)
        ord_labels.append(target3)

    choice_rows, choice_labels = mixed_rows(binary=30, quad=30)
    profile = fit_temperature(
        choice_rows,
        choice_labels,
        ordinal_rows=ord_rows,
        ordinal_labels=ord_labels,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
    )
    assert profile.score_temperature is not None
    assert profile.score_temperature < 1.0
    # Deliberately make T_choice["4"] huge so coupling would flatten K=4 scores.
    decoupled = profile.model_copy(
        update={
            "temperature": 5.0,
            "temperatures": {"2": 9.0, "3": 7.5, "4": 8.5},
            "statement_temperature": 2.0,
            "score_temperature": 0.4,
        }
    )

    model_k3 = DecisionModel(backend=FixedBackend([0.0, 0.0, 1.2]), calibration=decoupled)
    res_k3 = model_k3.score(state="s", question="Severity?", levels=["low", "medium", "high"])
    expected_k3 = softmax([0.0, 0.0, 1.2], 0.4)
    assert [res_k3.probabilities[str(i)] for i in range(3)] == pytest.approx(expected_k3)
    assert res_k3.decision.metadata["calibration_temperature"] == pytest.approx(0.4)

    model_k4 = DecisionModel(backend=FixedBackend([0.0, 0.0, 0.0, 1.2]), calibration=decoupled)
    res_k4 = model_k4.score(
        state="s", question="Severity?", levels=["none", "low", "medium", "high"]
    )
    expected_k4 = softmax([0.0, 0.0, 0.0, 1.2], 0.4)
    assert [res_k4.probabilities[str(i)] for i in range(4)] == pytest.approx(expected_k4)
    assert res_k4.decision.metadata["calibration_temperature"] == pytest.approx(0.4)

    # Mixed ask() batch dispatches choice -> T_choice, boolean -> T_statement, score -> T_score.
    mixed_backend = StatementBackend([2.0, 0.0, -1.0])
    mixed_backend.scores = [0.0, 0.0, 0.0, 1.2]
    mixed_model = DecisionModel(backend=mixed_backend, calibration=decoupled)
    answers = mixed_model.ask(
        state="outage",
        questions={
            "pick4": {"type": "choice", "question": "Which?", "choices": ["a", "b", "c", "d"]},
            "verify": {"type": "boolean", "statement": "There is an outage."},
            "rate4": {"type": "score", "question": "Severity?", "levels": ["l0", "l1", "l2", "l3"]},
        },
    )
    assert answers["pick4"].metadata["calibration_temperature"] == pytest.approx(8.5)
    assert answers["verify"].decision.metadata["calibration_temperature"] == pytest.approx(2.0)
    assert answers["rate4"].decision.metadata["calibration_temperature"] == pytest.approx(0.4)


def test_audit_exclusions_no_residual_calibrator_or_noul_floor():
    """Confirm excluded ResidualCalibrator and noul_floor do not exist anywhere."""
    assert not hasattr(opendecision, "ResidualCalibrator")
    assert not hasattr(calibration_mod, "ResidualCalibrator")
    assert not hasattr(opendecision, "noul_floor")
    assert not hasattr(calibration_mod, "noul_floor")
    assert "noul_floor" not in CalibrationProfile.model_fields
    with pytest.raises(ValidationError):
        CalibrationProfile.model_validate({**fit().model_dump(), "noul_floor": 0.801})


def test_group_clustered_bootstrap_validation_ece_guard_rejects_overfit_temperatures():
    """Corrupted calibration clusters that regress validation ECE fall back safely."""
    # Corrupted calibration choice set: binary rows are inverted (0% accurate at logit 6 -> T_2 = 100),
    # 4-way rows are flat-but-wrong (pushing T_4 high), while held-out validation is well-calibrated
    # at pooled T_choice ~ 1.5 for K=2 and T=1.0 for statements/scores.
    cal_choice_rows, cal_choice_labels, cal_choice_groups = [], [], []
    # Overall choice calibration is moderately overconfident (needs T_pool > 1),
    # while K=2 calibration has corrupted groups pushing raw T_2 -> 100.
    for g in range(6):
        for idx in range(10):
            cal_choice_rows.append([4.0, 0.0])
            # Only 20% accurate in K=2 calibration -> raw T_2 shoots to 100.0!
            cal_choice_labels.append(0 if idx < 2 else 1)
            cal_choice_groups.append(f"cal-k2-g{g}")
    for g in range(6):
        for idx in range(10):
            cal_choice_rows.append([3.0, 0.0, 0.0, 0.0])
            # 70% accurate at raw confidence ~0.87 -> moderate smoothing T > 1 helps.
            cal_choice_labels.append(0 if idx < 7 else 1)
            cal_choice_groups.append(f"cal-k4-g{g}")

    # Held-out validation: K=2 is ~82% accurate at raw logit 2.5 (raw conf 0.924 -> pooled T ~ 2
    # gives conf ~0.78, close to 0.82, whereas raw T_2 = 100 collapses conf to 0.506 -> big ECE regression!).
    val_choice_rows, val_choice_labels, val_choice_groups = [], [], []
    for g in range(4):
        for idx in range(10):
            val_choice_rows.append([2.5, 0.0])
            val_choice_labels.append(0 if idx < 8 else 1)
            val_choice_groups.append(f"val-k2-g{g}")
    for g in range(4):
        for idx in range(10):
            val_choice_rows.append([3.0, 0.0, 0.0, 0.0])
            val_choice_labels.append(0 if idx < 6 else 1)
            val_choice_groups.append(f"val-k4-g{g}")

    # Corrupted statement calibration wants extreme sharpening (100% accurate at logit 0.5 -> T_stmt = 0.05),
    # whereas held-out statement validation is already calibrated at T = 1.0 (75% accurate at logit 1.1 -> p=0.75).
    cal_stmt_rows = [[0.5, 0.0]] * 30
    cal_stmt_labels = [0] * 30
    cal_stmt_groups = [f"cal-st-g{i // 5}" for i in range(30)]
    val_stmt_rows = [[1.1, 0.0]] * 40
    val_stmt_labels = [0 if (i % 4 != 0) else 1 for i in range(40)]
    val_stmt_groups = [f"val-st-g{i // 10}" for i in range(40)]

    # Corrupted ordinal score calibration wants extreme sharpening (T_score = 0.05),
    # whereas held-out ordinal validation is already calibrated at T = 1.0.
    cal_ord_rows = [[0.6, 0.0, 0.0, 0.0]] * 30
    cal_ord_labels = [0] * 30
    cal_ord_groups = [f"cal-sc-g{i // 5}" for i in range(30)]
    val_ord_rows = [[1.5, 0.0, 0.0]] * 40
    val_ord_labels = [0 if (i % 10 < 7) else 1 for i in range(40)]
    val_ord_groups = [f"val-sc-g{i // 10}" for i in range(40)]

    p1 = fit_temperature(
        cal_choice_rows,
        cal_choice_labels,
        cluster_ids=cal_choice_groups,
        validation_rows=val_choice_rows,
        validation_labels=val_choice_labels,
        validation_cluster_ids=val_choice_groups,
        statement_rows=cal_stmt_rows,
        statement_labels=cal_stmt_labels,
        statement_cluster_ids=cal_stmt_groups,
        validation_statement_rows=val_stmt_rows,
        validation_statement_labels=val_stmt_labels,
        validation_statement_cluster_ids=val_stmt_groups,
        ordinal_rows=cal_ord_rows,
        ordinal_labels=cal_ord_labels,
        ordinal_cluster_ids=cal_ord_groups,
        validation_ordinal_rows=val_ord_rows,
        validation_ordinal_labels=val_ord_labels,
        validation_ordinal_cluster_ids=val_ord_groups,
        bootstrap_replicates=200,
        bootstrap_seed=42,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
    )
    # Deterministic seeded bootstrap produces identical diagnostics across runs.
    p2 = fit_temperature(
        cal_choice_rows,
        cal_choice_labels,
        cluster_ids=cal_choice_groups,
        validation_rows=val_choice_rows,
        validation_labels=val_choice_labels,
        validation_cluster_ids=val_choice_groups,
        statement_rows=cal_stmt_rows,
        statement_labels=cal_stmt_labels,
        statement_cluster_ids=cal_stmt_groups,
        validation_statement_rows=val_stmt_rows,
        validation_statement_labels=val_stmt_labels,
        validation_statement_cluster_ids=val_stmt_groups,
        ordinal_rows=cal_ord_rows,
        ordinal_labels=cal_ord_labels,
        ordinal_cluster_ids=cal_ord_groups,
        validation_ordinal_rows=val_ord_rows,
        validation_ordinal_labels=val_ord_labels,
        validation_ordinal_cluster_ids=val_ord_groups,
        bootstrap_replicates=200,
        bootstrap_seed=42,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
    )
    assert p1.diagnostics == p2.diagnostics
    assert p1.diagnostics["bootstrap_replicates"] == 200

    # Overfitted K=2 choice bucket (raw T_2 = 100.0) was rejected back to pooled T_choice!
    k2_diag = p1.diagnostics["primitives"]["choice"]["by_count"]["2"]
    assert k2_diag["raw_temperature"] > 20.0
    assert k2_diag["rejected"] is True
    assert p1.temperature_for(2) == pytest.approx(p1.temperature)

    # Overfitted T_statement and T_score were rejected back to 1.0!
    stmt_diag = p1.diagnostics["primitives"]["statement"]
    assert stmt_diag["rejected"] is True
    assert p1.statement_temperature == pytest.approx(1.0)

    score_diag = p1.diagnostics["primitives"]["score"]
    assert score_diag["rejected"] is True
    assert p1.score_temperature == pytest.approx(1.0)

    # Safety invariant: 0 primitives regress validation ECE.
    for prim_diag in p1.diagnostics["primitives"].values():
        val_info = prim_diag["validation"]
        assert val_info["ece_selected"] <= val_info["ece_baseline"] + 1e-12


def test_legacy_v020_calibration_profile_json_backwards_compatibility(tmp_path):
    """Legacy v0.2.0 profile JSON without statement_temperature or score_temperature loads cleanly."""
    legacy_payload = {
        "version": 1,
        "method": "temperature_scaling",
        "temperature": 2.2733156212699366,
        "temperatures": {
            "2": 9.123037811325341,
            "4": 0.3917847002611409,
            "12": 0.30625199851071,
        },
        "backend": "fixture",
        "model": "fixture-v1",
        "revision": "abc123",
        "template": "default",
        "task_family": "objective_agent_control",
        "max_length": 512,
        "precision": "float32",
        "dataset_sha256": "914ad6aaac290b4ba10ef5d40abd5a41b30e0cfe5cd0e3942c0ecdc46c28bfd3",
        "split": "calibration",
        "sample_count": 741,
        "choice_count_min": 2,
        "choice_count_max": 12,
        "nll_before": 1.1779835015331481,
        "nll_after": 0.9603052506401901,
        "created_at": "2026-09-18T14:44:45.070402+00:00",
    }
    legacy_path = tmp_path / "legacy-v020.json"
    import json

    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded = CalibrationProfile.load(legacy_path)
    assert loaded.statement_temperature is None
    assert loaded.score_temperature is None
    assert loaded.diagnostics is None
    assert loaded.temperature_for(2) == pytest.approx(9.123037811325341)
    # Missing statement_temperature and score_temperature default safely to 1.0 identity, NEVER T_choice!
    assert loaded.transform_statement([3.5, 0.0, -3.5]) == pytest.approx(softmax([3.5, -3.5], 1.0))
    assert loaded.transform_score([0.0, 1.0, 2.0, 3.0]) == pytest.approx(
        softmax([0.0, 1.0, 2.0, 3.0], 1.0)
    )
    assert loaded.empirical_cutoffs is None
    assert loaded.ltt_certificate is None
    assert loaded.empirical_cutoff(2) is None
    assert loaded.certified_cutoff(2) is None


def _logit_row_for_prob(p: float) -> list[float]:
    import math

    return [math.log(p / (1.0 - p)), 0.0]


def test_calibration_error_exported_from_top_level_and_calibration_module():
    from opendecision.errors import OpenDecisionError

    assert opendecision.CalibrationError is CalibrationError
    assert calibration_mod.CalibrationError is CalibrationError
    assert issubclass(CalibrationError, OpenDecisionError)


def test_analytical_binomial_bounds_58_vs_59_and_large_n_stability():
    from opendecision.calibration import (
        binomial_pvalue,
        fit_ltt_cutoff,
        ltt_min_accepted_samples,
    )

    assert ltt_min_accepted_samples(0.05, 0.05) == 59
    assert binomial_pvalue(0, 58, 0.05) == pytest.approx(0.95**58, rel=1e-12)
    assert binomial_pvalue(0, 58, 0.05) > 0.05
    assert binomial_pvalue(0, 59, 0.05) == pytest.approx(0.95**59, rel=1e-12)
    assert binomial_pvalue(0, 59, 0.05) <= 0.05

    # n = 58 zero-error i.i.d. examples CANNOT certify alpha=0.05, delta=0.05 -> raises CalibrationError.
    rows_58 = [_logit_row_for_prob(0.92) for _ in range(58)]
    with pytest.raises(CalibrationError, match="n_min=59"):
        fit_ltt_cutoff(rows_58, [0] * 58, target_risk=0.05, delta=0.05, iid=True)

    # n = 59 zero-error i.i.d. examples certifies alpha=0.05, delta=0.05 cleanly!
    # Also note scores are 0.92 < 1.0, proving starting threshold tau_1 is chosen from
    # unlabeled scores (n(tau) >= 59) rather than failing at tau = 1.0 where n(1.0) = 0.
    rows_59 = [_logit_row_for_prob(0.92) for _ in range(59)]
    cert_59 = fit_ltt_cutoff(rows_59, [0] * 59, target_risk=0.05, delta=0.05, iid=True)
    assert cert_59["certified"] is True
    assert cert_59["min_required_accepted"] == 59
    assert cert_59["start_threshold"] == pytest.approx(0.92)
    assert cert_59["certified_threshold"] == pytest.approx(0.0)
    assert cert_59["accepted_count"] == 59
    assert cert_59["error_count"] == 0
    assert cert_59["p_value"] == pytest.approx(0.95**59, rel=1e-12)

    # Large n = 5,000 numerical stability in log space (zero SciPy/NumPy, no overflow/underflow).
    p_zero_5000 = binomial_pvalue(0, 5000, 0.05)
    assert 0.0 <= p_zero_5000 < 1e-100
    p_low_err_5000 = binomial_pvalue(150, 5000, 0.05)  # 3.0% observed error vs 5.0% target
    assert 0.0 < p_low_err_5000 < 1e-8
    p_high_err_5000 = binomial_pvalue(260, 5000, 0.05)  # 5.2% observed error vs 5.0% target
    assert 0.5 < p_high_err_5000 <= 1.0

    rows_5000 = [_logit_row_for_prob(0.95) for _ in range(2500)] + [
        _logit_row_for_prob(0.75) for _ in range(2500)
    ]
    # 50 errors out of 5,000 (1.0% error) certifies down to 0.0 cleanly at n = 5,000.
    labels_5000 = [0] * 4950 + [1] * 50
    cert_5000 = fit_ltt_cutoff(rows_5000, labels_5000, target_risk=0.05, delta=0.05, iid=True)
    assert cert_5000["certified"] is True
    assert cert_5000["accepted_count"] == 5000
    assert cert_5000["error_count"] == 50
    assert cert_5000["p_value"] < 1e-15


def test_downward_fixed_sequence_ltt_stops_at_first_non_monotone_uncertified_threshold():
    """Downward LTT must stop at the first uncertified threshold and never skip over it."""
    from opendecision.calibration import binomial_pvalue, fit_ltt_cutoff

    # Construct a non-monotone selective-error dataset across 3 confidence tiers:
    # - Tier 1 (score ~0.96): 65 examples, 0 errors -> e(0.95)=0, n(0.95)=65, p_val=0.0357 <= 0.05 (CERTIFIED)
    # - Tier 2 (score ~0.86): 10 examples, 6 errors -> e(0.85)=6, n(0.85)=75, err=8.0%, p_val=0.835 > 0.05 (UNCERTIFIED!)
    # - Tier 3 (score ~0.66): 300 examples, 0 errors -> e(0.65)=6, n(0.65)=375, err=1.6%, p_val=0.00073 <= 0.05!
    rows = (
        [_logit_row_for_prob(0.96) for _ in range(65)]
        + [_logit_row_for_prob(0.86) for _ in range(10)]
        + [_logit_row_for_prob(0.66) for _ in range(300)]
    )
    labels = [0] * 65 + ([1] * 6 + [0] * 4) + [0] * 300

    # Confirm the non-monotonicity trap: naive p-value at 0.65 is << 0.05 even though 0.85 fails!
    assert binomial_pvalue(0, 65, 0.05) <= 0.05
    assert binomial_pvalue(6, 75, 0.05) > 0.05
    assert binomial_pvalue(6, 375, 0.05) < 0.001

    cert = fit_ltt_cutoff(
        rows,
        labels,
        target_risk=0.05,
        delta=0.05,
        iid=True,
        thresholds=[0.99, 0.95, 0.90, 0.85, 0.75, 0.65, 0.50],
    )
    # Unlabeled start skips 0.99 (n=0 < 59), starts at 0.95 (n=65 >= 59), certifies 0.95 and 0.90,
    # stops IMMEDIATELY at 0.85 (p_val > 0.05), and NEVER skips down to 0.65!
    assert cert["start_threshold"] == pytest.approx(0.95)
    assert cert["certified_threshold"] == pytest.approx(0.90)
    assert cert["stopped_at_threshold"] == pytest.approx(0.85)
    assert cert["stopped_p_value"] > 0.05
    assert cert["accepted_count"] == 65
    assert cert["error_count"] == 0
    assert cert["tested_steps"] == 3  # tested 0.95, 0.90, 0.85 and stopped

    # If even tau_1 fails (e.g. 5 errors in Tier 1 out of 65 -> p_val > 0.05), downward LTT raises
    # CalibrationError even though Tier 3 (5 errors out of 375 -> p_val < 0.001) has tiny error!
    bad_top_labels = ([1] * 5 + [0] * 60) + [0] * 10 + [0] * 300
    assert binomial_pvalue(5, 375, 0.05) < 0.001
    with pytest.raises(CalibrationError, match="starting threshold"):
        fit_ltt_cutoff(
            rows,
            bad_top_labels,
            target_risk=0.05,
            delta=0.05,
            iid=True,
            thresholds=[0.95, 0.85, 0.65],
        )


def test_ltt_iid_and_correlation_guardrails_and_profile_validation():
    from opendecision.calibration import CORE_DATASET_SHA256, fit_ltt_cutoff

    rows = [_logit_row_for_prob(0.93) for _ in range(65)]
    labels = [0] * 65

    # Missing iid=True raises CalibrationError.
    with pytest.raises(CalibrationError, match="iid=True"):
        fit_ltt_cutoff(rows, labels, target_risk=0.05)

    # Duplicate seed_ids or cluster_ids raises CalibrationError even with iid=True.
    dup_seeds = [f"seed-{i // 2}" for i in range(65)]
    with pytest.raises(CalibrationError, match="duplicate seed"):
        fit_ltt_cutoff(rows, labels, target_risk=0.05, iid=True, seed_ids=dup_seeds)

    dup_clusters = [f"group-{i // 5}" for i in range(65)]
    with pytest.raises(CalibrationError, match="duplicate cluster"):
        fit_ltt_cutoff(rows, labels, target_risk=0.05, iid=True, cluster_ids=dup_clusters)

    # Known correlated core.jsonl SHA-256 raises CalibrationError.
    with pytest.raises(CalibrationError, match="core.jsonl"):
        fit_ltt_cutoff(
            rows,
            labels,
            target_risk=0.05,
            iid=True,
            dataset_sha256=CORE_DATASET_SHA256,
        )

    # Forged LTT certificate with < 59 accepted samples is rejected by CalibrationProfile validator.
    base_prof = fit()
    forged_cert = {
        "certified": True,
        "method": "fixed_sequence_downward_ltt",
        "iid_assumed": True,
        "metric": "abstain_threshold",
        "target_risk": 0.05,
        "delta": 0.05,
        "confidence_level": 0.95,
        "min_required_accepted": 59,
        "sample_count": 32,
        "accepted_count": 32,
        "error_count": 0,
        "certified_threshold": 0.8,
        "p_value": 0.01,
    }
    with pytest.raises(ValidationError, match="n_min"):
        CalibrationProfile.model_validate(
            {**base_prof.model_dump(), "ltt_certificate": forged_cert}
        )

    # Empirical cutoffs claiming certified=True or target_risk are rejected by CalibrationProfile.
    with pytest.raises(ValidationError, match="certified=False"):
        CalibrationProfile.model_validate(
            {
                **base_prof.model_dump(),
                "empirical_cutoffs": {
                    "2": {
                        "certified": True,
                        "sample_count": 50,
                        "abstain_threshold": 0.7,
                        "margin_threshold": 0.4,
                        "selective_error": 0.02,
                        "coverage": 0.9,
                    }
                },
            }
        )


def test_empirical_per_k_validation_cutoffs_prevent_cross_k_margin_collapse():
    # K=2 validation has wide margins [0.60..0.90], while K=12 validation has small margins [0.12..0.28]
    # that are 100% accurate above margin 0.18.
    val_rows = (
        [[2.2, 0.0]] * 20
        + [[0.3, 0.0]] * 10  # lower-margin K=2 rows have errors
        + [[1.4, 0.4] + [-2.0] * 10] * 25
    )
    val_labels = [0] * 20 + [1] * 10 + [0] * 25
    profile = fit_temperature(
        val_rows,
        val_labels,
        validation_rows=val_rows,
        validation_labels=val_labels,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
    )
    assert profile.ltt_certificate is None
    assert profile.certified_cutoff(2) is None
    assert set(profile.empirical_cutoffs) == {"2", "12", "pooled"}

    c2 = profile.empirical_cutoff(2)
    c12 = profile.empirical_cutoff(12)
    cpool = profile.empirical_cutoff("pooled")
    assert c2 is not None and c12 is not None and cpool is not None
    assert c2["certified"] is False and c12["certified"] is False and cpool["certified"] is False
    assert c2["sample_count"] == 30
    assert c12["sample_count"] == 25
    assert c2["margin_threshold"] > 0.5
    assert c12["margin_threshold"] == pytest.approx(0.0)
    # Unseen K=7 returns None by default (no silent cross-K margin collapse), unless fallback_pooled=True.
    assert profile.empirical_cutoff(7) is None
    assert profile.empirical_cutoff(7, fallback_pooled=True) == cpool


def test_ltt_huge_n_zero_error_stability_infeasible_bounds_and_certificate_validation():
    from opendecision.calibration import (
        MAX_FEASIBLE_LTT_SAMPLES,
        binomial_pvalue,
        fit_ltt_cutoff,
        ltt_min_accepted_samples,
    )

    # 1. binomial_pvalue(0, huge_trials, alpha) never calls math.lgamma(trials + 1) -> no OverflowError!
    assert binomial_pvalue(0, 10**18, 0.05) == 0.0
    assert binomial_pvalue(0, 10**305, 0.05) == 0.0

    # 2. ltt_min_accepted_samples rejects infeasible tiny alpha (> 10**12 samples) immediately.
    with pytest.raises(CalibrationError, match="Infeasible LTT"):
        ltt_min_accepted_samples(1e-20, 0.05)
    with pytest.raises(CalibrationError, match="Infeasible LTT"):
        ltt_min_accepted_samples(1e-320, 0.05)
    assert ltt_min_accepted_samples(1e-6, 0.05) <= MAX_FEASIBLE_LTT_SAMPLES

    # 3. _validate_ltt_certificate_dict catches CalibrationError -> Pydantic ValidationError,
    # verifies exact p_value & threshold equality, forbids recursive by_choice_count,
    # and routes primitive="choice" vs primitive="statement".
    rows_65 = [_logit_row_for_prob(0.94) for _ in range(65)]
    valid_cert = fit_ltt_cutoff(rows_65, [0] * 65, target_risk=0.05, delta=0.05, iid=True)
    base_dump = fit().model_dump()

    # Valid choice certificate + valid 1-level by_choice_count
    valid_with_sub = {**valid_cert, "by_choice_count": {"2": dict(valid_cert)}}
    prof_choice = CalibrationProfile.model_validate(
        {**base_dump, "ltt_certificate": valid_with_sub}
    )
    assert prof_choice.certified_cutoff(2) is not None
    assert prof_choice.certified_cutoff(primitive="statement") is None

    # Valid statement certificate separates cleanly from choice
    stmt_cert = fit_ltt_cutoff(
        rows_65, [0] * 65, target_risk=0.05, delta=0.05, iid=True, primitive="statement"
    )
    prof_stmt = CalibrationProfile.model_validate({**base_dump, "ltt_certificate": stmt_cert})
    assert prof_stmt.certified_cutoff(primitive="statement") is not None
    assert prof_stmt.certified_cutoff(primitive="choice") is None
    assert prof_stmt.certified_cutoff(4, primitive="statement") is None

    # Infeasible target_risk inside forged dict raises ValidationError (not raw CalibrationError)
    with pytest.raises(ValidationError, match="Infeasible LTT"):
        CalibrationProfile.model_validate(
            {**base_dump, "ltt_certificate": {**valid_cert, "target_risk": 1e-20}}
        )

    # Forged p_value disagreeing with binomial_pvalue raises ValidationError
    with pytest.raises(ValidationError, match="p_value does not match"):
        CalibrationProfile.model_validate(
            {**base_dump, "ltt_certificate": {**valid_cert, "p_value": 1e-9}}
        )

    # Threshold field mismatch raises ValidationError
    with pytest.raises(ValidationError, match="abstain_threshold must equal certified_threshold"):
        CalibrationProfile.model_validate(
            {
                **base_dump,
                "ltt_certificate": {
                    **valid_cert,
                    "certified_threshold": 0.50,
                    "abstain_threshold": 0.75,
                },
            }
        )

    # Recursive by_choice_count inside a sub-certificate raises ValidationError
    nested_sub = {**valid_cert, "by_choice_count": {"2": dict(valid_cert)}}
    with pytest.raises(ValidationError, match="nested by_choice_count"):
        CalibrationProfile.model_validate(
            {
                **base_dump,
                "ltt_certificate": {**valid_cert, "by_choice_count": {"2": nested_sub}},
            }
        )


def test_extreme_near_chance_damping_oob_small_b_and_combined_per_count_diagnostics():
    # 1. Out-of-domain <50%-accurate K=2 slice with ~54% validation accuracy must NOT ship T_2 = 100.0!
    cal_rows = [[4.0, -4.0]] * 30
    cal_labels = [0] * 13 + [1] * 17  # 43.3% accuracy -> raw T_2 = 100.0
    cal_groups = [f"cg-{i // 5}" for i in range(30)]
    val_rows = [[4.0, -4.0]] * 40
    val_labels = [0] * 21 + [1] * 19  # 52.5% accuracy (T=100 would lower validation ECE/Brier/NLL!)
    val_groups = [f"vg-{i // 10}" for i in range(40)]

    prof = fit_temperature(
        cal_rows,
        cal_labels,
        cluster_ids=cal_groups,
        validation_rows=val_rows,
        validation_labels=val_labels,
        validation_cluster_ids=val_groups,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
    )
    assert prof.temperature == pytest.approx(1.0)
    assert prof.temperature_for(2) == pytest.approx(1.0)
    assert prof.transform([4.0, -4.0])[0] > 0.999
    assert prof.diagnostics["primitives"]["choice"]["by_count"]["2"]["rejected"] is True

    # 2. Small bootstrap_replicates (B=2 across 10 clusters -> several clusters have 0 OOB draws)
    # still activates the OOB cluster guard via any(oob_temps_by_cluster)!
    oob_rows = [[4.0, -4.0]] * 30
    oob_labels = [0] * 12 + [1] * 18
    oob_groups = [f"g-{i // 3}" for i in range(30)]
    oob_prof = fit_temperature(
        oob_rows,
        oob_labels,
        cluster_ids=oob_groups,
        bootstrap_replicates=2,
        bootstrap_seed=7,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
    )
    choice_val = oob_prof.diagnostics["primitives"]["choice"]["validation"]
    assert choice_val is not None
    assert choice_val["source"] == "oob_clusters"
    assert oob_prof.temperature == pytest.approx(1.0)
