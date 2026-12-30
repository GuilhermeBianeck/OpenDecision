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
