"""Decoupled cluster-bootstrap temperature scaling with held-out validation ECE guard."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from pydantic import Field, model_validator

from .confidence import softmax
from .errors import CalibrationError
from .metrics import percentile
from .schemas import PublicModel

BOOTSTRAP_DEFAULT_REPLICATES = 200
GUARD_TOLERANCE = 1e-12


class CalibrationProfile(PublicModel):
    """Portable model-bound calibration metadata with decoupled primitive temperatures."""

    version: int = Field(default=1, ge=1, le=1)
    method: Literal["temperature_scaling"] = "temperature_scaling"
    # Choice temperatures: pooled fallback plus optional per-K candidate buckets.
    temperature: float = Field(gt=0, allow_inf_nan=False)
    temperatures: dict[str, float] | None = None
    # Decoupled boolean/verification statement scalar temperature (never falls back to choice K=2).
    statement_temperature: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Decoupled single pooled ordinal rubric scalar temperature across all rubric sizes K=2..10.
    score_temperature: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    backend: str
    model: str
    revision: str
    template: str = "default"
    task_family: str = "general"
    max_length: int = 512
    precision: str = "float32"
    dataset_sha256: str | None = None
    split: Literal["calibration"] = "calibration"
    sample_count: int = Field(ge=1)
    # Number of candidates per fitted choice row.
    choice_count_min: int | None = Field(default=None, ge=2)
    choice_count_max: int | None = Field(default=None, ge=2)
    nll_before: float = Field(ge=0)
    nll_after: float = Field(ge=0)
    diagnostics: dict[str, Any] | None = None
    created_at: str

    @model_validator(mode="after")
    def valid_temperatures(self) -> CalibrationProfile:
        for key, value in (self.temperatures or {}).items():
            if not key.isdigit() or int(key) < 2:
                raise ValueError("temperatures keys must be candidate counts of at least two")
            if not math.isfinite(value) or value <= 0:
                raise ValueError("temperatures must be finite and positive")
        for scalar in (self.statement_temperature, self.score_temperature):
            if scalar is not None and (not math.isfinite(scalar) or scalar <= 0):
                raise ValueError("primitive temperatures must be finite and positive")
        return self

    def temperature_for(self, choice_count: int) -> float:
        """The choice temperature applied to a choice request with this many candidates."""
        if self.temperatures is not None:
            return self.temperatures.get(str(choice_count), self.temperature)
        return self.temperature

    @property
    def effective_statement_temperature(self) -> float:
        """Effective scalar temperature for boolean/statement scoring (1.0 when unset)."""
        return self.statement_temperature if self.statement_temperature is not None else 1.0

    @property
    def effective_score_temperature(self) -> float:
        """Effective pooled scalar temperature for ordinal rubric scoring (1.0 when unset)."""
        return self.score_temperature if self.score_temperature is not None else 1.0

    def transform(self, scores: Sequence[float]) -> list[float]:
        """Apply choice calibration without changing candidate ordering."""
        return softmax(scores, self.temperature_for(len(scores)))

    def transform_statement(self, logits: Sequence[float]) -> list[float]:
        """Apply decoupled statement calibration to [yes, no] or [entailment, neutral, contradiction].

        Both 3-way NLI ``[entailment, neutral, contradiction]`` and 2-way decoder/encoder
        ``[true, -1e4, false]`` statement logits resolve yes/no over ``[logits[0], logits[2]]``
        while leaving raw 3-way ``unsupported`` neutral mass untouched. Defaults to ``T = 1.0``
        when ``statement_temperature`` is ``None`` and never falls back to ``temperatures["2"]``.
        """
        if len(logits) == 3:
            if not all(math.isfinite(value) for value in logits):
                raise ValueError("statement logits must be finite")
            pair: Sequence[float] = (logits[0], logits[2])
        elif len(logits) == 2:
            if not all(math.isfinite(value) for value in logits):
                raise ValueError("statement logits must be finite")
            pair = logits
        else:
            raise ValueError(
                "statement logits must contain 2 ([yes, no]) or 3 "
                "([entailment, neutral, contradiction]) finite values"
            )
        return softmax(pair, self.effective_statement_temperature)

    def transform_score(self, logits: Sequence[float]) -> list[float]:
        """Apply decoupled pooled ordinal rubric calibration across any level count K=2..10.

        Defaults to ``T = 1.0`` when ``score_temperature`` is ``None`` and never falls back
        to ``temperatures[str(len(logits))]``.
        """
        if len(logits) < 2 or not all(math.isfinite(value) for value in logits):
            raise ValueError("score logits require at least two finite values")
        return softmax(logits, self.effective_score_temperature)

    def covers(self, choice_count: int) -> bool | None:
        """Whether this many choice candidates was fitted; None if the profile is silent.

        With per-count temperatures this is exact. With a pooled temperature it
        reports whether the count falls inside the fitted range.
        """
        if self.temperatures is not None:
            return str(choice_count) in self.temperatures
        if self.choice_count_min is None or self.choice_count_max is None:
            return None
        return self.choice_count_min <= choice_count <= self.choice_count_max

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CalibrationProfile:
        try:
            return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise CalibrationError(f"Cannot load calibration profile: {exc}") from exc


def _temp_for_row(
    row: Sequence[float],
    index: int,
    temperature: float | dict[int, float] | Sequence[float],
) -> float:
    if isinstance(temperature, dict):
        return temperature[len(row)]
    if isinstance(temperature, (int, float)):
        return float(temperature)
    return float(temperature[index])


def _nll(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float | dict[int, float] | Sequence[float],
) -> float:
    """Mean negative log likelihood under scalar, per-count, or per-row temperature."""
    losses = []
    for index, (row, label) in enumerate(zip(rows, labels)):
        value = _temp_for_row(row, index, temperature)
        peak = max(row)
        shifted = [(item - peak) / value for item in row]
        losses.append(math.log(math.fsum(math.exp(x) for x in shifted)) - shifted[label])
    return math.fsum(losses) / len(losses)


def _brier(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float | dict[int, float] | Sequence[float],
) -> float:
    """Mean unscaled multiclass Brier score matching ``metrics.classification_metrics``."""
    scores = []
    for index, (row, label) in enumerate(zip(rows, labels)):
        probs = softmax(row, _temp_for_row(row, index, temperature))
        scores.append(
            math.fsum((p - (1.0 if opt == label else 0.0)) ** 2 for opt, p in enumerate(probs))
        )
    return math.fsum(scores) / len(scores)


def _ece(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float | dict[int, float] | Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """Expected calibration error over 10 fixed bins matching ``metrics.classification_metrics``."""
    if not rows:
        return 0.0
    confidences: list[float] = []
    correctness: list[float] = []
    for index, (row, label) in enumerate(zip(rows, labels)):
        probs = softmax(row, _temp_for_row(row, index, temperature))
        pred = max(range(len(probs)), key=probs.__getitem__)
        confidences.append(probs[pred])
        correctness.append(1.0 if pred == label else 0.0)
    ece = 0.0
    total = len(rows)
    for bucket in range(bins):
        lower, upper = bucket / bins, (bucket + 1) / bins
        members = [
            i
            for i, p in enumerate(confidences)
            if lower <= p < upper or (bucket == bins - 1 and p == 1.0)
        ]
        if members:
            acc = mean(correctness[i] for i in members)
            conf = mean(confidences[i] for i in members)
            ece += (len(members) / total) * abs(acc - conf)
    return ece


def _minimize(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    steps: int = 80,
) -> float:
    """Minimize NLL over T in [0.05, 100] by golden-section search on inverse temperature."""
    lo, hi = 0.01, 20.0
    ratio = (math.sqrt(5) - 1) / 2
    left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    left_loss = _nll(rows, labels, 1 / left)
    right_loss = _nll(rows, labels, 1 / right)
    for _ in range(steps):
        if left_loss < right_loss:
            hi, right, right_loss = right, left, left_loss
            left = hi - ratio * (hi - lo)
            left_loss = _nll(rows, labels, 1 / left)
        else:
            lo, left, left_loss = left, right, right_loss
            right = lo + ratio * (hi - lo)
            right_loss = _nll(rows, labels, 1 / right)
    candidates = [1.0, 0.05, 100.0, 1 / ((lo + hi) / 2)]
    return min(candidates, key=lambda t: _nll(rows, labels, t))


def _validate_rows_and_labels(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    name: str,
    cluster_ids: Sequence[str] | None = None,
    seed_ids: Sequence[str] | None = None,
) -> None:
    if len(rows) != len(labels):
        raise CalibrationError(f"Provide equally sized {name} rows and labels")
    if cluster_ids is not None and len(cluster_ids) != len(rows):
        raise CalibrationError(f"{name} cluster_ids length must match rows")
    if seed_ids is not None and len(seed_ids) != len(rows):
        raise CalibrationError(f"{name} seed_ids length must match rows")
    for row, label in zip(rows, labels):
        if len(row) < 2 or not all(math.isfinite(value) for value in row):
            raise CalibrationError(f"{name} rows require at least two finite scores")
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < len(row):
            raise CalibrationError(f"{name} labels must be valid integer choice indexes")


def _resolve_clusters(
    count: int,
    cluster_ids: Sequence[str] | None = None,
    seed_ids: Sequence[str] | None = None,
) -> tuple[list[list[int]], str]:
    """Group row indexes by ``group_id`` clusters, falling back to ``seed_id`` then per-row."""
    if cluster_ids is not None:
        by_group: dict[str, list[int]] = defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            by_group[str(cid)].append(idx)
        if len(by_group) >= 2:
            return [by_group[key] for key in sorted(by_group)], "group_id"
    if seed_ids is not None:
        by_seed: dict[str, list[int]] = defaultdict(list)
        for idx, sid in enumerate(seed_ids):
            by_seed[str(sid)].append(idx)
        if len(by_seed) >= 2:
            return [by_seed[key] for key in sorted(by_seed)], "seed_id"
    return [[idx] for idx in range(count)], "row"


def _bootstrap_validation_ece(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    clusters: list[list[int]],
    baseline_temp: float | dict[int, float],
    candidate_temp: float | dict[int, float],
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, float, list[float]]:
    """Paired group-clustered bootstrap validation ECE for candidate vs baseline."""
    if len(clusters) < 2:
        base_val = _ece(rows, labels, baseline_temp)
        cand_val = _ece(rows, labels, candidate_temp)
        delta = cand_val - base_val
        return base_val, cand_val, delta, [delta, delta]
    rng = random.Random(seed)
    n_clusters = len(clusters)
    base_eces: list[float] = []
    cand_eces: list[float] = []
    deltas: list[float] = []
    for _ in range(replicates):
        picked = [rng.randrange(n_clusters) for _ in range(n_clusters)]
        sample_rows = [rows[idx] for cid in picked for idx in clusters[cid]]
        sample_labels = [labels[idx] for cid in picked for idx in clusters[cid]]
        b_ece = _ece(sample_rows, sample_labels, baseline_temp)
        c_ece = _ece(sample_rows, sample_labels, candidate_temp)
        base_eces.append(b_ece)
        cand_eces.append(c_ece)
        deltas.append(c_ece - b_ece)
    ci95 = [float(percentile(deltas, 0.025)), float(percentile(deltas, 0.975))]
    return mean(base_eces), mean(cand_eces), mean(deltas), ci95


def _fit_guarded_scalar(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    baseline_temp: float,
    baseline_name: str,
    cluster_ids: Sequence[str] | None = None,
    seed_ids: Sequence[str] | None = None,
    validation_rows: Sequence[Sequence[float]] | None = None,
    validation_labels: Sequence[int] | None = None,
    validation_cluster_ids: Sequence[str] | None = None,
    validation_seed_ids: Sequence[str] | None = None,
    replicates: int = BOOTSTRAP_DEFAULT_REPLICATES,
    seed: int = 0,
    guard_ece: bool = True,
    guard_brier_nll: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Fit scalar temperature with group-clustered bootstrap and strict validation ECE guard."""
    raw_temp = _minimize(rows, labels)
    clusters, cluster_source = _resolve_clusters(len(rows), cluster_ids, seed_ids)
    n_clusters = len(clusters)

    rng = random.Random(seed)
    boot_temps: list[float] = []
    oob_temps_by_cluster: list[list[float]] = [[] for _ in range(n_clusters)]
    if n_clusters >= 2:
        for _ in range(replicates):
            picked = [rng.randrange(n_clusters) for _ in range(n_clusters)]
            picked_set = set(picked)
            sample_rows = [rows[idx] for cid in picked for idx in clusters[cid]]
            sample_labels = [labels[idx] for cid in picked for idx in clusters[cid]]
            t_boot = _minimize(sample_rows, sample_labels, steps=45)
            boot_temps.append(t_boot)
            for cid in range(n_clusters):
                if cid not in picked_set:
                    oob_temps_by_cluster[cid].append(t_boot)
    else:
        boot_temps = [raw_temp]

    temp_median = float(percentile(boot_temps, 0.50))
    temp_ci95 = [float(percentile(boot_temps, 0.025)), float(percentile(boot_temps, 0.975))]

    rejected = False
    reject_reason: str | None = None
    validation_diag: dict[str, Any] | None = None

    has_val = bool(validation_rows and validation_labels)
    if has_val:
        assert validation_rows is not None and validation_labels is not None
        val_clusters, val_cluster_source = _resolve_clusters(
            len(validation_rows), validation_cluster_ids, validation_seed_ids
        )
        ece_base = _ece(validation_rows, validation_labels, baseline_temp)
        ece_cand = _ece(validation_rows, validation_labels, raw_temp)
        brier_base = _brier(validation_rows, validation_labels, baseline_temp)
        brier_cand = _brier(validation_rows, validation_labels, raw_temp)
        nll_base = _nll(validation_rows, validation_labels, baseline_temp)
        nll_cand = _nll(validation_rows, validation_labels, raw_temp)
        boot_base, boot_cand, boot_delta, boot_delta_ci95 = _bootstrap_validation_ece(
            validation_rows,
            validation_labels,
            val_clusters,
            baseline_temp,
            raw_temp,
            replicates=replicates,
            seed=seed + 10_000,
        )
        if guard_ece:
            reasons: list[str] = []
            if ece_cand > ece_base + GUARD_TOLERANCE:
                reasons.append("validation_ece_regressed")
            if boot_cand > boot_base + GUARD_TOLERANCE:
                reasons.append("bootstrap_validation_ece_regressed")
            if guard_brier_nll:
                if brier_cand > brier_base + GUARD_TOLERANCE:
                    reasons.append("validation_brier_regressed")
                if nll_cand > nll_base + GUARD_TOLERANCE:
                    reasons.append("validation_nll_regressed")
            if reasons:
                rejected = True
                reject_reason = ",".join(reasons)
        selected_temp = baseline_temp if rejected else raw_temp
        validation_diag = {
            "source": "validation_split",
            "sample_count": len(validation_rows),
            "cluster_count": len(val_clusters),
            "cluster_key": val_cluster_source,
            "baseline_temperature": baseline_temp,
            "ece_baseline": ece_base,
            "ece_candidate": ece_cand,
            "ece_selected": ece_base if rejected else ece_cand,
            "bootstrap_ece_baseline": boot_base,
            "bootstrap_ece_candidate": boot_cand,
            "bootstrap_ece_delta_mean": boot_delta,
            "bootstrap_ece_delta_ci95": boot_delta_ci95,
            "brier_baseline": brier_base,
            "brier_candidate": brier_cand,
            "nll_baseline": nll_base,
            "nll_candidate": nll_cand,
        }
    elif cluster_source != "row" and n_clusters >= 2 and all(oob_temps_by_cluster):
        per_row_oob_temp = [baseline_temp] * len(rows)
        for cid, member_indexes in enumerate(clusters):
            t_oob = float(percentile(oob_temps_by_cluster[cid], 0.50))
            for idx in member_indexes:
                per_row_oob_temp[idx] = t_oob
        oob_ece_base = _ece(rows, labels, baseline_temp)
        oob_ece_cand = _ece(rows, labels, per_row_oob_temp)
        oob_brier_base = _brier(rows, labels, baseline_temp)
        oob_brier_cand = _brier(rows, labels, per_row_oob_temp)
        oob_nll_base = _nll(rows, labels, baseline_temp)
        oob_nll_cand = _nll(rows, labels, per_row_oob_temp)
        if guard_ece:
            reasons = []
            if oob_ece_cand > oob_ece_base + GUARD_TOLERANCE:
                reasons.append("oob_cluster_ece_regressed")
            if guard_brier_nll:
                if oob_brier_cand > oob_brier_base + GUARD_TOLERANCE:
                    reasons.append("oob_cluster_brier_regressed")
                if oob_nll_cand > oob_nll_base + GUARD_TOLERANCE:
                    reasons.append("oob_cluster_nll_regressed")
            if reasons:
                rejected = True
                reject_reason = ",".join(reasons)
        selected_temp = baseline_temp if rejected else raw_temp
        validation_diag = {
            "source": "oob_clusters",
            "sample_count": len(rows),
            "cluster_count": n_clusters,
            "cluster_key": cluster_source,
            "baseline_temperature": baseline_temp,
            "ece_baseline": oob_ece_base,
            "ece_candidate": oob_ece_cand,
            "ece_selected": oob_ece_base if rejected else oob_ece_cand,
            "brier_baseline": oob_brier_base,
            "brier_candidate": oob_brier_cand,
            "nll_baseline": oob_nll_base,
            "nll_candidate": oob_nll_cand,
        }
    else:
        selected_temp = raw_temp

    diag: dict[str, Any] = {
        "sample_count": len(rows),
        "cluster_count": n_clusters,
        "cluster_key": cluster_source,
        "raw_temperature": raw_temp,
        "selected_temperature": selected_temp,
        "rejected": rejected,
        "fallback": baseline_name if rejected else None,
        "reject_reason": reject_reason,
        "bootstrap": {
            "replicates": replicates if n_clusters >= 2 else 1,
            "temperature_median": temp_median,
            "temperature_ci95": temp_ci95,
        },
        "calibration": {
            "ece_before": _ece(rows, labels, 1.0),
            "ece_after": _ece(rows, labels, selected_temp),
            "nll_before": _nll(rows, labels, 1.0),
            "nll_after": _nll(rows, labels, selected_temp),
        },
        "validation": validation_diag,
    }
    return selected_temp, diag


def fit_temperature(
    score_rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    backend: str,
    model: str,
    revision: str,
    template: str = "default",
    task_family: str = "general",
    dataset_sha256: str | None = None,
    max_length: int = 512,
    precision: str = "float32",
    per_choice_count: bool = True,
    min_rows_per_count: int = 25,
    cluster_ids: Sequence[str] | None = None,
    seed_ids: Sequence[str] | None = None,
    validation_rows: Sequence[Sequence[float]] | None = None,
    validation_labels: Sequence[int] | None = None,
    validation_cluster_ids: Sequence[str] | None = None,
    validation_seed_ids: Sequence[str] | None = None,
    statement_rows: Sequence[Sequence[float]] | None = None,
    statement_labels: Sequence[int] | None = None,
    statement_cluster_ids: Sequence[str] | None = None,
    statement_seed_ids: Sequence[str] | None = None,
    validation_statement_rows: Sequence[Sequence[float]] | None = None,
    validation_statement_labels: Sequence[int] | None = None,
    validation_statement_cluster_ids: Sequence[str] | None = None,
    validation_statement_seed_ids: Sequence[str] | None = None,
    ordinal_rows: Sequence[Sequence[float]] | None = None,
    ordinal_labels: Sequence[int] | None = None,
    ordinal_cluster_ids: Sequence[str] | None = None,
    ordinal_seed_ids: Sequence[str] | None = None,
    validation_ordinal_rows: Sequence[Sequence[float]] | None = None,
    validation_ordinal_labels: Sequence[int] | None = None,
    validation_ordinal_cluster_ids: Sequence[str] | None = None,
    validation_ordinal_seed_ids: Sequence[str] | None = None,
    bootstrap_replicates: int = BOOTSTRAP_DEFAULT_REPLICATES,
    bootstrap_seed: int = 0,
    guard_ece: bool = True,
) -> CalibrationProfile:
    """Fit decoupled, cluster-bootstrapped, validation-guarded temperatures without SciPy.

    Fits separate scalar temperatures for:
    - ``choice``: pooled ``temperature`` plus optional per-``K`` ``temperatures`` buckets;
    - ``statement`` (``boolean`` / ``verification``): ``statement_temperature``, completely
      decoupled from 2-way ``choice`` ``temperatures["2"]``;
    - ``score`` (``ordinal``): one single pooled ``score_temperature`` across all rubric
      sizes ``K=2..10`` so ``K=4`` calibration transfers cleanly to unseen ``K=3`` rubrics.

    Every fitted scalar is evaluated against held-out validation rows (or out-of-bag
    group/seed clusters when no validation split is supplied) and rejected back to its
    safe baseline (``1.0``, or pooled ``T_choice`` for per-``K`` choice buckets) whenever
    group-clustered validation ECE regresses.
    """
    has_choice = bool(score_rows or labels)
    has_statement = statement_rows is not None or statement_labels is not None
    has_ordinal = ordinal_rows is not None or ordinal_labels is not None

    if not has_choice and not (statement_rows or ordinal_rows):
        raise CalibrationError("Provide equally sized, nonempty score rows and labels")
    if min_rows_per_count < 2:
        raise CalibrationError("min_rows_per_count must be at least two")
    if bootstrap_replicates < 1:
        raise CalibrationError("bootstrap_replicates must be positive")

    if has_choice:
        if not score_rows or len(score_rows) != len(labels):
            raise CalibrationError("Provide equally sized, nonempty score rows and labels")
        _validate_rows_and_labels(
            score_rows,
            labels,
            name="Calibration",
            cluster_ids=cluster_ids,
            seed_ids=seed_ids,
        )
    if validation_rows is not None or validation_labels is not None:
        if validation_rows is None or validation_labels is None:
            raise CalibrationError("Provide both validation_rows and validation_labels")
        if validation_rows:
            _validate_rows_and_labels(
                validation_rows,
                validation_labels,
                name="Validation choice",
                cluster_ids=validation_cluster_ids,
                seed_ids=validation_seed_ids,
            )

    if has_statement:
        if statement_rows is None or statement_labels is None:
            raise CalibrationError("Provide both statement_rows and statement_labels")
        if statement_rows:
            _validate_rows_and_labels(
                statement_rows,
                statement_labels,
                name="Statement calibration",
                cluster_ids=statement_cluster_ids,
                seed_ids=statement_seed_ids,
            )
            if any(len(row) != 2 for row in statement_rows):
                raise CalibrationError("Statement calibration rows must be 2-way [yes, no] logits")
    if validation_statement_rows is not None or validation_statement_labels is not None:
        if validation_statement_rows is None or validation_statement_labels is None:
            raise CalibrationError(
                "Provide both validation_statement_rows and validation_statement_labels"
            )
        if validation_statement_rows:
            _validate_rows_and_labels(
                validation_statement_rows,
                validation_statement_labels,
                name="Validation statement",
                cluster_ids=validation_statement_cluster_ids,
                seed_ids=validation_statement_seed_ids,
            )

    if has_ordinal:
        if ordinal_rows is None or ordinal_labels is None:
            raise CalibrationError("Provide both ordinal_rows and ordinal_labels")
        if ordinal_rows:
            _validate_rows_and_labels(
                ordinal_rows,
                ordinal_labels,
                name="Ordinal score calibration",
                cluster_ids=ordinal_cluster_ids,
                seed_ids=ordinal_seed_ids,
            )
    if validation_ordinal_rows is not None or validation_ordinal_labels is not None:
        if validation_ordinal_rows is None or validation_ordinal_labels is None:
            raise CalibrationError(
                "Provide both validation_ordinal_rows and validation_ordinal_labels"
            )
        if validation_ordinal_rows:
            _validate_rows_and_labels(
                validation_ordinal_rows,
                validation_ordinal_labels,
                name="Validation ordinal score",
                cluster_ids=validation_ordinal_cluster_ids,
                seed_ids=validation_ordinal_seed_ids,
            )

    diagnostics: dict[str, Any] = {
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "guard_ece": guard_ece,
        "primitives": {},
    }

    total_samples = 0
    weighted_nll_before = 0.0
    weighted_nll_after = 0.0

    # 1. Choice primitive (pooled + optional per-K candidate count buckets).
    temperatures: dict[str, float] | None = None
    choice_min: int | None = None
    choice_max: int | None = None
    if has_choice:
        temperature, choice_diag = _fit_guarded_scalar(
            score_rows,
            labels,
            baseline_temp=1.0,
            baseline_name="identity_1.0",
            cluster_ids=cluster_ids,
            seed_ids=seed_ids,
            validation_rows=validation_rows,
            validation_labels=validation_labels,
            validation_cluster_ids=validation_cluster_ids,
            validation_seed_ids=validation_seed_ids,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed,
            guard_ece=guard_ece,
        )
        by_count_diag: dict[str, Any] = {}
        if per_choice_count:
            grouped: dict[int, list[int]] = defaultdict(list)
            for index, row in enumerate(score_rows):
                grouped[len(row)].append(index)
            val_grouped: dict[int, list[int]] = defaultdict(list)
            if validation_rows:
                for index, row in enumerate(validation_rows):
                    val_grouped[len(row)].append(index)

            fitted_buckets: dict[str, float] = {}
            for count, indexes in sorted(grouped.items()):
                if len(indexes) < min_rows_per_count:
                    continue
                sub_rows = [score_rows[i] for i in indexes]
                sub_labels = [labels[i] for i in indexes]
                sub_cids = [cluster_ids[i] for i in indexes] if cluster_ids is not None else None
                sub_sids = [seed_ids[i] for i in indexes] if seed_ids is not None else None

                v_idx = val_grouped.get(count, [])
                v_rows = (
                    [validation_rows[i] for i in v_idx] if (validation_rows and v_idx) else None
                )
                v_labels = (
                    [validation_labels[i] for i in v_idx] if (validation_labels and v_idx) else None
                )
                v_cids = (
                    [validation_cluster_ids[i] for i in v_idx]
                    if (validation_cluster_ids is not None and v_idx)
                    else None
                )
                v_sids = (
                    [validation_seed_ids[i] for i in v_idx]
                    if (validation_seed_ids is not None and v_idx)
                    else None
                )
                bucket_temp, bucket_diag = _fit_guarded_scalar(
                    sub_rows,
                    sub_labels,
                    baseline_temp=temperature,
                    baseline_name="pooled_choice",
                    cluster_ids=sub_cids,
                    seed_ids=sub_sids,
                    validation_rows=v_rows,
                    validation_labels=v_labels,
                    validation_cluster_ids=v_cids,
                    validation_seed_ids=v_sids,
                    replicates=bootstrap_replicates,
                    seed=bootstrap_seed + 100 * count,
                    guard_ece=guard_ece,
                )
                fitted_buckets[str(count)] = bucket_temp
                by_count_diag[str(count)] = bucket_diag

            if fitted_buckets:
                # Guarantee the primitive-level safety invariant: combined per-K choice
                # temperatures must never regress held-out choice validation ECE vs T = 1.0.
                if guard_ece and validation_rows and validation_labels:
                    val_clusters, _ = _resolve_clusters(
                        len(validation_rows), validation_cluster_ids, validation_seed_ids
                    )
                    cand_map = {
                        len(r): float(fitted_buckets.get(str(len(r)), temperature))
                        for r in validation_rows
                    }
                    ece_ident = _ece(validation_rows, validation_labels, 1.0)
                    ece_map = _ece(validation_rows, validation_labels, cand_map)
                    boot_ident, boot_map, _, _ = _bootstrap_validation_ece(
                        validation_rows,
                        validation_labels,
                        val_clusters,
                        1.0,
                        cand_map,
                        replicates=bootstrap_replicates,
                        seed=bootstrap_seed + 50_000,
                    )
                    if (
                        ece_map > ece_ident + GUARD_TOLERANCE
                        or boot_map > boot_ident + GUARD_TOLERANCE
                    ):
                        fitted_buckets = {k: temperature for k in fitted_buckets}
                        choice_diag["per_count_combined_rejected"] = True
                temperatures = fitted_buckets

        choice_diag["by_count"] = by_count_diag or None
        diagnostics["primitives"]["choice"] = choice_diag
        choice_min = min(len(row) for row in score_rows)
        choice_max = max(len(row) for row in score_rows)
        effective_choice: float | dict[int, float] = (
            {
                len(row): float((temperatures or {}).get(str(len(row)), temperature))
                for row in score_rows
            }
            if temperatures
            else temperature
        )
        n_choice = len(labels)
        total_samples += n_choice
        weighted_nll_before += n_choice * _nll(score_rows, labels, 1.0)
        weighted_nll_after += n_choice * _nll(score_rows, labels, effective_choice)
    else:
        temperature = 1.0

    # 2. Decoupled statement (boolean / verification) primitive.
    statement_temperature: float | None = None
    if statement_rows and statement_labels:
        statement_temperature, stmt_diag = _fit_guarded_scalar(
            statement_rows,
            statement_labels,
            baseline_temp=1.0,
            baseline_name="identity_1.0",
            cluster_ids=statement_cluster_ids,
            seed_ids=statement_seed_ids,
            validation_rows=validation_statement_rows,
            validation_labels=validation_statement_labels,
            validation_cluster_ids=validation_statement_cluster_ids,
            validation_seed_ids=validation_statement_seed_ids,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed + 1_000,
            guard_ece=guard_ece,
        )
        diagnostics["primitives"]["statement"] = stmt_diag
        n_stmt = len(statement_labels)
        total_samples += n_stmt
        weighted_nll_before += n_stmt * _nll(statement_rows, statement_labels, 1.0)
        weighted_nll_after += n_stmt * _nll(statement_rows, statement_labels, statement_temperature)

    # 3. Decoupled single pooled ordinal rubric score primitive across all K.
    score_temperature: float | None = None
    if ordinal_rows and ordinal_labels:
        score_temperature, score_diag = _fit_guarded_scalar(
            ordinal_rows,
            ordinal_labels,
            baseline_temp=1.0,
            baseline_name="identity_1.0",
            cluster_ids=ordinal_cluster_ids,
            seed_ids=ordinal_seed_ids,
            validation_rows=validation_ordinal_rows,
            validation_labels=validation_ordinal_labels,
            validation_cluster_ids=validation_ordinal_cluster_ids,
            validation_seed_ids=validation_ordinal_seed_ids,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed + 2_000,
            guard_ece=guard_ece,
            guard_brier_nll=True,
        )
        score_diag["rubric_level_counts"] = sorted({len(row) for row in ordinal_rows})
        diagnostics["primitives"]["score"] = score_diag
        n_ord = len(ordinal_labels)
        total_samples += n_ord
        weighted_nll_before += n_ord * _nll(ordinal_rows, ordinal_labels, 1.0)
        weighted_nll_after += n_ord * _nll(ordinal_rows, ordinal_labels, score_temperature)

    return CalibrationProfile(
        temperature=temperature,
        temperatures=temperatures,
        statement_temperature=statement_temperature,
        score_temperature=score_temperature,
        backend=backend,
        model=model,
        revision=revision,
        template=template,
        task_family=task_family,
        max_length=max_length,
        precision=precision,
        dataset_sha256=dataset_sha256,
        sample_count=total_samples,
        choice_count_min=choice_min,
        choice_count_max=choice_max,
        nll_before=weighted_nll_before / total_samples,
        nll_after=weighted_nll_after / total_samples,
        diagnostics=diagnostics,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


BUNDLED_PROFILES = Path(__file__).parent / "profiles"


def bundled_profile(
    backend: object, *, template: str, max_length: int
) -> CalibrationProfile | None:
    """The profile shipped for ``backend``, if there is one and it matches.

    A profile ships only where it measurably improves held-out calibration. It
    applies when its identity matches the backend as configured; with another
    template, context length or precision the backend runs uncalibrated, exactly
    as without a shipped profile.
    """
    name = getattr(backend, "name", "")
    precision = getattr(backend, "precision", None)
    # Shipped profiles are fitted on single-order scores; averaging over option
    # orders flattens the distribution, so the fitted temperatures no longer apply.
    if not name or precision is None or getattr(backend, "permutations", 1) != 1:
        return None
    expected = {
        "backend": name,
        "model": getattr(backend, "model_id", None),
        "revision": getattr(backend, "revision", None),
        "template": template,
        "max_length": max_length,
        "precision": precision,
    }
    for candidate in (
        BUNDLED_PROFILES / f"{name}.json",
        BUNDLED_PROFILES / f"{name}-{precision}.json",
    ):
        if not candidate.is_file():
            continue
        profile = CalibrationProfile.load(candidate)
        if all(getattr(profile, key) == value for key, value in expected.items()):
            return profile
    return None
