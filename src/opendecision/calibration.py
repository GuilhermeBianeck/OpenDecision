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

from .confidence import margin, softmax
from .errors import CalibrationError
from .metrics import percentile
from .schemas import PublicModel

BOOTSTRAP_DEFAULT_REPLICATES = 200
GUARD_TOLERANCE = 1e-12
MAX_GUARDED_TEMPERATURE = 10.0
MAX_FEASIBLE_LTT_SAMPLES = 10**12
CORE_DATASET_SHA256 = "914ad6aaac290b4ba10ef5d40abd5a41b30e0cfe5cd0e3942c0ecdc46c28bfd3"
EMPIRICAL_NOMINAL_SELECTIVE_ERROR = 0.05
EMPIRICAL_MIN_COVERAGE = 0.25

__all__ = [
    "BUNDLED_PROFILES",
    "CORE_DATASET_SHA256",
    "CalibrationError",
    "CalibrationProfile",
    "MAX_FEASIBLE_LTT_SAMPLES",
    "binomial_pvalue",
    "bundled_profile",
    "compute_empirical_cutoffs",
    "fit_ltt_cutoff",
    "fit_temperature",
    "ltt_min_accepted_samples",
]


def _is_valid_open_prob(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 < float(value) < 1.0
    )


def _is_valid_closed_prob(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


def binomial_pvalue(errors: int, trials: int, alpha: float) -> float:
    """Exact binomial lower-tail p-value under ``H_0: P(error | accepted) >= alpha``.

    Computes ``sum_{j=0}^{errors} C(trials, j) * alpha^j * (1 - alpha)^(trials - j)``
    purely in log space via ``math.lgamma`` + log-sum-exp with zero SciPy/NumPy
    dependencies so large sample sizes (``trials >= 10,000``) never overflow or
    underflow intermediate binomial coefficients.
    """
    if isinstance(errors, bool) or not isinstance(errors, int):
        raise CalibrationError("errors must be a non-negative integer")
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 0:
        raise CalibrationError("trials must be a non-negative integer")
    if errors < 0 or errors > trials:
        raise CalibrationError("errors must satisfy 0 <= errors <= trials")
    if not _is_valid_open_prob(alpha):
        raise CalibrationError("alpha (target_risk) must be finite and strictly between 0 and 1")
    if trials == 0 or errors == trials:
        return 1.0
    alpha_f = float(alpha)
    if errors == 0:
        log_p = trials * math.log1p(-alpha_f)
        return 1.0 if log_p >= 0.0 else min(1.0, math.exp(log_p))
    log_alpha = math.log(alpha_f)
    log_one_minus_alpha = math.log1p(-alpha_f)
    log_n_fact = math.lgamma(trials + 1)
    log_terms = [
        log_n_fact
        - math.lgamma(j + 1)
        - math.lgamma(trials - j + 1)
        + j * log_alpha
        + (trials - j) * log_one_minus_alpha
        for j in range(errors + 1)
    ]
    max_log = max(log_terms)
    log_sum = max_log + math.log(math.fsum(math.exp(term - max_log) for term in log_terms))
    if log_sum >= 0.0:
        return 1.0
    return min(1.0, math.exp(log_sum))


def ltt_min_accepted_samples(alpha: float, delta: float = 0.05) -> int:
    """Minimum i.i.d. zero-error accepted count required to certify ``alpha`` at ``1 - delta``.

    Even with ``0`` observed errors, ``(1 - alpha)^n <= delta`` requires
    ``n >= ceil(ln(delta) / ln(1 - alpha))`` (``59`` for ``alpha = 0.05, delta = 0.05``).
    """
    if not _is_valid_open_prob(alpha):
        raise CalibrationError("alpha (target_risk) must be finite and strictly between 0 and 1")
    if not _is_valid_open_prob(delta):
        raise CalibrationError("delta must be finite and strictly between 0 and 1")
    alpha_f = float(alpha)
    delta_f = float(delta)
    denom = math.log1p(-alpha_f)
    if denom == 0.0:
        raise CalibrationError(
            f"Infeasible LTT sample requirement for alpha={alpha_f:g}, delta={delta_f:g} "
            f"(exceeds {MAX_FEASIBLE_LTT_SAMPLES:,} samples)"
        )
    raw_n = math.log(delta_f) / denom
    if not math.isfinite(raw_n) or raw_n > MAX_FEASIBLE_LTT_SAMPLES:
        raise CalibrationError(
            f"Infeasible LTT sample requirement n_min > {MAX_FEASIBLE_LTT_SAMPLES:,} "
            f"for alpha={alpha_f:g}, delta={delta_f:g}"
        )
    n_min = max(1, int(math.floor(raw_n)))
    while binomial_pvalue(0, n_min, alpha_f) > delta_f:
        n_min += 1
        if n_min > MAX_FEASIBLE_LTT_SAMPLES:
            raise CalibrationError(
                f"Infeasible LTT sample requirement n_min > {MAX_FEASIBLE_LTT_SAMPLES:,} "
                f"for alpha={alpha_f:g}, delta={delta_f:g}"
            )
    while n_min > 1 and binomial_pvalue(0, n_min - 1, alpha_f) <= delta_f:
        n_min -= 1
    return n_min


def _validate_ltt_certificate_dict(
    cert: dict[str, Any],
    *,
    allow_by_count: bool = True,
) -> None:
    if not isinstance(cert, dict):
        raise ValueError("ltt_certificate must be a mapping")
    if cert.get("certified") is not True or cert.get("iid_assumed") is not True:
        raise ValueError("ltt_certificate requires certified=True and iid_assumed=True")
    if cert.get("method") != "fixed_sequence_downward_ltt":
        raise ValueError("ltt_certificate method must be 'fixed_sequence_downward_ltt'")
    primitive = cert.get("primitive", "choice")
    if primitive not in ("choice", "statement"):
        raise ValueError("ltt_certificate primitive must be 'choice' or 'statement'")
    metric = cert.get("metric", "abstain_threshold")
    if metric not in ("abstain_threshold", "margin_threshold"):
        raise ValueError("ltt_certificate metric must be 'abstain_threshold' or 'margin_threshold'")
    target_risk = cert.get("target_risk")
    delta = cert.get("delta")
    if not _is_valid_open_prob(target_risk) or not _is_valid_open_prob(delta):
        raise ValueError("ltt_certificate target_risk and delta must lie in (0, 1)")
    try:
        n_min = ltt_min_accepted_samples(float(target_risk), float(delta))
    except CalibrationError as exc:
        raise ValueError(str(exc)) from exc
    sample_count = cert.get("sample_count")
    accepted_count = cert.get("accepted_count")
    error_count = cert.get("error_count")
    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or isinstance(accepted_count, bool)
        or not isinstance(accepted_count, int)
        or isinstance(error_count, bool)
        or not isinstance(error_count, int)
    ):
        raise ValueError("ltt_certificate counts must be integers")
    if sample_count < n_min or accepted_count < n_min or accepted_count > sample_count:
        raise ValueError(
            f"ltt_certificate requires sample_count >= accepted_count >= n_min ({n_min})"
        )
    if not 0 <= error_count <= accepted_count:
        raise ValueError("ltt_certificate error_count must lie in [0, accepted_count]")
    if not _is_valid_closed_prob(cert.get("certified_threshold")):
        raise ValueError("ltt_certificate certified_threshold must lie in [0, 1]")
    cert_tau = float(cert["certified_threshold"])
    if metric == "abstain_threshold":
        if "abstain_threshold" in cert and (
            not _is_valid_closed_prob(cert.get("abstain_threshold"))
            or not math.isclose(
                float(cert["abstain_threshold"]), cert_tau, rel_tol=0.0, abs_tol=1e-12
            )
        ):
            raise ValueError("ltt_certificate abstain_threshold must equal certified_threshold")
        if cert.get("margin_threshold") is not None:
            raise ValueError(
                "ltt_certificate margin_threshold must be null when metric='abstain_threshold'"
            )
    else:
        if "margin_threshold" in cert and (
            not _is_valid_closed_prob(cert.get("margin_threshold"))
            or not math.isclose(
                float(cert["margin_threshold"]), cert_tau, rel_tol=0.0, abs_tol=1e-12
            )
        ):
            raise ValueError("ltt_certificate margin_threshold must equal certified_threshold")
        if cert.get("abstain_threshold") is not None:
            raise ValueError(
                "ltt_certificate abstain_threshold must be null when metric='margin_threshold'"
            )
    try:
        pval = binomial_pvalue(error_count, accepted_count, float(target_risk))
    except CalibrationError as exc:
        raise ValueError(str(exc)) from exc
    if pval > float(delta) + GUARD_TOLERANCE:
        raise ValueError("ltt_certificate fails exact binomial p_value <= delta verification")
    if "p_value" in cert:
        reported_pval = cert.get("p_value")
        if not _is_valid_closed_prob(reported_pval) or not math.isclose(
            float(reported_pval), pval, rel_tol=1e-5, abs_tol=1e-9
        ):
            raise ValueError("ltt_certificate p_value does not match exact binomial p-value")
    by_count = cert.get("by_choice_count")
    if by_count is not None:
        if not allow_by_count:
            raise ValueError("nested by_choice_count inside sub-certificates is not allowed")
        if primitive != "choice":
            raise ValueError("by_choice_count is only valid for choice ltt_certificate")
        if not isinstance(by_count, dict):
            raise ValueError("ltt_certificate.by_choice_count must be a mapping")
        for key, sub_cert in by_count.items():
            if not isinstance(key, str) or not key.isdigit() or int(key) < 2:
                raise ValueError("by_choice_count keys must be candidate counts >= 2")
            if isinstance(sub_cert, dict) and sub_cert.get("primitive", "choice") != "choice":
                raise ValueError("by_choice_count sub-certificates must have primitive='choice'")
            _validate_ltt_certificate_dict(sub_cert, allow_by_count=False)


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
    permutations: int | Literal["auto"] = 1
    dataset_sha256: str | None = None
    split: Literal["calibration"] = "calibration"
    sample_count: int = Field(ge=1)
    # Number of candidates per fitted choice row.
    choice_count_min: int | None = Field(default=None, ge=2)
    choice_count_max: int | None = Field(default=None, ge=2)
    nll_before: float = Field(ge=0)
    nll_after: float = Field(ge=0)
    diagnostics: dict[str, Any] | None = None
    empirical_cutoffs: dict[str, dict[str, Any]] | None = None
    ltt_certificate: dict[str, Any] | None = None
    created_at: str

    @model_validator(mode="after")
    def valid_temperatures(self) -> CalibrationProfile:
        if self.permutations != "auto" and (
            isinstance(self.permutations, bool)
            or not isinstance(self.permutations, int)
            or self.permutations < 1
        ):
            raise ValueError("permutations must be a positive integer or 'auto'")
        for key, value in (self.temperatures or {}).items():
            if not key.isdigit() or int(key) < 2:
                raise ValueError("temperatures keys must be candidate counts of at least two")
            if not math.isfinite(value) or value <= 0:
                raise ValueError("temperatures must be finite and positive")
        for scalar in (self.statement_temperature, self.score_temperature):
            if scalar is not None and (not math.isfinite(scalar) or scalar <= 0):
                raise ValueError("primitive temperatures must be finite and positive")
        for key, entry in (self.empirical_cutoffs or {}).items():
            if key != "pooled" and (not key.isdigit() or int(key) < 2):
                raise ValueError(
                    "empirical_cutoffs keys must be 'pooled' or candidate counts of at least two"
                )
            if not isinstance(entry, dict):
                raise ValueError("empirical_cutoffs entries must be mappings")
            if entry.get("certified") is not False:
                raise ValueError("empirical_cutoffs entries must explicitly set certified=False")
            if "target_risk" in entry:
                raise ValueError("empirical_cutoffs entries cannot claim certified target_risk")
            sample_count = entry.get("sample_count")
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count < 1
            ):
                raise ValueError("empirical_cutoffs sample_count must be a positive integer")
            for prob_field in (
                "abstain_threshold",
                "margin_threshold",
                "selective_error",
                "coverage",
            ):
                if not _is_valid_closed_prob(entry.get(prob_field)):
                    raise ValueError(f"empirical_cutoffs {prob_field} must lie in [0, 1]")
        if self.ltt_certificate is not None:
            _validate_ltt_certificate_dict(self.ltt_certificate)
        return self

    @staticmethod
    def _normalize_cutoff_key(option_count: int | str | None) -> str:
        if option_count is None or option_count == "pooled":
            return "pooled"
        if isinstance(option_count, bool):
            raise ValueError("option_count must be an integer >= 2 or 'pooled'")
        if isinstance(option_count, int):
            if option_count < 2:
                raise ValueError("option_count must be an integer >= 2 or 'pooled'")
            return str(option_count)
        if isinstance(option_count, str) and option_count.isdigit() and int(option_count) >= 2:
            return option_count
        raise ValueError("option_count must be an integer >= 2 or 'pooled'")

    def empirical_cutoff(
        self,
        option_count: int | str | None = None,
        *,
        fallback_pooled: bool = False,
    ) -> dict[str, Any] | None:
        """Held-out empirical validation cutoff for ``option_count`` (never certified).

        Pass an integer candidate count (e.g. ``2``, ``4``, ``12``) to avoid cross-``K``
        raw ``margin_threshold`` collapse, or ``None`` / ``"pooled"`` for the pooled
        validation slice. Unfitted candidate counts return ``None`` unless
        ``fallback_pooled=True`` is explicitly requested.
        """
        if self.empirical_cutoffs is None:
            return None
        key = self._normalize_cutoff_key(option_count)
        if key in self.empirical_cutoffs:
            return dict(self.empirical_cutoffs[key])
        if fallback_pooled and "pooled" in self.empirical_cutoffs:
            return dict(self.empirical_cutoffs["pooled"])
        return None

    def certified_cutoff(
        self,
        option_count: int | str | None = None,
        *,
        primitive: Literal["choice", "statement"] = "choice",
    ) -> dict[str, Any] | None:
        """Opt-in i.i.d. downward LTT certificate, or ``None`` when uncertified."""
        if primitive not in ("choice", "statement"):
            raise ValueError("primitive must be 'choice' or 'statement'")
        if self.ltt_certificate is None:
            return None
        cert_primitive = self.ltt_certificate.get("primitive", "choice")
        if cert_primitive != primitive:
            return None
        key = self._normalize_cutoff_key(option_count)
        if primitive == "statement":
            return dict(self.ltt_certificate) if key == "pooled" else None
        if key == "pooled":
            return dict(self.ltt_certificate)
        by_count = self.ltt_certificate.get("by_choice_count")
        if isinstance(by_count, dict) and key in by_count:
            return dict(by_count[key])
        return None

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
    cal_acc = mean(
        1.0 if max(range(len(r)), key=r.__getitem__) == lbl else 0.0 for r, lbl in zip(rows, labels)
    )
    cal_chance = mean(1.0 / len(r) for r in rows)
    near_chance_extreme = raw_temp > MAX_GUARDED_TEMPERATURE and cal_acc <= cal_chance + 0.02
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
            val_acc = mean(
                1.0 if max(range(len(r)), key=r.__getitem__) == lbl else 0.0
                for r, lbl in zip(validation_rows, validation_labels)
            )
            val_chance = mean(1.0 / len(r) for r in validation_rows)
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
            if raw_temp > MAX_GUARDED_TEMPERATURE and (
                cal_acc <= cal_chance + 0.02 or val_acc <= val_chance + 0.05
            ):
                reasons.append("extreme_damping_near_chance")
            if reasons:
                rejected = True
                reject_reason = ",".join(reasons)
        selected_temp = (
            baseline_temp
            if rejected
            else (min(raw_temp, MAX_GUARDED_TEMPERATURE) if guard_ece else raw_temp)
        )
        validation_diag = {
            "source": "validation_split",
            "sample_count": len(validation_rows),
            "cluster_count": len(val_clusters),
            "cluster_key": val_cluster_source,
            "baseline_temperature": baseline_temp,
            "ece_baseline": ece_base,
            "ece_candidate": ece_cand,
            "ece_selected": ece_base
            if rejected
            else _ece(validation_rows, validation_labels, selected_temp),
            "bootstrap_ece_baseline": boot_base,
            "bootstrap_ece_candidate": boot_cand,
            "bootstrap_ece_delta_mean": boot_delta,
            "bootstrap_ece_delta_ci95": boot_delta_ci95,
            "brier_baseline": brier_base,
            "brier_candidate": brier_cand,
            "nll_baseline": nll_base,
            "nll_candidate": nll_cand,
        }
    elif cluster_source != "row" and n_clusters >= 2 and any(oob_temps_by_cluster):
        oob_cids = [cid for cid, draws in enumerate(oob_temps_by_cluster) if draws]
        oob_rows: list[Sequence[float]] = []
        oob_labels: list[int] = []
        per_row_oob_temp: list[float] = []
        for cid in oob_cids:
            t_oob = float(percentile(oob_temps_by_cluster[cid], 0.50))
            for idx in clusters[cid]:
                oob_rows.append(rows[idx])
                oob_labels.append(labels[idx])
                per_row_oob_temp.append(t_oob)
        oob_ece_base = _ece(oob_rows, oob_labels, baseline_temp)
        oob_ece_cand = _ece(oob_rows, oob_labels, per_row_oob_temp)
        oob_brier_base = _brier(oob_rows, oob_labels, baseline_temp)
        oob_brier_cand = _brier(oob_rows, oob_labels, per_row_oob_temp)
        oob_nll_base = _nll(oob_rows, oob_labels, baseline_temp)
        oob_nll_cand = _nll(oob_rows, oob_labels, per_row_oob_temp)
        if guard_ece:
            reasons = []
            if oob_ece_cand > oob_ece_base + GUARD_TOLERANCE:
                reasons.append("oob_cluster_ece_regressed")
            if guard_brier_nll:
                if oob_brier_cand > oob_brier_base + GUARD_TOLERANCE:
                    reasons.append("oob_cluster_brier_regressed")
                if oob_nll_cand > oob_nll_base + GUARD_TOLERANCE:
                    reasons.append("oob_cluster_nll_regressed")
            if near_chance_extreme:
                reasons.append("extreme_damping_near_chance")
            if reasons:
                rejected = True
                reject_reason = ",".join(reasons)
        selected_temp = (
            baseline_temp
            if rejected
            else (min(raw_temp, MAX_GUARDED_TEMPERATURE) if guard_ece else raw_temp)
        )
        validation_diag = {
            "source": "oob_clusters",
            "sample_count": len(oob_rows),
            "cluster_count": len(oob_cids),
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
        if guard_ece and cluster_source != "row" and near_chance_extreme:
            rejected = True
            reject_reason = "extreme_damping_near_chance"
            selected_temp = baseline_temp
        elif guard_ece:
            selected_temp = min(raw_temp, MAX_GUARDED_TEMPERATURE)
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
    permutations: int | Literal["auto"] = 1,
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
            sub_data_by_count: dict[str, tuple[list[Sequence[float]], list[int]]] = {}
            for count, indexes in sorted(grouped.items()):
                if len(indexes) < min_rows_per_count:
                    continue
                sub_rows = [score_rows[i] for i in indexes]
                sub_labels = [labels[i] for i in indexes]
                sub_data_by_count[str(count)] = (sub_rows, sub_labels)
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
                    guard_brier_nll=True,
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
                        for k_str, b_diag in by_count_diag.items():
                            b_diag["selected_temperature"] = temperature
                            if not b_diag["rejected"]:
                                b_diag["rejected"] = True
                                b_diag["fallback"] = "pooled_choice"
                                b_diag["reject_reason"] = "per_count_combined_ece_regressed"
                            s_rows, s_labels = sub_data_by_count[k_str]
                            b_diag["calibration"]["ece_after"] = _ece(s_rows, s_labels, temperature)
                            b_diag["calibration"]["nll_after"] = _nll(s_rows, s_labels, temperature)
                            if b_diag.get("validation") is not None:
                                b_diag["validation"]["ece_selected"] = b_diag["validation"][
                                    "ece_baseline"
                                ]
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

    empirical_cutoffs: dict[str, dict[str, Any]] | None = None
    if has_choice and validation_rows and validation_labels:
        val_choice_temp: float | dict[int, float] = (
            {
                len(row): float((temperatures or {}).get(str(len(row)), temperature))
                for row in validation_rows
            }
            if temperatures
            else temperature
        )
        empirical_cutoffs = compute_empirical_cutoffs(
            validation_rows,
            validation_labels,
            temperature=val_choice_temp,
            cluster_ids=validation_cluster_ids,
            seed_ids=validation_seed_ids,
        )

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
        permutations=permutations,
        dataset_sha256=dataset_sha256,
        sample_count=total_samples,
        choice_count_min=choice_min,
        choice_count_max=choice_max,
        nll_before=weighted_nll_before / total_samples,
        nll_after=weighted_nll_after / total_samples,
        diagnostics=diagnostics,
        empirical_cutoffs=empirical_cutoffs,
        ltt_certificate=None,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _select_empirical_threshold(
    scores: Sequence[float],
    errors: Sequence[int],
    *,
    nominal_selective_error: float,
    min_coverage: float,
) -> tuple[float, float, float, int, str]:
    """Select an empirical validation threshold without claiming finite-sample guarantees."""
    total = len(scores)
    min_accepted = 1 if total < 4 else max(1, math.ceil(min_coverage * total))
    candidates = sorted({0.0, *(float(s) for s in scores)})

    achievable: list[tuple[int, float, float, int]] = []
    fallback: list[tuple[float, int, float, int]] = []
    for tau in candidates:
        accepted_errors = [err for score, err in zip(scores, errors) if score >= tau]
        acc_count = len(accepted_errors)
        if acc_count < min_accepted:
            continue
        sel_err = math.fsum(accepted_errors) / acc_count
        if sel_err <= nominal_selective_error + GUARD_TOLERANCE:
            achievable.append((-acc_count, tau, sel_err, acc_count))
        fallback.append((sel_err, -acc_count, tau, acc_count))

    if achievable:
        _, best_tau, best_err, best_count = min(achievable)
        rule = f"empirical_selective_error<={nominal_selective_error:g}"
    else:
        best_err, _, best_tau, best_count = min(fallback)
        rule = f"min_selective_error_at_coverage>={min_coverage:g}"
    return best_tau, best_err, best_count / total, best_count, rule


def _empirical_slice_entry(
    probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    option_count: int | None,
    cluster_ids: Sequence[str] | None,
    seed_ids: Sequence[str] | None,
    nominal_selective_error: float,
    min_coverage: float,
) -> dict[str, Any]:
    total = len(probs_list)
    tops: list[float] = []
    margins: list[float] = []
    errors: list[int] = []
    for probs, label in zip(probs_list, labels):
        pred = max(range(len(probs)), key=probs.__getitem__)
        tops.append(float(probs[pred]))
        margins.append(float(margin(probs)))
        errors.append(1 if pred != label else 0)

    full_err = math.fsum(errors) / total
    tau_top, err_top, cov_top, acc_top, rule_top = _select_empirical_threshold(
        tops,
        errors,
        nominal_selective_error=nominal_selective_error,
        min_coverage=min_coverage,
    )
    tau_mar, err_mar, cov_mar, acc_mar, rule_mar = _select_empirical_threshold(
        margins,
        errors,
        nominal_selective_error=nominal_selective_error,
        min_coverage=min_coverage,
    )
    return {
        "certified": False,
        "estimate_type": "empirical_validation",
        "source": "validation_split",
        "option_count": option_count,
        "sample_count": total,
        "seed_count": len({str(s) for s in seed_ids}) if seed_ids is not None else None,
        "cluster_count": len({str(c) for c in cluster_ids}) if cluster_ids is not None else None,
        "nominal_selective_error": float(nominal_selective_error),
        "selection_rule": rule_top,
        "margin_selection_rule": rule_mar,
        "full_coverage_selective_error": full_err,
        "abstain_threshold": tau_top,
        "selective_error": err_top,
        "coverage": cov_top,
        "accepted_count": acc_top,
        "margin_threshold": tau_mar,
        "margin_selective_error": err_mar,
        "margin_coverage": cov_mar,
        "margin_accepted_count": acc_mar,
        "min_observed_top_probability": min(tops),
        "min_observed_margin": min(margins),
    }


def compute_empirical_cutoffs(
    validation_rows: Sequence[Sequence[float]],
    validation_labels: Sequence[int],
    *,
    profile: CalibrationProfile | None = None,
    temperature: float | dict[int, float] = 1.0,
    cluster_ids: Sequence[str] | None = None,
    seed_ids: Sequence[str] | None = None,
    nominal_selective_error: float = EMPIRICAL_NOMINAL_SELECTIVE_ERROR,
    min_coverage: float = EMPIRICAL_MIN_COVERAGE,
) -> dict[str, dict[str, Any]]:
    """Compute held-out empirical validation per-``K`` and pooled cutoffs (never certified)."""
    if not validation_rows or len(validation_rows) != len(validation_labels):
        raise CalibrationError("Provide equally sized, nonempty validation rows and labels")
    if profile is not None and temperature != 1.0:
        raise CalibrationError("Pass either profile or temperature, not both")
    if not _is_valid_open_prob(nominal_selective_error):
        raise CalibrationError("nominal_selective_error must lie strictly between 0 and 1")
    if not _is_valid_open_prob(min_coverage):
        raise CalibrationError("min_coverage must lie strictly between 0 and 1")
    _validate_rows_and_labels(
        validation_rows,
        validation_labels,
        name="Validation",
        cluster_ids=cluster_ids,
        seed_ids=seed_ids,
    )

    calibrated: list[list[float]] = [
        profile.transform(row)
        if profile is not None
        else softmax(row, _temp_for_row(row, idx, temperature))
        for idx, row in enumerate(validation_rows)
    ]

    grouped: dict[int, list[int]] = defaultdict(list)
    for idx, row in enumerate(validation_rows):
        grouped[len(row)].append(idx)

    cutoffs: dict[str, dict[str, Any]] = {}
    for count in sorted(grouped):
        idxs = grouped[count]
        cutoffs[str(count)] = _empirical_slice_entry(
            [calibrated[i] for i in idxs],
            [validation_labels[i] for i in idxs],
            option_count=count,
            cluster_ids=[cluster_ids[i] for i in idxs] if cluster_ids is not None else None,
            seed_ids=[seed_ids[i] for i in idxs] if seed_ids is not None else None,
            nominal_selective_error=nominal_selective_error,
            min_coverage=min_coverage,
        )
    cutoffs["pooled"] = _empirical_slice_entry(
        calibrated,
        validation_labels,
        option_count=None,
        cluster_ids=cluster_ids,
        seed_ids=seed_ids,
        nominal_selective_error=nominal_selective_error,
        min_coverage=min_coverage,
    )
    return cutoffs


def fit_ltt_cutoff(
    score_rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    target_risk: float,
    delta: float = 0.05,
    iid: bool = False,
    profile: CalibrationProfile | None = None,
    temperature: float | dict[int, float] = 1.0,
    metric: Literal["abstain_threshold", "margin_threshold"] = "abstain_threshold",
    primitive: Literal["choice", "statement"] = "choice",
    thresholds: Sequence[float] | None = None,
    grid_size: int = 1000,
    cluster_ids: Sequence[str] | None = None,
    seed_ids: Sequence[str] | None = None,
    dataset_sha256: str | None = None,
) -> dict[str, Any]:
    """Fixed-sequence downward Learn-Then-Test for ``P(error | S >= tau) <= target_risk``.

    Requires explicit ``iid=True`` on genuinely independent held-out examples and
    uses pure-Python ``math.lgamma`` exact binomial p-values at FWER level ``delta``.
    Because conditional selective error ``P(error | S >= tau)`` is non-monotone,
    testing starts at the highest descending grid threshold ``tau_1`` whose unlabeled
    accepted count satisfies ``n(tau_1) >= n_min`` (without inspecting labels) and
    stops immediately at the first threshold ``tau_m`` where ``p_val > delta``.
    """
    if not isinstance(iid, bool) or not iid:
        raise CalibrationError(
            "Finite-sample LTT risk certification requires iid=True (--iid) on independent data"
        )
    if dataset_sha256 is not None and dataset_sha256 == CORE_DATASET_SHA256:
        raise CalibrationError(
            "Refusing --iid LTT certification on built-in correlated core.jsonl dataset "
            "(11-13x perturbation copies and small seed counts violate i.i.d. assumptions)"
        )
    if not _is_valid_open_prob(target_risk):
        raise CalibrationError("target_risk must be finite and strictly between 0 and 1")
    if not _is_valid_open_prob(delta):
        raise CalibrationError("delta must be finite and strictly between 0 and 1")
    if metric not in ("abstain_threshold", "margin_threshold"):
        raise CalibrationError("metric must be 'abstain_threshold' or 'margin_threshold'")
    if primitive not in ("choice", "statement"):
        raise CalibrationError("primitive must be 'choice' or 'statement'")
    if profile is not None and temperature != 1.0:
        raise CalibrationError("Pass either profile or temperature, not both")
    if not score_rows or len(score_rows) != len(labels):
        raise CalibrationError("Provide equally sized, nonempty score rows and labels")
    _validate_rows_and_labels(
        score_rows,
        labels,
        name="LTT validation",
        cluster_ids=cluster_ids,
        seed_ids=seed_ids,
    )

    if seed_ids is not None and len({str(s) for s in seed_ids}) < len(seed_ids):
        raise CalibrationError(
            "Refusing --iid LTT certification: duplicate seed/base_id perturbation clusters detected"
        )
    if cluster_ids is not None and len({str(c) for c in cluster_ids}) < len(cluster_ids):
        raise CalibrationError(
            "Refusing --iid LTT certification: duplicate cluster/group_id entries detected"
        )

    alpha_f = float(target_risk)
    delta_f = float(delta)
    n_min = ltt_min_accepted_samples(alpha_f, delta_f)
    total = len(score_rows)
    if total < n_min:
        raise CalibrationError(
            f"Sample count N={total} is below the minimum n_min={n_min} zero-error i.i.d. "
            f"examples required to certify target_risk={alpha_f:g} at confidence={1.0 - delta_f:g} "
            f"(delta={delta_f:g})"
        )

    if thresholds is not None:
        raw_grid = list(thresholds)
        if not raw_grid or any(not _is_valid_closed_prob(t) for t in raw_grid):
            raise CalibrationError("thresholds must be a nonempty sequence of values in [0, 1]")
        candidate_grid = sorted({float(t) for t in raw_grid}, reverse=True)
    else:
        if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 1:
            raise CalibrationError("grid_size must be a positive integer")
        candidate_grid = [step / grid_size for step in range(grid_size, -1, -1)]

    scores: list[float] = []
    errors: list[int] = []
    for idx, (row, label) in enumerate(zip(score_rows, labels)):
        probs = (
            profile.transform(row)
            if profile is not None
            else softmax(row, _temp_for_row(row, idx, temperature))
        )
        pred = max(range(len(probs)), key=probs.__getitem__)
        score = float(probs[pred]) if metric == "abstain_threshold" else float(margin(probs))
        scores.append(score)
        errors.append(1 if pred != label else 0)

    # Sort descending by unlabeled score once so accepted counts n(tau) and error counts e(tau)
    # update monotonically as tau steps downward across candidate_grid.
    unlabeled_sorted = sorted(scores, reverse=True)
    # Choose starting threshold tau_1 using ONLY unlabeled scores: highest grid point with n >= n_min.
    cutoff_score_for_n_min = unlabeled_sorted[n_min - 1]
    eligible_grid = [tau for tau in candidate_grid if tau <= cutoff_score_for_n_min]
    if not eligible_grid:
        raise CalibrationError(
            f"No threshold in grid accepts at least n_min={n_min} examples "
            f"(n_min-th highest score is {cutoff_score_for_n_min:.6g})"
        )

    paired_sorted = sorted(zip(scores, errors), key=lambda item: item[0], reverse=True)
    ptr = 0
    accepted = 0
    err_sum = 0

    last_certified: dict[str, Any] | None = None
    stopped_tau: float | None = None
    stopped_pval: float | None = None
    tested_steps = 0

    for tau in eligible_grid:
        while ptr < total and paired_sorted[ptr][0] >= tau:
            accepted += 1
            err_sum += paired_sorted[ptr][1]
            ptr += 1
        pval = binomial_pvalue(err_sum, accepted, alpha_f)
        tested_steps += 1
        if pval <= delta_f:
            last_certified = {
                "threshold": tau,
                "accepted_count": accepted,
                "error_count": err_sum,
                "p_value": pval,
            }
        else:
            stopped_tau = tau
            stopped_pval = pval
            break

    if last_certified is None:
        raise CalibrationError(
            f"Cannot certify target_risk={alpha_f:g} at confidence={1.0 - delta_f:g} "
            f"(delta={delta_f:g}): starting threshold tau_1={eligible_grid[0]:.6g} had "
            f"{err_sum}/{accepted} errors (p_value={stopped_pval:.6g} > delta={delta_f:g})"
        )

    cert_tau = float(last_certified["threshold"])
    cert_n = int(last_certified["accepted_count"])
    cert_e = int(last_certified["error_count"])
    return {
        "certified": True,
        "method": "fixed_sequence_downward_ltt",
        "iid_assumed": True,
        "primitive": primitive,
        "metric": metric,
        "target_risk": alpha_f,
        "delta": delta_f,
        "confidence_level": 1.0 - delta_f,
        "min_required_accepted": n_min,
        "sample_count": total,
        "grid_size": len(eligible_grid),
        "start_threshold": float(eligible_grid[0]),
        "certified_threshold": cert_tau,
        "abstain_threshold": cert_tau if metric == "abstain_threshold" else None,
        "margin_threshold": cert_tau if metric == "margin_threshold" else None,
        "accepted_count": cert_n,
        "error_count": cert_e,
        "empirical_selective_error": cert_e / cert_n,
        "coverage": cert_n / total,
        "p_value": float(last_certified["p_value"]),
        "stopped_at_threshold": stopped_tau,
        "stopped_p_value": stopped_pval,
        "tested_steps": tested_steps,
    }


BUNDLED_PROFILES = Path(__file__).parent / "profiles"


def _infer_expected_precision(backend: object) -> str | None:
    """Infer target precision for a lazy backend without loading model weights."""
    precision = getattr(backend, "precision", None)
    if isinstance(precision, str) and precision:
        return precision
    device = getattr(backend, "device", None)
    if not isinstance(device, str) or not device:
        return None
    if device != "auto":
        return "bfloat16" if device.startswith(("mps", "cuda")) else "float32"
    try:
        import torch

        from .backends.transformers import default_precision, select_device

        return default_precision(select_device("auto", torch))
    except Exception:
        return "float32"


def bundled_profile(
    backend: object, *, template: str, max_length: int
) -> CalibrationProfile | None:
    """The profile shipped for ``backend``, if there is one and it matches.

    A profile ships only where it measurably improves held-out calibration. It
    applies when its identity matches the backend as configured; with another
    template, context length or precision the backend runs uncalibrated, exactly
    as without a shipped profile.
    """
    from .backends.catalog import MODEL_SPECS

    name = getattr(backend, "name", "")
    precision = _infer_expected_precision(backend)
    # Shipped profiles are fitted on single-order scores; fixed multi-order
    # averaging flattens every distribution, whereas margin-gated "auto" keeps
    # single-order scores on confident fast-path decisions and statements.
    if not name or precision is None or getattr(backend, "permutations", 1) not in (1, "auto"):
        return None
    spec = MODEL_SPECS.get(name)
    if spec is not None:
        if hasattr(backend, "two_way") and bool(getattr(backend, "two_way")) != bool(
            spec.get("two_way", False)
        ):
            return None
        if hasattr(backend, "prompt_format") and getattr(backend, "prompt_format") != spec.get(
            "prompt_format"
        ):
            return None
        if hasattr(backend, "reread_below") and getattr(backend, "reread_below") != spec.get(
            "reread_below"
        ):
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
        if profile.permutations not in (1, "auto"):
            continue
        if all(getattr(profile, key) == value for key, value in expected.items()):
            return profile
    return None
