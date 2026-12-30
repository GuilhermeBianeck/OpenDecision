"""Public local decision API. No inference network calls or prompt logging."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .calibration import CalibrationProfile, bundled_profile
from .confidence import margin, softmax
from .decisions_openai import OpenAIDecisionsRequest, OpenAIDecisionsResponse
from .decisions_openai import answer as answer_decisions
from .errors import BackendError, CalibrationError
from .images import validate_images
from .schemas import (
    MAX_QUESTIONS_PER_STATE,
    TRUNCATION_MODES,
    Answer,
    BooleanQuestion,
    BooleanResult,
    BoxResult,
    ChoiceOption,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResult,
    Question,
    QuestionsRequest,
    RankedChoice,
    RankingResult,
    ScoreQuestion,
    ScoreRequest,
    ScoreResult,
    StatementRequest,
    StateValue,
    TruncationMode,
    WideDecisionRequest,
    evaluate_fallback,
    render_state,
    validate_state,
)
from .systemone import SystemOneRequest, SystemOneResponse
from .systemone import answer as answer_systemone

if TYPE_CHECKING:
    from .backends.base import DecisionBackend

_UNSET: Any = object()


def _pass_metadata(
    was_truncated: bool,
    passes: int = 1,
    reread_tokens: int = 0,
    orders_evaluated: int = 1,
    order_tokens: int = 0,
    image_reread: int | str | None = None,
) -> dict[str, object]:
    meta: dict[str, object] = {
        "truncated": was_truncated,
        "passes_per_decision": passes,
        "orders_evaluated": orders_evaluated,
    }
    if reread_tokens > 0:
        meta["reread_input_tokens"] = reread_tokens
    if order_tokens > 0:
        meta["order_averaging_input_tokens"] = order_tokens
    if image_reread is not None:
        meta["image_reread"] = image_reread
    return meta


class DecisionModel:
    """Load a cached open-weight scorer, or supply a custom backend.

    Download weights explicitly with ``opendecision pull base`` first.
    The per-instance lock bounds simultaneous model inference; use batches
    to improve throughput. Normalized scores alone are not calibrated.
    """

    def __init__(
        self,
        name: str | None = None,
        *,
        task: str | None = None,
        device: str = "auto",
        backend: DecisionBackend | None = None,
        calibration: CalibrationProfile | str | Path | bool | None = None,
        batch_size: int = 32,
        max_length: int | None = None,
        template: str = "default",
        truncation: TruncationMode = "head_tail",
        permutations: int | Literal["auto"] = _UNSET,
        order_cutoff: float | None = _UNSET,
        reread_below: float | None = _UNSET,
        reread_max_tokens: int | None = _UNSET,
        image_reread_below: float | None = _UNSET,
        **backend_options: object,
    ) -> None:
        """``max_length=None`` uses the model's context, capped at 2048 tokens.

        Pass ``task`` instead of ``name`` to select the backend measured best for a
        question shape; see :mod:`opendecision.routing` for the table and its evidence.
        """
        from .backends.decoder import validate_order_options, validate_reread_options
        from .backends.vision_mlx import validate_image_reread_below
        from .registry import create_backend
        from .routing import recommend

        if truncation not in TRUNCATION_MODES:
            raise ValueError(f"truncation must be one of {TRUNCATION_MODES}, got {truncation!r}")
        if permutations is not _UNSET or order_cutoff is not _UNSET:
            validate_order_options(
                1 if permutations is _UNSET else permutations,
                None if order_cutoff is _UNSET else order_cutoff,
            )
            if permutations is not _UNSET:
                backend_options = {**backend_options, "permutations": permutations}
            if order_cutoff is not _UNSET:
                backend_options = {**backend_options, "order_cutoff": order_cutoff}
        if reread_below is not _UNSET or reread_max_tokens is not _UNSET:
            validate_reread_options(
                None if reread_below is _UNSET else reread_below,
                None if reread_max_tokens is _UNSET else reread_max_tokens,
            )
            if reread_below is not _UNSET:
                backend_options = {**backend_options, "reread_below": reread_below}
            if reread_max_tokens is not _UNSET:
                backend_options = {**backend_options, "reread_max_tokens": reread_max_tokens}
        if image_reread_below is not _UNSET:
            validate_image_reread_below(image_reread_below)
            backend_options = {**backend_options, "image_reread_below": image_reread_below}
        if name is not None and task is not None:
            raise ValueError("Pass either name or task, not both")
        self.task = task
        if task is not None:
            name = recommend(task).backend
        elif name is None:
            name = "auto"

        if not 1 <= batch_size <= 1024:
            raise ValueError("batch_size must be between 1 and 1024")
        # The upper bound is each backend's measured context limit, checked there.
        if max_length is not None and max_length < 32:
            raise ValueError("max_length must be at least 32")
        started = time.perf_counter()
        self.backend = (
            backend
            if backend is not None
            else create_backend(
                name,
                device=device,
                batch_size=batch_size,
                max_length=max_length,
                template=template,
                truncation=truncation,
                **backend_options,
            )
        )
        self.initialization_ms = (time.perf_counter() - started) * 1000
        self.template = template
        self.truncation: TruncationMode = truncation
        # The resolved limit is part of the calibration identity, so record what
        # the backend actually applies rather than the caller's None.
        self.max_length = (
            max_length if max_length is not None else getattr(self.backend, "max_length", 512)
        )
        self.batch_size = batch_size
        if calibration is None:
            # A backend may ship a measured default profile; False opts out.
            self.calibration = bundled_profile(
                self.backend, template=self.template, max_length=self.max_length
            )
        elif calibration is False:
            self.calibration = None
        elif isinstance(calibration, (str, Path)):
            self.calibration = CalibrationProfile.load(calibration)
        else:
            self.calibration = calibration
        self._lock = threading.Lock()
        if self.calibration is not None:
            # A profile is bound to the precision actually used, which resolves with
            # the device, so load now rather than compare against an unresolved None.
            if getattr(self.backend, "precision", "") is None:
                self.backend.ensure_loaded()
            expected = {
                "backend": self.backend.name,
                "model": self.backend.model_id,
                "revision": self.backend.revision,
                "template": self.template,
                "max_length": self.max_length,
                "precision": self.backend.precision,
            }
            mismatched = [
                k for k, value in expected.items() if getattr(self.calibration, k) != value
            ]
            if mismatched:
                raise CalibrationError("Calibration identity mismatch: " + ", ".join(mismatched))

    @property
    def load_time_ms(self) -> float | None:
        """Actual checkpoint load time, available after the lazy backend has loaded."""
        return getattr(self.backend, "load_time_ms", None)

    def _effective_truncation(self, mode: TruncationMode | None) -> TruncationMode:
        resolved = self.truncation if mode is None else mode
        if resolved not in TRUNCATION_MODES:
            raise ValueError(f"truncation must be one of {TRUNCATION_MODES}, got {resolved!r}")
        return resolved

    def _bind_decision_request(self, request: DecisionRequest) -> DecisionRequest:
        mode = self._effective_truncation(request.truncation)
        if mode == "error":
            validate_state(request.state, truncation="error")
        if request.truncation == mode:
            return request
        copied = request.model_copy(update={"truncation": mode})
        copied._is_score = request._is_score
        return copied

    def _bind_statement_request(self, request: StatementRequest) -> StatementRequest:
        mode = self._effective_truncation(request.truncation)
        if mode == "error":
            validate_state(request.state, truncation="error")
        if request.truncation == mode:
            return request
        copied = request.model_copy(update={"truncation": mode})
        copied._noul_options = request._noul_options
        return copied

    def _truncated_flags(self, attr: str, expected: int) -> list[bool]:
        flags = getattr(self.backend, attr, None)
        if isinstance(flags, list) and len(flags) == expected:
            return [bool(flag) for flag in flags]
        return [False] * expected

    def _int_flags(self, attr: str, expected: int, *, default: int) -> list[int]:
        values = getattr(self.backend, attr, None)
        if isinstance(values, list) and len(values) == expected:
            return [int(value) for value in values]
        return [default] * expected

    def _any_flags(self, attr: str, expected: int, *, default: Any = None) -> list[Any]:
        values = getattr(self.backend, attr, None)
        if isinstance(values, list) and len(values) == expected:
            return list(values)
        return [default] * expected

    def choose(
        self,
        *,
        state: StateValue,
        question: str,
        choices: list[str | ChoiceOption | dict[str, Any]],
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        idk_cutoff: float | None = None,
        include_raw_scores: bool = False,
        images: list[str] | None = None,
        assets: dict[str, Any] | None = None,
        truncation: TruncationMode | None = None,
    ) -> DecisionResult:
        """Score choices; abstain below either optional probability or margin threshold."""
        payload: dict[str, Any] = {
            "state": state,
            "question": question,
            "choices": choices,
            "abstain_threshold": abstain_threshold,
            "margin_threshold": margin_threshold,
            "idk_cutoff": idk_cutoff,
            "include_raw_scores": include_raw_scores,
            "truncation": truncation,
            "images": images or [],
        }
        if assets is not None:
            payload["assets"] = assets
        request = DecisionRequest.model_validate(payload)
        return self.choose_batch([request])[0]

    def choose_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        """Score a request batch. Latency is shared batch wall time, not a percentile sample."""
        validated = [
            self._bind_decision_request(DecisionRequest.model_validate(request))
            for request in requests
        ]
        if not validated:
            return []
        if len(validated) > 1024:
            raise ValueError("at most 1024 requests per batch")
        self._check_images(validated)
        started = time.perf_counter()
        with self._lock:
            inference_start = time.perf_counter()
            rows = self.backend.score_batch(validated)
            inference_ms = (time.perf_counter() - inference_start) * 1000
            if len(rows) != len(validated):
                raise BackendError("Backend returned the wrong number of score rows")
            truncated_flags = self._truncated_flags("_last_truncated", len(validated))
            passes_flags = self._int_flags("_last_passes", len(validated), default=1)
            orders_flags = self._int_flags("_last_orders", len(validated), default=1)
            reread_tokens = self._int_flags("_last_reread_tokens", len(validated), default=0)
            order_tokens = self._int_flags("_last_order_tokens", len(validated), default=0)
            image_rereads = self._any_flags("_last_image_reread", len(validated), default=None)
            elapsed_ms = (time.perf_counter() - started) * 1000
            return [
                self._result(
                    request,
                    row,
                    elapsed_ms,
                    inference_ms,
                    len(validated),
                    extra_metadata=_pass_metadata(
                        was_truncated,
                        passes,
                        extra_tok,
                        orders_evaluated=orders,
                        order_tokens=ord_tok,
                        image_reread=img_reread,
                    ),
                )
                for (
                    request,
                    row,
                    was_truncated,
                    passes,
                    orders,
                    extra_tok,
                    ord_tok,
                    img_reread,
                ) in zip(
                    validated,
                    rows,
                    truncated_flags,
                    passes_flags,
                    orders_flags,
                    reread_tokens,
                    order_tokens,
                    image_rereads,
                )
            ]

    def _build_decision(
        self,
        request: DecisionRequest,
        scores: list[float],
        calibrated: list[float] | None,
        calibration_temperature: float | None,
        calibration_covers_choice_count: bool | None,
        elapsed_ms: float,
        inference_ms: float,
        batch_count: int,
        *,
        force_abstain: bool = False,
        extra_metadata: dict[str, object] | None = None,
    ) -> DecisionResult:
        labels = request.labels
        if len(scores) != len(labels) or not all(math.isfinite(s) for s in scores):
            raise BackendError("Backend must return exactly one finite score per choice")
        normalized = softmax(scores)
        effective = calibrated if calibrated is not None else normalized
        # Deterministic tie-breaking is independent of caller option ordering.
        top = min(range(len(effective)), key=lambda i: (-effective[i], labels[i]))
        confidence = margin(effective)
        fallback_info = (
            {}
            if request._is_score
            else evaluate_fallback(request.choices, labels, effective, request.idk_cutoff)
        )
        if fallback_info.get("fallback_triggered") and not force_abstain:
            abstained = False
            selected_choice: str | None = str(fallback_info["fallback_choice"])
        else:
            abstained = (
                force_abstain
                or (
                    request.abstain_threshold is not None
                    and effective[top] < request.abstain_threshold
                )
                or (request.margin_threshold is not None and confidence < request.margin_threshold)
            )
            selected_choice = None if abstained else labels[top]
        effective_truncation = self._effective_truncation(request.truncation)
        metadata = {
            "revision": self.backend.revision,
            "device": self.backend.device,
            "precision": self.backend.precision,
            "template": self.template,
            "max_length": self.max_length,
            "truncation": effective_truncation,
            "truncated": False,
            "calibrated": self.calibration is not None,
            "calibration_covers_choice_count": calibration_covers_choice_count,
            "calibration_temperature": calibration_temperature,
            "confidence_definition": "top1_minus_top2",
            "batch_size": batch_count,
            "batch_inference_ms": inference_ms,
            "latency_scope": "batch_wall_including_lock",
            "passes_per_decision": 1,
            "orders_evaluated": 1,
            "elimination_rounds": 1,
            "distribution_scope": "all",
            "calibration": self.calibration.model_dump() if self.calibration else None,
            **fallback_info,
            **(extra_metadata or {}),
        }
        backend_metadata = getattr(self.backend, "metadata", {})
        if isinstance(backend_metadata, dict):
            metadata["backend_details"] = backend_metadata
        return DecisionResult(
            choice=selected_choice,
            probabilities=dict(zip(labels, effective)),
            normalized_probabilities=dict(zip(labels, normalized)),
            calibrated_probabilities=dict(zip(labels, calibrated)) if calibrated else None,
            confidence=confidence,
            top_probability=effective[top],
            abstained=abstained,
            raw_scores=dict(zip(labels, scores)) if request.include_raw_scores else None,
            latency_ms=elapsed_ms,
            backend=self.backend.name,
            model=self.backend.model_id,
            metadata=metadata,
        )

    def _result(
        self,
        request: DecisionRequest,
        scores: list[float],
        elapsed_ms: float,
        inference_ms: float,
        batch_count: int,
        *,
        force_abstain: bool = False,
        extra_metadata: dict[str, object] | None = None,
    ) -> DecisionResult:
        labels = request.labels
        if len(scores) != len(labels) or not all(math.isfinite(s) for s in scores):
            raise BackendError("Backend must return exactly one finite score per choice")
        calibrated = self.calibration.transform(scores) if self.calibration else None
        return self._build_decision(
            request,
            scores,
            calibrated,
            self.calibration.temperature_for(len(request.choices)) if self.calibration else None,
            self.calibration.covers(len(request.choices)) if self.calibration else None,
            elapsed_ms,
            inference_ms,
            batch_count,
            force_abstain=force_abstain,
            extra_metadata=extra_metadata,
        )

    @property
    def supports_statements(self) -> bool:
        """True when the backend judges statements as entailed, neutral or contradicted."""
        return bool(getattr(self.backend, "supports_statements", False))

    def choose_wide(
        self,
        *,
        state: StateValue,
        question: str,
        choices: list[str | ChoiceOption | dict[str, Any]],
        shortlist: int | None = None,
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        idk_cutoff: float | None = None,
        include_raw_scores: bool = False,
        truncation: TruncationMode | None = None,
    ) -> DecisionResult:
        """Choose among more candidates than one round can hold, by elimination.

        Candidates are scored in groups of ``shortlist``; the strongest of each
        group meet again, until one round holds them all. Use it when a candidate
        set exceeds a backend's single-pass cap (255 on 255-label decoders, up to
        2,048 candidates here), or when a cross-encoder would otherwise pay a
        forward pass for every candidate in one request.

        When elimination runs, the returned distribution covers **the finalists
        only**, not every candidate supplied: a candidate eliminated in an earlier
        round has no comparable probability in the final round. ``metadata``
        records how many candidates were considered, how many rounds ran, and
        which reached the end. When every candidate fits one round this is
        exactly ``choose``.
        """
        mode = self._effective_truncation(truncation)
        request = WideDecisionRequest(
            state=state,
            question=question,
            choices=choices,
            abstain_threshold=abstain_threshold,
            margin_threshold=margin_threshold,
            idk_cutoff=idk_cutoff,
            include_raw_scores=include_raw_scores,
            truncation=mode,
        )
        limit = shortlist if shortlist is not None else self.max_choices
        if limit < 2:
            raise ValueError("shortlist must allow at least two candidates")
        if limit > self.max_choices:
            raise ValueError(
                f"shortlist ({limit}) cannot exceed backend max_choices ({self.max_choices})"
            )
        pool = list(request.choices)
        rounds = 0
        while len(pool) > limit:
            rounds += 1
            groups = [pool[i : i + limit] for i in range(0, len(pool), limit)]
            # Keep enough from each group that the next round is strictly smaller.
            keep = max(1, limit // len(groups)) if len(groups) > 1 else 1
            multi_indexes = [idx for idx, group in enumerate(groups) if len(group) > 1]
            batch_results = (
                self.choose_batch(
                    [
                        DecisionRequest(
                            state=state,
                            question=question,
                            choices=groups[idx],
                            truncation=mode,
                        )
                        for idx in multi_indexes
                    ]
                )
                if multi_indexes
                else []
            )
            by_group_index = dict(zip(multi_indexes, batch_results))
            survivors: list[Any] = []
            for idx, group in enumerate(groups):
                if len(group) == 1:
                    survivors.extend(group)
                    continue
                scored = by_group_index[idx]
                ordered_labels = [
                    label
                    for label, _ in sorted(
                        scored.probabilities.items(), key=lambda item: (-item[1], item[0])
                    )[:keep]
                ]
                by_label = {(c.label if isinstance(c, ChoiceOption) else c): c for c in group}
                survivors.extend(by_label[label] for label in ordered_labels)
            if len(survivors) >= len(pool):  # no progress; stop rather than loop
                pool = survivors[:limit]
                break
            pool = survivors
        explicit_fallback = next(
            (c for c in request.choices if isinstance(c, ChoiceOption) and c.is_fallback),
            None,
        )
        if explicit_fallback is not None and all(
            (c.label if isinstance(c, ChoiceOption) else c) != explicit_fallback.label for c in pool
        ):
            if len(pool) >= limit:
                pool = [*pool[:-1], explicit_fallback]
            else:
                pool = [*pool, explicit_fallback]
        final = self.choose(
            state=state,
            question=question,
            choices=pool,
            abstain_threshold=abstain_threshold,
            margin_threshold=margin_threshold,
            idk_cutoff=idk_cutoff,
            include_raw_scores=include_raw_scores,
            truncation=mode,
        )
        return final.model_copy(
            update={
                "metadata": {
                    **final.metadata,
                    "selection": "elimination",
                    "candidates_considered": len(request.choices),
                    "elimination_rounds": rounds,
                    "finalists": len(pool),
                    "distribution_scope": (
                        "all" if rounds == 0 else "finalists only, not every candidate supplied"
                    ),
                }
            }
        )

    @property
    def max_choices(self) -> int:
        """Largest candidate count this backend scores in one request."""
        return int(getattr(self.backend, "max_options", 256))

    def boolean(
        self,
        *,
        state: StateValue,
        question: str,
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        unsupported_threshold: float | None = None,
        images: list[str] | None = None,
        assets: dict[str, Any] | None = None,
        truncation: TruncationMode | None = None,
    ) -> BooleanResult:
        """Return an independent yes/no decision with yes probability.

        ``question`` is read as a statement about the state. With statement
        scoring, ``probability`` is entailment versus contradiction and
        ``unsupported`` is the probability that the state settles neither way;
        ``unsupported_threshold`` abstains above it. Other backends score a
        two-way ``yes``/``no`` choice and cannot honour ``unsupported_threshold``.
        """
        payload: dict[str, Any] = {
            "state": state,
            "statement": question,
            "abstain_threshold": abstain_threshold,
            "margin_threshold": margin_threshold,
            "unsupported_threshold": unsupported_threshold,
            "truncation": truncation,
            "images": images or [],
        }
        if assets is not None:
            payload["assets"] = assets
        request = StatementRequest.model_validate(payload)
        return self.statement_batch([request])[0]

    def statement_batch(self, requests: list[StatementRequest]) -> list[BooleanResult]:
        """Score independent statements; each result is its own yes/no distribution."""
        validated = [
            self._bind_statement_request(StatementRequest.model_validate(request))
            for request in requests
        ]
        if not validated:
            return []
        if len(validated) > 1024:
            raise ValueError("at most 1024 statements per batch")
        self._check_images(validated)
        if not self.supports_statements:
            if any(r.unsupported_threshold is not None for r in validated):
                raise ValueError(
                    f"unsupported_threshold requires statement scoring; backend "
                    f"{self.backend.name!r} scores statements as a two-way choice"
                )
            choice_requests = [self._as_choice(request) for request in validated]
            started = time.perf_counter()
            with self._lock:
                inference_start = time.perf_counter()
                rows = self.backend.score_batch(choice_requests)
                inference_ms = (time.perf_counter() - inference_start) * 1000
                if len(rows) != len(choice_requests):
                    raise BackendError("Backend returned the wrong number of score rows")
                truncated_flags = self._truncated_flags("_last_truncated", len(choice_requests))
                passes_flags = self._int_flags("_last_passes", len(choice_requests), default=1)
                orders_flags = self._int_flags("_last_orders", len(choice_requests), default=1)
                reread_tokens = self._int_flags(
                    "_last_reread_tokens", len(choice_requests), default=0
                )
                order_tokens = self._int_flags(
                    "_last_order_tokens", len(choice_requests), default=0
                )
                image_rereads = self._any_flags(
                    "_last_image_reread", len(choice_requests), default=None
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                decisions = [
                    self._build_decision(
                        req,
                        row,
                        self.calibration.transform_statement(row)
                        if self.calibration is not None
                        and len(row) == len(req.labels)
                        and all(math.isfinite(s) for s in row)
                        else None,
                        self.calibration.effective_statement_temperature
                        if self.calibration
                        else None,
                        (self.calibration.statement_temperature is not None)
                        if self.calibration
                        else None,
                        elapsed_ms,
                        inference_ms,
                        len(choice_requests),
                        extra_metadata=_pass_metadata(
                            was_truncated,
                            passes,
                            extra_tok,
                            orders_evaluated=orders,
                            order_tokens=ord_tok,
                            image_reread=img_reread,
                        ),
                    )
                    for (
                        req,
                        row,
                        was_truncated,
                        passes,
                        orders,
                        extra_tok,
                        ord_tok,
                        img_reread,
                    ) in zip(
                        choice_requests,
                        rows,
                        truncated_flags,
                        passes_flags,
                        orders_flags,
                        reread_tokens,
                        order_tokens,
                        image_rereads,
                    )
                ]
            return [self._boolean_result(result) for result in decisions]
        started = time.perf_counter()
        with self._lock:
            inference_start = time.perf_counter()
            rows = self.backend.score_statements(validated)
            inference_ms = (time.perf_counter() - inference_start) * 1000
            if len(rows) != len(validated):
                raise BackendError("Backend returned the wrong number of statement rows")
            truncated_flags = self._truncated_flags("_last_statement_truncated", len(validated))
            passes_flags = self._int_flags("_last_statement_passes", len(validated), default=1)
            reread_tokens = self._int_flags(
                "_last_statement_reread_tokens", len(validated), default=0
            )
            image_rereads = self._any_flags(
                "_last_statement_image_reread", len(validated), default=None
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            return [
                self._statement_result(
                    request,
                    row,
                    elapsed_ms,
                    inference_ms,
                    len(validated),
                    truncated=was_truncated,
                    passes_per_decision=passes,
                    reread_input_tokens=extra_tok,
                    image_reread=img_reread,
                )
                for request, row, was_truncated, passes, extra_tok, img_reread in zip(
                    validated,
                    rows,
                    truncated_flags,
                    passes_flags,
                    reread_tokens,
                    image_rereads,
                )
            ]

    @staticmethod
    def _as_choice(request: StatementRequest) -> DecisionRequest:
        return DecisionRequest(
            state=request.state,
            question=request.statement,
            choices=["yes", "no"],
            abstain_threshold=request.abstain_threshold,
            margin_threshold=request.margin_threshold,
            truncation=request.truncation,
            images=request.images,
        )

    def _statement_result(
        self,
        request: StatementRequest,
        logits: list[float],
        elapsed_ms: float,
        inference_ms: float,
        batch_count: int,
        *,
        truncated: bool = False,
        passes_per_decision: int = 1,
        reread_input_tokens: int = 0,
        image_reread: int | str | None = None,
    ) -> BooleanResult:
        if len(logits) != 3 or not all(math.isfinite(value) for value in logits):
            raise BackendError("Statement backends must return three finite logits")
        entailment, neutral, contradiction = logits
        # Yes versus no is decided between support and contradiction; the neutral
        # mass is the separate, absolute signal that the state settles neither.
        unsupported = softmax([entailment, neutral, contradiction])[1]
        force_abstain = (
            request.unsupported_threshold is not None
            and unsupported > request.unsupported_threshold
        )
        decision = self._build_decision(
            self._as_choice(request),
            [entailment, contradiction],
            self.calibration.transform_statement(logits) if self.calibration else None,
            self.calibration.effective_statement_temperature if self.calibration else None,
            (self.calibration.statement_temperature is not None) if self.calibration else None,
            elapsed_ms,
            inference_ms,
            batch_count,
            force_abstain=force_abstain,
            extra_metadata={
                "method": "statement",
                "unsupported": unsupported,
                "unsupported_definition": "p(neutral) over entailment, neutral, contradiction",
                "unsupported_threshold": request.unsupported_threshold,
                **_pass_metadata(
                    truncated,
                    passes_per_decision,
                    reread_input_tokens,
                    image_reread=image_reread,
                ),
            },
        )
        return BooleanResult(
            value=None if decision.abstained else decision.choice == "yes",
            probability=decision.probabilities["yes"],
            unsupported=unsupported,
            method="statement",
            decision=decision,
        )

    @staticmethod
    def _boolean_result(result: DecisionResult) -> BooleanResult:
        return BooleanResult(
            value=None if result.abstained else result.choice == "yes",
            probability=result.probabilities["yes"],
            method="binary_choice",
            decision=result,
        )

    def rank(
        self,
        *,
        state: StateValue,
        question: str,
        choices: list[str | ChoiceOption | dict[str, Any]],
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        idk_cutoff: float | None = None,
        include_raw_scores: bool = False,
        images: list[str] | None = None,
        assets: dict[str, Any] | None = None,
        truncation: TruncationMode | None = None,
    ) -> RankingResult:
        """Rank candidates. A full ordering is returned even if the winner is abstained."""
        result = self.choose(
            state=state,
            question=question,
            choices=choices,
            abstain_threshold=abstain_threshold,
            margin_threshold=margin_threshold,
            idk_cutoff=idk_cutoff,
            include_raw_scores=include_raw_scores,
            images=images,
            assets=assets,
            truncation=truncation,
        )
        ranking = [
            RankedChoice(
                choice=choice,
                probability=probability,
                raw_score=result.raw_scores[choice] if result.raw_scores else None,
            )
            for choice, probability in sorted(
                result.probabilities.items(), key=lambda item: (-item[1], item[0])
            )
        ]
        return RankingResult(ranking=ranking, decision=result)

    def score(
        self,
        *,
        state: StateValue,
        question: str,
        levels: list[str],
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        include_raw_scores: bool = False,
        truncation: TruncationMode | None = None,
    ) -> ScoreResult:
        """Rate the state on ordered levels; the score is the expected level index."""
        request = ScoreRequest(
            state=state,
            question=question,
            levels=levels,
            abstain_threshold=abstain_threshold,
            margin_threshold=margin_threshold,
            include_raw_scores=include_raw_scores,
            truncation=truncation,
        )
        return self.score_batch([request])[0]

    def score_batch(self, requests: list[ScoreRequest]) -> list[ScoreResult]:
        """Score rubric requests as candidate decisions over their level descriptions."""
        validated = [ScoreRequest.model_validate(request) for request in requests]
        if not validated:
            return []
        if len(validated) > 1024:
            raise ValueError("at most 1024 requests per batch")
        decision_requests: list[DecisionRequest] = []
        for request in validated:
            mode = self._effective_truncation(request.truncation)
            if mode == "error":
                validate_state(request.state, truncation="error")
            item = DecisionRequest(
                state=request.state,
                question=request.question,
                choices=request.levels,
                abstain_threshold=request.abstain_threshold,
                margin_threshold=request.margin_threshold,
                include_raw_scores=request.include_raw_scores,
                truncation=mode,
            )
            item._is_score = True
            decision_requests.append(item)
        started = time.perf_counter()
        with self._lock:
            inference_start = time.perf_counter()
            rows = self.backend.score_batch(decision_requests)
            inference_ms = (time.perf_counter() - inference_start) * 1000
            if len(rows) != len(validated):
                raise BackendError("Backend returned the wrong number of score rows")
            truncated_flags = self._truncated_flags("_last_truncated", len(validated))
            passes_flags = self._int_flags("_last_passes", len(validated), default=1)
            reread_tokens = self._int_flags("_last_reread_tokens", len(validated), default=0)
            elapsed_ms = (time.perf_counter() - started) * 1000
            return [
                self._score_result(
                    request,
                    row,
                    elapsed_ms,
                    inference_ms,
                    len(validated),
                    decision_request=decision_request,
                    truncated=was_truncated,
                    passes_per_decision=passes,
                    reread_input_tokens=extra_tok,
                )
                for request, decision_request, row, was_truncated, passes, extra_tok in zip(
                    validated,
                    decision_requests,
                    rows,
                    truncated_flags,
                    passes_flags,
                    reread_tokens,
                )
            ]

    def _score_result(
        self,
        request: ScoreRequest,
        scores: list[float],
        elapsed_ms: float,
        inference_ms: float,
        batch_count: int,
        *,
        decision_request: DecisionRequest | None = None,
        truncated: bool = False,
        passes_per_decision: int = 1,
        reread_input_tokens: int = 0,
    ) -> ScoreResult:
        req = decision_request or DecisionRequest(
            state=request.state,
            question=request.question,
            choices=request.levels,
            abstain_threshold=request.abstain_threshold,
            margin_threshold=request.margin_threshold,
            include_raw_scores=request.include_raw_scores,
            truncation=self._effective_truncation(request.truncation),
        )
        if len(scores) != len(req.labels) or not all(math.isfinite(s) for s in scores):
            raise BackendError("Backend must return exactly one finite score per choice")
        calibrated = self.calibration.transform_score(scores) if self.calibration else None
        decision = self._build_decision(
            req,
            scores,
            calibrated,
            self.calibration.effective_score_temperature if self.calibration else None,
            (self.calibration.score_temperature is not None) if self.calibration else None,
            elapsed_ms,
            inference_ms,
            batch_count,
            extra_metadata=_pass_metadata(truncated, passes_per_decision, reread_input_tokens),
        )
        return self._score_from_decision(request, decision)

    @staticmethod
    def _score_from_decision(request: ScoreRequest, decision: DecisionResult) -> ScoreResult:
        probabilities = {
            str(index): decision.probabilities[level] for index, level in enumerate(request.levels)
        }
        return ScoreResult(
            score=math.fsum(index * p for index, p in enumerate(probabilities.values())),
            level=None if decision.abstained else request.levels.index(decision.choice),
            probabilities=probabilities,
            legend={str(index): level for index, level in enumerate(request.levels)},
            confidence=decision.confidence,
            abstained=decision.abstained,
            decision=decision,
        )

    def multi_label(
        self,
        *,
        state: StateValue,
        labels: list[str],
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        unsupported_threshold: float | None = None,
        truncation: TruncationMode | None = None,
    ) -> dict[str, BooleanResult]:
        """Evaluate each label as its own statement, never a shared softmax."""
        if not labels or len(labels) > MAX_QUESTIONS_PER_STATE or len(set(labels)) != len(labels):
            raise ValueError(f"provide 1–{MAX_QUESTIONS_PER_STATE} unique labels")
        requests = [
            StatementRequest(
                state=state,
                statement=label,
                abstain_threshold=abstain_threshold,
                margin_threshold=margin_threshold,
                unsupported_threshold=unsupported_threshold,
                truncation=truncation,
            )
            for label in labels
        ]
        return dict(zip(labels, self.statement_batch(requests)))

    def locate(self, *, state: StateValue, target: str, image: str) -> BoxResult:
        """Find ``target`` in ``image`` (a data URI) and return its bounding box.

        Experimental and vision backends only. ``state`` is read alongside the
        image as context; the model writes the box, so this is the one call
        that generates text.
        """
        if not hasattr(self.backend, "locate"):
            raise ValueError(
                f"backend {self.backend.name!r} cannot locate objects in images; "
                "use a vision backend such as 'lightning_vision'"
            )
        if not target.strip():
            raise ValueError("target must not be blank")
        (uri,) = validate_images([image])
        started = time.perf_counter()
        box, (width, height), tokens = self.backend.locate(render_state(state), target, uri)
        return BoxResult(
            box=box,
            pixels=None
            if box is None
            else [
                round(box[0] * width),
                round(box[1] * height),
                round(box[2] * width),
                round(box[3] * height),
            ],
            found=box is not None,
            output_tokens=tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
            backend=self.backend.name,
            model=self.backend.model_id,
        )

    def _check_images(self, requests: list[Any]) -> None:
        if any(r.images for r in requests) and not getattr(self.backend, "supports_images", False):
            raise ValueError(
                f"backend {self.backend.name!r} cannot read images; "
                "use a vision backend such as 'lightning_vision'"
            )

    def ask(
        self,
        *,
        state: StateValue,
        questions: dict[str, Question | dict[str, Any]],
        images: list[str] | None = None,
        assets: dict[str, Any] | None = None,
        truncation: TruncationMode | None = None,
    ) -> dict[str, Answer]:
        """Answer independent typed questions about one state, keyed by your ids.

        Choice and score questions are scored in one candidate batch and boolean
        questions in one statement batch. Answers come back under the same ids,
        in request order, each with its own thresholds applied.
        """
        mode = self._effective_truncation(truncation)
        payload: dict[str, Any] = {
            "state": state,
            "questions": questions,
            "truncation": mode,
            "images": images or [],
        }
        if assets is not None:
            payload["assets"] = assets
        request = QuestionsRequest.model_validate(payload)
        decisions: list[tuple[str, DecisionRequest]] = []
        statements: list[tuple[str, StatementRequest]] = []
        scores: dict[str, ScoreRequest] = {}
        for key, spec in request.questions.items():
            if isinstance(spec, BooleanQuestion):
                statement_request = StatementRequest(
                    state=request.state,
                    statement=spec.statement,
                    abstain_threshold=spec.abstain_threshold,
                    margin_threshold=spec.margin_threshold,
                    unsupported_threshold=spec.unsupported_threshold,
                    truncation=mode,
                    images=request.images,
                )
                statement_request._noul_options = spec._noul_options
                statements.append((key, statement_request))
                continue
            candidates = spec.levels if isinstance(spec, ScoreQuestion) else spec.choices
            decision_request = DecisionRequest(
                state=request.state,
                question=spec.question,
                choices=candidates,
                abstain_threshold=spec.abstain_threshold,
                margin_threshold=spec.margin_threshold,
                idk_cutoff=None if isinstance(spec, ScoreQuestion) else spec.idk_cutoff,
                include_raw_scores=spec.include_raw_scores,
                truncation=mode,
                images=request.images,
            )
            if isinstance(spec, ScoreQuestion):
                decision_request._is_score = True
            decisions.append((key, decision_request))
            if isinstance(spec, ScoreQuestion):
                scores[key] = ScoreRequest(
                    state=request.state,
                    question=spec.question,
                    levels=spec.levels,
                    abstain_threshold=spec.abstain_threshold,
                    margin_threshold=spec.margin_threshold,
                    include_raw_scores=spec.include_raw_scores,
                    truncation=mode,
                )
        decision_batch = [r for _, r in decisions]
        statement_batch = [r for _, r in statements]
        total_count = len(decision_batch) + len(statement_batch)
        if total_count > 1024:
            raise ValueError("at most 1024 requests per batch")
        self._check_images([*decision_batch, *statement_batch])

        answers: dict[str, Answer] = {}
        if statement_batch and not self.supports_statements:
            if any(r.unsupported_threshold is not None for r in statement_batch):
                raise ValueError(
                    f"unsupported_threshold requires statement scoring; backend "
                    f"{self.backend.name!r} scores statements as a two-way choice"
                )
            choice_statements = [self._as_choice(req) for req in statement_batch]
            combined = [*decision_batch, *choice_statements]
            started = time.perf_counter()
            with self._lock:
                inference_start = time.perf_counter()
                rows = self.backend.score_batch(combined)
                inference_ms = (time.perf_counter() - inference_start) * 1000
                if len(rows) != len(combined):
                    raise BackendError("Backend returned the wrong number of score rows")
                truncated_flags = self._truncated_flags("_last_truncated", len(combined))
                passes_flags = self._int_flags("_last_passes", len(combined), default=1)
                orders_flags = self._int_flags("_last_orders", len(combined), default=1)
                reread_tokens = self._int_flags("_last_reread_tokens", len(combined), default=0)
                order_tokens = self._int_flags("_last_order_tokens", len(combined), default=0)
                elapsed_ms = (time.perf_counter() - started) * 1000
                d_rows = rows[: len(decision_batch)]
                s_rows = rows[len(decision_batch) :]
                d_trunc = truncated_flags[: len(decision_batch)]
                s_trunc = truncated_flags[len(decision_batch) :]
                d_passes = passes_flags[: len(decision_batch)]
                s_passes = passes_flags[len(decision_batch) :]
                d_orders = orders_flags[: len(decision_batch)]
                s_orders = orders_flags[len(decision_batch) :]
                d_reread_tok = reread_tokens[: len(decision_batch)]
                s_reread_tok = reread_tokens[len(decision_batch) :]
                d_order_tok = order_tokens[: len(decision_batch)]
                s_order_tok = order_tokens[len(decision_batch) :]
                for (
                    (key, decision_req),
                    row,
                    was_truncated,
                    passes,
                    orders,
                    extra_tok,
                    ord_tok,
                ) in zip(
                    decisions,
                    d_rows,
                    d_trunc,
                    d_passes,
                    d_orders,
                    d_reread_tok,
                    d_order_tok,
                ):
                    if key in scores:
                        answers[key] = self._score_result(
                            scores[key],
                            row,
                            elapsed_ms,
                            inference_ms,
                            total_count,
                            decision_request=decision_req,
                            truncated=was_truncated,
                            passes_per_decision=passes,
                            reread_input_tokens=extra_tok,
                        )
                    else:
                        answers[key] = self._result(
                            decision_req,
                            row,
                            elapsed_ms,
                            inference_ms,
                            total_count,
                            extra_metadata=_pass_metadata(
                                was_truncated,
                                passes,
                                extra_tok,
                                orders_evaluated=orders,
                                order_tokens=ord_tok,
                            ),
                        )
                for (
                    (key, _),
                    choice_req,
                    row,
                    was_truncated,
                    passes,
                    orders,
                    extra_tok,
                    ord_tok,
                ) in zip(
                    statements,
                    choice_statements,
                    s_rows,
                    s_trunc,
                    s_passes,
                    s_orders,
                    s_reread_tok,
                    s_order_tok,
                ):
                    dec = self._build_decision(
                        choice_req,
                        row,
                        self.calibration.transform_statement(row)
                        if self.calibration is not None
                        and len(row) == len(choice_req.labels)
                        and all(math.isfinite(s) for s in row)
                        else None,
                        self.calibration.effective_statement_temperature
                        if self.calibration
                        else None,
                        (self.calibration.statement_temperature is not None)
                        if self.calibration
                        else None,
                        elapsed_ms,
                        inference_ms,
                        total_count,
                        extra_metadata=_pass_metadata(
                            was_truncated,
                            passes,
                            extra_tok,
                            orders_evaluated=orders,
                            order_tokens=ord_tok,
                        ),
                    )
                    answers[key] = self._boolean_result(dec)
            return {key: answers[key] for key in request.questions}

        started = time.perf_counter()
        with self._lock:
            inference_start = time.perf_counter()
            if hasattr(self.backend, "score_mixed"):
                d_rows, s_rows = self.backend.score_mixed(decision_batch, statement_batch)
                d_trunc = self._truncated_flags("_last_truncated", len(decision_batch))
                s_trunc = self._truncated_flags("_last_statement_truncated", len(statement_batch))
                d_passes = self._int_flags("_last_passes", len(decision_batch), default=1)
                d_orders = self._int_flags("_last_orders", len(decision_batch), default=1)
                s_passes = self._int_flags(
                    "_last_statement_passes", len(statement_batch), default=1
                )
                d_reread_tok = self._int_flags(
                    "_last_reread_tokens", len(decision_batch), default=0
                )
                d_order_tok = self._int_flags("_last_order_tokens", len(decision_batch), default=0)
                s_reread_tok = self._int_flags(
                    "_last_statement_reread_tokens", len(statement_batch), default=0
                )
                d_img_reread = self._any_flags(
                    "_last_image_reread", len(decision_batch), default=None
                )
                s_img_reread = self._any_flags(
                    "_last_statement_image_reread", len(statement_batch), default=None
                )
            else:
                if decision_batch:
                    d_rows = self.backend.score_batch(decision_batch)
                    d_trunc = self._truncated_flags("_last_truncated", len(decision_batch))
                    d_passes = self._int_flags("_last_passes", len(decision_batch), default=1)
                    d_orders = self._int_flags("_last_orders", len(decision_batch), default=1)
                    d_reread_tok = self._int_flags(
                        "_last_reread_tokens", len(decision_batch), default=0
                    )
                    d_order_tok = self._int_flags(
                        "_last_order_tokens", len(decision_batch), default=0
                    )
                    d_img_reread = self._any_flags(
                        "_last_image_reread", len(decision_batch), default=None
                    )
                else:
                    (
                        d_rows,
                        d_trunc,
                        d_passes,
                        d_orders,
                        d_reread_tok,
                        d_order_tok,
                        d_img_reread,
                    ) = ([], [], [], [], [], [], [])
                if statement_batch:
                    s_rows = self.backend.score_statements(statement_batch)
                    s_trunc = self._truncated_flags(
                        "_last_statement_truncated", len(statement_batch)
                    )
                    s_passes = self._int_flags(
                        "_last_statement_passes", len(statement_batch), default=1
                    )
                    s_reread_tok = self._int_flags(
                        "_last_statement_reread_tokens", len(statement_batch), default=0
                    )
                    s_img_reread = self._any_flags(
                        "_last_statement_image_reread", len(statement_batch), default=None
                    )
                else:
                    s_rows, s_trunc, s_passes, s_reread_tok, s_img_reread = [], [], [], [], []
            inference_ms = (time.perf_counter() - inference_start) * 1000
            if len(d_rows) != len(decision_batch):
                raise BackendError("Backend returned the wrong number of score rows")
            if len(s_rows) != len(statement_batch):
                raise BackendError("Backend returned the wrong number of statement rows")
            elapsed_ms = (time.perf_counter() - started) * 1000
            for (
                (key, decision_req),
                row,
                was_truncated,
                passes,
                orders,
                extra_tok,
                ord_tok,
                img_reread,
            ) in zip(
                decisions,
                d_rows,
                d_trunc,
                d_passes,
                d_orders,
                d_reread_tok,
                d_order_tok,
                d_img_reread,
            ):
                if key in scores:
                    answers[key] = self._score_result(
                        scores[key],
                        row,
                        elapsed_ms,
                        inference_ms,
                        total_count,
                        decision_request=decision_req,
                        truncated=was_truncated,
                        passes_per_decision=passes,
                        reread_input_tokens=extra_tok,
                    )
                else:
                    answers[key] = self._result(
                        decision_req,
                        row,
                        elapsed_ms,
                        inference_ms,
                        total_count,
                        extra_metadata=_pass_metadata(
                            was_truncated,
                            passes,
                            extra_tok,
                            orders_evaluated=orders,
                            order_tokens=ord_tok,
                            image_reread=img_reread,
                        ),
                    )
            for (key, stmt_req), row, was_truncated, passes, extra_tok, img_reread in zip(
                statements, s_rows, s_trunc, s_passes, s_reread_tok, s_img_reread
            ):
                answers[key] = self._statement_result(
                    stmt_req,
                    row,
                    elapsed_ms,
                    inference_ms,
                    total_count,
                    truncated=was_truncated,
                    passes_per_decision=passes,
                    reread_input_tokens=extra_tok,
                    image_reread=img_reread,
                )
        return {key: answers[key] for key in request.questions}

    def systemone(self, request: SystemOneRequest | dict[str, Any]) -> SystemOneResponse:
        """Answer a request in the shared ``/v1/systemone`` format, in process.

        Accepts the same JSON a server would receive, as a dict or a validated
        :class:`~opendecision.systemone.SystemOneRequest`, and returns the same
        response the server would send.
        """
        return answer_systemone(self, SystemOneRequest.model_validate(request))

    def decisions(
        self, request: OpenAIDecisionsRequest | dict[str, Any]
    ) -> OpenAIDecisionsResponse:
        """Answer a request in the OpenAI ``/v1/decisions`` format, in process.

        Accepts the same JSON a server would receive, as a dict or a validated
        :class:`~opendecision.decisions_openai.OpenAIDecisionsRequest`, and
        returns the same response envelope the server would send.
        """
        return answer_decisions(self, OpenAIDecisionsRequest.model_validate(request))

    def decide_many(
        self,
        *,
        state: StateValue,
        questions: dict[str, list[str | ChoiceOption | dict[str, Any]]],
        abstain_threshold: float | None = None,
        margin_threshold: float | None = None,
        idk_cutoff: float | None = None,
        truncation: TruncationMode | None = None,
    ) -> dict[str, DecisionResult]:
        """Batch independent choice questions over a shared state, keyed by question text.

        Prefer :meth:`ask`, which accepts explicit ids, mixed question types and
        per-question thresholds.
        """
        if not questions or len(questions) > MAX_QUESTIONS_PER_STATE:
            raise ValueError(f"provide 1–{MAX_QUESTIONS_PER_STATE} questions")
        answers = self.ask(
            state=state,
            truncation=truncation,
            questions={
                question: ChoiceQuestion(
                    question=question,
                    choices=choices,
                    abstain_threshold=abstain_threshold,
                    margin_threshold=margin_threshold,
                    idk_cutoff=idk_cutoff,
                )
                for question, choices in questions.items()
            },
        )
        return {
            key: answer for key, answer in answers.items() if isinstance(answer, DecisionResult)
        }
