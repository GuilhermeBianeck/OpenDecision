"""Validated public schemas shared by the Python and HTTP interfaces."""

from __future__ import annotations

import json
import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from .errors import InputTooLongError
from .images import (
    MAX_IMAGES,
    AssetBinder,
    prepare_initial_images,
    resolve_assets,
    validate_images,
)

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
TruncationMode = Literal["head_tail", "prefix", "error"]
TRUNCATION_MODES: tuple[TruncationMode, ...] = ("head_tail", "prefix", "error")
HEAD_TAIL_MARKER = "\n...\n"

MAX_STATE_CHARACTERS = 2_097_152
MAX_STRICT_STATE_CHARACTERS = 262_144
MAX_STATE_NESTING_DEPTH = 64
MAX_QUESTIONS_PER_STATE = 128
MAX_WIDE_CHOICES = 2048

CANONICAL_FALLBACK_LABELS: frozenset[str] = frozenset(
    {
        # H2O-Lightning v2.0.6 IDK_LABELS & answerer-epistemic abstention phrases
        "i don't know",
        "i do not know",
        "don't know",
        "do not know",
        "dont know",
        "i dont know",
        "idk",
        "not sure",
        "i'm not sure",
        "im not sure",
        "i am not sure",
        "unsure",
        "no idea",
        "insufficient information",
        "not enough information",
        "abstain",
    }
)

StateValue = str | dict[str, Any] | list[str]
"""Context to decide about: plain text, a record with named fields, or a list of texts."""


class PublicModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ImageAsset(PublicModel):
    """A named inline base64 image entry in a request's ``assets`` map."""

    type: Literal["image"]
    format: Literal["png", "jpg", "jpeg", "webp", "gif"] | None = None
    data_base64: str | None = None
    data: str | None = None
    url: str | None = None

    @field_validator("format", mode="before")
    @classmethod
    def _normalize_format(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


def _bind_native_question_spec(spec: Any, binder: AssetBinder) -> Any:
    if hasattr(spec, "model_copy") and hasattr(spec, "type"):
        q_type = getattr(spec, "type", None)
        if q_type == "choice":
            return spec.model_copy(
                update={
                    "question": binder.walk(spec.question),
                    "choices": [binder.walk_choice_item(c) for c in spec.choices],
                }
            )
        if q_type == "boolean":
            copied = spec.model_copy(update={"statement": binder.walk(spec.statement)})
            if getattr(spec, "_noul_options", None) is not None:
                raw_inst, opts = spec._noul_options
                copied._noul_options = (
                    binder.walk(raw_inst),
                    tuple((is_true, binder.walk(text)) for is_true, text in opts),
                )
            return copied
        if q_type == "score":
            return spec.model_copy(
                update={
                    "question": binder.walk(spec.question),
                    "levels": [binder.walk(level) for level in spec.levels],
                }
            )
        return spec
    if isinstance(spec, dict):
        copied = dict(spec)
        if "question" in copied:
            copied["question"] = binder.walk(copied["question"])
        if "statement" in copied:
            copied["statement"] = binder.walk(copied["statement"])
        if "choices" in copied and isinstance(copied["choices"], list):
            copied["choices"] = [binder.walk_choice_item(c) for c in copied["choices"]]
        if "levels" in copied and isinstance(copied["levels"], list):
            copied["levels"] = [binder.walk(level) for level in copied["levels"]]
        return copied
    return spec


def _check_state_depth(value: Any, *, max_depth: int = MAX_STATE_NESTING_DEPTH) -> None:
    """Iteratively guard nested records/lists so extreme depth raises ValueError, never RecursionError."""
    if not isinstance(value, (dict, list)):
        return
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"state nesting exceeds {max_depth} levels")
        if isinstance(node, dict):
            for child in node.values():
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
        elif isinstance(node, list):
            for child in node:
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))


def _render_scalar(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return json.dumps(value)
    raise ValueError("state values must be text, numbers, booleans, null, records, or lists")


def _render_fields(record: dict[str, Any], depth: int) -> list[str]:
    if depth > MAX_STATE_NESTING_DEPTH:
        raise ValueError(f"state nesting exceeds {MAX_STATE_NESTING_DEPTH} levels")
    indent = "  " * depth
    lines: list[str] = []
    for key, value in record.items():
        if isinstance(value, dict):
            lines.append(f"{indent}{key}:")
            lines.extend(_render_fields(value, depth + 1))
        elif isinstance(value, list):
            if all(not isinstance(item, (dict, list)) for item in value):
                lines.append(f"{indent}{key}: " + ", ".join(_render_scalar(v) for v in value))
            else:
                if depth + 1 > MAX_STATE_NESTING_DEPTH:
                    raise ValueError(f"state nesting exceeds {MAX_STATE_NESTING_DEPTH} levels")
                lines.append(f"{indent}{key}:")
                for item in value:
                    if isinstance(item, dict):
                        nested = _render_fields(item, depth + 2)
                        lines.append(
                            f"{indent}  -" + (nested[0][len(indent) + 3 :] if nested else "")
                        )
                        lines.extend(nested[1:])
                    else:
                        lines.append(f"{indent}  - {_render_scalar(item)}")
        else:
            lines.append(f"{indent}{key}: {_render_scalar(value)}")
    return lines


def render_state(state: StateValue) -> str:
    """Deterministic text for a state value, in the caller's field order.

    Text passes through unchanged. A record becomes ``key: value`` lines with
    nested records indented; a list becomes one ``- item`` line per entry.
    Field names are part of what the model reads, so name them meaningfully.
    """
    if isinstance(state, str):
        return state
    _check_state_depth(state)
    if isinstance(state, list):
        return "\n".join(f"- {_render_scalar(item)}" for item in state)
    if isinstance(state, dict):
        return "\n".join(_render_fields(state, 0))
    raise ValueError("state must be text, a record, or a list of texts")


def validate_state(
    value: StateValue,
    *,
    truncation: TruncationMode | None = None,
) -> StateValue:
    """Reject unrenderable or oversized state at the boundary, before any model runs."""
    rendered = render_state(value)
    limit = MAX_STRICT_STATE_CHARACTERS if truncation == "error" else MAX_STATE_CHARACTERS
    if len(rendered) > limit:
        raise InputTooLongError(f"state renders to more than {limit} characters")
    return value


class ChoiceOption(PublicModel):
    """A candidate with optional text that separates it from its neighbours.

    Only ``label`` identifies the option in results. The other fields are shown
    to the model alongside the label; use them when bare labels are ambiguous.
    """

    label: str = Field(min_length=1, max_length=4096)
    description: str | None = Field(default=None, max_length=4096)
    not_for: str | None = Field(default=None, max_length=4096)
    examples: list[Annotated[str, Field(min_length=1, max_length=1024)]] | None = Field(
        default=None, max_length=8
    )
    is_fallback: bool = False

    @field_validator("label")
    @classmethod
    def nonblank_label(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("label must not be blank")
        return value

    @field_validator("examples")
    @classmethod
    def nonblank_examples(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and any(not example.strip() for example in value):
            raise ValueError("examples must not be blank")
        return value

    def render(self) -> str:
        """Text presented to the model for this candidate."""
        text = f"{self.label}: {self.description}" if self.description else self.label
        if self.not_for:
            text += f". Not for: {self.not_for}"
        if self.examples:
            text += ". Examples: " + "; ".join(self.examples)
        return text


def _labels(choices: list[str | ChoiceOption]) -> list[str]:
    return [choice.label if isinstance(choice, ChoiceOption) else choice for choice in choices]


def _normalize_fallback_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = text.replace("’", "'").replace("‘", "'").replace("_", " ").replace("-", " ").lower()
    return " ".join(cleaned.split()).strip(" .!?\"'()[]")


def resolve_fallback_choice(
    choices: list[str | ChoiceOption],
    *,
    allow_canonical: bool = False,
) -> tuple[str | None, str | None]:
    """Identify an explicit ``is_fallback=True`` option or opt-in canonical fallback label."""
    explicit = [
        choice.label
        for choice in choices
        if isinstance(choice, ChoiceOption) and choice.is_fallback
    ]
    if len(explicit) > 1:
        raise ValueError("at most one choice may set is_fallback=True")
    if len(explicit) == 1:
        return explicit[0], "explicit"
    if not allow_canonical:
        return None, None
    hits: list[str] = []
    for choice in choices:
        if isinstance(choice, ChoiceOption):
            if (
                _normalize_fallback_text(choice.label) in CANONICAL_FALLBACK_LABELS
                or _normalize_fallback_text(choice.description) in CANONICAL_FALLBACK_LABELS
            ):
                hits.append(choice.label)
        elif _normalize_fallback_text(choice) in CANONICAL_FALLBACK_LABELS:
            hits.append(choice)
    if len(hits) == 1:
        return hits[0], "canonical_label"
    return None, None


def evaluate_fallback(
    choices: list[str | ChoiceOption],
    labels: list[str],
    effective: list[float],
    idk_cutoff: float | None,
) -> dict[str, Any]:
    """Renormalize non-fallback real options and evaluate ``idk_cutoff`` selection.

    Matches H2O-Lightning v2.0.6's IDK rule (real options renormalized; select the
    fallback option iff their top probability is strictly below ``idk_cutoff``)
    without injecting any virtual candidate or mutating ``DecisionResult.probabilities``.
    """
    fallback_choice, fallback_source = resolve_fallback_choice(
        choices, allow_canonical=(idk_cutoff is not None)
    )
    if fallback_choice is None:
        if idk_cutoff is None:
            return {}
        return {
            "fallback_choice": None,
            "fallback_source": None,
            "fallback_triggered": False,
            "idk_cutoff": idk_cutoff,
            "non_fallback_probabilities": None,
            "top_non_fallback_choice": None,
            "top_non_fallback_probability": None,
        }
    real_pairs = [
        (label, float(prob))
        for label, prob in zip(labels, effective, strict=True)
        if label != fallback_choice
    ]
    real_mass = min(1.0, max(0.0, math.fsum(prob for _, prob in real_pairs)))
    if len(real_pairs) == 1:
        only_label, _ = real_pairs[0]
        non_fallback_probs = {only_label: real_mass}
        top_non_fallback_choice = only_label
        top_non_fallback_prob = real_mass
        effective_real_conf = real_mass
    elif real_mass > 1e-12:
        non_fallback_probs = {
            label: min(1.0, max(0.0, prob / real_mass)) for label, prob in real_pairs
        }
        top_non_fallback_choice = min(
            (label for label, _ in real_pairs),
            key=lambda label: (-non_fallback_probs[label], label),
        )
        top_non_fallback_prob = non_fallback_probs[top_non_fallback_choice]
        effective_real_conf = min(top_non_fallback_prob, real_mass)
    else:
        uniform = 1.0 / len(real_pairs)
        non_fallback_probs = {label: uniform for label, _ in real_pairs}
        raw_by_label = dict(real_pairs)
        top_non_fallback_choice = min(
            (label for label, _ in real_pairs),
            key=lambda label: (-raw_by_label[label], label),
        )
        top_non_fallback_prob = 0.0
        effective_real_conf = 0.0
    triggered = idk_cutoff is not None and effective_real_conf < idk_cutoff
    return {
        "fallback_choice": fallback_choice,
        "fallback_source": fallback_source,
        "fallback_triggered": triggered,
        "idk_cutoff": idk_cutoff,
        "non_fallback_probabilities": non_fallback_probs,
        "top_non_fallback_choice": top_non_fallback_choice,
        "top_non_fallback_probability": top_non_fallback_prob,
    }


def _validate_choices(value: list[str | ChoiceOption]) -> list[str | ChoiceOption]:
    labels = _labels(value)
    if any(not label.strip() or len(label) > 4096 for label in labels):
        raise ValueError("choices must be nonblank and at most 4096 characters")
    if len({label.strip() for label in labels}) != len(labels):
        raise ValueError("choices must be unique, including surrounding whitespace")
    fallback_count = sum(
        1 for choice in value if isinstance(choice, ChoiceOption) and choice.is_fallback
    )
    if fallback_count > 1:
        raise ValueError("at most one choice may set is_fallback=True")
    return value


class DecisionRequest(PublicModel):
    """A finite choice problem. Thresholds apply to the effective distribution.

    ``choices`` may mix bare labels and :class:`ChoiceOption` entries. Results
    are always keyed by label.
    """

    state: StateValue
    question: str = Field(min_length=1, max_length=8192)
    choices: list[str | ChoiceOption] = Field(min_length=2, max_length=256)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    idk_cutoff: Probability | None = None
    include_raw_scores: bool = False
    truncation: TruncationMode | None = None
    # Base64 data URIs, read by vision backends; see opendecision.images.
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)
    assets: dict[str, ImageAsset] | None = Field(default=None, exclude=True)
    _is_score: bool = PrivateAttr(default=False)

    @model_validator(mode="before")
    @classmethod
    def _bind_assets_map(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        raw_assets = data.get("assets")
        has_assets = "assets" in data and raw_assets is not None
        resolved = resolve_assets(raw_assets) if has_assets else {}
        binder = AssetBinder(resolved, has_assets_field=has_assets)
        binder.images = prepare_initial_images(data.get("images"), binder)
        updated = dict(data)
        if "state" in updated:
            _check_state_depth(updated["state"])
            updated["state"] = binder.walk(updated["state"])
        if "question" in updated:
            updated["question"] = binder.walk(updated["question"])
        if "choices" in updated and isinstance(updated["choices"], list):
            updated["choices"] = [binder.walk_choice_item(c) for c in updated["choices"]]
        final_images = binder.finalize()
        if has_assets or final_images or "images" in updated:
            updated["images"] = final_images
        if "assets" in updated:
            updated["assets"] = None
        return updated

    _validate_images = field_validator("images")(classmethod(lambda cls, v: validate_images(v)))

    _validate_state = field_validator("state")(classmethod(lambda cls, v: validate_state(v)))

    @model_validator(mode="after")
    def _enforce_strict_state_limit(self) -> DecisionRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, value: list[str | ChoiceOption]) -> list[str | ChoiceOption]:
        return _validate_choices(value)

    @property
    def state_text(self) -> str:
        return render_state(self.state)

    @property
    def labels(self) -> list[str]:
        """Result keys, in request order."""
        return _labels(self.choices)

    @property
    def candidate_texts(self) -> list[str]:
        """What the model reads for each candidate, in request order."""
        return [
            choice.render() if isinstance(choice, ChoiceOption) else choice
            for choice in self.choices
        ]


class WideDecisionRequest(PublicModel):
    """A wide finite choice problem (up to ``MAX_WIDE_CHOICES`` candidates) for elimination."""

    state: StateValue
    question: str = Field(min_length=1, max_length=8192)
    choices: list[str | ChoiceOption] = Field(min_length=2, max_length=MAX_WIDE_CHOICES)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    idk_cutoff: Probability | None = None
    include_raw_scores: bool = False
    truncation: TruncationMode | None = None

    _validate_state = field_validator("state")(classmethod(lambda cls, v: validate_state(v)))

    @model_validator(mode="after")
    def _enforce_strict_state_limit(self) -> WideDecisionRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, value: list[str | ChoiceOption]) -> list[str | ChoiceOption]:
        return _validate_choices(value)


class StatementRequest(PublicModel):
    """A yes/no statement about the state.

    Backends with statement scoring evaluate it directly as entailment versus
    contradiction; others fall back to a two-way choice. ``unsupported_threshold``
    abstains when the state neither supports nor contradicts the statement.
    """

    state: StateValue
    statement: str = Field(min_length=1, max_length=8192)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    unsupported_threshold: Probability | None = None
    truncation: TruncationMode | None = None
    # Base64 data URIs, read by vision backends; see opendecision.images.
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)
    assets: dict[str, ImageAsset] | None = Field(default=None, exclude=True)
    _noul_options: tuple[str, tuple[tuple[bool, str], ...]] | None = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _bind_assets_map(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        raw_assets = data.get("assets")
        has_assets = "assets" in data and raw_assets is not None
        resolved = resolve_assets(raw_assets) if has_assets else {}
        binder = AssetBinder(resolved, has_assets_field=has_assets)
        binder.images = prepare_initial_images(data.get("images"), binder)
        updated = dict(data)
        if "state" in updated:
            _check_state_depth(updated["state"])
            updated["state"] = binder.walk(updated["state"])
        if "statement" in updated:
            updated["statement"] = binder.walk(updated["statement"])
        final_images = binder.finalize()
        if has_assets or final_images or "images" in updated:
            updated["images"] = final_images
        if "assets" in updated:
            updated["assets"] = None
        return updated

    _validate_images = field_validator("images")(classmethod(lambda cls, v: validate_images(v)))

    _validate_state = field_validator("state")(classmethod(lambda cls, v: validate_state(v)))

    @model_validator(mode="after")
    def _enforce_strict_state_limit(self) -> StatementRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("statement")
    @classmethod
    def nonblank_statement(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("statement must not be blank")
        return value

    @property
    def state_text(self) -> str:
        return render_state(self.state)


class ScoreRequest(PublicModel):
    """Rate the state on an ordered rubric.

    ``levels`` are descriptions ordered from the lowest to the highest level.
    Each level is scored as a candidate; the score is the probability-weighted
    level index, so it can fall between two levels.
    """

    state: StateValue
    question: str = Field(min_length=1, max_length=8192)
    levels: list[str] = Field(min_length=2, max_length=10)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    include_raw_scores: bool = False
    truncation: TruncationMode | None = None

    _validate_state = field_validator("state")(classmethod(lambda cls, v: validate_state(v)))

    @model_validator(mode="after")
    def _enforce_strict_state_limit(self) -> ScoreRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("levels")
    @classmethod
    def valid_levels(cls, value: list[str]) -> list[str]:
        if any(not level.strip() or len(level) > 4096 for level in value):
            raise ValueError("levels must be nonblank descriptions of at most 4096 characters")
        if len({level.strip() for level in value}) != len(value):
            raise ValueError("levels must be unique, including surrounding whitespace")
        return value


class DecisionResult(PublicModel):
    """Normalized scores are not empirical correctness probabilities.

    ``probabilities`` uses the calibrated distribution when a matching profile
    is supplied; otherwise it equals ``normalized_probabilities``.
    ``confidence`` is always the top-one minus top-two probability margin.
    """

    type: Literal["choice"] = "choice"
    choice: str | None
    probabilities: dict[str, Probability]
    normalized_probabilities: dict[str, Probability]
    calibrated_probabilities: dict[str, Probability] | None = None
    confidence: Probability
    top_probability: Probability
    abstained: bool
    raw_scores: dict[str, float] | None = None
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    backend: str
    model: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent_result(self) -> DecisionResult:
        keys = set(self.probabilities)
        if len(keys) < 2:
            raise ValueError("a distribution requires at least two choices")
        for distribution in (
            self.probabilities,
            self.normalized_probabilities,
            self.calibrated_probabilities,
        ):
            if distribution is not None:
                if set(distribution) != keys:
                    raise ValueError("all distributions must use the same choices")
                if not math.isclose(math.fsum(distribution.values()), 1.0, abs_tol=1e-6):
                    raise ValueError("probabilities must sum to one")
        effective = self.calibrated_probabilities or self.normalized_probabilities
        if any(not math.isclose(self.probabilities[k], effective[k], abs_tol=1e-8) for k in keys):
            raise ValueError("probabilities must equal the effective distribution")
        if self.abstained != (self.choice is None):
            raise ValueError("choice must be null exactly when abstained")
        if self.choice is not None and self.choice not in keys:
            raise ValueError("selected choice is absent from the distribution")
        ordered = sorted(self.probabilities.values(), reverse=True)
        if not math.isclose(self.top_probability, ordered[0], abs_tol=1e-8):
            raise ValueError("top_probability must match the distribution")
        if not math.isclose(self.confidence, ordered[0] - ordered[1], abs_tol=1e-8):
            raise ValueError("confidence must equal the top-two margin")
        is_triggered_fallback = (
            self.choice is not None
            and self.metadata.get("fallback_triggered") is True
            and self.metadata.get("fallback_choice") == self.choice
        )
        if (
            self.choice is not None
            and not is_triggered_fallback
            and not math.isclose(self.probabilities[self.choice], ordered[0], abs_tol=1e-8)
        ):
            raise ValueError("selected choice must maximize probability")
        if self.raw_scores is not None and (
            set(self.raw_scores) != keys or not all(map(math.isfinite, self.raw_scores.values()))
        ):
            raise ValueError("raw scores must be finite and match the choice keys")
        return self


class BooleanResult(PublicModel):
    """``probability`` is the effective yes probability, even if abstained.

    ``method`` is ``"statement"`` when the backend scored the statement directly
    against the state; ``unsupported`` is then the probability that the state
    neither supports nor contradicts it. With ``"binary_choice"`` the statement
    was scored as a two-way choice and ``unsupported`` is null.
    """

    type: Literal["boolean"] = "boolean"
    value: bool | None
    probability: Probability
    unsupported: Probability | None = None
    method: Literal["statement", "binary_choice"] = "binary_choice"
    decision: DecisionResult

    @model_validator(mode="after")
    def consistent_method(self) -> BooleanResult:
        if (self.method == "statement") != (self.unsupported is not None):
            raise ValueError("unsupported is reported exactly for statement scoring")
        return self


class ScoreResult(PublicModel):
    """``score`` is the expected level index under the effective distribution.

    ``level`` is the most probable level index, or null when abstained. Keys of
    ``probabilities`` and ``legend`` are level indexes as strings, in rubric order.
    The score is a probability-weighted position, not a calibrated magnitude.
    """

    type: Literal["score"] = "score"
    score: float = Field(ge=0, allow_inf_nan=False)
    level: int | None
    probabilities: dict[str, Probability]
    legend: dict[str, str]
    confidence: Probability
    abstained: bool
    decision: DecisionResult

    @model_validator(mode="after")
    def consistent_score(self) -> ScoreResult:
        indexes = [str(index) for index in range(len(self.legend))]
        if list(self.legend) != indexes or list(self.probabilities) != indexes:
            raise ValueError("levels must be indexed 0..n-1 in rubric order")
        expected = math.fsum(int(k) * p for k, p in self.probabilities.items())
        if not math.isclose(self.score, expected, abs_tol=1e-6):
            raise ValueError("score must be the probability-weighted level index")
        if self.abstained != (self.level is None):
            raise ValueError("level must be null exactly when abstained")
        return self


class RankedChoice(PublicModel):
    choice: str
    probability: Probability
    raw_score: float | None = None


class RankingResult(PublicModel):
    type: Literal["ranking"] = "ranking"
    ranking: list[RankedChoice]
    decision: DecisionResult


class ChoiceQuestion(PublicModel):
    """One finite choice over the shared state of a :class:`QuestionsRequest`."""

    type: Literal["choice"] = "choice"
    question: str = Field(min_length=1, max_length=8192)
    choices: list[str | ChoiceOption] = Field(min_length=2, max_length=256)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    idk_cutoff: Probability | None = None
    include_raw_scores: bool = False

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, value: list[str | ChoiceOption]) -> list[str | ChoiceOption]:
        return _validate_choices(value)


class BooleanQuestion(PublicModel):
    """One statement about the shared state."""

    type: Literal["boolean"] = "boolean"
    statement: str = Field(min_length=1, max_length=8192)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    unsupported_threshold: Probability | None = None
    _noul_options: tuple[str, tuple[tuple[bool, str], ...]] | None = PrivateAttr(default=None)

    @field_validator("statement")
    @classmethod
    def nonblank_statement(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("statement must not be blank")
        return value


class ScoreQuestion(PublicModel):
    """One ordered rubric over the shared state."""

    type: Literal["score"] = "score"
    question: str = Field(min_length=1, max_length=8192)
    levels: list[str] = Field(min_length=2, max_length=10)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    include_raw_scores: bool = False

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("levels")
    @classmethod
    def valid_levels(cls, value: list[str]) -> list[str]:
        return ScoreRequest.valid_levels(value)


Question = Annotated[ChoiceQuestion | BooleanQuestion | ScoreQuestion, Field(discriminator="type")]
Answer = Annotated[DecisionResult | BooleanResult | ScoreResult, Field(discriminator="type")]


class QuestionsRequest(PublicModel):
    """Independent typed questions about one state, keyed by caller-chosen ids.

    Every question sees the same state and is evaluated independently; the ids
    only route answers back and are never shown to the model. Whether the state
    is encoded once or once per candidate is a backend property.
    """

    state: StateValue
    questions: dict[str, Question] = Field(min_length=1, max_length=MAX_QUESTIONS_PER_STATE)
    truncation: TruncationMode | None = None
    # Base64 data URIs, read by vision backends; see opendecision.images.
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)
    assets: dict[str, ImageAsset] | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _bind_assets_map(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        raw_assets = data.get("assets")
        has_assets = "assets" in data and raw_assets is not None
        resolved = resolve_assets(raw_assets) if has_assets else {}
        binder = AssetBinder(resolved, has_assets_field=has_assets)
        binder.images = prepare_initial_images(data.get("images"), binder)
        updated = dict(data)
        if "state" in updated:
            _check_state_depth(updated["state"])
            updated["state"] = binder.walk(updated["state"])
        raw_questions = updated.get("questions")
        if isinstance(raw_questions, dict):
            updated["questions"] = {
                qid: _bind_native_question_spec(spec, binder) for qid, spec in raw_questions.items()
            }
        final_images = binder.finalize()
        if has_assets or final_images or "images" in updated:
            updated["images"] = final_images
        if "assets" in updated:
            updated["assets"] = None
        return updated

    _validate_images = field_validator("images")(classmethod(lambda cls, v: validate_images(v)))

    _validate_state = field_validator("state")(classmethod(lambda cls, v: validate_state(v)))

    @model_validator(mode="after")
    def _enforce_strict_state_limit(self) -> QuestionsRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("questions")
    @classmethod
    def valid_ids(cls, value: dict[str, Question]) -> dict[str, Question]:
        if any(not key.strip() or len(key) > 256 for key in value):
            raise ValueError("question ids must be nonblank and at most 256 characters")
        return value

    @property
    def state_text(self) -> str:
        return render_state(self.state)


class BoxResult(PublicModel):
    """Where something is in an image. Experimental: the answer is generated text.

    ``box`` is ``[left, top, right, bottom]`` as fractions of the image's width
    and height; ``pixels`` is the same box in the original image's pixels.
    Both are ``None`` when the model gave no usable box.
    """

    type: Literal["box"] = "box"
    box: list[float] | None
    pixels: list[int] | None
    found: bool
    output_tokens: int
    latency_ms: float
    backend: str
    model: str
