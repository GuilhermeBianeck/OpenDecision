"""The shared typed-decision wire format, served on top of :meth:`DecisionModel.ask`.

``POST /v1/systemone`` is the request shape the decision-model ecosystem
converged on: Ollama, llama.cpp, SGLang, vLLM and most open decision models
serve it, and SDKs in many languages send it. A request names a ``state`` and a
map of ``questions``; each question is a ``choice`` among named options, a
``score`` on ordered levels, or a ``noul`` — a yes/no statement answered with
the probability that it is true.

This module only translates. Every question becomes the equivalent OpenDecision
question, all of them are answered by one ``ask`` call over the shared state,
and the answers are translated back, so the shared format inherits the same
backends, calibration and routing as the native API.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union

from pydantic import Field, PrivateAttr, field_validator, model_validator

from opendecision.images import (
    AssetBinder,
    extract_images,
    prepare_initial_images,
    resolve_assets,
)
from opendecision.schemas import (
    BooleanQuestion,
    BooleanResult,
    ChoiceOption,
    ChoiceQuestion,
    DecisionResult,
    ImageAsset,
    Probability,
    PublicModel,
    ScoreQuestion,
    ScoreResult,
    StateValue,
    render_state,
    validate_state,
)

if TYPE_CHECKING:
    from opendecision.api import DecisionModel


MAX_OPTIONS = 255
MAX_SCORE_LEVELS = 10

# Instructions and criteria may be any JSON value: plain text, a record such as
# {"what": ..., "not_for": ..., "examples": [...]}, or a list.
JsonValue = Union[str, int, float, bool, None, dict[str, Any], list[Any]]


def render(value: Any, depth: int = 0) -> str:
    """Deterministic text for a JSON value, preserving the caller's key order.

    Text passes through. A record becomes ``key: value`` lines with nested
    records indented; a list becomes ``- item`` lines. The model reads the
    field names, so a rubric written as {what, not_for, examples} keeps its
    structure instead of being flattened into one sentence.
    """
    if depth > 64 or (isinstance(value, (dict, list)) and depth >= 64):
        raise ValueError("JSON nesting exceeds 64 levels")
    indent = "  " * depth
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return json.dumps(value)
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{indent}{key}:")
                lines.append(render(item, depth + 1))
            else:
                lines.append(f"{indent}{key}: {render(item, depth + 1).strip()}")
        return "\n".join(lines)
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)) and item:
                nested = render(item, depth + 1).splitlines()
                lines.append(f"{indent}- {nested[0].strip()}")
                lines.extend(nested[1:])
            else:
                lines.append(f"{indent}- {render(item, depth + 1).strip()}")
        return "\n".join(lines)
    raise ValueError(f"cannot render a {type(value).__name__} as decision text")


def _text(value: Any, what: str) -> str:
    text = render(value).strip()
    if not text:
        raise ValueError(f"{what} must not be blank")
    return text


class ChoiceSpec(PublicModel):
    """Pick one option. Keys are the option names; values describe them."""

    type: Literal["choice"]
    instructions: JsonValue
    criteria: dict[str, JsonValue] = Field(min_length=2, max_length=MAX_OPTIONS)
    fallback: str | None = None
    idk_cutoff: Probability | None = None

    _instructions = field_validator("instructions")(
        classmethod(lambda cls, v: _text(v, "instructions") and v)
    )

    @model_validator(mode="after")
    def valid_fallback(self) -> ChoiceSpec:
        if self.fallback is not None and self.fallback not in self.criteria:
            raise ValueError("fallback must name an option in criteria")
        return self


class ScoreSpec(PublicModel):
    """Rate on ordered levels, lowest first. Each level may be text or a record."""

    type: Literal["score"]
    instructions: JsonValue
    criteria: list[JsonValue] = Field(min_length=2, max_length=MAX_SCORE_LEVELS)

    _instructions = field_validator("instructions")(
        classmethod(lambda cls, v: _text(v, "instructions") and v)
    )


class NoulCriteria(PublicModel):
    """What counts as true and as false, when the boundary needs spelling out."""

    true: JsonValue = None
    false: JsonValue = None
    _order: tuple[Literal["true", "false"], ...] = PrivateAttr(default=("true", "false"))

    @model_validator(mode="wrap")
    @classmethod
    def _capture_key_order(cls, data: Any, handler: Any) -> NoulCriteria:
        instance: NoulCriteria = handler(data)
        if isinstance(data, dict):
            seen = [k for k in data if k in ("true", "false")]
            rest = [k for k in ("true", "false") if k not in seen]
            instance._order = tuple(seen + rest)  # type: ignore[assignment]
        return instance


class NoulSpec(PublicModel):
    """A statement about the state; the answer is the probability it is true."""

    type: Literal["noul"]
    instructions: JsonValue
    criteria: NoulCriteria | None = None

    _instructions = field_validator("instructions")(
        classmethod(lambda cls, v: _text(v, "instructions") and v)
    )


class BoxSpec(PublicModel):
    """Experimental: where the thing named by ``instructions`` is in the image."""

    type: Literal["box"]
    instructions: JsonValue

    _instructions = field_validator("instructions")(
        classmethod(lambda cls, v: _text(v, "instructions") and v)
    )


QuestionSpec = Annotated[ChoiceSpec | ScoreSpec | NoulSpec | BoxSpec, Field(discriminator="type")]


class SystemOneRequest(PublicModel):
    state: StateValue
    model: str = Field(min_length=1)
    questions: dict[str, QuestionSpec] = Field(min_length=1)
    idk_cutoff: Probability | None = None
    # Data URIs, a top-level field in the shared format; images found inside
    # ``state`` or bound from ``assets`` are moved here and replaced by ``[image N]``.
    images: list[str] = Field(default_factory=list)
    assets: dict[str, ImageAsset] | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def lift_images(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        raw_assets = data.get("assets")
        has_assets = "assets" in data and raw_assets is not None
        updated = dict(data)
        initial_images = updated.get("images")
        if has_assets or "state" in updated:
            resolved = resolve_assets(raw_assets) if has_assets else {}
            binder = AssetBinder(resolved, has_assets_field=has_assets)
            binder.images = prepare_initial_images(initial_images, binder)
            if "state" in updated:
                updated["state"] = binder.walk(updated["state"])
            raw_questions = updated.get("questions")
            if isinstance(raw_questions, dict):
                bound_questions: dict[str, Any] = {}
                for qid, qspec in raw_questions.items():
                    if isinstance(qspec, dict):
                        q_copy = dict(qspec)
                        if "instructions" in q_copy:
                            q_copy["instructions"] = binder.walk(q_copy["instructions"])
                        if "criteria" in q_copy and q_copy["criteria"] is not None:
                            q_copy["criteria"] = binder.walk(q_copy["criteria"])
                        bound_questions[qid] = q_copy
                    else:
                        bound_questions[qid] = qspec
                updated["questions"] = bound_questions
            bound_images = binder.finalize()
            if "state" in updated:
                state, images = extract_images(updated["state"], bound_images or None)
                updated["state"] = state
                updated["images"] = images
            elif bound_images:
                updated["images"] = bound_images
        if "assets" in updated:
            updated["assets"] = None
        return updated

    _validate_state = field_validator("state")(classmethod(lambda cls, v: validate_state(v)))


class ChoiceAnswer(PublicModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(PublicModel):
    type: Literal["score"] = "score"
    score: float
    legend: dict[str, str]
    probabilities: dict[str, float]
    confidence: float


class NoulAnswer(PublicModel):
    type: Literal["noul"] = "noul"
    noul: float


class BoxAnswer(PublicModel):
    type: Literal["box"] = "box"
    # [left, top, right, bottom] as fractions of the image, and in its pixels;
    # null when the model gave no usable box.
    box: list[float] | None
    pixels: list[int] | None


AnswerSpec = Annotated[
    ChoiceAnswer | ScoreAnswer | NoulAnswer | BoxAnswer, Field(discriminator="type")
]


class Usage(PublicModel):
    """Tokens read and written. Decisions are read off one forward pass (plus
    any conditional prefill re-read or multi-order pass tracked in
    ``processed_input_tokens``), so ``output_tokens`` is zero except for the
    experimental ``box`` question, whose answer is generated."""

    input_tokens: int = Field(ge=0)
    processed_input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _default_processed_input_tokens(self) -> Usage:
        if self.processed_input_tokens is None:
            object.__setattr__(self, "processed_input_tokens", self.input_tokens)
        return self


class SystemOneResponse(PublicModel):
    model: str
    answers: dict[str, AnswerSpec]
    usage: Usage


def _statement(spec: NoulSpec) -> str:
    """The statement, with any true/false definitions folded in as plain clauses."""
    statement = _text(spec.instructions, "instructions")
    if spec.criteria is None:
        return statement
    clauses = []
    if spec.criteria.true is not None:
        clauses.append(f"It counts as true when: {render(spec.criteria.true).strip()}")
    if spec.criteria.false is not None:
        clauses.append(f"It counts as false when: {render(spec.criteria.false).strip()}")
    return "\n".join([statement, *clauses])


def _to_question(
    spec: ChoiceSpec | ScoreSpec | NoulSpec,
    *,
    default_idk_cutoff: float | None = None,
) -> Any:
    if isinstance(spec, ChoiceSpec):
        return ChoiceQuestion(
            question=_text(spec.instructions, "instructions"),
            choices=[
                ChoiceOption(
                    label=label,
                    description=None if description is None else render(description).strip(),
                    is_fallback=(spec.fallback == label),
                )
                for label, description in spec.criteria.items()
            ],
            idk_cutoff=spec.idk_cutoff if spec.idk_cutoff is not None else default_idk_cutoff,
        )
    if isinstance(spec, ScoreSpec):
        return ScoreQuestion(
            question=_text(spec.instructions, "instructions"),
            levels=[_text(level, "score level") for level in spec.criteria],
        )
    question = BooleanQuestion(statement=_statement(spec))
    if spec.criteria is not None:
        raw_instructions = _text(spec.instructions, "instructions")
        options: list[tuple[bool, str]] = []
        for key in spec.criteria._order:
            value = getattr(spec.criteria, key)
            rendered = "" if value is None else render(value).strip()
            options.append((key == "true", rendered if rendered else key))
        question._noul_options = (raw_instructions, tuple(options))
    return question


def _to_answer(result: Any) -> ChoiceAnswer | ScoreAnswer | NoulAnswer:
    # The shared format has no abstention, so the argmax is always reported.
    if isinstance(result, ScoreResult):
        return ScoreAnswer(
            score=result.score,
            legend=dict(result.legend),
            probabilities=dict(result.probabilities),
            confidence=result.confidence,
        )
    if isinstance(result, BooleanResult):
        return NoulAnswer(noul=result.probability)
    if isinstance(result, DecisionResult):
        top = max(result.probabilities, key=result.probabilities.get)
        return ChoiceAnswer(
            choice=result.choice if result.choice is not None else top,
            probabilities=dict(result.probabilities),
            confidence=result.confidence,
        )
    raise TypeError(f"unexpected answer type {type(result).__name__}")


def _question_texts(question: Any) -> list[str]:
    if isinstance(question, ChoiceQuestion):
        options = [c.render() if isinstance(c, ChoiceOption) else c for c in question.choices]
        return [question.question, *options]
    if isinstance(question, ScoreQuestion):
        return [question.question, *question.levels]
    return [question.statement]


def _usage(
    engine: DecisionModel,
    state: StateValue,
    questions: dict[str, Any],
    boxes: dict[str, BoxSpec] | None = None,
) -> Usage:
    """Count the state once plus every question's own text.

    Backends with a tokenizer count exactly; ones without (the dependency-free
    demo backend) report whitespace-separated words. Prompt scaffolding the
    backend adds around these texts is not counted, so the figure is the same
    whichever template a checkpoint uses.
    """
    count = getattr(engine.backend, "count_tokens", None) or (lambda text: len(text.split()))
    texts = [render_state(state)]
    for question in questions.values():
        texts.extend(_question_texts(question))
    if boxes:
        for spec in boxes.values():
            texts.append(_text(spec.instructions, "instructions"))
    return Usage(input_tokens=sum(count(text) for text in texts))


def answer(engine: DecisionModel, request: SystemOneRequest) -> SystemOneResponse:
    """Answer every question about the shared state in one ``ask`` call.

    The requested ``model`` name is accepted as given, the way a local runtime
    accepts whatever name an SDK sends by default, and the response reports the
    checkpoint that actually answered.
    """
    boxes = {k: s for k, s in request.questions.items() if isinstance(s, BoxSpec)}
    questions = {
        key: _to_question(spec, default_idk_cutoff=request.idk_cutoff)
        for key, spec in request.questions.items()
        if key not in boxes
    }
    if boxes and len(request.images) != 1:
        raise ValueError("box questions need exactly one image in the request")
    results: dict[str, Any] = {}
    if questions:
        results = engine.ask(state=request.state, questions=questions, images=request.images)
    generated = 0
    for key, spec in boxes.items():
        located = engine.locate(
            state=request.state,
            target=_text(spec.instructions, "instructions"),
            image=request.images[0],
        )
        generated += located.output_tokens
        results[key] = BoxAnswer(box=located.box, pixels=located.pixels)
    base_usage = _usage(engine, request.state, questions, boxes)
    extra_input_tokens = 0
    for key in questions:
        ans_obj = results[key]
        decision = getattr(ans_obj, "decision", ans_obj)
        meta = getattr(decision, "metadata", None)
        if isinstance(meta, dict):
            extra_input_tokens += int(meta.get("reread_input_tokens", 0))
            extra_input_tokens += int(meta.get("order_averaging_input_tokens", 0))
    return SystemOneResponse(
        model=engine.backend.model_id,
        answers={
            key: results[key] if key in boxes else _to_answer(results[key])
            for key in request.questions
        },
        usage=base_usage.model_copy(
            update={
                "processed_input_tokens": base_usage.input_tokens + extra_input_tokens,
                "output_tokens": generated,
            }
        ),
    )
