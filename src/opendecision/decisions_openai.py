"""OpenAI ``POST /v1/decisions`` wire format, served on top of :meth:`DecisionModel.ask`.

Every ``predicate``, ``choice`` and ``score`` question in a request is
translated into the equivalent native OpenDecision question and evaluated in a
single :meth:`~opendecision.DecisionModel.ask` call over the shared ``input``,
preserving shared-prefix packing, calibration profiles, explicit fallback
options, and 100% offline image validation.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, PrivateAttr, field_validator, model_validator

from opendecision.images import MAX_IMAGES, extract_images
from opendecision.schemas import (
    MAX_QUESTIONS_PER_STATE,
    BooleanQuestion,
    BooleanResult,
    ChoiceOption,
    ChoiceQuestion,
    DecisionResult,
    Probability,
    PublicModel,
    ScoreQuestion,
    ScoreResult,
    StateValue,
    TruncationMode,
    _validate_choices,
    render_state,
    validate_state,
)
from opendecision.systemone import MAX_OPTIONS, MAX_SCORE_LEVELS, _question_texts, render

if TYPE_CHECKING:
    from opendecision.api import DecisionModel

DECISIONS_PATH = "/v1/decisions"
DECISIONS_MAX_BODY_BYTES = 33_554_432

_IMAGE_BLOCK_TYPES = ("input_image", "image_url")
_TEXT_BLOCK_TYPES = ("input_text", "text")
_ALLOWED_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original", None})


def _prompt_text(value: Any, what: str) -> str:
    if value is None or isinstance(value, (bool, int, float)):
        raise ValueError(f"{what} must be a non-blank string or structured object")
    text = render(value).strip()
    if not text:
        raise ValueError(f"{what} must not be blank")
    return text


def _pick_alias(
    data: dict[str, Any],
    aliases: tuple[str, ...],
    canonical: str,
    context: str,
) -> dict[str, Any]:
    present = [key for key in aliases if key in data and data[key] is not None]
    if not present:
        raise ValueError(f"{context} requires {canonical!r}")
    if len(present) > 1:
        names = ", ".join(repr(key) for key in aliases)
        raise ValueError(f"{context} accepts only one of {names}")
    chosen = present[0]
    out = {k: v for k, v in data.items() if k not in aliases}
    out[canonical] = data[chosen]
    return out


def _normalize_question_id(data: dict[str, Any], default_id: str | None = None) -> dict[str, Any]:
    has_id = "id" in data and data["id"] is not None
    has_name = "name" in data and data["name"] is not None
    if has_id and has_name and data["id"] != data["name"]:
        raise ValueError("question cannot specify conflicting 'id' and 'name'")
    out = {k: v for k, v in data.items() if k != "name"}
    if has_id:
        out["id"] = data["id"]
    elif has_name:
        out["id"] = data["name"]
    elif default_id is not None:
        out["id"] = default_id
    return out


def _validate_question_id(value: str) -> str:
    if not value.strip() or len(value) > 256:
        raise ValueError("question ids must be nonblank and at most 256 characters")
    return value


def _extract_image_block_uri(block: dict[str, Any]) -> str:
    kind = block.get("type")
    unknown = set(block) - {"type", "image_url", "detail"}
    if unknown:
        raise ValueError(f"unknown fields on {kind!r} block: {', '.join(sorted(unknown))}")
    detail = block.get("detail")
    if detail not in _ALLOWED_IMAGE_DETAILS:
        raise ValueError("image detail must be auto, low, high, or original")
    raw_field = block.get("image_url")
    if isinstance(raw_field, str):
        raw_url = raw_field
    elif isinstance(raw_field, dict):
        inner_unknown = set(raw_field) - {"url", "detail"}
        if inner_unknown:
            raise ValueError(f"unknown fields on image_url: {', '.join(sorted(inner_unknown))}")
        if raw_field.get("detail") not in _ALLOWED_IMAGE_DETAILS:
            raise ValueError("image detail must be auto, low, high, or original")
        url_val = raw_field.get("url")
        if not isinstance(url_val, str):
            raise ValueError("image_url.url must be a string")
        raw_url = url_val
    else:
        raise ValueError(f"{kind!r} block requires a string image_url or {{'url': ...}}")

    stripped = raw_url.strip()
    if stripped.lower().startswith(("http://", "https://")):
        raise ValueError(
            "image URLs are not fetched: local inference makes no network requests; "
            "send the image bytes as a base64 data URI"
        )
    _, extracted = extract_images("", [stripped])
    return extracted[0]


def _parse_content_blocks(blocks: list[Any], images: list[str]) -> str:
    if not blocks:
        raise ValueError("input content blocks must not be empty")
    lines: list[str] = []
    for part in blocks:
        if not isinstance(part, dict):
            raise ValueError("each input content block must be an object")
        kind = part.get("type")
        if kind in _TEXT_BLOCK_TYPES:
            unknown = set(part) - {"type", "text"}
            if unknown:
                raise ValueError(f"unknown fields on {kind!r} block: {', '.join(sorted(unknown))}")
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError(f"{kind!r} block requires a string 'text' field")
            lines.append(text)
        elif kind in _IMAGE_BLOCK_TYPES:
            uri = _extract_image_block_uri(part)
            images.append(uri)
            lines.append(f"[image {len(images)}]")
        else:
            raise ValueError(
                f"unsupported input content block type {kind!r}; "
                "expected 'input_text', 'text', 'input_image', or 'image_url'"
            )
    return "\n".join(lines)


def _check_nested_image_blocks(value: Any) -> None:
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            if current.get("type") in _IMAGE_BLOCK_TYPES and "image_url" in current:
                _extract_image_block_uri(current)
            else:
                stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)


def _is_content_block_list(items: list[Any]) -> bool:
    if any(
        isinstance(item, dict)
        and (
            item.get("type") in ("input_text", "input_image", "image_url")
            or (isinstance(item.get("type"), str) and item["type"].startswith("input_"))
        )
        for item in items
    ):
        return True
    return all(
        isinstance(item, dict)
        and item.get("type") in (*_TEXT_BLOCK_TYPES, *_IMAGE_BLOCK_TYPES)
        and set(item) <= {"type", "text", "image_url", "detail"}
        for item in items
    )


def _is_message_list(items: list[Any]) -> bool:
    return all(
        isinstance(item, dict)
        and "role" in item
        and "content" in item
        and set(item) <= {"role", "type", "content"}
        for item in items
    )


def _normalize_input(inp: Any) -> tuple[StateValue, list[str]]:
    """Normalize OpenAI ``input`` into ``(state, images)`` without network fetches."""
    if inp is None or isinstance(inp, (bool, int, float)):
        raise ValueError(
            "input must be text, a JSON object, a list of records/texts, or content blocks"
        )
    if isinstance(inp, str):
        state, images = extract_images(inp)
        return state, images

    if isinstance(inp, dict):
        if (
            inp.get("type") in (*_TEXT_BLOCK_TYPES, *_IMAGE_BLOCK_TYPES)
            and set(inp) <= {"type", "text", "image_url", "detail"}
            and ("text" in inp or "image_url" in inp)
        ):
            images: list[str] = []
            text = _parse_content_blocks([inp], images)
            if len(images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
            return text, images
        _check_nested_image_blocks(inp)
        lifted, images = extract_images(inp)
        try:
            render_state(lifted)
            return lifted, images
        except ValueError:
            return render(lifted), images

    if isinstance(inp, list):
        if not inp:
            raise ValueError("input list must not be empty")
        if _is_content_block_list(inp):
            images = []
            text = _parse_content_blocks(inp, images)
            if len(images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
            return text, images
        if _is_message_list(inp):
            images = []
            rendered_messages: list[str] = []
            for msg in inp:
                if msg.get("type", "message") != "message":
                    raise ValueError("only message items are supported in input")
                role = msg.get("role")
                if role not in ("user", "system", "developer"):
                    raise ValueError(f"unsupported input message role {role!r}")
                content = msg["content"]
                if isinstance(content, str):
                    lifted_text, msg_images = extract_images(content)
                    if msg_images:
                        offset = len(images)
                        for idx in range(len(msg_images), 0, -1):
                            lifted_text = lifted_text.replace(
                                f"[image {idx}]", f"[image {offset + idx}]"
                            )
                        images.extend(msg_images)
                    rendered_messages.append(lifted_text)
                elif isinstance(content, list):
                    rendered_messages.append(_parse_content_blocks(content, images))
                else:
                    raise ValueError("message content must be a string or content block array")
            if len(images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
            return "\n\n".join(rendered_messages), images
        if all(isinstance(item, str) for item in inp):
            lifted, images = extract_images(inp)
            return lifted, images
        _check_nested_image_blocks(inp)
        lifted, images = extract_images(inp)
        return render(lifted), images

    raise ValueError(
        "input must be text, a JSON object, a list of records/texts, or content blocks"
    )


class PredicateQuestion(PublicModel):
    """A yes/no statement evaluated against ``input``."""

    id: str = Field(default="0", min_length=1, max_length=256)
    type: Literal["predicate"] = "predicate"
    statement: str = Field(min_length=1, max_length=8192)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    unsupported_threshold: Probability | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        normalized = _normalize_question_id(data)
        if normalized.get("type") == "boolean":
            normalized = {**normalized, "type": "predicate"}
        normalized = _pick_alias(
            normalized,
            ("statement", "prompt", "question", "instructions"),
            "statement",
            "predicate question",
        )
        normalized["statement"] = _prompt_text(normalized["statement"], "statement")
        return normalized

    _valid_id = field_validator("id")(classmethod(lambda cls, v: _validate_question_id(v)))


class OpenAIChoiceOption(PublicModel):
    """One structured candidate option inside an OpenAI ``choice`` question."""

    id: str = Field(min_length=1, max_length=4096)
    description: str | None = Field(default=None, max_length=4096)
    not_for: str | None = Field(default=None, max_length=4096)
    examples: list[Annotated[str, Field(min_length=1, max_length=1024)]] | None = Field(
        default=None, max_length=8
    )
    is_fallback: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        normalized = _pick_alias(data, ("id", "label", "value"), "id", "choice option")
        if "is_fallback" in normalized and "fallback" in normalized:
            if normalized["is_fallback"] != normalized["fallback"]:
                raise ValueError(
                    "choice option cannot set conflicting 'is_fallback' and 'fallback'"
                )
            normalized = {k: v for k, v in normalized.items() if k != "fallback"}
        elif "fallback" in normalized:
            fb = normalized["fallback"]
            normalized = {k: v for k, v in normalized.items() if k != "fallback"}
            if fb is not None:
                normalized["is_fallback"] = fb
        desc = normalized.get("description")
        if isinstance(desc, (dict, list)):
            rendered_desc = render(desc).strip()
            normalized["description"] = rendered_desc or None
        elif isinstance(desc, str):
            normalized["description"] = desc.strip() or None
        return normalized

    @field_validator("id")
    @classmethod
    def _nonblank_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("option id/label must not be blank")
        return value

    def to_choice_option(self, *, force_fallback: bool = False) -> ChoiceOption:
        return ChoiceOption(
            label=self.id,
            description=self.description,
            not_for=self.not_for,
            examples=self.examples,
            is_fallback=self.is_fallback or force_fallback,
        )


class OpenAIChoiceQuestion(PublicModel):
    """Pick one option among 2 to 255 candidates."""

    id: str = Field(default="0", min_length=1, max_length=256)
    type: Literal["choice"] = "choice"
    question: str = Field(min_length=1, max_length=8192)
    options: list[str | OpenAIChoiceOption] = Field(min_length=2, max_length=MAX_OPTIONS)
    fallback: str | None = None
    idk_cutoff: Probability | None = None
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        normalized = _normalize_question_id(data)
        normalized = _pick_alias(
            normalized,
            ("question", "prompt", "instructions"),
            "question",
            "choice question",
        )
        normalized = _pick_alias(
            normalized,
            ("options", "choices"),
            "options",
            "choice question",
        )
        normalized["question"] = _prompt_text(normalized["question"], "question")
        return normalized

    _valid_id = field_validator("id")(classmethod(lambda cls, v: _validate_question_id(v)))

    def to_native_choices(self) -> list[str | ChoiceOption]:
        converted: list[str | ChoiceOption] = []
        for opt in self.options:
            if isinstance(opt, OpenAIChoiceOption):
                converted.append(opt.to_choice_option(force_fallback=(self.fallback == opt.id)))
            elif self.fallback == opt:
                converted.append(ChoiceOption(label=opt, is_fallback=True))
            else:
                converted.append(opt)
        return converted

    @model_validator(mode="after")
    def _validate_options_and_fallback(self) -> OpenAIChoiceQuestion:
        labels = [opt.id if isinstance(opt, OpenAIChoiceOption) else opt for opt in self.options]
        if self.fallback is not None and self.fallback not in labels:
            raise ValueError("fallback must name one of the question's options")
        _validate_choices(self.to_native_choices())
        return self


def _parse_rubric(raw: Any) -> tuple[list[str], int]:
    """Normalize ordered levels, ``{min, max}``, or keyed rubric dicts into ``(levels, offset)``."""
    if isinstance(raw, list):
        if not (2 <= len(raw) <= MAX_SCORE_LEVELS):
            raise ValueError(f"score levels must have 2 to {MAX_SCORE_LEVELS} entries")
        levels: list[str] = []
        for entry in raw:
            if isinstance(entry, str):
                text = entry.strip()
                if not text:
                    raise ValueError("score levels must not be blank")
                levels.append(entry)
            elif isinstance(entry, dict):
                if ("label" in entry or "id" in entry) and set(entry) <= {
                    "label",
                    "id",
                    "description",
                }:
                    key_field = "label" if "label" in entry else "id"
                    label_val = entry.get(key_field)
                    if not isinstance(label_val, str) or not label_val.strip():
                        raise ValueError(f"score level {key_field!r} must be a non-blank string")
                    desc_val = entry.get("description")
                    if desc_val is None:
                        levels.append(label_val)
                    else:
                        desc_text = _prompt_text(desc_val, "score level description")
                        levels.append(f"{label_val}: {desc_text}")
                else:
                    levels.append(_prompt_text(entry, "score level"))
            else:
                levels.append(_prompt_text(entry, "score level"))
        return levels, 0

    if isinstance(raw, dict):
        if "min" in raw and "max" in raw and set(raw) <= {"min", "max", "descriptions"}:
            min_val = raw["min"]
            max_val = raw["max"]
            if (
                not isinstance(min_val, int)
                or isinstance(min_val, bool)
                or not isinstance(max_val, int)
                or isinstance(max_val, bool)
            ):
                raise ValueError("score rubric min and max must be integers")
            count = max_val - min_val + 1
            if not (2 <= count <= MAX_SCORE_LEVELS):
                raise ValueError(
                    f"score rubric range must span 2 to {MAX_SCORE_LEVELS} integer levels"
                )
            descriptions = raw.get("descriptions")
            scale = list(range(min_val, max_val + 1))
            if descriptions is None:
                return [str(v) for v in scale], min_val
            if isinstance(descriptions, list):
                if len(descriptions) != count:
                    raise ValueError(f"score rubric descriptions list must have {count} entries")
                return [
                    f"{v}: {_prompt_text(desc, 'score level description')}"
                    for v, desc in zip(scale, descriptions, strict=True)
                ], min_val
            if isinstance(descriptions, dict):
                allowed_keys = {str(v) for v in scale}
                extra_keys = {str(k) for k in descriptions} - allowed_keys
                if extra_keys:
                    raise ValueError(
                        f"score rubric description keys outside {min_val}..{max_val}: "
                        f"{', '.join(sorted(extra_keys))}"
                    )
                str_descs = {str(k): v for k, v in descriptions.items()}
                return [
                    f"{v}: {_prompt_text(str_descs[str(v)], 'score level description')}"
                    if str(v) in str_descs and str_descs[str(v)] is not None
                    else str(v)
                    for v in scale
                ], min_val
            raise ValueError("score rubric descriptions must be a list or object")

        if not (2 <= len(raw) <= MAX_SCORE_LEVELS):
            raise ValueError(f"score rubric must have 2 to {MAX_SCORE_LEVELS} levels")
        levels = []
        raw_keys = list(raw.keys())
        for key, desc in raw.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("score rubric keys must be non-blank strings")
            if desc is None:
                levels.append(key)
            else:
                desc_text = _prompt_text(desc, f"score rubric {key!r}")
                levels.append(f"{key}: {desc_text}")
        offset = 0
        if all(k.lstrip("-").isdigit() for k in raw_keys):
            parsed_ints = [int(k) for k in raw_keys]
            if parsed_ints == list(range(parsed_ints[0], parsed_ints[0] + len(parsed_ints))):
                offset = parsed_ints[0]
        return levels, offset

    raise ValueError("score levels/rubric must be an ordered array or rubric object")


class OpenAIScoreQuestion(PublicModel):
    """Rate ``input`` across 2 to 10 ordered rubric levels."""

    id: str = Field(default="0", min_length=1, max_length=256)
    type: Literal["score"] = "score"
    question: str = Field(min_length=1, max_length=8192)
    levels: list[str] = Field(min_length=2, max_length=MAX_SCORE_LEVELS)
    abstain_threshold: Probability | None = None
    margin_threshold: Probability | None = None
    _level_offset: int = PrivateAttr(default=0)

    @model_validator(mode="wrap")
    @classmethod
    def _parse_and_capture_offset(cls, data: Any, handler: Any) -> OpenAIScoreQuestion:
        if isinstance(data, cls):
            return data
        offset = 0
        if isinstance(data, dict):
            normalized = _normalize_question_id(data)
            normalized = _pick_alias(
                normalized,
                ("question", "prompt", "instructions"),
                "question",
                "score question",
            )
            normalized = _pick_alias(
                normalized,
                ("levels", "rubric"),
                "levels",
                "score question",
            )
            normalized["question"] = _prompt_text(normalized["question"], "question")
            levels, offset = _parse_rubric(normalized["levels"])
            normalized["levels"] = levels
            instance: OpenAIScoreQuestion = handler(normalized)
            instance._level_offset = offset
            return instance
        return handler(data)

    _valid_id = field_validator("id")(classmethod(lambda cls, v: _validate_question_id(v)))
    _valid_levels = field_validator("levels")(
        classmethod(lambda cls, v: ScoreQuestion.valid_levels(v))
    )


OpenAIQuestion = Annotated[
    PredicateQuestion | OpenAIChoiceQuestion | OpenAIScoreQuestion,
    Field(discriminator="type"),
]


class OpenAIDecisionsRequest(PublicModel):
    """OpenAI ``POST /v1/decisions`` request envelope."""

    model: str = Field(min_length=1)
    input: Any
    questions: list[OpenAIQuestion] = Field(min_length=1, max_length=MAX_QUESTIONS_PER_STATE)
    safety_identifier: str | None = Field(default=None, max_length=256)
    idk_cutoff: Probability | None = None
    truncation: TruncationMode | None = None

    _state: StateValue = PrivateAttr(default="")
    _images: list[str] = PrivateAttr(default_factory=list)

    @field_validator("model")
    @classmethod
    def _nonblank_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model must not be blank")
        return value

    @model_validator(mode="before")
    @classmethod
    def _normalize_questions_container(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        if "input" not in data:
            raise ValueError("input is required")
        raw_questions = data.get("questions")
        if isinstance(raw_questions, dict):
            items: list[Any] = []
            for key, spec in raw_questions.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("question keys must be non-blank strings")
                if not isinstance(spec, dict):
                    raise ValueError("each question must be an object")
                existing_id = spec.get("id")
                existing_name = spec.get("name")
                if existing_id is not None and existing_id != key:
                    raise ValueError(f"question id {existing_id!r} does not match key {key!r}")
                if existing_name is not None and existing_name != key:
                    raise ValueError(f"question name {existing_name!r} does not match key {key!r}")
                normalized_spec = (
                    {**spec, "type": "predicate"} if spec.get("type") == "boolean" else spec
                )
                items.append({**normalized_spec, "id": key})
            return {**data, "questions": items}
        if isinstance(raw_questions, list):
            indexed: list[Any] = []
            for idx, item in enumerate(raw_questions):
                if isinstance(item, dict):
                    if item.get("type") == "boolean":
                        item = {**item, "type": "predicate"}
                    if item.get("id") is None and item.get("name") is None:
                        item = {**item, "id": str(idx)}
                indexed.append(item)
            return {**data, "questions": indexed}
        return data

    @model_validator(mode="after")
    def _validate_input_and_ids(self) -> OpenAIDecisionsRequest:
        seen_ids: set[str] = set()
        for question in self.questions:
            if question.id in seen_ids:
                raise ValueError(f"duplicate question id {question.id!r}")
            seen_ids.add(question.id)
        state, images = _normalize_input(self.input)
        validate_state(state, truncation=self.truncation)
        self._state = state
        self._images = images
        return self

    @property
    def state(self) -> StateValue:
        return self._state

    @property
    def images(self) -> list[str]:
        return list(self._images)


class PredicateAnswer(PublicModel):
    id: str
    type: Literal["predicate"] = "predicate"
    decision: bool | None
    probabilities: dict[str, Probability]
    confidence: Probability


class OpenAIChoiceAnswer(PublicModel):
    id: str
    type: Literal["choice"] = "choice"
    decision: str | None
    probabilities: dict[str, Probability]
    confidence: Probability


class OpenAIScoreAnswer(PublicModel):
    id: str
    type: Literal["score"] = "score"
    score: float = Field(allow_inf_nan=False)
    level: int | None
    probabilities: dict[str, Probability]
    confidence: Probability


OpenAIAnswer = Annotated[
    PredicateAnswer | OpenAIChoiceAnswer | OpenAIScoreAnswer,
    Field(discriminator="type"),
]


class OutputTokensDetails(PublicModel):
    reasoning_tokens: int = Field(default=0, ge=0)


class OpenAIDecisionsUsage(PublicModel):
    input_tokens: int = Field(ge=0)
    processed_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(ge=0)
    output_tokens_details: OutputTokensDetails = Field(default_factory=OutputTokensDetails)


class OpenAIDecisionsResponse(PublicModel):
    id: str
    object: Literal["decision"] = "decision"
    model: str
    answers: list[OpenAIAnswer]
    usage: OpenAIDecisionsUsage


def _to_native_question(
    spec: PredicateQuestion | OpenAIChoiceQuestion | OpenAIScoreQuestion,
    *,
    default_idk_cutoff: float | None = None,
) -> BooleanQuestion | ChoiceQuestion | ScoreQuestion:
    if isinstance(spec, PredicateQuestion):
        return BooleanQuestion(
            statement=spec.statement,
            abstain_threshold=spec.abstain_threshold,
            margin_threshold=spec.margin_threshold,
            unsupported_threshold=spec.unsupported_threshold,
        )
    if isinstance(spec, OpenAIChoiceQuestion):
        return ChoiceQuestion(
            question=spec.question,
            choices=spec.to_native_choices(),
            idk_cutoff=spec.idk_cutoff if spec.idk_cutoff is not None else default_idk_cutoff,
            abstain_threshold=spec.abstain_threshold,
            margin_threshold=spec.margin_threshold,
        )
    return ScoreQuestion(
        question=spec.question,
        levels=spec.levels,
        abstain_threshold=spec.abstain_threshold,
        margin_threshold=spec.margin_threshold,
    )


def _to_openai_answer(
    spec: PredicateQuestion | OpenAIChoiceQuestion | OpenAIScoreQuestion,
    result: Any,
) -> PredicateAnswer | OpenAIChoiceAnswer | OpenAIScoreAnswer:
    if isinstance(spec, PredicateQuestion) and isinstance(result, BooleanResult):
        p_true = min(1.0, max(0.0, float(result.probability)))
        p_false = min(1.0, max(0.0, 1.0 - p_true))
        return PredicateAnswer(
            id=spec.id,
            decision=result.value,
            probabilities={"true": p_true, "false": p_false},
            confidence=float(result.decision.confidence),
        )
    if isinstance(spec, OpenAIChoiceQuestion) and isinstance(result, DecisionResult):
        return OpenAIChoiceAnswer(
            id=spec.id,
            decision=result.choice,
            probabilities=dict(result.probabilities),
            confidence=float(result.confidence),
        )
    if isinstance(spec, OpenAIScoreQuestion) and isinstance(result, ScoreResult):
        offset = spec._level_offset
        probabilities = {
            str(offset + int(index)): float(prob) for index, prob in result.probabilities.items()
        }
        weighted_score = math.fsum(int(key) * prob for key, prob in probabilities.items())
        return OpenAIScoreAnswer(
            id=spec.id,
            score=weighted_score,
            level=None if result.level is None else offset + result.level,
            probabilities=probabilities,
            confidence=float(result.confidence),
        )
    raise TypeError(f"unexpected answer type {type(result).__name__} for {spec.type!r}")


def _decision_id(
    model_id: str,
    state: StateValue,
    images: list[str],
    questions: list[OpenAIQuestion],
) -> str:
    canonical = json.dumps(
        {
            "model": model_id,
            "state": render_state(state),
            "images": [hashlib.sha256(img.encode("ascii")).hexdigest()[:16] for img in images],
            "questions": [
                {
                    **q.model_dump(exclude_none=True),
                    **(
                        {"_level_offset": q._level_offset}
                        if isinstance(q, OpenAIScoreQuestion) and q._level_offset != 0
                        else {}
                    ),
                }
                for q in questions
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"dec_{hashlib.sha256(canonical).hexdigest()[:24]}"


def answer(engine: DecisionModel, request: OpenAIDecisionsRequest) -> OpenAIDecisionsResponse:
    """Answer every question in an OpenAI ``/v1/decisions`` request in one ``ask`` call."""
    native_questions = {
        spec.id: _to_native_question(spec, default_idk_cutoff=request.idk_cutoff)
        for spec in request.questions
    }
    results = engine.ask(
        state=request.state,
        questions=native_questions,
        images=request.images,
        truncation=request.truncation,
    )

    count = getattr(engine.backend, "count_tokens", None) or (lambda text: len(text.split()))
    texts = [render_state(request.state)]
    for native_q in native_questions.values():
        texts.extend(_question_texts(native_q))
    input_tokens = sum(count(text) for text in texts)

    extra_input_tokens = 0
    for key in native_questions:
        ans_obj = results[key]
        decision = getattr(ans_obj, "decision", ans_obj)
        meta = getattr(decision, "metadata", None)
        if isinstance(meta, dict):
            extra_input_tokens += int(meta.get("reread_input_tokens", 0))
            extra_input_tokens += int(meta.get("order_averaging_input_tokens", 0))

    model_id = engine.backend.model_id
    return OpenAIDecisionsResponse(
        id=_decision_id(model_id, request.state, request.images, request.questions),
        model=model_id,
        answers=[_to_openai_answer(spec, results[spec.id]) for spec in request.questions],
        usage=OpenAIDecisionsUsage(
            input_tokens=input_tokens,
            processed_input_tokens=input_tokens + extra_input_tokens,
            output_tokens=0,
            total_tokens=input_tokens,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        ),
    )
