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

from opendecision.images import (
    _ASSET_URI,
    MAX_IMAGES,
    AssetBinder,
    extract_images,
    resolve_assets,
)
from opendecision.schemas import (
    MAX_QUESTIONS_PER_STATE,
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

_IMAGE_BLOCK_TYPES = ("input_image", "image_url", "image")
_TEXT_BLOCK_TYPES = ("input_text", "text")
_ALLOWED_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original", None})
_OFFLINE_URL_ERROR = (
    "image URLs are not fetched: local inference makes no network requests; "
    "send the image bytes as a base64 data URI"
)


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


def _reject_remote_image_fields(block: dict[str, Any]) -> None:
    for field in ("image_url", "image", "url"):
        candidate = block.get(field)
        if isinstance(candidate, str) and candidate.strip().lower().startswith(
            ("http://", "https://")
        ):
            raise ValueError(_OFFLINE_URL_ERROR)
        if isinstance(candidate, dict):
            for sub in ("url", "data", "image_url"):
                sub_val = candidate.get(sub)
                if isinstance(sub_val, str) and sub_val.strip().lower().startswith(
                    ("http://", "https://")
                ):
                    raise ValueError(_OFFLINE_URL_ERROR)


def _extract_image_block_uri(
    block: dict[str, Any],
    binder: AssetBinder | None = None,
    *,
    bind: bool = True,
) -> tuple[str, bool]:
    """Return ``(uri_or_placeholder, already_bound_placeholder)`` for an image content block."""
    kind = block.get("type")
    if kind in ("asset", "image_asset"):
        if binder is None:
            _, extracted = extract_images(block)
            return extracted[0], False
        if not bind:
            from opendecision.images import _asset_key_from_part

            ref = _asset_key_from_part(block)
            if ref not in binder.resolved:
                raise ValueError(f"unknown image asset {ref!r}")
            return "", True
        return binder.walk(block), True

    _reject_remote_image_fields(block)
    if kind == "image":
        allowed_top = {"type", "image", "image_url", "url", "detail"}
        payload_keys = [k for k in ("image", "image_url", "url") if block.get(k) is not None]
    else:
        allowed_top = {"type", "image_url", "detail"}
        payload_keys = ["image_url"] if "image_url" in block else []

    unknown = set(block) - allowed_top
    if unknown:
        raise ValueError(
            f"unknown fields on {kind!r} block: {', '.join(sorted(str(k) for k in unknown))}"
        )
    detail = block.get("detail")
    if detail not in _ALLOWED_IMAGE_DETAILS:
        raise ValueError("image detail must be auto, low, high, or original")
    if len(payload_keys) != 1:
        raise ValueError(f"{kind!r} block requires a string image_url or {{'url': ...}}")
    raw_field = block[payload_keys[0]]
    if isinstance(raw_field, str):
        raw_url = raw_field
    elif isinstance(raw_field, dict):
        allowed_inner = {"url", "data", "detail"} if kind == "image" else {"url", "detail"}
        inner_unknown = set(raw_field) - allowed_inner
        if inner_unknown:
            raise ValueError(
                f"unknown fields on {payload_keys[0]}: "
                f"{', '.join(sorted(str(k) for k in inner_unknown))}"
            )
        if raw_field.get("detail") not in _ALLOWED_IMAGE_DETAILS:
            raise ValueError("image detail must be auto, low, high, or original")
        url_val = (
            raw_field.get("url", raw_field.get("data")) if kind == "image" else raw_field.get("url")
        )
        if not isinstance(url_val, str):
            raise ValueError("image_url.url must be a string")
        raw_url = url_val
    else:
        raise ValueError(f"{kind!r} block requires a string image_url or {{'url': ...}}")

    stripped = raw_url.strip()
    if stripped.lower().startswith(("http://", "https://")):
        raise ValueError(_OFFLINE_URL_ERROR)
    if binder is not None:
        if not bind:
            asset_match = _ASSET_URI.match(stripped)
            if asset_match:
                ref = asset_match.group(1)
                if ref not in binder.resolved:
                    raise ValueError(f"unknown image asset {ref!r}")
                return "", True
            if stripped in binder.resolved:
                return "", True
        else:
            bound_placeholder = binder.resolve_explicit_image_ref(stripped)
            if bound_placeholder is not None:
                return bound_placeholder, True
    _, extracted = extract_images("", [stripped])
    return extracted[0], False


def _parse_content_blocks(
    blocks: list[Any],
    images: list[str],
    binder: AssetBinder | None = None,
) -> str:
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
            lines.append(binder.text(text) if binder is not None else text)
        elif kind in (*_IMAGE_BLOCK_TYPES, "asset", "image_asset"):
            val, is_placeholder = _extract_image_block_uri(part, binder=binder)
            if is_placeholder:
                lines.append(val)
            else:
                images.append(val)
                lines.append(f"[image {len(images)}]")
        else:
            raise ValueError(
                f"unsupported input content block type {kind!r}; "
                "expected 'input_text', 'text', 'input_image', or 'image_url'"
            )
    return "\n".join(lines)


def _check_nested_image_blocks(value: Any, binder: AssetBinder | None = None) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            if depth >= 64:
                raise ValueError("JSON nesting exceeds 64 levels")
            if current.get("type") in _IMAGE_BLOCK_TYPES:
                _extract_image_block_uri(current, binder=binder, bind=False)
            else:
                stack.extend((child, depth + 1) for child in current.values())
        elif isinstance(current, list):
            if depth >= 64:
                raise ValueError("JSON nesting exceeds 64 levels")
            stack.extend((child, depth + 1) for child in current)


def _is_single_content_block(inp: dict[str, Any]) -> bool:
    kind = inp.get("type")
    if kind in ("asset", "image_asset"):
        return True
    if kind in _TEXT_BLOCK_TYPES:
        return set(inp) <= {"type", "text"} and "text" in inp
    if kind in ("input_image", "image_url"):
        return set(inp) <= {"type", "image_url", "detail"} and "image_url" in inp
    if kind == "image":
        return set(inp) <= {"type", "image", "image_url", "url", "detail"} and any(
            k in inp for k in ("image", "image_url", "url")
        )
    return False


def _is_content_block_list(items: list[Any]) -> bool:
    if any(
        isinstance(item, dict)
        and (
            item.get("type") in ("input_text", "input_image", "image_url", "asset", "image_asset")
            or (isinstance(item.get("type"), str) and item["type"].startswith("input_"))
        )
        for item in items
    ):
        return True
    return all(isinstance(item, dict) and _is_single_content_block(item) for item in items)


def _is_message_list(items: list[Any]) -> bool:
    return all(
        isinstance(item, dict)
        and "role" in item
        and "content" in item
        and set(item) <= {"role", "type", "content"}
        for item in items
    )


def _lift_with_shared_images(value: Any, images: list[str]) -> Any:
    lifted, extracted = extract_images(value, images or None)
    images[:] = extracted
    return lifted


def _normalize_input(
    inp: Any,
    *,
    binder: AssetBinder | None = None,
) -> tuple[StateValue, list[str]]:
    """Normalize OpenAI ``input`` into ``(state, images)`` without network fetches."""
    images = binder.images if binder is not None else []
    if inp is None or isinstance(inp, (bool, int, float)):
        raise ValueError(
            "input must be text, a JSON object, a list of records/texts, or content blocks"
        )
    if isinstance(inp, str):
        bound_str = binder.text(inp) if binder is not None else inp
        state = _lift_with_shared_images(bound_str, images)
        return state, images

    if isinstance(inp, dict):
        if _is_single_content_block(inp):
            text = _parse_content_blocks([inp], images, binder=binder)
            if len(images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
            return text, images
        _check_nested_image_blocks(inp, binder=binder)
        bound_dict = binder.walk(inp) if binder is not None else inp
        lifted = _lift_with_shared_images(bound_dict, images)
        try:
            render_state(lifted)
            return lifted, images
        except ValueError:
            return render(lifted), images

    if isinstance(inp, list):
        if not inp:
            raise ValueError("input list must not be empty")
        if _is_content_block_list(inp):
            text = _parse_content_blocks(inp, images, binder=binder)
            if len(images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
            return text, images
        if _is_message_list(inp):
            rendered_messages: list[str] = []
            for msg in inp:
                if msg.get("type", "message") != "message":
                    raise ValueError("only message items are supported in input")
                role = msg.get("role")
                if role not in ("user", "system", "developer"):
                    raise ValueError(f"unsupported input message role {role!r}")
                content = msg["content"]
                if isinstance(content, str):
                    bound_content = binder.text(content) if binder is not None else content
                    lifted_text = _lift_with_shared_images(bound_content, images)
                    rendered_messages.append(lifted_text)
                elif isinstance(content, list):
                    rendered_messages.append(_parse_content_blocks(content, images, binder=binder))
                else:
                    raise ValueError("message content must be a string or content block array")
            if len(images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
            return "\n\n".join(rendered_messages), images
        if all(isinstance(item, str) for item in inp):
            bound_list = [binder.text(item) for item in inp] if binder is not None else inp
            lifted = _lift_with_shared_images(bound_list, images)
            return lifted, images
        _check_nested_image_blocks(inp, binder=binder)
        bound_list = binder.walk(inp) if binder is not None else inp
        lifted = _lift_with_shared_images(bound_list, images)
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
        if all(
            k.isascii() and (k.isdigit() or (k.startswith("-") and k[1:].isdigit()))
            for k in raw_keys
        ):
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


def _bind_openai_question(question: OpenAIQuestion, binder: AssetBinder) -> OpenAIQuestion:
    if isinstance(question, PredicateQuestion):
        new_stmt = binder.text(question.statement)
        return (
            question.model_copy(update={"statement": new_stmt})
            if new_stmt != question.statement
            else question
        )
    if isinstance(question, OpenAIChoiceQuestion):
        new_q = binder.text(question.question)
        new_opts: list[str | OpenAIChoiceOption] = []
        changed = new_q != question.question
        for opt in question.options:
            if isinstance(opt, str):
                bound_opt = binder.text(opt)
                if bound_opt != opt:
                    changed = True
                    new_opts.append(OpenAIChoiceOption(id=opt, description=bound_opt))
                else:
                    new_opts.append(opt)
            else:
                new_desc = None if opt.description is None else binder.text(opt.description)
                new_not_for = None if opt.not_for is None else binder.text(opt.not_for)
                new_examples = (
                    None if opt.examples is None else [binder.text(ex) for ex in opt.examples]
                )
                if (
                    new_desc != opt.description
                    or new_not_for != opt.not_for
                    or new_examples != opt.examples
                ):
                    changed = True
                    new_opts.append(
                        opt.model_copy(
                            update={
                                "description": new_desc,
                                "not_for": new_not_for,
                                "examples": new_examples,
                            }
                        )
                    )
                else:
                    new_opts.append(opt)
        if not changed:
            return question
        updated = question.model_copy(update={"question": new_q, "options": new_opts})
        _validate_choices(updated.to_native_choices())
        return updated
    new_q = binder.text(question.question)
    new_levels = [binder.text(level) for level in question.levels]
    if new_q == question.question and new_levels == question.levels:
        return question
    ScoreQuestion.valid_levels(new_levels)
    copied = question.model_copy(update={"question": new_q, "levels": new_levels})
    copied._level_offset = question._level_offset
    return copied


class OpenAIDecisionsRequest(PublicModel):
    """OpenAI ``POST /v1/decisions`` request envelope."""

    model: str = Field(min_length=1)
    input: Any
    questions: list[OpenAIQuestion] = Field(min_length=1, max_length=MAX_QUESTIONS_PER_STATE)
    assets: dict[str, ImageAsset] | None = Field(default=None, exclude=True)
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
        if "assets" in data and data["assets"] is not None:
            resolve_assets(data["assets"])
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
        has_assets = self.assets is not None
        resolved = resolve_assets(self.assets) if has_assets else {}
        binder = AssetBinder(resolved, has_assets_field=has_assets)
        state, images = _normalize_input(self.input, binder=binder)
        if has_assets:
            bound_questions = [_bind_openai_question(q, binder) for q in self.questions]
            object.__setattr__(self, "questions", bound_questions)
        images = binder.finalize()
        validate_state(state, truncation=self.truncation)
        self._state = state
        self._images = images
        object.__setattr__(self, "assets", None)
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
    *,
    idk_cutoff: float | None = None,
    truncation: TruncationMode | None = None,
) -> str:
    canonical = json.dumps(
        {
            "model": model_id,
            "state": render_state(state),
            "images": [hashlib.sha256(img.encode("ascii")).hexdigest()[:16] for img in images],
            "idk_cutoff": idk_cutoff,
            "truncation": truncation,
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
        id=_decision_id(
            model_id,
            request.state,
            request.images,
            request.questions,
            idk_cutoff=request.idk_cutoff,
            truncation=request.truncation,
        ),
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
