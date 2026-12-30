"""Images in a decision request: accepted forms, validation, assets and placeholders.

Requests carry images as ``data:image/...;base64,`` URIs. The shared decision
format also allows them inside ``state`` or in a top-level ``images`` field as
bare base64 or image parts such as ``{"type": "image_url", "image_url":
{"url": ...}}``, or in a top-level ``assets`` reference map; :func:`bind_assets`
and :func:`extract_images` lift every image out once and leave an ``[image N]``
placeholder where it was, so the state and questions stay readable text.

Images are never fetched: an ``http(s)`` URL is rejected, because local
inference makes no network requests. Only PNG, JPEG, GIF and WebP bytes are
accepted, recognised by their signature rather than by what the request claims.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from typing import Any

MAX_IMAGES = 8
MAX_IMAGE_BYTES = 20 << 20
_MAX_RAW_ASSET_ENTRIES = 64

ASSET_FORMATS: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}

_DATA_URI = re.compile(r"\s*data:image/[A-Za-z0-9.+-]+;base64,(.*)", re.S | re.I)
_BASE64 = re.compile(r"[A-Za-z0-9+/=_-]+")
# How base64 of a PNG, JPEG, GIF and WebP begins: the cheap test before any
# string inside a state is decoded, so ordinary text never qualifies.
_BASE64_HEADS = ("iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR")
_PART_TYPES = ("image_url", "image", "input_image")
_ASSET_PART_TYPES = ("asset", "image_asset")
_ASSET_URI = re.compile(r"^\s*asset:(?://)?([^\s]*)\s*$", re.I)
_DANGLING_ASSET_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])asset:(?://)?([A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*)",
    re.I,
)
_RESERVED_ASSET_KEY = re.compile(r"image\s+\d+", re.I)
_ASSET_ALLOWED_KEYS = frozenset({"type", "format", "data_base64", "data", "url"})
_ASSET_PAYLOAD_KEYS = ("data_base64", "data", "url")


def image_type(raw: bytes) -> str | None:
    """The media type of supported image bytes, or None."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _decode(text: str) -> bytes | None:
    compact = re.sub(r"\s+", "", text)
    if not compact or not _BASE64.fullmatch(compact):
        return None
    padded = compact + "=" * (-len(compact) % 4)
    try:
        if "-" in compact or "_" in compact:
            return base64.urlsafe_b64decode(padded)
        return base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return None


def to_data_uri(raw: bytes) -> str:
    """Validate image bytes and return them as a data URI."""
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"an image of {len(raw)} bytes is over the {MAX_IMAGE_BYTES}-byte limit")
    media = image_type(raw)
    if media is None:
        raise ValueError("images must be PNG, JPEG, GIF or WebP")
    return f"data:{media};base64,{base64.b64encode(raw).decode('ascii')}"


def decode_data_uri(uri: str) -> bytes:
    """The bytes of a data URI produced by :func:`to_data_uri`."""
    match = _DATA_URI.match(uri)
    raw = _decode(match.group(1)) if match else None
    if raw is None:
        raise ValueError("an image must be a base64 data URI")
    return raw


def _asset_key_from_part(value: Mapping[str, Any]) -> str:
    for field in ("asset", "ref", "name", "id", "asset_id"):
        candidate = value.get(field)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    raise ValueError(f"an image asset part of type {value.get('type')!r} requires an asset key")


def _from_string(text: str, explicit: bool) -> str | None:
    """A string as a data URI; None when it is ordinary text inside a state."""
    stripped = text.strip()
    data_match = _DATA_URI.match(stripped)
    if data_match:
        raw = _decode(data_match.group(1))
        if raw is None:
            raise ValueError("an image data URI does not carry valid base64")
        return to_data_uri(raw)
    if re.match(r"https?://", stripped, re.I):
        if explicit:
            raise ValueError(
                "image URLs are not fetched: local inference makes no network requests; "
                "send the image bytes as a base64 data URI"
            )
        return None
    asset_match = _ASSET_URI.match(stripped)
    if asset_match and explicit:
        raise ValueError(f"unknown image asset {asset_match.group(1)!r}")
    if explicit:
        raw = _decode(stripped)
        if raw is None or image_type(raw) is None:
            raise ValueError("an image must be a data URI or base64 PNG, JPEG, GIF or WebP")
        return to_data_uri(raw)
    if len(stripped) < 64 or any(c.isspace() for c in stripped):
        return None
    if not stripped.startswith(_BASE64_HEADS):
        return None
    raw = _decode(stripped)
    return to_data_uri(raw) if raw is not None and image_type(raw) else None


def _is_inline_image_string(text: str) -> bool:
    stripped = text.strip()
    if _DATA_URI.match(stripped):
        return True
    return (
        len(stripped) >= 64
        and not any(c.isspace() for c in stripped)
        and stripped.startswith(_BASE64_HEADS)
    )


def _part_payload(value: Mapping[str, Any]) -> Any:
    kind = value.get("type")
    if kind == "input_image":
        inner = value.get("image_url", value.get("image", value.get("url")))
    elif kind == "image":
        inner = value.get("image", value.get("image_url", value.get("url")))
    elif kind == "image_url":
        inner = value.get("image_url", value.get("url"))
    else:
        return None
    if isinstance(inner, Mapping):
        inner = inner.get("url", inner.get("data"))
    return inner


def _from_part(value: dict[str, Any], explicit: bool) -> str | None:
    """An image part object as a data URI; None when the object is not one."""
    kind = value.get("type")
    if kind in _ASSET_PART_TYPES:
        raise ValueError(f"unknown image asset {_asset_key_from_part(value)!r}")
    if kind == "base64" and isinstance(value.get("data"), str):
        return _from_string(value["data"], True)
    if kind not in _PART_TYPES:
        return None
    inner = _part_payload(value)
    if not isinstance(inner, str):
        if explicit:
            raise ValueError(f"an image part of type {kind!r} has no url or data")
        return None
    return _from_string(inner, explicit)


def _explicit(value: Any) -> str:
    if isinstance(value, str):
        return _from_string(value, True)  # type: ignore[return-value]
    if isinstance(value, dict):
        found = _from_part(value, True)
        if found is not None:
            return found
        for key in ("url", "image_url", "data", "image"):
            inner = value.get(key)
            if isinstance(inner, dict):
                inner = inner.get("url", inner.get("data"))
            if isinstance(inner, str):
                return _from_string(inner, True)  # type: ignore[return-value]
    raise ValueError("an image entry must be a data URI, base64 image, or image part")


def resolve_assets(assets: Any) -> dict[str, str]:
    """Validate an ``assets`` map and return ``{ref: canonical_data_uri}``."""
    if not isinstance(assets, Mapping):
        raise ValueError("assets must be an object mapping reference names to image assets")
    if len(assets) > _MAX_RAW_ASSET_ENTRIES:
        raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(assets)}")
    resolved: dict[str, str] = {}
    for ref, entry in assets.items():
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("asset reference keys must be non-empty strings")
        if _RESERVED_ASSET_KEY.fullmatch(ref.strip()):
            raise ValueError(f"asset key {ref!r} is reserved for [image N] placeholders")
        if any(ch.isspace() for ch in ref):
            raise ValueError(f"asset key {ref!r} must not contain whitespace")
        if hasattr(entry, "model_dump"):
            entry = entry.model_dump(exclude_none=True)
        if not isinstance(entry, Mapping) or entry.get("type") != "image":
            raise ValueError(f"asset {ref!r} must be an object with type 'image'")
        unknown = set(entry) - _ASSET_ALLOWED_KEYS
        if unknown:
            names = ", ".join(sorted(str(k) for k in unknown))
            raise ValueError(f"asset {ref!r} has unsupported field(s): {names}")
        present = [k for k in _ASSET_PAYLOAD_KEYS if entry.get(k) is not None]
        if not present:
            raise ValueError(f"asset {ref!r} requires 'data_base64', 'data', or 'url'")
        if len(present) > 1:
            raise ValueError(
                f"asset {ref!r} must specify only one of 'data_base64', 'data', or 'url'"
            )
        payload_key = present[0]
        payload = entry[payload_key]
        if not isinstance(payload, str) or not payload.strip():
            raise ValueError(f"asset {ref!r}: {payload_key!r} must be a non-empty base64 string")
        stripped = payload.strip()
        if re.match(r"https?://", stripped, re.I):
            raise ValueError(
                "image URLs are not fetched: local inference makes no network requests; "
                "send the image bytes as a base64 data URI"
            )
        declared = entry.get("format")
        expected_media: str | None = None
        if declared is not None:
            if not isinstance(declared, str) or declared.strip().lower() not in ASSET_FORMATS:
                raise ValueError(
                    f"asset {ref!r}: format must be one of png, jpg, jpeg, webp, or gif"
                )
            expected_media = ASSET_FORMATS[declared.strip().lower()]

        data_match = _DATA_URI.match(stripped)
        raw = _decode(data_match.group(1)) if data_match else _decode(stripped)
        if raw is None:
            raise ValueError(f"asset {ref!r}: {payload_key!r} is not valid base64")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"asset {ref!r} of {len(raw)} bytes is over the {MAX_IMAGE_BYTES}-byte limit"
            )
        media = image_type(raw)
        if media is None:
            raise ValueError(f"asset {ref!r} is not a valid PNG, JPEG, GIF or WebP image")
        if expected_media is not None and expected_media != media:
            raise ValueError(f"asset {ref!r}: decoded bytes are {media}, not {declared!r}")
        resolved[ref] = to_data_uri(raw)
    return resolved


class AssetBinder:
    """Bind named image assets once per distinct reference in reading order."""

    def __init__(
        self,
        resolved: Mapping[str, str],
        images: list[str] | None = None,
        *,
        has_assets_field: bool = False,
    ) -> None:
        self.resolved = dict(resolved)
        self.images: list[str] = list(images) if images is not None else []
        self.uses: dict[str, int] = dict.fromkeys(self.resolved, 0)
        self.placeholder: dict[str, str] = {}
        self.has_assets_field = has_assets_field
        if self.resolved:
            ordered = sorted(self.resolved, key=len, reverse=True)
            patterns: list[str] = [r"(?P<_keep>\[image [1-9]\d*\])"]
            for idx, ref in enumerate(ordered):
                esc = re.escape(ref)
                branches = [
                    rf"\{{\{{\s*{esc}\s*\}}\}}",
                    rf"\[{esc}\]",
                    rf"(?<![A-Za-z0-9_])asset:(?://)?{esc}(?![A-Za-z0-9_])",
                ]
                if not (len(ref) <= 2 and ref.isalpha() and ref.islower()):
                    branches.append(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])")
                patterns.append(f"(?P<r{idx}>{'|'.join(branches)})")
            self._ordered = ordered
            self._pattern: re.Pattern[str] | None = re.compile("|".join(patterns))
        else:
            self._ordered = []
            self._pattern = None

    def bind_ref(self, ref: str) -> str:
        if ref not in self.resolved:
            raise ValueError(f"unknown image asset {ref!r}")
        self.uses[ref] += 1
        if ref not in self.placeholder:
            self.images.append(self.resolved[ref])
            if len(self.images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(self.images)}")
            self.placeholder[ref] = f"[image {len(self.images)}]"
        return self.placeholder[ref]

    def resolve_explicit_image_ref(self, value: str) -> str | None:
        """Resolve ``asset:<ref>`` or an exact asset key in an explicit image slot."""
        stripped = value.strip()
        asset_match = _ASSET_URI.match(stripped)
        if asset_match:
            return self.bind_ref(asset_match.group(1))
        if stripped in self.resolved:
            return self.bind_ref(stripped)
        return None

    def text(self, value: str) -> str:
        if value in self.resolved:
            return self.bind_ref(value)
        if _is_inline_image_string(value):
            return value
        out = value
        if self._pattern is not None:

            def _replace(match: re.Match[str]) -> str:
                group = match.lastgroup
                assert group is not None
                if group == "_keep":
                    return match.group(0)
                ref = self._ordered[int(group[1:])]
                return self.bind_ref(ref)

            out = self._pattern.sub(_replace, out)
        if self.has_assets_field:
            dangling = _DANGLING_ASSET_TOKEN.search(out)
            if dangling is not None:
                raise ValueError(f"unknown image asset {dangling.group(1)!r}")
        return out

    def walk(self, value: Any, depth: int = 0) -> Any:
        if depth > 64 or (isinstance(value, (Mapping, list, tuple)) and depth >= 64):
            raise ValueError("JSON nesting exceeds 64 levels")
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            kind = value.get("type")
            if kind in _ASSET_PART_TYPES:
                return self.bind_ref(_asset_key_from_part(value))
            if kind in _PART_TYPES:
                inner = _part_payload(value)
                if isinstance(inner, str):
                    bound = self.resolve_explicit_image_ref(inner)
                    if bound is not None:
                        return bound
                return dict(value)
            return {k: self.walk(v, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [self.walk(item, depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(self.walk(item, depth + 1) for item in value)
        return value

    def walk_choice_item(self, item: Any) -> Any:
        """Resolve asset placeholders inside choice descriptions without mutating option IDs."""
        if isinstance(item, str):
            if not item.strip():
                return item
            bound = self.text(item)
            if bound == item:
                return item
            from opendecision.schemas import ChoiceOption

            return ChoiceOption(label=item, description=bound)
        if hasattr(item, "model_copy") and hasattr(item, "label"):
            updates: dict[str, Any] = {}
            for field in ("description", "not_for", "examples"):
                cur = getattr(item, field, None)
                if cur is not None:
                    updates[field] = self.walk(cur)
            return item.model_copy(update=updates) if updates else item
        if isinstance(item, Mapping):
            copied = dict(item)
            for field in ("description", "not_for", "examples"):
                if copied.get(field) is not None:
                    copied[field] = self.walk(copied[field])
            return copied
        return item

    def finalize(self) -> list[str]:
        unused = [ref for ref, count in self.uses.items() if count == 0]
        if unused:
            raise ValueError(
                f"asset(s) {unused} are not referenced anywhere in the request; "
                "every asset must be referenced"
            )
        if len(self.images) > MAX_IMAGES:
            raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(self.images)}")
        return list(self.images)


def prepare_initial_images(images: Any, binder: AssetBinder | None = None) -> list[str]:
    """Validate explicit top-level ``images`` entries, resolving any ``asset:<ref>`` entries."""
    if images is None:
        return []
    raw_items = images if isinstance(images, list) else [images]
    out: list[str] = []
    for item in raw_items:
        if binder is not None:
            if isinstance(item, str):
                stripped = item.strip()
                asset_match = _ASSET_URI.match(stripped)
                if asset_match:
                    ref = asset_match.group(1)
                    if ref not in binder.resolved:
                        raise ValueError(f"unknown image asset {ref!r}")
                    binder.uses[ref] += 1
                    if ref not in binder.placeholder:
                        out.append(binder.resolved[ref])
                        binder.placeholder[ref] = f"[image {len(out)}]"
                    continue
                if stripped in binder.resolved:
                    binder.uses[stripped] += 1
                    if stripped not in binder.placeholder:
                        out.append(binder.resolved[stripped])
                        binder.placeholder[stripped] = f"[image {len(out)}]"
                    continue
            elif isinstance(item, Mapping) and item.get("type") in _ASSET_PART_TYPES:
                ref = _asset_key_from_part(item)
                if ref not in binder.resolved:
                    raise ValueError(f"unknown image asset {ref!r}")
                binder.uses[ref] += 1
                if ref not in binder.placeholder:
                    out.append(binder.resolved[ref])
                    binder.placeholder[ref] = f"[image {len(out)}]"
                continue
        out.append(_explicit(item))
    if len(out) > MAX_IMAGES:
        raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(out)}")
    return out


def _lift(value: Any, found: list[str], depth: int = 0) -> Any:
    if depth > 64 or (isinstance(value, (dict, list)) and depth >= 64):
        raise ValueError("JSON nesting exceeds 64 levels")
    if isinstance(value, str):
        uri = _from_string(value, False)
        if uri is None:
            return value
        found.append(uri)
        return f"[image {len(found)}]"
    if isinstance(value, dict):
        uri = _from_part(value, False)
        if uri is not None:
            found.append(uri)
            return f"[image {len(found)}]"
        return {key: _lift(item, found, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_lift(item, found, depth + 1) for item in value]
    return value


def extract_images(state: Any, images: Any = None) -> tuple[Any, list[str]]:
    """Return ``state`` with images replaced by ``[image N]`` and the images as data URIs.

    Images from the top-level ``images`` field are numbered first, then those
    found inside the state, in reading order.
    """
    found: list[str] = []
    if images is not None:
        for item in images if isinstance(images, list) else [images]:
            found.append(_explicit(item))
    lifted = _lift(state, found)
    if len(found) > MAX_IMAGES:
        raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(found)}")
    return lifted, found


def validate_images(images: list[str]) -> list[str]:
    """Normalise a request's ``images`` list of data URIs, enforcing the limits."""
    if len(images) > MAX_IMAGES:
        raise ValueError(f"at most {MAX_IMAGES} images per request; got {len(images)}")
    return [to_data_uri(decode_data_uri(uri)) for uri in images]
