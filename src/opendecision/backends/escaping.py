"""Control-token escaping for user-supplied decision fields.

Chat, vision, reasoning, and tool templates demarcate model turns with special
and added tokens such as ``<|im_end|>``, ``<|im_start|>``, ``<|image_pad|>``,
and ``<think>``. Passing untrusted text straight to a tokenizer or
``apply_chat_template`` lets literal delimiter spellings forge role boundaries,
inject synthetic vision placeholder slots, or prefill assistant output.

Global ``<``/``>`` escaping corrupts ordinary operators, generics, and markup
(``a < b``, ``Vec<T>``, ``<p>hello</p>``), while stripping matched tokens allows
nested reconstruction (``<|im_<|im_end|>end|>``). Instead, this module collects
every control-token spelling from the loaded tokenizer (unwrapping ``mlx_lm``
wrappers and ``mlx_vlm`` processors) together with standard ChatML/Qwen/LFM
delimiters, compiles a cached character-trie regex ordered longest-match-first,
and replaces ``<`` and ``>`` with the literal 6-character escapes ``\\u003c``
and ``\\u003e`` only inside matched control tokens.
"""

from __future__ import annotations

import functools
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable

# Literal 6-character escape sequences (len == 6), never decoded "<" or ">".
ESCAPED_LT = r"\u003c"
ESCAPED_GT = r"\u003e"
ESCAPED_LB = r"\u005b"
ESCAPED_RB = r"\u005d"

DEFAULT_CONTROL_TOKENS: frozenset[str] = frozenset(
    {
        # ChatML / sequence boundaries
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|startoftext|>",
        "<|pad|>",
        "<|padding|>",
        "<bos>",
        "<eos>",
        "<pad>",
        "<unk>",
        "<mask>",
        "<s>",
        "</s>",
        "<start_of_turn>",
        "<end_of_turn>",
        # Vision / multimodal placeholders and grounding delimiters
        "<|vision_start|>",
        "<|vision_end|>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|image_split|>",
        "<|img_thumbnail|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|quad_start|>",
        "<|quad_end|>",
        # Audio / TTS placeholders (Qwen3.5 / LFM2.5)
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
        "<tts_pad>",
        "<tts_text_bos>",
        "<tts_text_eod>",
        "<tts_text_bos_single>",
        # Reasoning / CoT / modality blocks
        "<think>",
        "</think>",
        "<|cot_start|>",
        "<|cot_end|>",
        "<|review_start|>",
        "<|review_end|>",
        "<|text_start|>",
        "<|text_end|>",
        "<|mixed_start|>",
        "<|mixed_end|>",
        # Tool calling & FIM delimiters
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|tool_call_start|>",
        "<|tool_call_end|>",
        "<|tool_list_start|>",
        "<|tool_list_end|>",
        "<|tool_response_start|>",
        "<|tool_response_end|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_pad|>",
        "<|fim_pre|>",
        "<|fim_mid|>",
        "<|fim_suf|>",
        "<|repo_name|>",
        "<|file_sep|>",
        "<|file_start|>",
        "<|file_end|>",
    }
)

_OPERATOR_CHARS = frozenset("<>=-!|&+*/%^~")
_NATIVE_TOKENIZER_ATTRS = (
    "added_tokens_decoder",
    "all_special_tokens",
    "get_added_tokens_decoder",
)


def _has_native_attr(obj: Any, name: str) -> bool:
    instance_dict = getattr(obj, "__dict__", None)
    if isinstance(instance_dict, dict) and name in instance_dict:
        return True
    return any(name in cls.__dict__ for cls in type(obj).__mro__)


def _iter_tokenizer_layers(tokenizer: Any) -> list[Any]:
    """Return ``tokenizer`` and any wrapped ``.tokenizer`` / ``._tokenizer`` layers."""
    if tokenizer is None:
        return []
    layers: list[Any] = []
    seen: set[int] = set()
    queue: list[Any] = [tokenizer]
    while queue and len(layers) < 8:
        current = queue.pop(0)
        if current is None or isinstance(current, (str, bytes, int, float, bool)):
            continue
        ident = id(current)
        if ident in seen:
            continue
        seen.add(ident)
        layers.append(current)
        instance_dict = getattr(current, "__dict__", None)
        for attr in ("tokenizer", "_tokenizer"):
            child = (
                instance_dict[attr]
                if isinstance(instance_dict, dict) and attr in instance_dict
                else getattr(current, attr, None)
            )
            if child is not None and id(child) not in seen:
                queue.append(child)
    return layers


def unwrap_tokenizer(tokenizer: Any) -> Any:
    """Unwrap ``mlx_vlm`` processors and ``mlx_lm`` ``TokenizerWrapper`` objects."""
    if tokenizer is None:
        return None
    current = tokenizer
    seen: set[int] = set()
    for _ in range(6):
        ident = id(current)
        if ident in seen:
            break
        seen.add(ident)
        if any(_has_native_attr(current, attr) for attr in _NATIVE_TOKENIZER_ATTRS):
            return current
        instance_dict = getattr(current, "__dict__", None)
        nxt = None
        for attr in ("tokenizer", "_tokenizer"):
            candidate = (
                instance_dict[attr]
                if isinstance(instance_dict, dict) and attr in instance_dict
                else getattr(current, attr, None)
            )
            if candidate is not None and id(candidate) not in seen:
                nxt = candidate
                break
        if nxt is None:
            break
        current = nxt
    return current


def _is_control_token(token: str, *, is_special: bool) -> bool:
    """True when ``token`` is a special/control delimiter rather than normal vocab.

    Some checkpoints place ordinary BPE vocabulary patches in
    ``added_tokens_decoder`` with ``special=False`` (for example ``'Mathias'``
    and ``'python'`` in LFM2.5, or multi-space indentation runs in ModernBERT).
    Those are excluded so normal text and token-ID verification stay exact.
    """
    if not isinstance(token, str) or len(token) < 3 or token.isspace():
        return False
    if "<" in token or ">" in token:
        if all(ch in _OPERATOR_CHARS for ch in token):
            return False
        if is_special:
            return True
        return token.startswith("<") and token.endswith(">")
    return bool(is_special and not token.isalnum())


def _escape_token_literal(token: str) -> str:
    if "<" in token or ">" in token:
        return token.replace("<", ESCAPED_LT).replace(">", ESCAPED_GT)
    if "[" in token or "]" in token:
        return token.replace("[", ESCAPED_LB).replace("]", ESCAPED_RB)
    return f"\\u{ord(token[0]):04x}{token[1:]}"


def _unpack_token_entry(entry: Any, *, default_special: bool) -> list[tuple[str, bool]]:
    if entry is None:
        return []
    if isinstance(entry, str):
        return [(entry, default_special)]
    if hasattr(entry, "content"):
        content = getattr(entry, "content", None)
        special = bool(getattr(entry, "special", default_special))
        return [(content, special)] if isinstance(content, str) else []
    if isinstance(entry, dict):
        if "content" in entry and isinstance(entry["content"], str):
            return [(entry["content"], bool(entry.get("special", default_special)))]
        out: list[tuple[str, bool]] = []
        for value in entry.values():
            out.extend(_unpack_token_entry(value, default_special=default_special))
        return out
    if isinstance(entry, (list, tuple, set, frozenset)):
        out = []
        for item in entry:
            out.extend(_unpack_token_entry(item, default_special=default_special))
        return out
    return []


def _decoder_mapping(layer: Any) -> dict[Any, Any] | None:
    if _has_native_attr(layer, "added_tokens_decoder"):
        mapping = getattr(layer, "added_tokens_decoder", None)
        if isinstance(mapping, dict):
            return mapping
    getter = getattr(layer, "get_added_tokens_decoder", None)
    if callable(getter) and _has_native_attr(layer, "get_added_tokens_decoder"):
        try:
            mapping = getter()
        except Exception:
            return None
        if isinstance(mapping, dict):
            return mapping
    return None


def collect_control_tokens(tokenizer: Any = None) -> frozenset[str]:
    """Collect control/special token spellings from ``tokenizer`` and built-in defaults."""
    tokens: set[str] = set(DEFAULT_CONTROL_TOKENS)
    for layer in _iter_tokenizer_layers(tokenizer):
        decoder_map = _decoder_mapping(layer)
        if decoder_map:
            for entry in decoder_map.values():
                for content, special in _unpack_token_entry(entry, default_special=False):
                    if _is_control_token(content, is_special=special or content in tokens):
                        tokens.add(content)

        for attr in (
            "all_special_tokens",
            "additional_special_tokens",
            "extra_special_tokens",
            "special_tokens_map",
            "special_tokens_map_extended",
            "bos_token",
            "eos_token",
            "cls_token",
            "sep_token",
            "pad_token",
            "unk_token",
            "mask_token",
        ):
            if not _has_native_attr(layer, attr):
                continue
            value = getattr(layer, attr, None)
            for content, _ in _unpack_token_entry(value, default_special=True):
                if _is_control_token(content, is_special=True):
                    tokens.add(content)

        if _has_native_attr(layer, "added_tokens_encoder"):
            encoder_map = getattr(layer, "added_tokens_encoder", None)
            if isinstance(encoder_map, dict):
                for content in encoder_map:
                    if isinstance(content, str) and _is_control_token(
                        content, is_special=content in tokens
                    ):
                        tokens.add(content)
    return frozenset(tokens)


def _build_trie_regex(tokens: frozenset[str]) -> re.Pattern[str]:
    """Compile a character-trie regex that prefers the longest matching token.

    A flat 500-branch alternation backtracks across every branch on each ``<`` in
    HTML or code; a prefix trie rejects ``<p>`` or ``a < b`` on the second
    character while greedy optional continuations preserve longest-match-first
    ordering whenever one token is a prefix of another.
    """
    trie: dict[str, Any] = {}
    for token in sorted(tokens, key=lambda s: (-len(s), s)):
        node = trie
        for ch in token:
            node = node.setdefault(ch, {})
        node[""] = True

    def render(node: dict[str, Any]) -> str:
        has_end = "" in node
        children = [key for key in node if key != ""]
        if not children:
            return ""
        if len(children) == 1 and not has_end:
            ch = children[0]
            return re.escape(ch) + render(node[ch])
        parts = [re.escape(ch) + render(node[ch]) for ch in sorted(children)]
        alt = parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"
        return f"(?:{alt})?" if has_end else alt

    return re.compile(render(trie))


@dataclass(frozen=True)
class _EscapePlan:
    tokens: frozenset[str]
    pattern: re.Pattern[str]
    trigger_chars: tuple[str, ...]
    replacements: dict[str, str]

    def escape(self, text: str) -> str:
        if not text:
            return text
        triggers = self.trigger_chars
        if len(triggers) == 1:
            if triggers[0] not in text:
                return text
        elif not any(ch in text for ch in triggers):
            return text
        replacements = self.replacements
        return self.pattern.sub(lambda match: replacements[match.group(0)], text)


@functools.lru_cache(maxsize=64)
def _compile_plan_for_tokens(tokens: frozenset[str]) -> _EscapePlan:
    replacements = {token: _escape_token_literal(token) for token in tokens}
    triggers = tuple(sorted({token[0] for token in tokens if token}))
    return _EscapePlan(
        tokens=tokens,
        pattern=_build_trie_regex(tokens),
        trigger_chars=triggers,
        replacements=replacements,
    )


_CACHE_LOCK = threading.Lock()
_STRONG_CACHE_LIMIT = 16
_TOKENIZER_PLAN_CACHE: dict[int, tuple[weakref.ReferenceType[Any], _EscapePlan]] = {}
_STRONG_PLAN_CACHE: OrderedDict[int, tuple[Any, _EscapePlan]] = OrderedDict()
_TOKENIZER_IDS_CACHE: dict[int, tuple[weakref.ReferenceType[Any], frozenset[int]]] = {}
_STRONG_IDS_CACHE: OrderedDict[int, tuple[Any, frozenset[int]]] = OrderedDict()


def _evict_plan(key: int) -> Any:
    def _callback(_ref: Any) -> None:
        with _CACHE_LOCK:
            _TOKENIZER_PLAN_CACHE.pop(key, None)

    return _callback


def _evict_ids(key: int) -> Any:
    def _callback(_ref: Any) -> None:
        with _CACHE_LOCK:
            _TOKENIZER_IDS_CACHE.pop(key, None)

    return _callback


def _plan_for(tokenizer: Any) -> _EscapePlan:
    if tokenizer is None:
        return _compile_plan_for_tokens(DEFAULT_CONTROL_TOKENS)
    key = id(tokenizer)
    cached = _TOKENIZER_PLAN_CACHE.get(key)
    if cached is not None and cached[0]() is tokenizer:
        return cached[1]
    strong = _STRONG_PLAN_CACHE.get(key)
    if strong is not None and strong[0] is tokenizer:
        return strong[1]
    tokens = collect_control_tokens(tokenizer)
    plan = _compile_plan_for_tokens(tokens)
    try:
        ref = weakref.ref(tokenizer, _evict_plan(key))
    except TypeError:
        with _CACHE_LOCK:
            _STRONG_PLAN_CACHE[key] = (tokenizer, plan)
            _STRONG_PLAN_CACHE.move_to_end(key)
            while len(_STRONG_PLAN_CACHE) > _STRONG_CACHE_LIMIT:
                _STRONG_PLAN_CACHE.popitem(last=False)
        return plan
    with _CACHE_LOCK:
        _TOKENIZER_PLAN_CACHE[key] = (ref, plan)
    return plan


def compile_control_token_regex(tokenizer: Any = None) -> re.Pattern[str]:
    """Return the cached longest-match-first regex for ``tokenizer`` or a token set."""
    if isinstance(tokenizer, (set, frozenset, list, tuple)):
        tokens = frozenset(t for t in tokenizer if isinstance(t, str) and t)
        if not tokens:
            tokens = DEFAULT_CONTROL_TOKENS
        return _compile_plan_for_tokens(tokens).pattern
    return _plan_for(tokenizer).pattern


def escape_control_tokens(tokenizer: Any, text: str) -> str:
    """Escape matched special/control tokens in ``text`` using literal ``\\u003c``/``\\u003e``."""
    return _plan_for(tokenizer).escape(text)


def collect_control_token_ids(tokenizer: Any) -> frozenset[int]:
    """Return all special/control token IDs recognised by ``tokenizer``."""
    if tokenizer is None:
        return frozenset()
    key = id(tokenizer)
    cached = _TOKENIZER_IDS_CACHE.get(key)
    if cached is not None and cached[0]() is tokenizer:
        return cached[1]
    strong = _STRONG_IDS_CACHE.get(key)
    if strong is not None and strong[0] is tokenizer:
        return strong[1]

    control_tokens = collect_control_tokens(tokenizer)
    ids: set[int] = set()
    for layer in _iter_tokenizer_layers(tokenizer):
        if _has_native_attr(layer, "all_special_ids"):
            special_ids = getattr(layer, "all_special_ids", None)
            if isinstance(special_ids, Iterable):
                for tid in special_ids:
                    if isinstance(tid, int) and not isinstance(tid, bool):
                        ids.add(tid)

        decoder_map = _decoder_mapping(layer)
        if decoder_map:
            for raw_id, entry in decoder_map.items():
                try:
                    tid = int(raw_id)
                except (TypeError, ValueError):
                    continue
                for content, special in _unpack_token_entry(entry, default_special=False):
                    if content in control_tokens or _is_control_token(content, is_special=special):
                        ids.add(tid)

        for dict_attr in ("added_tokens_encoder", "vocabulary", "vocab"):
            if not _has_native_attr(layer, dict_attr):
                continue
            mapping = getattr(layer, dict_attr, None)
            if isinstance(mapping, dict):
                for token in control_tokens:
                    tid = mapping.get(token)
                    if isinstance(tid, int) and not isinstance(tid, bool):
                        ids.add(tid)

        converter = getattr(layer, "convert_tokens_to_ids", None)
        if callable(converter) and _has_native_attr(layer, "convert_tokens_to_ids"):
            unk_id = getattr(layer, "unk_token_id", None)
            unk_token = getattr(layer, "unk_token", None)
            for token in control_tokens:
                try:
                    tid = converter(token)
                except Exception:
                    continue
                if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0:
                    continue
                if unk_id is not None and tid == unk_id and token != unk_token:
                    continue
                ids.add(tid)

        token_to_id = getattr(layer, "token_to_id", None)
        if callable(token_to_id) and _has_native_attr(layer, "token_to_id"):
            for token in control_tokens:
                try:
                    tid = token_to_id(token)
                except Exception:
                    continue
                if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                    ids.add(tid)

    result = frozenset(ids)
    try:
        ref = weakref.ref(tokenizer, _evict_ids(key))
    except TypeError:
        with _CACHE_LOCK:
            _STRONG_IDS_CACHE[key] = (tokenizer, result)
            _STRONG_IDS_CACHE.move_to_end(key)
            while len(_STRONG_IDS_CACHE) > _STRONG_CACHE_LIMIT:
                _STRONG_IDS_CACHE.popitem(last=False)
        return result
    with _CACHE_LOCK:
        _TOKENIZER_IDS_CACHE[key] = (ref, result)
    return result


def _encode_without_special_tokens(tokenizer: Any, text: str) -> list[int]:
    for layer in _iter_tokenizer_layers(tokenizer):
        encode = getattr(layer, "encode", None)
        if not callable(encode):
            continue
        try:
            encoded = encode(text, add_special_tokens=False)
        except TypeError:
            encoded = encode(text)
        if hasattr(encoded, "ids"):
            return [int(tid) for tid in encoded.ids]
        return list(encoded)
    raise TypeError(f"Tokenizer {type(tokenizer).__name__!r} has no callable encode() method.")


def find_special_token_ids(tokenizer: Any, text: str) -> list[int]:
    """Return any special/control token IDs emitted by ``encode(text, add_special_tokens=False)``."""
    control_ids = collect_control_token_ids(tokenizer)
    if not control_ids:
        return []
    encoded = _encode_without_special_tokens(tokenizer, text)
    return [tid for tid in encoded if tid in control_ids]


find_unencoded_special_token_ids = find_special_token_ids


def assert_no_special_token_ids(tokenizer: Any, text: str) -> None:
    """Verify encoding ``text`` with ``add_special_tokens=False`` yields 0 special/control IDs."""
    found = find_special_token_ids(tokenizer, text)
    if found:
        raise ValueError(f"Encoded text produced {len(found)} special/control token ID(s): {found}")
