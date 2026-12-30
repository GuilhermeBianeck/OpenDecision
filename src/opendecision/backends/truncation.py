"""Dependency-free state truncation helpers shared across all model backends."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from opendecision.errors import BackendError
from opendecision.schemas import HEAD_TAIL_MARKER, TRUNCATION_MODES, TruncationMode


def validate_truncation_mode(
    mode: Any,
    *,
    error_cls: type[Exception] = BackendError,
) -> TruncationMode:
    """Validate that ``mode`` is one of ``('head_tail', 'prefix', 'error')``."""
    if mode not in TRUNCATION_MODES:
        raise error_cls(f"truncation must be one of {TRUNCATION_MODES}, got {mode!r}.")
    return mode


def resolve_truncation_mode(
    request: Any,
    default_mode: TruncationMode,
) -> TruncationMode:
    """Return ``request.truncation`` when explicitly set, else ``default_mode``."""
    req_mode = getattr(request, "truncation", None)
    if req_mode is None:
        return default_mode
    return validate_truncation_mode(req_mode)


def decode_token_ids(tokenizer: Any, ids: Sequence[Any]) -> str:
    """Decode ``ids`` without dropping special tokens or mutating whitespace."""
    decode = getattr(tokenizer, "decode", None)
    if callable(decode):
        seq = list(ids)
        try:
            return str(decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        except TypeError:
            try:
                return str(decode(seq, skip_special_tokens=False))
            except TypeError:
                return str(decode(seq))
    return "".join(chr(int(tid)) for tid in ids)


def slice_state_text(
    tokenizer: Any,
    state_ids: Sequence[Any],
    budget: int,
    mode: TruncationMode,
    escape_fn: Callable[[str], str],
) -> str:
    """Decode a truncated ``prefix`` or ``head_tail`` slice and re-escape control tokens."""
    if budget >= len(state_ids):
        return escape_fn(decode_token_ids(tokenizer, state_ids))
    if mode == "prefix" or budget <= 1 or len(state_ids) <= 1:
        return escape_fn(decode_token_ids(tokenizer, state_ids[: max(0, budget)]))
    head_count = budget // 2
    tail_count = budget - head_count
    head_text = decode_token_ids(tokenizer, state_ids[:head_count])
    tail_text = decode_token_ids(tokenizer, state_ids[len(state_ids) - tail_count :])
    return escape_fn(f"{head_text}{HEAD_TAIL_MARKER}{tail_text}")
