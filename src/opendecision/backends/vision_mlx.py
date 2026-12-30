"""Images in the state, for the decision-trained checkpoint's vision build.

Qwen3.5 places image tokens with three-dimensional rotary positions, which only
the mlx-vlm language model implements, so this backend loads the checkpoint
once through mlx-vlm and serves text and images alike with the same prompt
contract as ``lightning``. Text-only answers match the mlx-lm path to within
0.04 in log-probability; the text-only default stays on mlx-lm, which caches a
shared state across questions and this backend does not.

Images are downscaled to at most 1.64 megapixels (1,638,400 pixels, about 1,600
image tokens) on the first pass, with an optional memory-guarded 3.28-megapixel
(3,276,800 pixels) adaptive re-read when first-pass top probability is below
``image_reread_below`` (default ``0.80``).
"""

from __future__ import annotations

import io
import math
import re
import time
from typing import Any

from opendecision import memory
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.backends.decision_mlx import NO_UNKNOWN, DecisionMLXBackend
from opendecision.backends.decoder import (
    MIN_STATE_TOKENS,
    _average_reread_logprobs,
    _softmax_probs,
    aggregate_group_logprobs,
    build_label_readout,
    decision_statement_spec,
    validate_reread_options,
)
from opendecision.backends.escaping import escape_control_tokens
from opendecision.backends.truncation import (
    resolve_truncation_mode,
    slice_state_text,
    validate_truncation_mode,
)
from opendecision.errors import BackendError, InputTooLongError
from opendecision.images import MAX_IMAGES, decode_data_uri
from opendecision.memory import MLX_CACHE_LIMIT_BYTES, RESERVE_BYTES, check_memory
from opendecision.schemas import HEAD_TAIL_MARKER, TruncationMode

MAX_IMAGE_PIXELS = 1_638_400
HIGH_RES_MAX_PIXELS = 3_276_800
# Multi-image total pixel budget across 1..8 attached images so 8-image requests
# fit within 8,192 tokens and remain strictly <= 4.50 GB peak Metal memory.
MAX_TOTAL_IMAGE_PIXELS = 3 * MAX_IMAGE_PIXELS
DEFAULT_IMAGE_REREAD_BELOW = 0.80
VISION_REREAD_MEMORY_CEILING_BYTES = 4_500_000_000
_REREAD_BASE_ACTIVATION_BYTES = 450_000_000
_REREAD_BYTES_PER_PIXEL = 190


def validate_image_reread_below(image_reread_below: float | None) -> float | None:
    """Validate and normalize ``image_reread_below``.

    ``None`` or ``0.0`` disables adaptive high-resolution image re-reading;
    active thresholds must satisfy ``0.0 < image_reread_below <= 1.0``.
    """
    if image_reread_below is None:
        return None
    if (
        isinstance(image_reread_below, bool)
        or not isinstance(image_reread_below, (int, float))
        or not math.isfinite(image_reread_below)
        or not 0.0 <= float(image_reread_below) <= 1.0
    ):
        raise ValueError("image_reread_below must be None or a finite probability in [0.0, 1.0].")
    val = float(image_reread_below)
    return None if val == 0.0 else val


class _CorruptImageError(ValueError):
    """Corrupt or unreadable image bytes, propagated as ``ValueError`` (HTTP 422)."""


def _pil(uri: str, max_pixels: int = MAX_IMAGE_PIXELS) -> Any:
    import zlib

    from PIL import Image

    bomb_err = getattr(Image, "DecompressionBombError", ValueError)
    try:
        src = Image.open(io.BytesIO(decode_data_uri(uri)))
        try:
            if hasattr(src, "load"):
                src.load()
            width, height = src.size
            pixels = int(width) * int(height)
            if pixels <= 0:
                raise ValueError("image dimensions must be positive")
            work: Any = src
            if pixels > max_pixels * 4:
                scale = math.sqrt(max_pixels / pixels)
                work = work.resize((max(1, int(width * scale)), max(1, int(height * scale))))
                pixels = work.width * work.height
            image = work.convert("RGB")
            if pixels > max_pixels:
                scale = math.sqrt(max_pixels / pixels)
                image = image.resize(
                    (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
                )
            return image
        finally:
            if hasattr(src, "close"):
                src.close()
    except (OSError, ValueError, EOFError, SyntaxError, zlib.error, bomb_err) as exc:
        raise _CorruptImageError(f"Invalid or corrupt image payload: {exc}") from exc


def _call_pil(uri: str, max_pixels: int) -> Any:
    if max_pixels == MAX_IMAGE_PIXELS:
        return _pil(uri)
    try:
        return _pil(uri, max_pixels)
    except TypeError:
        return _pil(uri)


def _native_image_pixels(uri: str, pil_obj: Any = None) -> int | None:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(decode_data_uri(uri))) as raw_img:
            width, height = raw_img.size
            return int(width) * int(height)
    except Exception:
        width = getattr(pil_obj, "width", None)
        height = getattr(pil_obj, "height", None)
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            return width * height
        return None


class VisionDecisionBackend(DecisionMLXBackend):
    supports_images = True

    def __init__(
        self,
        *,
        permutations: int = 1,
        two_way: bool = False,
        reread_below: float | None = None,
        image_reread_below: float | None = DEFAULT_IMAGE_REREAD_BELOW,
        **kwargs: Any,
    ):
        if permutations != 1:
            raise BackendError("Order averaging is not available on the vision backend.")
        if two_way:
            raise BackendError("Two-way attention is not available on the vision backend.")
        resolved_reread, _ = validate_reread_options(reread_below, kwargs.get("reread_max_tokens"))
        if resolved_reread is not None:
            raise BackendError(
                "Conditional prefill re-read is not available on the vision backend."
            )
        self.image_reread_below = validate_image_reread_below(image_reread_below)
        super().__init__(two_way=False, reread_below=None, **kwargs)
        self._processor: Any = None
        self._prepare: Any = None
        self._group_passes: int = 1
        self._group_reread_tokens: int = 0
        self._group_image_reread: int | str | None = None
        self._last_image_reread: list[int | str | None] = []
        self._last_statement_image_reread: list[int | str | None] = []

    @property
    def metadata(self) -> dict[str, Any]:
        reread_clause = (
            f"; adaptive {HIGH_RES_MAX_PIXELS}-pixel re-read below {self.image_reread_below:g}"
            if self.image_reread_below is not None
            else ""
        )
        return {
            **super().metadata,
            "runtime": "mlx-vlm",
            "cache_strategy": "none; every prompt is encoded in full",
            "images": (
                f"up to {MAX_IMAGES} per request, downscaled to {MAX_IMAGE_PIXELS} pixels"
                f"{reread_clause}"
            ),
            "image_reread_below": self.image_reread_below,
            "image_reread_max_pixels": (
                HIGH_RES_MAX_PIXELS if self.image_reread_below is not None else None
            ),
        }

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            started = time.perf_counter()
            try:
                import mlx.core as mx
                from huggingface_hub import snapshot_download
                from mlx_vlm import load
                from mlx_vlm.utils import prepare_inputs

                from opendecision.registry import DOWNLOAD_PATTERNS
            except ImportError as exc:
                raise BackendError(
                    "The vision backend needs mlx-vlm: pip install -e '.[vision]'"
                ) from exc
            try:
                if not mx.metal.is_available():
                    raise BackendError("MLX scoring requires an available Apple Metal GPU.")
                check_memory(MODEL_SPECS[self.name])
                mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
                path = snapshot_download(
                    self.model_id,
                    revision=self.revision,
                    local_files_only=True,
                    allow_patterns=DOWNLOAD_PATTERNS,
                )
                model, processor = load(path, trust_remote_code=False)
                quant = getattr(model.config, "quantization", None) or {}
                if quant and (quant.get("bits") != 4 or quant.get("group_size") != 64):
                    raise BackendError("Checkpoint does not match the pinned Q4/group64 format.")
                tokenizer = processor.tokenizer
                readout = build_label_readout(tokenizer, self.labels, self.label_prefix)
                self._mx, self._prepare, self._processor = mx, prepare_inputs, processor
                self._readout = readout
                self._tokenizer, self._letter_ids = tokenizer, list(readout.primary_ids)
                self._model = model
                self.load_time_ms = (time.perf_counter() - started) * 1000
            except BackendError:
                raise
            except Exception as exc:
                raise BackendError(
                    f"Cannot load cached {self.name}: {type(exc).__name__}: {exc}. "
                    f"Run 'opendecision pull {self.name}' first."
                ) from exc

    def _guard(self, run: Any) -> Any:
        try:
            return run()
        except (BackendError, InputTooLongError, _CorruptImageError):
            raise
        except Exception as exc:
            raise BackendError(
                f"{self.name} inference failed on {self.device}: {type(exc).__name__}. "
                "Try device='cpu', fewer permutations, or a shorter max_length."
            ) from exc

    def _escape(self, text: str) -> str:
        tokenizer = self._tokenizer if self._tokenizer is not None else self._processor
        return escape_control_tokens(tokenizer, text)

    def _fit_vision_text(
        self,
        safe_state: str,
        safe_question: str,
        n_images: int,
        limit: int,
        mode: TruncationMode,
    ) -> tuple[str, bool]:
        full_text = self._render_prompt(safe_state, safe_question, n_images)
        full_len = len(self._encode(full_text))
        if full_len <= limit:
            return full_text, False
        if mode == "error":
            raise InputTooLongError(
                f"Prompt requires {full_len} tokens before image expansion, exceeding "
                f"max_length={self.max_length} with truncation='error'."
            )
        state_ids = self._encode(safe_state)
        minimum = min(MIN_STATE_TOKENS, len(state_ids))
        empty_len = len(self._encode(self._render_prompt("", safe_question, n_images)))
        avail = limit - empty_len
        if avail < minimum or not state_ids:
            raise InputTooLongError(
                f"Prompt exceeds max_length {self.max_length} before image tokens; "
                "shorten the question/options or raise max_length."
            )
        if mode == "head_tail":
            marker_overhead = max(1, len(self._encode(HEAD_TAIL_MARKER)))
            keep = min(len(state_ids) - 1, max(2, avail - marker_overhead))
            min_keep = max(2, minimum - marker_overhead) if len(state_ids) >= 2 else minimum
        else:
            keep = min(len(state_ids) - 1, avail)
            min_keep = minimum
        while keep >= min_keep:
            shortened = slice_state_text(self._tokenizer, state_ids, keep, mode, self._escape)
            candidate = self._render_prompt(shortened, safe_question, n_images)
            overflow = len(self._encode(candidate)) - limit
            if overflow <= 0:
                return candidate, True
            keep -= max(1, overflow)
        raise InputTooLongError(
            f"Prompt exceeds max_length {self.max_length} before image tokens; "
            "shorten the question/options or raise max_length."
        )

    def _has_reread_memory_headroom(self, pass2_total_pixels: int) -> bool:
        """Confirm a ``3.28 MP`` re-read stays below ``4.50 GB`` Metal peak and host RAM reserve."""
        activation_need = _REREAD_BASE_ACTIVATION_BYTES + _REREAD_BYTES_PER_PIXEL * max(
            1, pass2_total_pixels
        )
        mx = self._mx
        active_metal = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
        if active_metal + activation_need > VISION_REREAD_MEMORY_CEILING_BYTES:
            return False
        avail = memory.available_memory_bytes("mps")
        if avail is not None and avail < activation_need + RESERVE_BYTES:
            return False
        return True

    def _forward_group_logprobs(self, inputs: dict[str, Any], count: int) -> list[float]:
        mx = self._mx
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        output = self._model(
            inputs["input_ids"],
            mask=inputs.get("attention_mask"),
            logits_to_keep=1,
            **extra,
        )
        logits = getattr(output, "logits", output)[0, -1].astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits)
        groups, flat_ids = self._option_token_groups(count)
        selected = logprobs[mx.array(flat_ids)]
        mx.eval(selected)
        return aggregate_group_logprobs(selected.tolist(), groups)

    def _score(
        self,
        state: str,
        question: str,
        images: list[str],
        count: int,
        *,
        truncation: TruncationMode | None = None,
        allow_image_reread: bool = False,
        is_score: bool = False,
    ) -> list[float]:
        mx = self._mx
        mode = (
            validate_truncation_mode(truncation)
            if truncation is not None
            else (self._active_truncation or self.truncation)
        )
        safe_state = self._escape(state)
        safe_question = self._escape(question)
        n_images = len(images)
        text, was_truncated = self._fit_vision_text(
            safe_state, safe_question, n_images, self.max_length, mode
        )
        pass1_max_pixels = (
            MAX_IMAGE_PIXELS
            if n_images <= 1
            else min(MAX_IMAGE_PIXELS, MAX_TOTAL_IMAGE_PIXELS // n_images)
        )
        pil_list = [_call_pil(uri, pass1_max_pixels) for uri in images]
        native_pixels = [
            _native_image_pixels(uri, pil_obj) for uri, pil_obj in zip(images, pil_list)
        ]
        pil_images = pil_list or None
        inputs = self._prepare(
            self._processor,
            images=pil_images,
            prompts=[text],
            image_token_index=self._model.config.image_token_index,
        )
        expanded_tokens = int(inputs["input_ids"].shape[-1])
        if expanded_tokens > self.max_length:
            if mode == "error":
                raise InputTooLongError(
                    f"Prompt with images expanded to {expanded_tokens} tokens, exceeding "
                    f"max_length={self.max_length} with truncation='error'."
                )
            image_delta = max(0, expanded_tokens - len(self._encode(text)))
            state_ids = self._encode(safe_state)
            minimum = min(MIN_STATE_TOKENS, len(state_ids))
            empty_len = len(self._encode(self._render_prompt("", safe_question, n_images)))
            target_limit = self.max_length - image_delta
            if len(state_ids) > minimum and target_limit - empty_len >= minimum:
                try:
                    text, was_truncated = self._fit_vision_text(
                        safe_state, safe_question, n_images, target_limit, mode
                    )
                except InputTooLongError:
                    pass
                else:
                    inputs = self._prepare(
                        self._processor,
                        images=pil_images,
                        prompts=[text],
                        image_token_index=self._model.config.image_token_index,
                    )
                    expanded_tokens = int(inputs["input_ids"].shape[-1])
            if expanded_tokens > self.max_length:
                raise BackendError(
                    f"Prompt with images expanded to {expanded_tokens} tokens, exceeding "
                    f"max_length={self.max_length}; shorten the state, remove images, or raise "
                    "max_length."
                )
        if was_truncated:
            self._truncated_states += 1
        self._group_truncated = was_truncated
        scores_1 = self._forward_group_logprobs(inputs, count)
        del inputs, pil_images, pil_list
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        self._group_passes = 1
        self._group_reread_tokens = 0
        self._group_image_reread = 1 if (n_images > 0 and not is_score) else None

        if n_images > 0 and allow_image_reread and self.image_reread_below is not None:
            p_1 = _softmax_probs(scores_1)
            if max(p_1) < self.image_reread_below:
                can_gain_detail = any(px is None or px > pass1_max_pixels for px in native_pixels)
                if can_gain_detail:
                    pass2_total_pixels = sum(
                        HIGH_RES_MAX_PIXELS if px is None else min(px, HIGH_RES_MAX_PIXELS)
                        for px in native_pixels
                    )
                    if not self._has_reread_memory_headroom(pass2_total_pixels):
                        self._group_image_reread = "skipped_memory"
                    else:
                        pil_images_2 = [_call_pil(uri, HIGH_RES_MAX_PIXELS) for uri in images]
                        inputs_2 = self._prepare(
                            self._processor,
                            images=pil_images_2,
                            prompts=[text],
                            image_token_index=self._model.config.image_token_index,
                        )
                        expanded_tokens_2 = int(inputs_2["input_ids"].shape[-1])
                        if expanded_tokens_2 <= self.max_length:
                            scores_2 = self._forward_group_logprobs(inputs_2, count)
                            scores_1 = _average_reread_logprobs(scores_1, scores_2)
                            self._group_passes = 2
                            self._group_reread_tokens = expanded_tokens_2
                            self._group_image_reread = 2
                        del inputs_2, pil_images_2
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()

        return scores_1

    def score_batch(self, requests: list[Any]) -> list[list[float]]:
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_states = 0
            self._last_truncated = []
            self._last_passes = []
            self._last_reread_tokens = []
            self._last_image_reread = []
            for r in requests:
                if len(r.choices) > self.max_options:
                    raise BackendError(
                        f"{self.name} scores at most {self.max_options} options per question; "
                        f"got {len(r.choices)}."
                    )

            def _run() -> list[list[float]]:
                out: list[list[float]] = []
                for r in requests:
                    is_score = bool(getattr(r, "_is_score", False))
                    out.append(
                        self._score(
                            self._escape(self._request_state_text(r)),
                            self._question_text(
                                self._escape(r.question),
                                [self._escape(c) for c in self._candidates(r)],
                            ),
                            r.images,
                            len(r.choices),
                            truncation=resolve_truncation_mode(r, self.truncation),
                            allow_image_reread=bool(r.images) and not is_score,
                            is_score=is_score,
                        )
                    )
                    self._last_truncated.append(self._group_truncated)
                    self._last_passes.append(self._group_passes)
                    self._last_reread_tokens.append(self._group_reread_tokens)
                    self._last_image_reread.append(self._group_image_reread)
                return out

            rows = self._guard(_run)
            self._warn_truncation("question and options")
            return rows

    def score_statements(self, requests: list[Any]) -> list[list[float]]:
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_states = 0
            self._last_statement_truncated = []
            self._last_statement_passes = []
            self._last_statement_reread_tokens = []
            self._last_statement_image_reread = []
            specs = [decision_statement_spec(r, self.prompt_format, self._escape) for r in requests]

            def _run() -> list[list[float]]:
                out: list[list[float]] = []
                for r, (safe_q, safe_opts, _) in zip(requests, specs):
                    out.append(
                        self._score(
                            self._escape(self._request_state_text(r)),
                            self._question_text(safe_q, safe_opts),
                            r.images,
                            len(safe_opts),
                            truncation=resolve_truncation_mode(r, self.truncation),
                            allow_image_reread=bool(r.images),
                            is_score=False,
                        )
                    )
                    self._last_statement_truncated.append(self._group_truncated)
                    self._last_statement_passes.append(self._group_passes)
                    self._last_statement_reread_tokens.append(self._group_reread_tokens)
                    self._last_statement_image_reread.append(self._group_image_reread)
                return out

            rows = self._guard(_run)
            self._warn_truncation("statements")
            return [
                [row[0], NO_UNKNOWN, row[1]] if true_first else [row[1], NO_UNKNOWN, row[0]]
                for row, (_, _, true_first) in zip(rows, specs)
            ]

    def score_mixed(
        self,
        decisions: list[Any],
        statements: list[Any],
    ) -> tuple[list[list[float]], list[list[float]]]:
        if not decisions and not statements:
            return [], []
        with self._lock:
            self._truncated_states = 0
            if decisions:
                d_rows = self.score_batch(decisions)
                d_trunc = self._truncated_states
            else:
                self._last_truncated = []
                self._last_passes = []
                self._last_reread_tokens = []
                self._last_image_reread = []
                d_rows = []
                d_trunc = 0
            if statements:
                s_rows = self.score_statements(statements)
                s_trunc = self._truncated_states
            else:
                self._last_statement_truncated = []
                self._last_statement_passes = []
                self._last_statement_reread_tokens = []
                self._last_statement_image_reread = []
                s_rows = []
                s_trunc = 0
            self._truncated_states = d_trunc + s_trunc
            return d_rows, s_rows

    @staticmethod
    def _locate_prompt_text(safe_state: str, safe_target: str) -> str:
        return (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            f"record: {safe_state}\nLocate {safe_target}. Output its bounding box as JSON: "
            '{"bbox_2d": [x1, y1, x2, y2]}.<|im_end|>\n'
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def _fit_locate_prompt(
        self,
        safe_state: str,
        safe_target: str,
        limit: int,
        mode: TruncationMode,
    ) -> tuple[str, bool]:
        full_text = self._locate_prompt_text(safe_state, safe_target)
        full_len = len(self._encode(full_text))
        if full_len <= limit:
            return full_text, False
        if mode == "error":
            raise InputTooLongError(
                f"Locate prompt requires {full_len} tokens (budget {limit} with "
                f"{BOX_MAX_TOKENS} generation tokens, max_length={self.max_length}) "
                "with truncation='error'."
            )
        state_ids = self._encode(safe_state)
        minimum = min(MIN_STATE_TOKENS, len(state_ids))
        empty_len = len(self._encode(self._locate_prompt_text("", safe_target)))
        avail = limit - empty_len
        if avail < minimum or not state_ids:
            raise InputTooLongError(
                f"Locate target exceeds max_length={self.max_length} budget "
                f"({limit} prompt tokens)."
            )
        if mode == "head_tail":
            marker_overhead = max(1, len(self._encode(HEAD_TAIL_MARKER)))
            keep = min(len(state_ids) - 1, max(2, avail - marker_overhead))
            min_keep = max(2, minimum - marker_overhead) if len(state_ids) >= 2 else minimum
        else:
            keep = min(len(state_ids) - 1, avail)
            min_keep = minimum
        while keep >= min_keep:
            shortened = slice_state_text(self._tokenizer, state_ids, keep, mode, self._escape)
            candidate = self._locate_prompt_text(shortened, safe_target)
            overflow = len(self._encode(candidate)) - limit
            if overflow <= 0:
                return candidate, True
            keep -= max(1, overflow)
        raise InputTooLongError(
            f"Locate target exceeds max_length={self.max_length} budget ({limit} prompt tokens)."
        )

    def locate(
        self,
        state: str,
        target: str,
        image: str,
        *,
        truncation: str | None = None,
    ) -> tuple[list[float] | None, tuple[int, int], int]:
        """The box around ``target`` in ``image``, the image's size, and tokens written.

        The box is ``[left, top, right, bottom]`` as fractions of the image.

        Unlike every other question this one generates text: the model writes
        the box as JSON in Qwen's 0-1000 grid, which is parsed and normalised.
        ``None`` means the answer held no usable box.
        """
        import zlib

        from mlx_vlm import generate
        from PIL import Image

        mode = validate_truncation_mode(truncation) if truncation is not None else self.truncation
        bomb_err = getattr(Image, "DecompressionBombError", ValueError)
        try:
            opened = Image.open(io.BytesIO(decode_data_uri(image)))
            try:
                if hasattr(opened, "load"):
                    opened.load()
                size = opened.size
            finally:
                if hasattr(opened, "close"):
                    opened.close()
            pil_image = _pil(image)
        except _CorruptImageError:
            raise
        except (OSError, ValueError, EOFError, SyntaxError, zlib.error, bomb_err) as exc:
            raise _CorruptImageError(f"Invalid or corrupt image payload: {exc}") from exc

        with self._lock:
            self.load()
            prompt_budget = self.max_length - BOX_MAX_TOKENS
            if prompt_budget < 1:
                raise InputTooLongError(
                    f"max_length={self.max_length} cannot reserve {BOX_MAX_TOKENS} tokens "
                    "for box generation."
                )
            safe_state = self._escape(state)
            safe_target = self._escape(target)
            prompt, was_truncated = self._fit_locate_prompt(
                safe_state, safe_target, prompt_budget, mode
            )
            img_tok_idx = getattr(getattr(self._model, "config", None), "image_token_index", None)
            if self._prepare is not None and img_tok_idx is not None:
                prepared = self._prepare(
                    self._processor,
                    images=[pil_image],
                    prompts=[prompt],
                    image_token_index=img_tok_idx,
                )
                expanded_tokens = int(prepared["input_ids"].shape[-1])
                del prepared
                if expanded_tokens > prompt_budget:
                    if mode == "error":
                        raise InputTooLongError(
                            f"Locate prompt with image expanded to {expanded_tokens} tokens "
                            f"(budget {prompt_budget} with {BOX_MAX_TOKENS} generation tokens, "
                            f"max_length={self.max_length}) with truncation='error'."
                        )
                    image_delta = max(0, expanded_tokens - len(self._encode(prompt)))
                    state_ids = self._encode(safe_state)
                    minimum = min(MIN_STATE_TOKENS, len(state_ids))
                    empty_len = len(self._encode(self._locate_prompt_text("", safe_target)))
                    target_limit = prompt_budget - image_delta
                    if len(state_ids) > minimum and target_limit - empty_len >= minimum:
                        prompt, was_truncated = self._fit_locate_prompt(
                            safe_state, safe_target, target_limit, mode
                        )
                        prepared_2 = self._prepare(
                            self._processor,
                            images=[pil_image],
                            prompts=[prompt],
                            image_token_index=img_tok_idx,
                        )
                        expanded_tokens = int(prepared_2["input_ids"].shape[-1])
                        del prepared_2
                    if expanded_tokens > prompt_budget:
                        raise InputTooLongError(
                            f"Locate prompt with image expanded to {expanded_tokens} tokens, "
                            f"exceeding prompt budget {prompt_budget} "
                            f"(max_length={self.max_length}); shorten target or raise max_length."
                        )
            self._truncated_states = 1 if was_truncated else 0
            self._warn_truncation("locate target")
            result = self._guard(
                lambda: generate(
                    self._model,
                    self._processor,
                    prompt,
                    image=[pil_image],
                    max_tokens=BOX_MAX_TOKENS,
                    temperature=0.0,
                    verbose=False,
                )
            )
            tokens = int(getattr(result, "generation_tokens", 0))
            return parse_box(getattr(result, "text", "")), size, tokens


BOX_MAX_TOKENS = 48


def parse_box(text: str) -> list[float] | None:
    """Four numbers on Qwen's 0-1000 grid as ordered, clamped fractions, or None."""
    number = r"\s*(-?\d+(?:\.\d+)?)\s*"
    match = re.search(r"\[" + ",".join([number] * 4) + r"\]", text)
    if match is None:
        return None
    numbers = [float(n) for n in match.groups()]
    x1, y1, x2, y2 = (min(max(n / 1000, 0.0), 1.0) for n in numbers)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]
