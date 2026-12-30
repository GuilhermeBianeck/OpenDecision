"""Images in the state, for the decision-trained checkpoint's vision build.

Qwen3.5 places image tokens with three-dimensional rotary positions, which only
the mlx-vlm language model implements, so this backend loads the checkpoint
once through mlx-vlm and serves text and images alike with the same prompt
contract as ``lightning``. Text-only answers match the mlx-lm path to within
0.04 in log-probability; the text-only default stays on mlx-lm, which caches a
shared state across questions and this backend does not.

Images are downscaled to at most one megapixel, about 1,024 image tokens each.
"""

from __future__ import annotations

import io
import math
import re
import time
from typing import Any

from opendecision.backends.catalog import MODEL_SPECS
from opendecision.backends.decision_mlx import NO_UNKNOWN, DecisionMLXBackend
from opendecision.backends.decoder import (
    aggregate_group_logprobs,
    build_label_readout,
    decision_statement_spec,
)
from opendecision.backends.escaping import escape_control_tokens
from opendecision.errors import BackendError
from opendecision.images import decode_data_uri
from opendecision.memory import MLX_CACHE_LIMIT_BYTES, check_memory

MAX_IMAGE_PIXELS = 1 << 20


def _pil(uri: str) -> Any:
    from PIL import Image

    image = Image.open(io.BytesIO(decode_data_uri(uri)))
    image = image.convert("RGB")
    pixels = image.width * image.height
    if pixels > MAX_IMAGE_PIXELS:
        scale = math.sqrt(MAX_IMAGE_PIXELS / pixels)
        image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
    return image


class VisionDecisionBackend(DecisionMLXBackend):
    supports_images = True

    def __init__(self, *, permutations: int = 1, two_way: bool = False, **kwargs: Any):
        if permutations != 1:
            raise BackendError("Order averaging is not available on the vision backend.")
        if two_way:
            raise BackendError("Two-way attention is not available on the vision backend.")
        super().__init__(two_way=False, **kwargs)
        self._processor: Any = None
        self._prepare: Any = None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata,
            "runtime": "mlx-vlm",
            "cache_strategy": "none; every prompt is encoded in full",
            "images": f"up to 4 per request, downscaled to {MAX_IMAGE_PIXELS} pixels",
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

    def _escape(self, text: str) -> str:
        tokenizer = self._tokenizer if self._tokenizer is not None else self._processor
        return escape_control_tokens(tokenizer, text)

    def _score(self, state: str, question: str, images: list[str], count: int) -> list[float]:
        mx = self._mx
        text = self._render_prompt(self._escape(state), self._escape(question), len(images))
        if len(self._encode(text)) > self.max_length:
            raise BackendError(
                f"Prompt exceeds max_length {self.max_length} before image tokens; "
                "shorten the state or raise max_length."
            )
        inputs = self._prepare(
            self._processor,
            images=[_pil(uri) for uri in images] or None,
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

    def score_batch(self, requests: list[Any]) -> list[list[float]]:
        if not requests:
            return []
        with self._lock:
            self.load()
            for r in requests:
                if len(r.choices) > self.max_options:
                    raise BackendError(
                        f"{self.name} scores at most {self.max_options} options per question; "
                        f"got {len(r.choices)}."
                    )
            return self._guard(
                lambda: [
                    self._score(
                        self._escape(self._request_state_text(r)),
                        self._question_text(
                            self._escape(r.question),
                            [self._escape(c) for c in self._candidates(r)],
                        ),
                        r.images,
                        len(r.choices),
                    )
                    for r in requests
                ]
            )

    def score_statements(self, requests: list[Any]) -> list[list[float]]:
        if not requests:
            return []
        with self._lock:
            self.load()
            specs = [decision_statement_spec(r, self.prompt_format, self._escape) for r in requests]
            rows = self._guard(
                lambda: [
                    self._score(
                        self._escape(self._request_state_text(r)),
                        self._question_text(safe_q, safe_opts),
                        r.images,
                        len(safe_opts),
                    )
                    for r, (safe_q, safe_opts, _) in zip(requests, specs)
                ]
            )
            return [
                [row[0], NO_UNKNOWN, row[1]] if true_first else [row[1], NO_UNKNOWN, row[0]]
                for row, (_, _, true_first) in zip(rows, specs)
            ]

    def score_mixed(
        self,
        decisions: list[Any],
        statements: list[Any],
    ) -> tuple[list[list[float]], list[list[float]]]:
        return self.score_batch(decisions), self.score_statements(statements)

    def locate(
        self, state: str, target: str, image: str
    ) -> tuple[list[float] | None, tuple[int, int], int]:
        """The box around ``target`` in ``image``, the image's size, and tokens written.

        The box is ``[left, top, right, bottom]`` as fractions of the image.

        Unlike every other question this one generates text: the model writes
        the box as JSON in Qwen's 0-1000 grid, which is parsed and normalised.
        ``None`` means the answer held no usable box.
        """
        from mlx_vlm import generate
        from PIL import Image

        size = Image.open(io.BytesIO(decode_data_uri(image))).size
        with self._lock:
            self.load()
            safe_state = self._escape(state)
            safe_target = self._escape(target)
            prompt = (
                "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                f"record: {safe_state}\nLocate {safe_target}. Output its bounding box as JSON: "
                '{"bbox_2d": [x1, y1, x2, y2]}.<|im_end|>\n'
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            result = self._guard(
                lambda: generate(
                    self._model,
                    self._processor,
                    prompt,
                    image=[_pil(image)],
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
