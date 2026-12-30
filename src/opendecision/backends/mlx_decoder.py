"""Offline, quantized Apple-silicon option scoring with native chat templates.

Hybrid recurrent models cannot rewind their state like a pure KV cache. Each
question therefore forks an evaluated prefix cache; no state crosses requests.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

from opendecision.backends.catalog import MODEL_SPECS
from opendecision.backends.decoder import (
    SYSTEM_PROMPT,
    TWO_WAY_MAX_TOKENS,
    TWO_WAY_PROBE_EPSILON,
    DecoderBackend,
    aggregate_group_logprobs,
    build_label_readout,
)
from opendecision.errors import BackendError
from opendecision.memory import MLX_CACHE_LIMIT_BYTES, check_memory


def common_prefix_length(rows: list[list[int]]) -> int:
    """Keep at least one suffix token, even for a single or identical prompt."""
    limit = min(map(len, rows)) - 1
    for index in range(limit):
        if any(row[index] != rows[0][index] for row in rows[1:]):
            return index
    return max(0, limit)


# Tokens per forward pass when encoding a long prompt.
PREFILL_CHUNK = 2048
# Layer interval between MLX graph flushes on >=1,024-token two-way prompts.
TWO_WAY_FLUSH_LAYERS = 4


def _is_mlx_recurrent_layer(layer: Any) -> bool:
    """True for GatedDeltaNet / SSM / ShortConv layers that must remain causal."""
    if getattr(layer, "is_linear", False):
        return True
    if hasattr(layer, "is_attention_layer") and not layer.is_attention_layer:
        return True
    return False


class MLXDecoderBackend(DecoderBackend):
    # Text before each option letter at the answer position.
    label_prefix = ""

    def __init__(
        self,
        *,
        device: str = "auto",
        precision: str | None = None,
        two_way: bool = False,
        **kwargs: Any,
    ):
        if device not in {"auto", "mps"}:
            raise BackendError("MLX checkpoints require Apple silicon: device='auto' or 'mps'.")
        if precision not in {None, "q4"}:
            raise BackendError("Pinned MLX checkpoints use precision='q4'.")
        super().__init__(device="mps", precision=None, two_way=two_way, **kwargs)
        self.precision = "q4"
        self._mx: Any = None
        self._lm: Any = None
        self._make_cache: Any = None
        self._create_ssm_mask: Any = None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata,
            "runtime": "mlx-lm",
            "prompt_format": "native-chat-template-v1",
            "thinking": False,
            "cache_strategy": (
                f"full-prompt two-way <= {TWO_WAY_MAX_TOKENS} tokens; causal prefix fallback above"
                if self.two_way
                else "fork evaluated common prefix per question"
            ),
            "question_execution": "sequential suffixes; no tensor batch claim",
            "quantization": "affine-4bit-group64",
        }

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            started = time.perf_counter()
            try:
                import mlx.core as mx
                from huggingface_hub import snapshot_download
                from mlx_lm import load
                from mlx_lm.models.base import create_ssm_mask
                from mlx_lm.models.cache import make_prompt_cache

                from opendecision.registry import DOWNLOAD_PATTERNS

                if not mx.metal.is_available():
                    raise BackendError("MLX scoring requires an available Apple Metal GPU.")
                check_memory(MODEL_SPECS[self.name])
                # Process-wide: bounds the reuse cache of freed GPU buffers.
                mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
                # Resolve locally first and pass a path: mlx-lm cannot implicitly fetch.
                path = snapshot_download(
                    self.model_id,
                    revision=self.revision,
                    local_files_only=True,
                    # Only what pull fetches; repositories may also ship code we never run.
                    allow_patterns=DOWNLOAD_PATTERNS,
                )
                model, tokenizer, config = load(
                    path, tokenizer_config={"trust_remote_code": False}, return_config=True
                )
                quant = config.get("quantization", {})
                if quant.get("bits") != 4 or quant.get("group_size") != 64:
                    raise BackendError("Checkpoint does not match the pinned Q4/group64 format.")
                readout = build_label_readout(tokenizer, self.labels, self.label_prefix)
                model.eval()
                self._lm = getattr(model, "language_model", model)
                self._mx, self._make_cache = mx, make_prompt_cache
                self._create_ssm_mask = create_ssm_mask
                self._readout = readout
                self._tokenizer, self._letter_ids = tokenizer, list(readout.primary_ids)
                if self.two_way:
                    self._verify_two_way_probe()
                self._model = model
                self.load_time_ms = (time.perf_counter() - started) * 1000
            except BackendError:
                raise
            except Exception as exc:
                raise BackendError(
                    f"Cannot load cached {self.name}: {type(exc).__name__}: {exc}. "
                    "Install opendecision[mlx], then explicitly pull the checkpoint."
                ) from exc

    def _question_text(self, question: str, options: list[str]) -> str:
        lines = [f"Question: {question}", "Options:"]
        lines.extend(f"{self.labels[i]}. {option}" for i, option in enumerate(options))
        return "\n".join(lines) + "\nAnswer with the letter of the best option."

    def _prompt_ids(self, state: str, question: str) -> list[int]:
        safe_state = self._escape(state)
        safe_question = self._escape(question)
        messages = []
        if self.template != "short":
            messages.append({"role": "system", "content": SYSTEM_PROMPT})
        messages.append({"role": "user", "content": f"Context:\n{safe_state}\n\n{safe_question}"})
        return list(
            self._tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        )

    def _prefill(self, ids: list[int], cache: Any) -> None:
        """Advance ``cache`` over ``ids`` in chunks, bounding activation memory.

        One pass over a 32k-token state would hold every layer's activations for
        all of it at once; chunks keep that to PREFILL_CHUNK tokens.
        """
        mx = self._mx
        for start in range(0, len(ids), PREFILL_CHUNK):
            hidden = self._lm.model(mx.array([ids[start : start + PREFILL_CHUNK]]), cache=cache)
            mx.eval(hidden, *[c.state for c in cache])

    def _project_last_hidden(self, hidden: Any) -> Any:
        if hasattr(self._lm, "lm_head"):
            return self._lm.lm_head(hidden)[0, -1]
        return self._lm.model.embed_tokens.as_linear(hidden)[0, -1]

    def _one_way_nocache_last_logits(self, ids: list[int]) -> Any:
        hidden = self._lm.model(self._mx.array([ids]), cache=None)[:, -1:, :]
        return self._project_last_hidden(hidden)

    def _resolve_ssm_mask(self, hidden_states: Any) -> Any:
        if self._create_ssm_mask is not None:
            return self._create_ssm_mask(hidden_states, None)
        return None

    def _two_way_last_logits(self, ids: list[int]) -> Any:
        """Walk text layers with mask=None on full attention and ssm_mask on linear layers."""
        inner = self._lm.model
        layers = getattr(inner, "pipeline_layers", None)
        if layers is None:
            layers = inner.layers
        hidden_states = inner.embed_tokens(self._mx.array([ids]))
        has_recurrent = getattr(inner, "ssm_idx", None) is not None or any(
            _is_mlx_recurrent_layer(layer) for layer in layers
        )
        ssm_mask = self._resolve_ssm_mask(hidden_states) if has_recurrent else None
        flush_periodic = len(ids) >= 1024
        for index, layer in enumerate(layers, 1):
            mask = ssm_mask if _is_mlx_recurrent_layer(layer) else None
            hidden_states = layer(hidden_states, mask=mask, cache=None)
            if flush_periodic and index % TWO_WAY_FLUSH_LAYERS == 0:
                self._mx.eval(hidden_states)
        norm = getattr(inner, "norm", None) or getattr(inner, "embedding_norm")
        return self._project_last_hidden(norm(hidden_states)[:, -1:, :])

    def _verify_two_way_probe(self) -> None:
        """Verify two-way full attention diverges from causal one-way attention at load time."""
        started = time.perf_counter()
        probe_ids = self._probe_token_ids()
        mx = self._mx
        one_way = self._one_way_nocache_last_logits(probe_ids).astype(mx.float32)
        two_way = self._two_way_last_logits(probe_ids).astype(mx.float32)
        if hasattr(mx, "max") and hasattr(mx, "abs"):
            max_diff = mx.max(mx.abs(two_way - one_way))
            mx.eval(max_diff)
            delta = float(max_diff.item() if hasattr(max_diff, "item") else max_diff)
        else:
            mx.eval(one_way, two_way)
            delta = max(
                abs(float(a) - float(b)) for a, b in zip(two_way.tolist(), one_way.tolist())
            )
        self.two_way_probe_ms = (time.perf_counter() - started) * 1000
        if not math.isfinite(delta) or delta <= TWO_WAY_PROBE_EPSILON:
            raise BackendError(
                f"Two-way attention startup probe failed for {self.name}: "
                f"bidirectional and causal last-token logits did not diverge "
                f"(max_delta={delta:.3e})."
            )

    def _last_logits(self, ids: list[int], cache: Any) -> Any:
        if len(ids) > PREFILL_CHUNK:
            head = len(ids) - ((len(ids) - 1) % PREFILL_CHUNK + 1)
            self._prefill(ids[:head], cache)
            ids = ids[head:]
        # Avoid projecting every input position to the complete vocabulary.
        hidden = self._lm.model(self._mx.array([ids]), cache=cache)[:, -1:, :]
        return self._project_last_hidden(hidden)

    def _run_group(self, state_text: str, suffixes: list[str]) -> list[list[float]]:
        mx = self._mx
        prompts = self._fit_prompts(state_text, suffixes)
        one_way_indexes = [
            index
            for index, prompt in enumerate(prompts)
            if not (self.two_way and len(prompt) <= TWO_WAY_MAX_TOKENS)
        ]
        # A single one-way question needs no fork or separate prefix invocation.
        shared = (
            common_prefix_length([prompts[index] for index in one_way_indexes])
            if len(one_way_indexes) > 1
            else 0
        )
        cache = self._make_cache(self._lm) if one_way_indexes else None
        if shared:
            self._prefill(prompts[one_way_indexes[0]][:shared], cache)
        counts = self._active_counts
        rows = []
        for index, prompt in enumerate(prompts):
            count = counts[index] if counts is not None else len(self._letter_ids)
            groups, flat_ids = self._option_token_groups(count)
            if self.two_way and len(prompt) <= TWO_WAY_MAX_TOKENS:
                logits = self._two_way_last_logits(prompt).astype(mx.float32)
            else:
                fork = copy.deepcopy(cache) if shared else self._make_cache(self._lm)
                logits = self._last_logits(prompt[shared:], fork).astype(mx.float32)
            logprobs = logits - mx.logsumexp(logits)
            selected = logprobs[mx.array(flat_ids)]
            mx.eval(selected)  # include completed GPU work in caller wall timings
            rows.append(aggregate_group_logprobs(selected.tolist(), groups))
        return rows
