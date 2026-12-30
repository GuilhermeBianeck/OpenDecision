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
    DEFAULT_ORDER_CUTOFF,
    DEFAULT_REREAD_MAX_TOKENS,
    HEADER_READ_AGAIN,
    SYSTEM_PROMPT,
    TWO_WAY_MAX_TOKENS,
    TWO_WAY_PROBE_EPSILON,
    DecoderBackend,
    OrderAveraging,
    _average_reread_logprobs,
    _build_backend_label_readout,
    _softmax_probs,
    _top2_margin,
    aggregate_group_logprobs,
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
        permutations: OrderAveraging = 1,
        order_cutoff: float | None = DEFAULT_ORDER_CUTOFF,
        two_way: bool = False,
        reread_below: float | None = None,
        reread_max_tokens: int | None = DEFAULT_REREAD_MAX_TOKENS,
        **kwargs: Any,
    ):
        if device not in {"auto", "mps"}:
            raise BackendError("MLX checkpoints require Apple silicon: device='auto' or 'mps'.")
        if precision not in {None, "q4"}:
            raise BackendError("Pinned MLX checkpoints use precision='q4'.")
        super().__init__(
            device="mps",
            precision=None,
            permutations=permutations,
            order_cutoff=order_cutoff,
            two_way=two_way,
            reread_below=reread_below,
            reread_max_tokens=reread_max_tokens,
            **kwargs,
        )
        self.precision = "q4"
        self._mx: Any = None
        self._lm: Any = None
        self._make_cache: Any = None
        self._create_ssm_mask: Any = None
        self._last_mlx_cache: Any = None
        self._last_mlx_shared: int = 0
        self._last_mlx_shared_head: list[int] = []
        self._last_mlx_use_two_way: bool = False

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
                readout = _build_backend_label_readout(
                    tokenizer,
                    self.labels,
                    self.label_prefix,
                    allow_saif_fallback=self._default_saif_labels,
                )
                model.eval()
                self.labels = readout.labels
                self.max_options = len(self.labels)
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

    def _prompt_ids(self, state: str, question: str, *, reread: bool = False) -> list[int]:
        safe_state = self._escape(state)
        safe_question = self._escape(question)
        messages = []
        if self.template != "short":
            messages.append({"role": "system", "content": SYSTEM_PROMPT})
        user_content = f"Context:\n{safe_state}\n\n{safe_question}"
        if reread:
            user_content = f"{user_content}{HEADER_READ_AGAIN}{user_content}"
        messages.append({"role": "user", "content": user_content})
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

    def _can_pack_tree(self, shared: int, suffixes: list[list[int]]) -> bool:
        if shared <= 0 or len(suffixes) < 2:
            return False
        if "_prefill" in self.__dict__ or "_last_logits" in self.__dict__:
            return False
        total_tokens = shared + sum(len(s) for s in suffixes)
        if total_tokens > PREFILL_CHUNK:
            return False
        inner = getattr(self._lm, "model", None)
        layers = getattr(inner, "pipeline_layers", None) or getattr(inner, "layers", None)
        if not layers:
            return False
        for layer in layers:
            if not (
                hasattr(layer, "input_layernorm")
                and hasattr(layer, "post_attention_layernorm")
                and hasattr(layer, "mlp")
            ):
                return False
            if getattr(layer, "use_sliding", False):
                return False
            if getattr(layer, "is_linear", False):
                lin = getattr(layer, "linear_attn", None)
                if lin is None or not hasattr(lin, "in_proj_qkv"):
                    return False
            else:
                if _is_mlx_recurrent_layer(layer):
                    return False
                att = getattr(layer, "self_attn", None)
                if (
                    att is None
                    or not hasattr(att, "q_proj")
                    or not hasattr(att, "k_proj")
                    or not hasattr(att, "v_proj")
                    or not hasattr(att, "o_proj")
                    or not hasattr(att, "rope")
                    or not (hasattr(att, "num_attention_heads") or hasattr(att, "n_heads"))
                    or not (hasattr(att, "num_key_value_heads") or hasattr(att, "n_kv_heads"))
                ):
                    return False
        return True

    def _packed_tree_logits(self, prefix: list[int], suffixes: list[list[int]]) -> Any:
        """Score a shared prefix and ``K`` causal suffixes in one packed weight-stream pass."""
        import mlx.nn as nn
        from mlx_lm.models.base import scaled_dot_product_attention

        mx = self._mx
        inner = self._lm.model
        layers = getattr(inner, "pipeline_layers", None) or inner.layers
        norm = getattr(inner, "norm", None) or getattr(inner, "embedding_norm")

        k_branches = len(suffixes)
        p_len = len(prefix)
        s_lens = [len(s) for s in suffixes]
        s_max = max(s_lens)

        packed_ids = list(prefix)
        offsets: list[int] = []
        for suf in suffixes:
            offsets.append(len(packed_ids))
            packed_ids.extend(suf)
        total_len = len(packed_ids)

        branch_of = [-1] * p_len
        for branch_idx, suf in enumerate(suffixes):
            branch_of.extend([branch_idx] * len(suf))
        br = mx.array(branch_of)
        pos = mx.arange(total_len)
        valid_tree = ((pos[None, :] < p_len) | (br[:, None] == br[None, :])) & (
            pos[None, :] <= pos[:, None]
        )

        has_linear = any(getattr(layer, "is_linear", False) for layer in layers)
        if has_linear:
            from mlx_lm.models import qwen3_5

            normalize_qk = qwen3_5.normalize_qk
            gated_delta_update = qwen3_5.gated_delta_update
            gather_rows = [
                [off + j if j < sl else 0 for j in range(s_max)] for off, sl in zip(offsets, s_lens)
            ]
            gather_idx = mx.array([i for row in gather_rows for i in row])
            flat_back = mx.array(
                [bi * s_max + j for bi, sl in enumerate(s_lens) for j in range(sl)]
            )
            suf_valid = mx.arange(s_max)[None, :] < mx.array(s_lens)[:, None]

        last_positions = mx.array([off + sl - 1 for off, sl in zip(offsets, s_lens)])
        hidden = inner.embed_tokens(mx.array([packed_ids]))
        tree_mask = mx.where(
            valid_tree,
            mx.array(0.0, dtype=hidden.dtype),
            mx.array(-1e9, dtype=hidden.dtype),
        )[None, None, :, :]
        flush_periodic = total_len >= 1024

        for layer_idx, layer in enumerate(layers, 1):
            normed = layer.input_layernorm(hidden)
            if getattr(layer, "is_linear", False):
                lin = layer.linear_attn
                qkv = lin.in_proj_qkv(normed)
                z = lin.in_proj_z(normed).reshape(1, total_len, lin.num_v_heads, lin.head_v_dim)
                b_gate = lin.in_proj_b(normed)
                a_gate = lin.in_proj_a(normed)

                n_keep = lin.conv_kernel_size - 1
                conv_in_pre = mx.concatenate(
                    [mx.zeros((1, n_keep, lin.conv_dim), dtype=normed.dtype), qkv[:, :p_len, :]],
                    axis=1,
                )
                conv_tail = conv_in_pre[:, -n_keep:, :]
                conv_out_pre = nn.silu(lin.conv1d(conv_in_pre))
                qp, kp, vp = [
                    t.reshape(1, p_len, h, d)
                    for t, h, d in zip(
                        mx.split(conv_out_pre, [lin.key_dim, 2 * lin.key_dim], -1),
                        [lin.num_k_heads, lin.num_k_heads, lin.num_v_heads],
                        [lin.head_k_dim, lin.head_k_dim, lin.head_v_dim],
                    )
                ]
                qp, kp = normalize_qk(qp, kp, inv_scale=lin.head_k_dim**-0.5, eps=1e-6)
                out_pre, ssm_state = gated_delta_update(
                    qp,
                    kp,
                    vp,
                    a_gate[:, :p_len, :],
                    b_gate[:, :p_len, :],
                    lin.A_log,
                    lin.dt_bias,
                    None,
                    None,
                    use_kernel=True,
                )

                qkv_suf = mx.where(
                    suf_valid[..., None], qkv[0][gather_idx].reshape(k_branches, s_max, -1), 0
                )
                a_suf = a_gate[0][gather_idx].reshape(k_branches, s_max, -1)
                b_suf = b_gate[0][gather_idx].reshape(k_branches, s_max, -1)
                conv_out_suf = nn.silu(
                    lin.conv1d(
                        mx.concatenate(
                            [
                                mx.broadcast_to(conv_tail, (k_branches, n_keep, lin.conv_dim)),
                                qkv_suf,
                            ],
                            axis=1,
                        )
                    )
                )
                qs, ks, vs = [
                    t.reshape(k_branches, s_max, h, d)
                    for t, h, d in zip(
                        mx.split(conv_out_suf, [lin.key_dim, 2 * lin.key_dim], -1),
                        [lin.num_k_heads, lin.num_k_heads, lin.num_v_heads],
                        [lin.head_k_dim, lin.head_k_dim, lin.head_v_dim],
                    )
                ]
                qs, ks = normalize_qk(qs, ks, inv_scale=lin.head_k_dim**-0.5, eps=1e-6)
                out_suf, _ = gated_delta_update(
                    qs,
                    ks,
                    vs,
                    a_suf,
                    b_suf,
                    lin.A_log,
                    lin.dt_bias,
                    mx.broadcast_to(ssm_state, (k_branches, *ssm_state.shape[1:])),
                    suf_valid,
                    use_kernel=True,
                )
                out_suf_packed = out_suf.reshape(
                    k_branches * s_max, lin.num_v_heads, lin.head_v_dim
                )[flat_back][None, ...]
                r = lin.out_proj(
                    lin.norm(mx.concatenate([out_pre, out_suf_packed], axis=1), z).reshape(
                        1, total_len, -1
                    )
                )
            else:
                att = layer.self_attn
                n_heads = getattr(att, "num_attention_heads", None) or att.n_heads
                n_kv_heads = getattr(att, "num_key_value_heads", None) or att.n_kv_heads
                q_reshaped = att.q_proj(normed).reshape(1, total_len, n_heads, -1)
                keys = att.k_proj(normed).reshape(1, total_len, n_kv_heads, -1)
                values = att.v_proj(normed).reshape(1, total_len, n_kv_heads, -1)
                if q_reshaped.shape[-1] == 2 * keys.shape[-1]:
                    queries, gate = mx.split(q_reshaped, 2, axis=-1)
                    gate = gate.reshape(1, total_len, -1)
                else:
                    queries = q_reshaped
                    gate = None
                if hasattr(att, "q_norm") and att.q_norm is not None:
                    queries = att.q_norm(queries)
                if hasattr(att, "k_norm") and att.k_norm is not None:
                    keys = att.k_norm(keys)
                queries = queries.transpose(0, 2, 1, 3)
                keys = keys.transpose(0, 2, 1, 3)
                values = values.transpose(0, 2, 1, 3)

                q_parts = [att.rope(queries[:, :, :p_len, :], offset=0)] + [
                    att.rope(queries[:, :, off : off + sl, :], offset=p_len)
                    for off, sl in zip(offsets, s_lens)
                ]
                k_parts = [att.rope(keys[:, :, :p_len, :], offset=0)] + [
                    att.rope(keys[:, :, off : off + sl, :], offset=p_len)
                    for off, sl in zip(offsets, s_lens)
                ]
                att_out = scaled_dot_product_attention(
                    mx.concatenate(q_parts, axis=2),
                    mx.concatenate(k_parts, axis=2),
                    values,
                    cache=None,
                    scale=att.scale,
                    mask=tree_mask,
                )
                flat_att = att_out.transpose(0, 2, 1, 3).reshape(1, total_len, -1)
                r = att.o_proj(flat_att * mx.sigmoid(gate) if gate is not None else flat_att)

            h = hidden + r
            hidden = h + layer.mlp(layer.post_attention_layernorm(h))
            if flush_periodic and layer_idx % TWO_WAY_FLUSH_LAYERS == 0:
                mx.eval(hidden)

        gathered = norm(hidden)[0][last_positions][:, None, :]
        if hasattr(self._lm, "lm_head"):
            return self._lm.lm_head(gathered)[:, 0, :]
        return inner.embed_tokens.as_linear(gathered)[:, 0, :]

    def _can_batch_suffix_cache(self, cache: Any, suffixes: list[list[int]]) -> bool:
        if not cache or not isinstance(cache, list) or "_last_logits" in self.__dict__:
            return False
        if not suffixes or max(len(s) for s in suffixes) > PREFILL_CHUNK:
            return False
        return all(
            (type(c).__name__ == "KVCache" and getattr(c, "keys", None) is not None)
            or type(c).__name__ == "ArraysCache"
            for c in cache
        )

    def _batched_suffix_logits(self, suffixes: list[list[int]], cache: list[Any]) -> Any:
        """Evaluate ``len(suffixes)`` causal suffixes against one prefilled cache in one pass."""
        from mlx_lm.models.cache import ArraysCache, BatchKVCache

        mx = self._mx
        batch_n = len(suffixes)
        lengths = [len(s) for s in suffixes]
        max_s = max(lengths)
        padded = mx.array([s + [0] * (max_s - len(s)) for s in suffixes])
        tiled: list[Any] = []
        for layer_cache in cache:
            if isinstance(layer_cache, ArraysCache):
                ac = ArraysCache(len(layer_cache.cache))
                ac.cache = [
                    mx.broadcast_to(arr, (batch_n, *arr.shape[1:])) if arr is not None else None
                    for arr in layer_cache.cache
                ]
                tiled.append(ac)
            else:
                off = int(layer_cache.offset)
                k_slice = layer_cache.keys[:, :, :off, :]
                v_slice = layer_cache.values[:, :, :off, :]
                pad_k = mx.zeros(
                    (1, k_slice.shape[1], max_s, k_slice.shape[3]), dtype=k_slice.dtype
                )
                pad_v = mx.zeros(
                    (1, v_slice.shape[1], max_s, v_slice.shape[3]), dtype=v_slice.dtype
                )
                bc = BatchKVCache([0] * batch_n)
                bc.keys = mx.repeat(mx.concatenate([k_slice, pad_k], axis=2), batch_n, axis=0)
                bc.values = mx.repeat(mx.concatenate([v_slice, pad_v], axis=2), batch_n, axis=0)
                bc.offset = mx.full((batch_n,), off, dtype=mx.int32)
                bc._idx = off
                tiled.append(bc)
        hidden = self._lm.model(padded, cache=tiled)
        last_pos = mx.array([length - 1 for length in lengths])
        gathered = hidden[mx.arange(batch_n), last_pos][:, None, :]
        if hasattr(self._lm, "lm_head"):
            return self._lm.lm_head(gathered)[:, 0, :]
        return self._lm.model.embed_tokens.as_linear(gathered)[:, 0, :]

    def _clear_group_runtime_state(self) -> None:
        super()._clear_group_runtime_state()
        self._last_mlx_cache = None
        self._last_mlx_shared = 0
        self._last_mlx_shared_head = []
        self._last_mlx_use_two_way = False

    def _run_multi_order_reread(
        self,
        order_suffixes: list[str],
        count: int,
        order_prompt_tokens: list[int],
    ) -> tuple[list[list[float]], int] | None:
        """Evaluate doubled MLX prompts across ``P >= 2`` option orders symmetrically."""
        if not self._group_auto_handled or not order_suffixes:
            return None
        mx = self._mx
        safe_questions = [self._escape(q) for q in order_suffixes]
        doubled_list = [
            self._prompt_ids(self._fitted_state, q, reread=True) for q in safe_questions
        ]
        if any(len(d_ids) > self.max_length for d_ids in doubled_list):
            return None
        item_use_two_way = (
            self._last_mlx_use_two_way and max(order_prompt_tokens) <= TWO_WAY_MAX_TOKENS
        )
        if item_use_two_way and any(len(d_ids) > TWO_WAY_MAX_TOKENS for d_ids in doubled_list):
            return None

        groups, flat_ids = self._option_token_groups(count)
        flat_arr = mx.array(flat_ids)
        selected_arrays: list[Any] = []
        reread_tokens = 0

        if item_use_two_way:
            for d_ids in doubled_list:
                logits = self._two_way_last_logits(d_ids).astype(mx.float32)
                logprobs = logits - mx.logsumexp(logits)
                selected_arrays.append(logprobs[flat_arr])
                reread_tokens += len(d_ids)
        elif (
            self._last_mlx_cache is not None
            and self._last_mlx_shared
            and all(
                d_ids[: self._last_mlx_shared] == self._last_mlx_shared_head
                for d_ids in doubled_list
            )
        ):
            d_sufs = [d_ids[self._last_mlx_shared :] for d_ids in doubled_list]
            reread_tokens = sum(len(suf) for suf in d_sufs)
            if len(d_sufs) > 1 and self._can_batch_suffix_cache(self._last_mlx_cache, d_sufs):
                batch_out = self._batched_suffix_logits(d_sufs, self._last_mlx_cache).astype(
                    mx.float32
                )
                lse = mx.logsumexp(batch_out, axis=-1, keepdims=True)
                all_lp = batch_out - lse
                for pos in range(len(d_sufs)):
                    selected_arrays.append(all_lp[pos][flat_arr])
            else:
                for suf in d_sufs:
                    fork = copy.deepcopy(self._last_mlx_cache)
                    logits = self._last_logits(suf, fork).astype(mx.float32)
                    logprobs = logits - mx.logsumexp(logits)
                    selected_arrays.append(logprobs[flat_arr])
        else:
            r_shared = common_prefix_length(doubled_list) if len(doubled_list) > 1 else 0
            d_sufs = [d_ids[r_shared:] for d_ids in doubled_list]
            reread_tokens = r_shared + sum(len(suf) for suf in d_sufs)
            if r_shared and len(d_sufs) > 1 and self._can_pack_tree(r_shared, d_sufs):
                tree_out = self._packed_tree_logits(doubled_list[0][:r_shared], d_sufs).astype(
                    mx.float32
                )
                lse = mx.logsumexp(tree_out, axis=-1, keepdims=True)
                all_lp = tree_out - lse
                for pos in range(len(d_sufs)):
                    selected_arrays.append(all_lp[pos][flat_arr])
            elif r_shared:
                r_cache = self._make_cache(self._lm)
                self._prefill(doubled_list[0][:r_shared], r_cache)
                if len(d_sufs) > 1 and self._can_batch_suffix_cache(r_cache, d_sufs):
                    batch_out = self._batched_suffix_logits(d_sufs, r_cache).astype(mx.float32)
                    lse = mx.logsumexp(batch_out, axis=-1, keepdims=True)
                    all_lp = batch_out - lse
                    for pos in range(len(d_sufs)):
                        selected_arrays.append(all_lp[pos][flat_arr])
                else:
                    for suf in d_sufs:
                        fork = copy.deepcopy(r_cache)
                        logits = self._last_logits(suf, fork).astype(mx.float32)
                        logprobs = logits - mx.logsumexp(logits)
                        selected_arrays.append(logprobs[flat_arr])
            else:
                for d_ids in doubled_list:
                    logits = self._last_logits(d_ids, self._make_cache(self._lm)).astype(mx.float32)
                    logprobs = logits - mx.logsumexp(logits)
                    selected_arrays.append(logprobs[flat_arr])

        mx.eval(*selected_arrays)
        return (
            [aggregate_group_logprobs(sel.tolist(), groups) for sel in selected_arrays],
            reread_tokens,
        )

    def _run_group(self, state_text: str, suffixes: list[str]) -> list[list[float]]:
        mx = self._mx
        prompts = self._fit_prompts(state_text, suffixes)
        auto_reversals = self._active_auto_reversals
        self._group_passes = [1] * len(prompts)
        self._group_orders = [1] * len(prompts)
        self._group_reread_tokens = [0] * len(prompts)
        self._group_order_tokens = [0] * len(prompts)
        self._group_prompt_tokens = [len(prompt) for prompt in prompts]
        self._group_auto_handled = True
        use_two_way = self.two_way and not getattr(self, "_share_prefix", False)
        one_way_indexes = [
            index
            for index, prompt in enumerate(prompts)
            if not (use_two_way and len(prompt) <= TWO_WAY_MAX_TOKENS)
        ]
        one_way_auto_rev_prompts: dict[int, list[int]] = {}
        if auto_reversals is not None and one_way_indexes:
            for idx in one_way_indexes:
                rev_text = auto_reversals[idx]
                if rev_text is not None:
                    rev_candidate = self._prompt_ids(self._fitted_state, self._escape(rev_text))
                    if len(rev_candidate) <= self.max_length:
                        one_way_auto_rev_prompts[idx] = rev_candidate
        # Share the common prefix across multiple one-way prompts or across a one-way
        # auto-reversal candidate so Pass 2 never re-prefills the state prefix.
        if len(one_way_indexes) > 1:
            shared_candidates = [prompts[index] for index in one_way_indexes]
            shared_candidates.extend(one_way_auto_rev_prompts.values())
            shared = common_prefix_length(shared_candidates)
        elif len(one_way_indexes) == 1 and one_way_indexes[0] in one_way_auto_rev_prompts:
            idx0 = one_way_indexes[0]
            shared = common_prefix_length([prompts[idx0], one_way_auto_rev_prompts[idx0]])
        else:
            shared = 0
        self._group_shared_tokens = shared
        counts = self._active_counts
        eligible = self._active_reread_eligible
        batched_logprobs: dict[int, Any] = {}
        one_way_suffixes = (
            [prompts[idx][shared:] for idx in one_way_indexes]
            if shared and len(one_way_indexes) > 1
            else []
        )
        # Retain a prefilled KVCache whenever one-way auto-reversal or re-read may need Pass 2.
        if (
            one_way_suffixes
            and not one_way_auto_rev_prompts
            and self.reread_below is None
            and self._can_pack_tree(shared, one_way_suffixes)
        ):
            cache = None
            tree_out = self._packed_tree_logits(
                prompts[one_way_indexes[0]][:shared], one_way_suffixes
            ).astype(mx.float32)
            lse = mx.logsumexp(tree_out, axis=-1, keepdims=True)
            all_lp = tree_out - lse
            for pos, idx in enumerate(one_way_indexes):
                batched_logprobs[idx] = all_lp[pos]
        else:
            cache = self._make_cache(self._lm) if one_way_indexes else None
            if shared:
                self._prefill(prompts[one_way_indexes[0]][:shared], cache)
            if one_way_suffixes and self._can_batch_suffix_cache(cache, one_way_suffixes):
                batch_out = self._batched_suffix_logits(one_way_suffixes, cache).astype(mx.float32)
                lse = mx.logsumexp(batch_out, axis=-1, keepdims=True)
                all_lp = batch_out - lse
                for pos, idx in enumerate(one_way_indexes):
                    batched_logprobs[idx] = all_lp[pos]

        selected_arrays: list[Any] = []
        option_groups: list[list[list[int]]] = []
        option_flat_ids: list[list[int]] = []
        for index, prompt in enumerate(prompts):
            count = counts[index] if counts is not None else len(self._letter_ids)
            groups, flat_ids = self._option_token_groups(count)
            option_groups.append(groups)
            option_flat_ids.append(flat_ids)
            if use_two_way and len(prompt) <= TWO_WAY_MAX_TOKENS:
                logits = self._two_way_last_logits(prompt).astype(mx.float32)
                logprobs = logits - mx.logsumexp(logits)
            elif index in batched_logprobs:
                logprobs = batched_logprobs[index]
            else:
                fork = copy.deepcopy(cache) if shared else self._make_cache(self._lm)
                logits = self._last_logits(prompt[shared:], fork).astype(mx.float32)
                logprobs = logits - mx.logsumexp(logits)
            selected_arrays.append(logprobs[mx.array(flat_ids)])
        mx.eval(*selected_arrays)  # single GPU barrier covering every question in the group
        rows = [
            aggregate_group_logprobs(selected.tolist(), groups)
            for selected, groups in zip(selected_arrays, option_groups)
        ]

        shared_head = prompts[one_way_indexes[0]][:shared] if shared and one_way_indexes else []
        auto_rev_lengths: dict[int, int] = {}
        if auto_reversals is not None:
            auto_jobs: list[tuple[int, int, Any]] = []
            batched_one_way_auto: list[tuple[int, list[int]]] = []
            for index, rev_text in enumerate(auto_reversals):
                if rev_text is None:
                    continue
                if not all(math.isfinite(v) for v in rows[index]):
                    continue
                if _top2_margin(rows[index]) >= self.order_cutoff:
                    continue
                rev_ids = one_way_auto_rev_prompts.get(index)
                if rev_ids is None:
                    rev_ids = self._prompt_ids(self._fitted_state, self._escape(rev_text))
                if len(rev_ids) > self.max_length:
                    continue
                auto_rev_lengths[index] = len(rev_ids)
                if use_two_way and len(rev_ids) <= TWO_WAY_MAX_TOKENS:
                    logits_2 = self._two_way_last_logits(rev_ids).astype(mx.float32)
                    logprobs_2 = logits_2 - mx.logsumexp(logits_2)
                    auto_jobs.append(
                        (index, len(rev_ids), logprobs_2[mx.array(option_flat_ids[index])])
                    )
                elif cache is not None and shared and rev_ids[:shared] == shared_head:
                    batched_one_way_auto.append((index, rev_ids[shared:]))
                else:
                    logits_2 = self._last_logits(rev_ids, self._make_cache(self._lm)).astype(
                        mx.float32
                    )
                    logprobs_2 = logits_2 - mx.logsumexp(logits_2)
                    auto_jobs.append(
                        (index, len(rev_ids), logprobs_2[mx.array(option_flat_ids[index])])
                    )
            if batched_one_way_auto:
                rev_suffix_list = [suf for _, suf in batched_one_way_auto]
                if len(rev_suffix_list) > 1 and self._can_batch_suffix_cache(
                    cache, rev_suffix_list
                ):
                    batch_out_2 = self._batched_suffix_logits(rev_suffix_list, cache).astype(
                        mx.float32
                    )
                    lse_2 = mx.logsumexp(batch_out_2, axis=-1, keepdims=True)
                    all_lp_2 = batch_out_2 - lse_2
                    for pos, (index, suf) in enumerate(batched_one_way_auto):
                        auto_jobs.append(
                            (index, len(suf), all_lp_2[pos][mx.array(option_flat_ids[index])])
                        )
                else:
                    for pos, (index, suf) in enumerate(batched_one_way_auto):
                        need_copy = pos < len(batched_one_way_auto) - 1 or (
                            self.reread_below is not None
                        )
                        fork_2 = copy.deepcopy(cache) if need_copy else cache
                        logits_2 = self._last_logits(suf, fork_2).astype(mx.float32)
                        logprobs_2 = logits_2 - mx.logsumexp(logits_2)
                        auto_jobs.append(
                            (index, len(suf), logprobs_2[mx.array(option_flat_ids[index])])
                        )
            if auto_jobs:
                mx.eval(*(arr for _, _, arr in auto_jobs))
                for index, extra_tok, selected_2 in auto_jobs:
                    scores_2 = aggregate_group_logprobs(selected_2.tolist(), option_groups[index])
                    rows[index] = [0.5 * (a + b) for a, b in zip(rows[index], scores_2[::-1])]
                    self._group_orders[index] = 2
                    self._group_passes[index] += 1
                    self._group_order_tokens[index] = extra_tok

        if self.reread_below is not None:
            reread_jobs: list[tuple[int, int, list[Any]]] = []
            for index, (prompt, row_first) in enumerate(zip(prompts, rows)):
                if eligible is not None and not eligible[index]:
                    continue
                if not all(math.isfinite(v) for v in row_first):
                    continue
                probs_after_order = _softmax_probs(row_first)
                if max(probs_after_order) >= self.reread_below:
                    continue
                rev_text_item = (
                    auto_reversals[index]
                    if auto_reversals is not None and self._group_orders[index] == 2
                    else None
                )
                if rev_text_item is not None:
                    max_p_len = max(len(prompt), auto_rev_lengths.get(index, len(prompt)))
                    q_list = [self._fitted_questions[index], self._escape(rev_text_item)]
                else:
                    max_p_len = len(prompt)
                    q_list = [self._fitted_questions[index]]
                if max_p_len > self.reread_max_tokens:
                    continue
                item_use_two_way = use_two_way and max_p_len <= TWO_WAY_MAX_TOKENS
                doubled_list = [
                    self._prompt_ids(self._fitted_state, q, reread=True) for q in q_list
                ]
                if any(len(d_ids) > self.max_length for d_ids in doubled_list):
                    continue
                if item_use_two_way and any(
                    len(d_ids) > TWO_WAY_MAX_TOKENS for d_ids in doubled_list
                ):
                    continue
                flat_arr = mx.array(option_flat_ids[index])
                item_arrays: list[Any] = []
                item_reread_tokens = 0
                for d_ids in doubled_list:
                    if item_use_two_way:
                        logits_2 = self._two_way_last_logits(d_ids).astype(mx.float32)
                        item_reread_tokens += len(d_ids)
                    elif cache is not None and shared and d_ids[:shared] == shared_head:
                        fork_2 = copy.deepcopy(cache)
                        logits_2 = self._last_logits(d_ids[shared:], fork_2).astype(mx.float32)
                        item_reread_tokens += len(d_ids) - shared
                    else:
                        logits_2 = self._last_logits(d_ids, self._make_cache(self._lm)).astype(
                            mx.float32
                        )
                        item_reread_tokens += len(d_ids)
                    logprobs_2 = logits_2 - mx.logsumexp(logits_2)
                    item_arrays.append(logprobs_2[flat_arr])
                reread_jobs.append((index, item_reread_tokens, item_arrays))
            if reread_jobs:
                mx.eval(*(arr for _, _, arr_list in reread_jobs for arr in arr_list))
                for index, reread_len, arr_list in reread_jobs:
                    if len(arr_list) == 2:
                        scores_id_2 = aggregate_group_logprobs(
                            arr_list[0].tolist(), option_groups[index]
                        )
                        scores_rev_2 = aggregate_group_logprobs(
                            arr_list[1].tolist(), option_groups[index]
                        )
                        scores_2 = [0.5 * (a + b) for a, b in zip(scores_id_2, scores_rev_2[::-1])]
                    else:
                        scores_2 = aggregate_group_logprobs(
                            arr_list[0].tolist(), option_groups[index]
                        )
                    rows[index] = _average_reread_logprobs(rows[index], scores_2)
                    self._group_passes[index] += len(arr_list)
                    self._group_reread_tokens[index] = reread_len
        self._last_mlx_cache = cache
        self._last_mlx_shared = shared
        self._last_mlx_shared_head = shared_head
        self._last_mlx_use_two_way = use_two_way
        return rows
