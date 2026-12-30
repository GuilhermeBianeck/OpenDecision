"""Single-pass Phocinae-Largha-150M-v1 typed decision encoder backend.

``Phocinae/Phocinae-Largha-150M-v1`` combines a 22-layer ``jhu-clsp/mmBERT-small``
(``ModernBertModel``) encoder with a 3-way question-type embedding (``choice=0``,
``score=1``, ``noul=2``), a 2-layer pre-norm Transformer head, and a marker-gathered
MLP scorer that reads one ``<mask>`` token prepended before each candidate option
in a single forward pass:

    <bos> {qtype} question: {instructions} <eos>
    <mask> {option_0} <mask> {option_1} ... <mask> {option_{K-1}} <eos>
    {state} <eos>

For unordered ``choice`` requests, options are canonically sorted before building
the single-pass sequence and their gathered logits are scattered back to the
caller's option indices, guaranteeing exact ``0.0%`` option-order flip rate and
zero total-variation drift across arbitrary option permutations in one pass.
Ordered ``score`` rubrics and ``[false, true]`` ``noul`` statements preserve
their trained ordinal / polarity positions.
"""

from __future__ import annotations

import contextlib
import json
import math
import struct
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opendecision.backends.catalog import MODEL_SPECS, backend_options
from opendecision.backends.escaping import _escape_token_literal, escape_control_tokens
from opendecision.backends.transformers import (
    default_max_length,
    default_precision,
    select_device,
)
from opendecision.backends.truncation import (
    resolve_truncation_mode,
    slice_state_text,
    validate_truncation_mode,
)
from opendecision.errors import BackendError, InputTooLongError
from opendecision.memory import check_memory
from opendecision.schemas import HEAD_TAIL_MARKER, TruncationMode

if TYPE_CHECKING:
    from opendecision.schemas import DecisionRequest, StatementRequest


QTYPE_CHOICE = 0
QTYPE_SCORE = 1
QTYPE_NOUL = 2
QTYPE_NAMES = ("choice", "score", "noul")

# Shipped task temperatures in Phocinae/Phocinae-Largha-150M-v1 rl_agent_config.json.
DEFAULT_TEMPERATURES: tuple[float, float, float] = (
    0.8660205006599426,
    0.8081192374229431,
    0.6624661087989807,
)

MAX_OPTIONS = 255
MIN_STATE_TOKENS = 32
NOUL_FALSE_DEFAULT = "no, the statement does not hold"
NOUL_TRUE_DEFAULT = "yes, the statement holds"
LARGHA_NO_UNKNOWN = -1e4

LARGHA_ALLOW_PATTERNS = [
    "config.json",
    "encoder/config.json",
    "rl_agent_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "README.md",
    "MODEL_CARD.md",
    "LICENSE*",
    "NOTICE*",
]


class FastJsonTokenizer:
    """Memory-lean wrapper over ``tokenizers.Tokenizer.from_file`` for 256k BPE vocabs.

    ``PreTrainedTokenizerFast`` duplicates a 256,000-token ``tokenizer.json`` into
    Python dictionaries (~620 MB extra RSS). Loading ``tokenizer.json`` directly
    through the Rust ``tokenizers`` crate keeps resident memory ~400 MB lower
    while producing identical token IDs and exposing the special-token tables
    inspected by :mod:`opendecision.backends.escaping`.
    """

    def __init__(self, tok_dir: Path) -> None:
        from tokenizers import Tokenizer

        tok_json = tok_dir / "tokenizer.json"
        cfg_json = tok_dir / "tokenizer_config.json"
        self._rust = Tokenizer.from_file(str(tok_json))
        cfg = json.loads(cfg_json.read_text(encoding="utf-8")) if cfg_json.is_file() else {}

        def _tok_str(val: Any) -> str | None:
            if isinstance(val, str):
                return val
            if isinstance(val, dict) and isinstance(val.get("content"), str):
                return val["content"]
            return None

        self.bos_token = _tok_str(cfg.get("bos_token")) or "<bos>"
        self.eos_token = _tok_str(cfg.get("eos_token")) or "<eos>"
        self.cls_token = _tok_str(cfg.get("cls_token")) or self.bos_token
        self.sep_token = _tok_str(cfg.get("sep_token")) or self.eos_token
        self.pad_token = _tok_str(cfg.get("pad_token")) or "<pad>"
        self.unk_token = _tok_str(cfg.get("unk_token")) or "<unk>"
        self.mask_token = _tok_str(cfg.get("mask_token")) or "<mask>"

        self.bos_token_id = self._rust.token_to_id(self.bos_token)
        self.eos_token_id = self._rust.token_to_id(self.eos_token)
        self.cls_token_id = self._rust.token_to_id(self.cls_token)
        self.sep_token_id = self._rust.token_to_id(self.sep_token)
        self.pad_token_id = self._rust.token_to_id(self.pad_token)
        self.unk_token_id = self._rust.token_to_id(self.unk_token)
        self.mask_token_id = self._rust.token_to_id(self.mask_token)

        self.added_tokens_decoder = self._rust.get_added_tokens_decoder()
        special_strs: list[str] = []
        for s in (
            self.bos_token,
            self.eos_token,
            self.cls_token,
            self.sep_token,
            self.pad_token,
            self.unk_token,
            self.mask_token,
        ):
            if s and s not in special_strs:
                special_strs.append(s)
        extra = cfg.get("extra_special_tokens")
        if isinstance(extra, dict):
            for v in extra.values():
                sv = _tok_str(v)
                if sv and sv not in special_strs:
                    special_strs.append(sv)
        elif isinstance(extra, list):
            for v in extra:
                sv = _tok_str(v)
                if sv and sv not in special_strs:
                    special_strs.append(sv)
        for entry in self.added_tokens_decoder.values():
            if getattr(entry, "special", False) and entry.content not in special_strs:
                special_strs.append(entry.content)
        self.all_special_tokens = special_strs
        self.all_special_ids = [
            tid for tid in (self._rust.token_to_id(s) for s in special_strs) if tid is not None
        ]

    def token_to_id(self, token: str) -> int | None:
        return self._rust.token_to_id(token)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        tid = self._rust.token_to_id(token)
        return self.unk_token_id if tid is None else tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._rust.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        return self._rust.decode(list(ids), skip_special_tokens=skip_special_tokens)


def load_largha_tokenizer(directory: Path) -> Any:
    """Load Largha's fast JSON tokenizer offline without Python 256k-dict bloat."""
    tok_dir = (
        directory / "tokenizer"
        if (directory / "tokenizer" / "tokenizer.json").is_file()
        else directory
    )
    if (tok_dir / "tokenizer.json").is_file():
        return FastJsonTokenizer(tok_dir)
    from transformers import AutoTokenizer

    subfolder = "tokenizer" if (directory / "tokenizer").is_dir() else ""
    kwargs: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
    if subfolder:
        kwargs["subfolder"] = subfolder
    return AutoTokenizer.from_pretrained(str(directory), **kwargs)


def load_largha_configs(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read encoder ``config.json`` and ``rl_agent_config.json`` from ``directory``."""
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        cfg_path = directory / "encoder" / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {directory}")
    ecfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rcfg_path = directory / "rl_agent_config.json"
    if rcfg_path.is_file():
        rcfg = json.loads(rcfg_path.read_text(encoding="utf-8"))
    else:
        rcfg = {
            "head_layers": 2,
            "max_len": 512,
            "head_max_len": 192,
            "temperature": list(DEFAULT_TEMPERATURES),
        }
    return ecfg, rcfg


def parse_largha_temperatures(raw: Any) -> tuple[float, float, float]:
    """Validate the 3-element ``[choice, score, noul]`` temperature vector."""
    if raw is None:
        return DEFAULT_TEMPERATURES
    if isinstance(raw, (str, bytes, dict)):
        raise ValueError("Largha temperature vector must contain 3 positive finite floats")
    values = tuple(float(v) for v in raw)
    if len(values) != 3 or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Largha temperature vector must contain 3 positive finite floats")
    return (values[0], values[1], values[2])


_TORCH_INIT_LOCK = threading.Lock()


@contextlib.contextmanager
def _skip_torch_random_init(torch: Any) -> Iterator[None]:
    """Skip expensive ``trunc_normal_``/``normal_`` temp allocations before weight loading."""
    with _TORCH_INIT_LOCK:
        saved: dict[str, Any] = {}
        for name in (
            "normal_",
            "trunc_normal_",
            "uniform_",
            "kaiming_uniform_",
            "xavier_uniform_",
        ):
            fn = getattr(torch.nn.init, name, None)
            if fn is not None:
                saved[name] = fn
                setattr(torch.nn.init, name, lambda tensor, *a, **kw: tensor)
        try:
            yield
        finally:
            for name, fn in saved.items():
                setattr(torch.nn.init, name, fn)


def stream_safetensors_into_module(
    weights_path: Path,
    model: Any,
    torch: Any,
    *,
    ignore_keys: frozenset[str] = frozenset({"temperature"}),
) -> None:
    """Stream tensors from ``weights_path`` one at a time without mmap RSS inflation."""
    dtype_map = {
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    targets = {**buffers, **params}
    seen: set[str] = set()
    with weights_path.open("rb") as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_size).decode("utf-8"))
        base_offset = 8 + header_size
        with torch.no_grad():
            for key, meta in header.items():
                if key == "__metadata__" or key in ignore_keys:
                    continue
                target = targets.get(key)
                if target is None:
                    raise ValueError(f"Unexpected safetensors weight key: {key}")
                start, end = meta["data_offsets"]
                fh.seek(base_offset + start)
                raw = bytearray(end - start)
                fh.readinto(raw)
                src = torch.frombuffer(raw, dtype=dtype_map[meta["dtype"]]).view(meta["shape"])
                target.copy_(src)
                seen.add(key)
                del src, raw
    missing = set(params.keys()) - seen
    if missing:
        raise ValueError(f"Missing safetensors weight keys: {sorted(missing)}")


def build_largha_torch_model(
    ecfg: dict[str, Any],
    rcfg: dict[str, Any],
    *,
    attn_implementation: str = "sdpa",
    compact_fp16_embeddings: bool = False,
    compute_dtype: Any = None,
) -> Any:
    """Construct the stock ``ModernBertModel`` + typed decision head ``nn.Module``.

    When ``compact_fp16_embeddings=True``, the 256k×384 token embedding matrix stays
    in its native checkpoint ``float16`` storage (196.6 MB instead of 393.2 MB) and
    widens only the gathered ``[B, L, 384]`` batch slice to ``compute_dtype`` — which
    is bit-for-bit exact in IEEE-754 float32 and cuts resident CPU RAM below 1.40 GB.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import ModernBertConfig, ModernBertModel

    target_dtype = torch.float32 if compute_dtype is None else compute_dtype

    class _NativeFp16Embedding(nn.Module):
        def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int) -> None:
            super().__init__()
            self.padding_idx = padding_idx
            self.weight = nn.Parameter(
                torch.empty((num_embeddings, embedding_dim), dtype=torch.float16),
                requires_grad=False,
            )

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(input_ids, self.weight, self.padding_idx).to(target_dtype)

    class _HeadSelfAttn(nn.Module):
        def __init__(self, d: int, heads: int) -> None:
            super().__init__()
            self.d = d
            self.heads = heads
            self.hd = d // heads
            self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
            self.in_proj_bias = nn.Parameter(torch.empty(3 * d))
            self.out_proj = nn.Linear(d, d)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            bsz, seqlen, _ = q.shape
            q = q.view(bsz, seqlen, self.heads, self.hd).transpose(1, 2)
            k = k.view(bsz, seqlen, self.heads, self.hd).transpose(1, 2)
            v = v.view(bsz, seqlen, self.heads, self.hd).transpose(1, 2)
            if not torch.onnx.is_in_onnx_export():
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(dtype=q.dtype))
            else:
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (
                    1.0 / math.sqrt(self.hd)
                )
                scores = scores + attn_bias
                probs = torch.softmax(scores, dim=-1).to(v.dtype)
                out = torch.matmul(probs, v)
            out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d)
            return self.out_proj(out)

    class _HeadLayer(nn.Module):
        def __init__(self, d: int, heads: int) -> None:
            super().__init__()
            self.self_attn = _HeadSelfAttn(d, heads)
            self.linear1 = nn.Linear(d, 4 * d)
            self.linear2 = nn.Linear(4 * d, d)
            self.norm1 = nn.LayerNorm(d)
            self.norm2 = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.norm1(x), attn_bias)
            x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
            return x

    class _HeadEncoder(nn.Module):
        def __init__(self, d: int, heads: int, num_layers: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_HeadLayer(d, heads) for _ in range(num_layers)])

        def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            attn_bias = (1.0 - attention_mask.float())[:, None, None, :] * -1e4
            for layer in self.layers:
                x = layer(x, attn_bias)
            return x

    class LarghaTorchModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            init_vocab = 8 if compact_fp16_embeddings else int(ecfg["vocab_size"])
            pad_id = int(ecfg.get("pad_token_id", 0))
            mb_dict = {
                **ecfg,
                "vocab_size": init_vocab,
                "pad_token_id": min(pad_id, init_vocab - 1),
                "bos_token_id": min(int(ecfg.get("bos_token_id", 2)), init_vocab - 1),
                "eos_token_id": min(int(ecfg.get("eos_token_id", 1)), init_vocab - 1),
                "cls_token_id": min(int(ecfg.get("cls_token_id", 1)), init_vocab - 1),
                "sep_token_id": min(int(ecfg.get("sep_token_id", 1)), init_vocab - 1),
                "mask_token_id": min(int(ecfg.get("mask_token_id", 4)), init_vocab - 1),
                "reference_compile": False,
                "_attn_implementation": attn_implementation,
            }
            mb_cfg = ModernBertConfig.from_dict(mb_dict)
            d = int(ecfg["hidden_size"])
            heads = int(ecfg.get("num_attention_heads", max(1, d // 64)))
            head_layers = int(rcfg.get("head_layers", 2))
            self.encoder = ModernBertModel(mb_cfg)
            self.type_emb = nn.Embedding(3, d)
            self.head = _HeadEncoder(d, heads, head_layers)
            self.scorer = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.act_head = nn.Sequential(
                nn.Linear(d + 4, 256),
                nn.GELU(),
                nn.Linear(256, 2),
            )
            if target_dtype != torch.float32:
                self.to(dtype=target_dtype)
            if compact_fp16_embeddings:
                self.encoder.embeddings.tok_embeddings = _NativeFp16Embedding(
                    int(ecfg["vocab_size"]), d, pad_id
                )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            marker_pos: torch.Tensor,
            qtype: torch.Tensor,
        ) -> torch.Tensor:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = h + self.type_emb(qtype)[:, None, :]
            h = self.head(h, attention_mask)
            idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
            gathered = torch.gather(h, 1, idx)
            return self.scorer(gathered).squeeze(-1).float()

    with _skip_torch_random_init(torch):
        return LarghaTorchModel()


class LarghaProtocolMixin:
    """Shared sequence construction, canonical option sorting, and decoding for PyTorch & ONNX."""

    name: str
    device: str
    batch_size: int
    max_length: int
    max_options: int = MAX_OPTIONS
    truncation: TruncationMode = "head_tail"
    _tokenizer: Any
    _lock: threading.RLock
    _truncated_candidates: int
    _item_truncated: bool
    _last_truncated: list[bool]
    _last_statement_truncated: list[bool]
    _temperatures: tuple[float, float, float]

    def _escape_largha(self, text: str) -> str:
        escaped = escape_control_tokens(self._tokenizer, text)
        mask_tok = getattr(self._tokenizer, "mask_token", None)
        if isinstance(mask_tok, str) and mask_tok and mask_tok in escaped:
            escaped = escaped.replace(mask_tok, _escape_token_literal(mask_tok))
        return escaped

    def _largha_special_ids(self) -> tuple[int, int, int, int]:
        tok = self._tokenizer
        cls_id = getattr(tok, "cls_token_id", None)
        if cls_id is None:
            cls_id = getattr(tok, "bos_token_id", None)
        sep_id = getattr(tok, "sep_token_id", None)
        if sep_id is None:
            sep_id = getattr(tok, "eos_token_id", None)
        pad_id = getattr(tok, "pad_token_id", None)
        mask_id = getattr(tok, "mask_token_id", None)
        ids = (cls_id, sep_id, pad_id, mask_id)
        if any(v is None or isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in ids):
            raise BackendError(
                "Largha tokenizer must define valid integer cls/bos, sep/eos, pad, and mask token IDs."
            )
        if mask_id == pad_id:
            raise BackendError("Largha tokenizer mask_token_id must differ from pad_token_id.")
        return int(cls_id), int(sep_id), int(pad_id), int(mask_id)

    def _encode_largha_tokens(self, text: str) -> list[int]:
        return [int(tid) for tid in self._tokenizer.encode(text, add_special_tokens=False)]

    def _build_largha_item(
        self,
        *,
        state_text: str,
        qtype: int,
        question: str,
        options: list[str],
        canonical_sort: bool,
        labels: list[str] | None = None,
        what: str = "Question and options",
        truncation: TruncationMode | None = None,
    ) -> tuple[list[int], list[int], int, list[int]]:
        mode = validate_truncation_mode(truncation) if truncation is not None else self.truncation
        k = len(options)
        if not 1 <= k <= self.max_options:
            raise BackendError(
                f"{self.name} supports between 1 and {self.max_options} options per pass (got {k})."
            )
        cls_id, sep_id, _pad_id, mask_id = self._largha_special_ids()
        safe_state = self._escape_largha(state_text)
        safe_question = self._escape_largha(question)
        safe_options = [self._escape_largha(opt) for opt in options]

        if canonical_sort:
            order = sorted(
                range(k),
                key=lambda i: (safe_options[i], labels[i] if labels is not None else "", i),
            )
        else:
            order = list(range(k))

        head_ids = self._encode_largha_tokens(f"{QTYPE_NAMES[qtype]} question: {safe_question}")
        opt_spans = [
            [mask_id, *self._encode_largha_tokens(" " + safe_options[idx])] for idx in order
        ]
        state_ids = self._encode_largha_tokens(safe_state)

        # Sequence: <bos> head <eos> (<mask> opt_0 ... <mask> opt_{k-1}) <eos> state <eos>
        required = 1 + len(head_ids) + 1 + sum(len(span) for span in opt_spans) + 1 + 1
        untruncated_total = required + len(state_ids)
        if untruncated_total <= self.max_length:
            self._item_truncated = False
        else:
            if mode == "error":
                raise InputTooLongError(
                    f"Prompt requires {untruncated_total} tokens, exceeding "
                    f"max_length={self.max_length} with truncation='error'."
                )
            minimum_state = min(MIN_STATE_TOKENS, len(state_ids))
            if required + minimum_state > self.max_length or not state_ids:
                raise BackendError(
                    f"{what} are too long for max_length while preserving state. "
                    "Shorten them or raise max_length within the model's context limit."
                )
            room = self.max_length - required
            if mode == "head_tail":
                marker_overhead = max(1, len(self._encode_largha_tokens(HEAD_TAIL_MARKER)))
                budget = min(len(state_ids) - 1, max(2, room - marker_overhead))
                min_budget = (
                    max(2, minimum_state - marker_overhead)
                    if len(state_ids) >= 2
                    else minimum_state
                )
            else:
                budget = min(len(state_ids) - 1, room)
                min_budget = minimum_state
            fitted_ids: list[int] | None = None
            while budget >= min_budget:
                shortened = slice_state_text(
                    self._tokenizer, state_ids, budget, mode, self._escape_largha
                )
                cand_ids = self._encode_largha_tokens(shortened)
                if len(cand_ids) <= room:
                    fitted_ids = cand_ids
                    break
                budget -= max(1, len(cand_ids) - room)
            if fitted_ids is None:
                raise BackendError(
                    "Cannot fit input without losing the question, options, or reserved state."
                )
            state_ids = fitted_ids
            self._truncated_candidates += 1
            self._item_truncated = True

        ids: list[int] = [cls_id, *head_ids, sep_id]
        markers: list[int] = []
        for span in opt_spans:
            markers.append(len(ids))
            ids.extend(span)
        ids.append(sep_id)
        ids.extend(state_ids)
        ids.append(sep_id)
        return ids, markers, qtype, order

    def _collate_largha_lists(
        self, chunk: list[tuple[list[int], list[int], int, list[int]]]
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]:
        _cls_id, _sep_id, pad_id, _mask_id = self._largha_special_ids()
        n = len(chunk)
        max_seq = max(len(item[0]) for item in chunk)
        max_opts = max(len(item[1]) for item in chunk)
        ids = [[pad_id] * max_seq for _ in range(n)]
        att = [[0] * max_seq for _ in range(n)]
        mpos = [[0] * max_opts for _ in range(n)]
        qtypes = [item[2] for item in chunk]
        for row_idx, (seq, markers, _qt, _order) in enumerate(chunk):
            seq_len = len(seq)
            ids[row_idx][:seq_len] = seq
            att[row_idx][:seq_len] = [1] * seq_len
            for opt_idx, pos in enumerate(markers):
                mpos[row_idx][opt_idx] = pos
        return ids, att, mpos, qtypes

    def _infer_largha_chunk(
        self, chunk: list[tuple[list[int], list[int], int, list[int]]]
    ) -> list[list[float]]:
        raise NotImplementedError

    def _run_largha_items(
        self,
        items: list[tuple[list[int], list[int], int, list[int]]],
        preserved: str,
    ) -> list[list[float]]:
        try:
            if self._truncated_candidates:
                warnings.warn(
                    f"State truncated for {self._truncated_candidates} candidates; "
                    f"{preserved} preserved. See result metadata.",
                    UserWarning,
                    stacklevel=3,
                )
            raw_rows: list[list[float]] = []
            for offset in range(0, len(items), self.batch_size):
                chunk = items[offset : offset + self.batch_size]
                raw_rows.extend(self._infer_largha_chunk(chunk))
            if len(raw_rows) != len(items):
                raise BackendError("Backend returned missing candidate scores.")
            scaled_rows: list[list[float]] = []
            for (_seq, markers, qtype, order), raw in zip(items, raw_rows, strict=True):
                k = len(markers)
                if len(raw) < k:
                    raise BackendError("Backend returned fewer marker logits than options.")
                temp = self._temperatures[qtype]
                unpermuted = [0.0] * k
                for pos, orig_idx in enumerate(order):
                    value = float(raw[pos]) / temp
                    if not math.isfinite(value):
                        raise BackendError("Backend returned non-finite candidate scores.")
                    unpermuted[orig_idx] = value
                scaled_rows.append(unpermuted)
            return scaled_rows
        except (BackendError, InputTooLongError):
            raise
        except Exception as exc:
            raise BackendError(
                f"{self.name} inference failed on {self.device}: {type(exc).__name__}. "
                "Try device='cpu', a smaller batch_size, or a shorter max_length."
            ) from exc

    def _build_largha_decision_items(
        self, requests: list[DecisionRequest]
    ) -> list[tuple[list[int], list[int], int, list[int]]]:
        items: list[tuple[list[int], list[int], int, list[int]]] = []
        self._last_truncated = []
        for request in requests:
            is_score = bool(getattr(request, "_is_score", False))
            if is_score:
                qtype = QTYPE_SCORE
                options = [
                    f"level {idx}: {text}" for idx, text in enumerate(request.candidate_texts)
                ]
                canonical = False
            else:
                qtype = QTYPE_CHOICE
                options = list(request.candidate_texts)
                canonical = True
            items.append(
                self._build_largha_item(
                    state_text=request.state_text,
                    qtype=qtype,
                    question=request.question,
                    options=options,
                    canonical_sort=canonical,
                    labels=request.labels,
                    what="Question and choices",
                    truncation=resolve_truncation_mode(request, self.truncation),
                )
            )
            self._last_truncated.append(self._item_truncated)
        return items

    def _build_largha_statement_items(
        self, requests: list[StatementRequest]
    ) -> list[tuple[list[int], list[int], int, list[int]]]:
        from opendecision.guards import GUARD_NOUL_SPECS

        items: list[tuple[list[int], list[int], int, list[int]]] = []
        self._last_statement_truncated = []
        for request in requests:
            noul_opts = getattr(request, "_noul_options", None) or GUARD_NOUL_SPECS.get(
                request.statement
            )
            if noul_opts is not None:
                raw_question, pairs = noul_opts
                by_bool = {bool(flag): text for flag, text in pairs}
                false_desc = by_bool.get(False) or NOUL_FALSE_DEFAULT
                true_desc = by_bool.get(True) or NOUL_TRUE_DEFAULT
                question_text = raw_question
            else:
                question_text = request.statement
                false_desc = NOUL_FALSE_DEFAULT
                true_desc = NOUL_TRUE_DEFAULT
            items.append(
                self._build_largha_item(
                    state_text=request.state_text,
                    qtype=QTYPE_NOUL,
                    question=question_text,
                    options=[f"false: {false_desc}", f"true: {true_desc}"],
                    canonical_sort=False,
                    what="Statement",
                    truncation=resolve_truncation_mode(request, self.truncation),
                )
            )
            self._last_statement_truncated.append(self._item_truncated)
        return items

    def _score_largha_decisions(self, requests: list[DecisionRequest]) -> list[list[float]]:
        return self._run_largha_items(
            self._build_largha_decision_items(requests), "question and choices"
        )

    def _score_largha_statements(self, requests: list[StatementRequest]) -> list[list[float]]:
        rows = self._run_largha_items(self._build_largha_statement_items(requests), "statements")
        return [[row[1], LARGHA_NO_UNKNOWN, row[0]] for row in rows]

    def _score_largha_mixed(
        self,
        decisions: list[DecisionRequest],
        statements: list[StatementRequest],
    ) -> tuple[list[list[float]], list[list[float]]]:
        d_items = self._build_largha_decision_items(decisions)
        s_items = self._build_largha_statement_items(statements)
        all_items = [*d_items, *s_items]
        if not all_items:
            return [], []
        rows = self._run_largha_items(
            all_items, "question and choices" if decisions else "statements"
        )
        d_rows = rows[: len(d_items)]
        s_rows = [[row[1], LARGHA_NO_UNKNOWN, row[0]] for row in rows[len(d_items) :]]
        return d_rows, s_rows


class LarghaBackend(LarghaProtocolMixin):
    """Offline single-pass ``Phocinae/Phocinae-Largha-150M-v1`` PyTorch scorer."""

    supports_statements = True

    def __init__(
        self,
        *,
        name: str | None = None,
        model_id: str | None = None,
        revision: str | None = None,
        family: str | None = None,
        context_limit: int | None = None,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int | None = None,
        template: str = "default",
        precision: str | None = None,
        model_path: str | None = None,
        truncation: TruncationMode = "head_tail",
    ) -> None:
        self.truncation: TruncationMode = validate_truncation_mode(truncation)
        defaults = backend_options("largha")
        name = defaults["name"] if name is None else name
        model_id = defaults["model_id"] if model_id is None else model_id
        revision = defaults["revision"] if revision is None else revision
        family = defaults["family"] if family is None else family
        context_limit = int(defaults["context_limit"] if context_limit is None else context_limit)
        if max_length is None:
            max_length = default_max_length(context_limit)
        if batch_size < 1 or max_length < 16:
            raise BackendError("batch_size must be positive and max_length at least 16.")
        if max_length > context_limit:
            raise BackendError(f"{name} supports max_length up to {context_limit}.")
        if template not in {"default", "short"}:
            raise BackendError("template must be 'default' or 'short'.")
        if precision is not None and precision not in {"float32", "float16", "bfloat16"}:
            raise BackendError("precision must be float32, float16, or bfloat16.")
        if model_path is not None:
            raise BackendError(
                "Custom PyTorch model_path is unsupported because it would misstate model identity. "
                "Use the 'onnx' backend with a verified export manifest for local artifacts."
            )
        if precision is None and device != "auto":
            precision = default_precision(device)
        self.name = name
        self.model_id = model_id
        self.revision = revision
        self.family = family
        self.context_limit = context_limit
        self.device = device
        self.precision = precision
        self.batch_size = batch_size
        self.max_length = max_length
        self.template = template
        self.model_path = model_path
        self.max_options = MAX_OPTIONS
        self._temperatures: tuple[float, float, float] = DEFAULT_TEMPERATURES
        self._model_file_size_bytes = MODEL_SPECS.get(name, {}).get("weights_bytes")
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._lock = threading.RLock()
        self._truncated_candidates = 0
        self._item_truncated = False
        self._last_truncated: list[bool] = []
        self._last_statement_truncated: list[bool] = []
        self.load_time_ms: float | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "runtime": "transformers",
            "supports_statements": self.supports_statements,
            "family": self.family,
            "template": self.template,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "max_options": self.max_options,
            "scoring": "single-pass marker-gathered head with canonical choice ordering",
            "temperatures": list(self._temperatures),
            "local_files_only": True,
            "load_time_ms": self.load_time_ms,
            "model_file_size_bytes": self._model_file_size_bytes,
            "truncated_candidates": self._truncated_candidates,
            "truncation": f"state-{self.truncation}; full question and options preserved",
            "truncation_mode": self.truncation,
        }

    def load(self) -> None:
        """Load pinned safetensors and ``tokenizer/`` subfolder offline (`trust_remote_code=False`)."""
        with self._lock:
            if self._model is not None:
                return
            started = time.perf_counter()
            try:
                import torch
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise BackendError(
                    "Local inference requires optional dependencies. "
                    "Install with: pip install -e '.[inference]'"
                ) from exc
            target_device = select_device(self.device, torch)
            if self.name in MODEL_SPECS:
                check_memory(MODEL_SPECS[self.name], device=target_device)
            self.device = target_device
            if self.precision is None:
                self.precision = default_precision(self.device)
            if self.device == "cpu" and self.precision == "float16":
                raise BackendError("float16 on CPU is unsupported; use precision='float32'.")
            try:
                snapshot = Path(
                    snapshot_download(
                        repo_id=self.model_id,
                        revision=self.revision,
                        allow_patterns=LARGHA_ALLOW_PATTERNS,
                        local_files_only=True,
                    )
                )
                weights_path = snapshot / "model.safetensors"
                if not weights_path.is_file():
                    raise FileNotFoundError(f"Missing model.safetensors in {snapshot}")
                ecfg, rcfg = load_largha_configs(snapshot)
                temperatures = parse_largha_temperatures(rcfg.get("temperature"))
                tokenizer = load_largha_tokenizer(snapshot)
                dtype = getattr(torch, self.precision)
                model = build_largha_torch_model(
                    ecfg,
                    rcfg,
                    attn_implementation="sdpa",
                    compact_fp16_embeddings=(self.device == "cpu"),
                    compute_dtype=dtype,
                )
                stream_safetensors_into_module(weights_path, model, torch)
                if self.device != "cpu":
                    model.to(self.device)
                model.eval()
                self._tokenizer = tokenizer
                self._largha_special_ids()
            except BackendError:
                self._tokenizer = None
                raise
            except Exception as exc:
                self._tokenizer = None
                raise BackendError(
                    f"Cannot load cached {self.name} on {self.device}. "
                    f"Run 'opendecision pull {self.name}' first; if already cached, "
                    "check inference dependencies and try device='cpu'. "
                    f"Cause: {type(exc).__name__}: {exc}"
                ) from exc
            self._temperatures = temperatures
            self._model = model
            self._torch = torch
            self.load_time_ms = (time.perf_counter() - started) * 1000

    def ensure_loaded(self) -> None:
        self.load()

    def count_tokens(self, text: str) -> int:
        self.load()
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def _infer_largha_chunk(
        self, chunk: list[tuple[list[int], list[int], int, list[int]]]
    ) -> list[list[float]]:
        ids, att, mpos, qtypes = self._collate_largha_lists(chunk)
        torch = self._torch
        input_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(att, dtype=torch.long, device=self.device)
        marker_pos = torch.tensor(mpos, dtype=torch.long, device=self.device)
        qtype = torch.tensor(qtypes, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self._model(input_ids, attention_mask, marker_pos, qtype)
            return logits.detach().float().cpu().tolist()

    def score_choices(self, *, state: str, question: str, choices: list[str]) -> list[float]:
        from opendecision.schemas import DecisionRequest

        return self.score_batch([DecisionRequest(state=state, question=question, choices=choices)])[
            0
        ]

    def score_batch(self, requests: list[DecisionRequest]) -> list[list[float]]:
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_candidates = 0
            return self._score_largha_decisions(requests)

    def score_statements(self, requests: list[StatementRequest]) -> list[list[float]]:
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_candidates = 0
            return self._score_largha_statements(requests)

    def score_mixed(
        self,
        decisions: list[DecisionRequest],
        statements: list[StatementRequest],
    ) -> tuple[list[list[float]], list[list[float]]]:
        with self._lock:
            if not decisions and not statements:
                self._last_truncated = []
                self._last_statement_truncated = []
                self._truncated_candidates = 0
                return [], []
            self.load()
            self._truncated_candidates = 0
            return self._score_largha_mixed(decisions, statements)
