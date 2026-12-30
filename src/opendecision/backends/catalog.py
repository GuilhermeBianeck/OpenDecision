"""Audited upstream model identities. Never follow a moving branch at inference."""

from typing import Any

VERIFIED_DATE = "2026-12-30"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "tiny": {
        "name": "tiny",
        "model_id": "cross-encoder/nli-deberta-v3-xsmall",
        "revision": "a150876415327c80daeff35ca6f68f5ed8cf5c24",
        "family": "nli",
        "license": "Apache-2.0",
        "parameters": 70_831_107,
        "weights_bytes": 283_353_172,
        # Isolated model peak from benchmarks/reports/tiny-mps-test.json
        # (1.21 GB process peak RSS minus 512 MiB runtime overhead; 0.60 GB total RSS on CPU).
        "memory_bytes": 680_000_000,
        "context_limit": 512,
        "description": "DeBERTa-v3-xsmall NLI baseline; English.",
    },
    "base": {
        "name": "base",
        "model_id": "tasksource/ModernBERT-base-nli",
        "revision": "de4ab7e77845098b7fab7f6ab9d370ddff27b19c",
        "family": "nli",
        "license": "Apache-2.0",
        "parameters": 149_607_171,
        "weights_bytes": 598_442_860,
        # Isolated model peak from benchmarks/reports/base-mps-test.json
        # (1.33 GB process peak RSS minus 512 MiB runtime overhead).
        "memory_bytes": 800_000_000,
        "context_limit": 2048,
        "description": "ModernBERT NLI baseline; English; retained NLI verifier.",
    },
    "largha": {
        "name": "largha",
        "model_id": "Phocinae/Phocinae-Largha-150M-v1",
        "revision": "a57030322df13c8c55ab7a99b8b7b176e2c5aa85",
        "family": "largha",
        "license": "Apache-2.0",
        "parameters": 144_292_870,
        "weights_bytes": 288_603_268,
        # Isolated CPU float32 model footprint (1.37 GB total process RSS minus 512 MiB runtime overhead).
        "memory_bytes": 830_000_000,
        "context_limit": 8192,
        "description": (
            "Phocinae-Largha-150M-v1 typed decision encoder (mmBERT-small + 2-layer marker head); "
            "single-pass CPU/ONNX default."
        ),
    },
    "smart": {
        "name": "smart",
        "model_id": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
        "revision": "8c14a4e9e6321deaf572544339b16b8d6bbe8886",
        "family": "reward",
        "license": "Apache-2.0",
        "parameters": 596_050_944,
        "weights_bytes": 1_192_137_232,
        # 1.19 GB bf16 weights plus non-overhead host buffers from benchmarks/reports/smart-mps-test.json
        # (0.90 GB host peak RSS alongside Metal GPU weights).
        "memory_bytes": 1_560_000_000,
        # Upstream recommends remaining within its 16,384-token training length.
        "context_limit": 16384,
        "description": "Skywork Qwen3 reward scorer; no text generation.",
    },
    "decoder": {
        "name": "decoder",
        "model_id": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "family": "decoder",
        "license": "Apache-2.0",
        "parameters": 596_049_920,
        "weights_bytes": 1_503_300_328,
        # 1.50 GB bf16 weights plus non-overhead host/KV buffers from benchmarks/reports/decoder-mps-test.json
        # (1.14 GB host peak RSS alongside Metal GPU weights).
        "memory_bytes": 2_110_000_000,
        # Upstream context is 32,768 tokens; the default limit caps at 2,048.
        "context_limit": 32768,
        "description": "Qwen3 0.6B decoder; encodes each state once and reads option letters.",
    },
    "saif": {
        "name": "saif",
        "model_id": "Ggabc/saif-2b-r3-mlx-4bit",
        "revision": "3c0144179d34b8cdd4998fe6cb3b1daacc0013f1",
        "family": "decision-mlx",
        "license": "Apache-2.0",
        "parameters": 2_000_000_000,
        "weights_bytes": 1_059_405_200,
        # Peak Metal memory measured up to the full 16,384-token context (2.17 GB at 4k two-way,
        # 2.31 GB at 8k default prefill, 2.41 GB at 16k prefill).
        "memory_bytes": 2_420_000_000,
        "context_limit": 16384,
        "two_way": True,
        "prompt_format": "saif-di-v1",
        "description": (
            "Saif 2B r3, a pure-text Apache-2.0 decision-merged Qwen3.5 2B, MLX affine Q4; "
            "low-memory Apple-silicon auto fallback."
        ),
    },
    "saif_torch": {
        "name": "saif_torch",
        "model_id": "GyrTech/saif-2b-r3",
        "revision": "7ba150ddefb31046a7449d64793497e28cfede99",
        "family": "decoder",
        "license": "Apache-2.0",
        "parameters": 2_000_000_000,
        "weights_bytes": 3_763_687_248,
        # Peak bf16 GPU memory across 4,096-token two-way and 8,192-token prefill prompts.
        "memory_bytes": 4_700_000_000,
        "context_limit": 32768,
        "two_way": True,
        "prompt_format": "saif-di-v1",
        "description": (
            "Saif 2B r3, pure-text Apache-2.0 decision-merged Qwen3.5 2B (PyTorch bf16/fp32); "
            "5-8 GB CUDA decision backend."
        ),
    },
    "qwen35": {
        "name": "qwen35",
        "model_id": "mlx-community/Qwen3.5-2B-4bit",
        "revision": "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
        "family": "decoder-mlx",
        "license": "Apache-2.0",
        "parameters": 2_000_000_000,
        "weights_bytes": 1_722_271_785,
        # Peak measured on the longest public benchmark states at full context.
        "memory_bytes": 2_570_000_000,
        # The checkpoint supports 262,144 tokens; 32,768 is measured to fit 16 GB.
        "context_limit": 32768,
        "description": "Qwen3.5 2B, MLX affine Q4; general local decision candidate.",
    },
    "lfm25": {
        "name": "lfm25",
        "model_id": "LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit",
        "revision": "7ccafdb04c36936f4f1c4685198c6c9a40275932",
        "family": "decoder-mlx",
        "license": "LFM-1.0",
        "deprecated": True,
        "parameters": 1_200_000_000,
        "weights_bytes": 658_540_250,
        # Peak measured on the longest public benchmark states at full context.
        "memory_bytes": 1_450_000_000,
        "context_limit": 8192,
        "description": (
            "Deprecated legacy LFM2.5 1.2B instruct (non-OSI LFM-1.0); use 'saif' or 'lightning' "
            "(Apache-2.0)."
        ),
    },
    "qwen35_4b": {
        "name": "qwen35_4b",
        "model_id": "mlx-community/Qwen3.5-4B-4bit",
        "revision": "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
        "family": "decoder-mlx",
        "license": "Apache-2.0",
        "parameters": 4_000_000_000,
        "weights_bytes": 3_034_300_695,
        # Peak measured on the longest public benchmark states at full context.
        "memory_bytes": 4_470_000_000,
        # The checkpoint supports 262,144 tokens; 32,768 is measured to fit 16 GB.
        "context_limit": 32768,
        "description": "Qwen3.5 4B, MLX affine Q4; quality-focused local decision candidate.",
    },
    "lfm25_26b": {
        "name": "lfm25_26b",
        "model_id": "LiquidAI/LFM2.5-2.6B-MLX-4bit",
        "revision": "04efa23776ce61ec34ec95ec34c859854c89542b",
        "family": "decoder-mlx",
        "license": "LFM-1.0",
        "deprecated": True,
        "parameters": 2_600_000_000,
        "weights_bytes": 1_583_152_892,
        "context_limit": 8192,
        "description": (
            "Deprecated legacy LFM2.5 2.6B (non-OSI LFM-1.0); use 'saif' or 'lightning' "
            "(Apache-2.0)."
        ),
    },
    "lightning": {
        "name": "lightning",
        "model_id": "Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit",
        "revision": "bc1df1f5d81834489f2c6ff1dc6cd2c02412d702",
        "family": "decision-mlx",
        "license": "Apache-2.0",
        "parameters": 4_000_000_000,
        "weights_bytes": 3_034_301_568,
        # Peak Metal memory measured on 4,096-token two-way and 8,192-token prefill prompts.
        "memory_bytes": 4_210_000_000,
        # The checkpoint supports 262,144 tokens. 16,384 peaks at ~4.2 GB; 32,768
        # left less free memory than a 16 GB desktop session should give up.
        "context_limit": 16384,
        "two_way": True,
        "prompt_format": "cygnet-trimmed-v2",
        "description": (
            "H2O-Lightning 4B v2.0.6, a decision-trained Qwen3.5 4B, MLX affine Q4; "
            "scored two-way under its Cygnet v2 training prompt."
        ),
    },
    "lightning_torch": {
        "name": "lightning_torch",
        "model_id": "h2oai/h2o-lightning-4b",
        "revision": "16910602afefc1ac381cc2a2e6f4fd51856b8ac4",
        "family": "decoder",
        "license": "Apache-2.0",
        "parameters": 4_000_000_000,
        "weights_bytes": 9_319_828_160,
        # Peak bf16 GPU memory budget for >= 10 GB CUDA auto selection.
        "memory_bytes": 10_000_000_000,
        "context_limit": 32768,
        "two_way": True,
        "prompt_format": "cygnet-trimmed-v2",
        "description": (
            "H2O-Lightning 4B v2.0.6, decision-trained Qwen3.5 4B (PyTorch bf16/fp32); "
            ">=10 GB CUDA decision backend."
        ),
    },
    "lightning_vision": {
        "name": "lightning_vision",
        "model_id": "Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit",
        "revision": "bc1df1f5d81834489f2c6ff1dc6cd2c02412d702",
        "family": "decision-vlm",
        "license": "Apache-2.0",
        "parameters": 4_000_000_000,
        "weights_bytes": 3_034_301_568,
        # 4.08 GB peak across < 0.80 3.28 MP adaptive re-reads and 8-image assets requests
        # in benchmarks/reports/vision/receipt_ui_probe.json (4,080,977,365 bytes).
        "memory_bytes": 4_081_000_000,
        "context_limit": 16384,
        "prompt_format": "cygnet-trimmed-v2",
        "image_reread_below": 0.80,
        "description": (
            "lightning with its vision tower through mlx-vlm: up to 8 images via images or "
            "assets maps, with < 0.80 3.28 MP adaptive re-read; experimental."
        ),
    },
    "multilingual": {
        "name": "multilingual",
        "model_id": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "family": "reranker",
        "license": "Apache-2.0",
        "parameters": 567_755_777,
        "weights_bytes": 2_271_071_852,
        # Isolated model peak from benchmarks/reports/multilingual-mps-test.json
        # (4.13 GB process peak RSS minus 512 MiB runtime overhead).
        "memory_bytes": 3_600_000_000,
        "context_limit": 8192,
        "description": "Multilingual BGE relevance scorer; experimental decision adapter.",
    },
}


OPTIONAL_BACKEND_KEYS = (
    "two_way",
    "prompt_format",
    "permutations",
    "order_cutoff",
    "reread_below",
    "reread_max_tokens",
    "image_reread_below",
)


def backend_options(name: str) -> dict[str, Any]:
    """Select model constructor fields, excluding display-only metadata."""
    spec = MODEL_SPECS[name]
    options = {
        key: spec[key] for key in ("name", "model_id", "revision", "family", "context_limit")
    }
    for key in OPTIONAL_BACKEND_KEYS:
        if key in spec:
            options[key] = spec[key]
    return options
