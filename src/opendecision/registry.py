"""Model catalog and explicit, pinned downloads; normal inference stays offline."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

from opendecision.backends.base import DecisionBackend
from opendecision.backends.catalog import (
    MODEL_SPECS,
    OPTIONAL_BACKEND_KEYS,
    VERIFIED_DATE,
    backend_options,
)
from opendecision.errors import BackendError
from opendecision.memory import check_memory

# Do not fetch pickle weights, Python modules, unrelated ONNX variants, or assets.
DOWNLOAD_PATTERNS = [
    ".gitattributes",
    "config.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spm.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "README.md",
    "LICENSE*",
    "NOTICE*",
]


def default_model(device: str = "auto") -> str:
    """The model ``auto`` resolves to on this machine.

    Apple silicon gets ``lightning``, the decision-trained 4B model: 208 of the
    231 public benchmark items and 0.946 objective accuracy on the committed
    test split. When free memory cannot hold it, ``auto`` falls back to ``saif``
    (pure-text Apache-2.0 2B decision merge, 2.42 GB peak) and then to ``base``
    or ``tiny`` rather than refusing to start. Every other platform keeps the
    portable baseline, which needs no MLX runtime.
    """
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    if not (apple and device in {"auto", "mps"}):
        return "base"
    for candidate in ("lightning", "saif", "base"):
        try:
            check_memory(MODEL_SPECS[candidate])
            return candidate
        except BackendError:
            continue
    return "tiny"


def _resolve_name(name: str, device: str = "auto") -> str:
    aliases = {
        "auto": "base",
        "bge": "multilingual",
        "modernbert": "base",
        "deberta": "tiny",
        "qwen": "decoder",
        "qwen3.5": "qwen35",
        "lfm": "lfm25",
        "h2o": "lightning",
        "saif-2b": "saif",
        "saif-2b-r3": "saif",
        "saif-torch": "saif_torch",
    }
    if name == "auto":
        return default_model(device)
    resolved = aliases.get(name, name)
    if resolved == "saif" and device in {"cuda", "cpu"}:
        return "saif_torch"
    if resolved not in {*MODEL_SPECS, "demo", "onnx"}:
        raise BackendError(
            f"Unknown model {name!r}. Choose tiny, base, smart, multilingual, decoder, "
            "saif, saif_torch, qwen35, lfm25, lightning, lightning_vision, demo, or onnx."
        )
    return resolved


def list_models() -> list[dict[str, Any]]:
    """Return a copy of model facts without importing torch or accessing the network."""
    models = [{**spec, "license_verified_at": VERIFIED_DATE} for spec in MODEL_SPECS.values()]
    models.append(
        {
            "name": "demo",
            "model_id": "opendecision/token-overlap-demo",
            "revision": "demo-v1",
            "family": "infrastructure-fixture",
            "license": "MIT",
            "parameters": 0,
            "weights_bytes": 0,
            "description": "Deterministic token overlap; no learned decision quality.",
        }
    )
    models.append(
        {
            "name": "onnx",
            "model_id": "local-export",
            "revision": "content-addressed at export",
            "family": "nli",
            "license": "inherits source checkpoint",
            "parameters": None,
            "weights_bytes": None,
            "description": "CPU ONNX export; requires model_path with an export manifest.",
        }
    )
    return models


# Backends that read options as a lettered list and so can average over orders.
DECODERS = frozenset(
    name
    for name, spec in MODEL_SPECS.items()
    if spec["family"] in {"decoder", "decoder-mlx", "decision-mlx"}
)


def create_backend(name: str = "base", device: str = "auto", **kwargs: Any) -> DecisionBackend:
    """Construct a lazy backend; auto prefers lightning (or saif) on Apple silicon."""
    if name == "auto":
        resolved = default_model(device)
    else:
        resolved = _resolve_name(name, device)
    if kwargs.get("permutations", 1) != 1 and resolved not in DECODERS:
        raise BackendError(
            f"Order averaging applies to decoder backends ({', '.join(sorted(DECODERS))}); "
            f"{resolved} scores each option on its own and is already order-invariant."
        )
    if resolved == "onnx":
        from opendecision.backends.onnx import OnnxBackend

        if not kwargs.get("model_path"):
            raise BackendError("ONNX requires model_path pointing to a verified export directory.")
        return OnnxBackend(device=device, **kwargs)
    if resolved == "demo":
        from opendecision.backends.demo import DemoBackend

        return DemoBackend()

    def _spec_options(target: str, extra: dict[str, Any]) -> dict[str, Any]:
        opts = backend_options(target)
        for key in OPTIONAL_BACKEND_KEYS:
            if key in extra:
                opts.pop(key, None)
        return opts

    if resolved in {"decoder", "saif_torch"}:
        from opendecision.backends.decoder import DecoderBackend

        if resolved == "saif_torch" and kwargs.get("max_length") is None:
            kwargs = {**kwargs, "max_length": 8192}
        return DecoderBackend(**_spec_options(resolved, kwargs), device=device, **kwargs)
    if resolved == "lightning_vision":
        from opendecision.backends.vision_mlx import VisionDecisionBackend

        return VisionDecisionBackend(**_spec_options(resolved, kwargs), device=device, **kwargs)
    if resolved in {"lightning", "saif"}:
        from opendecision.backends.decision_mlx import DecisionMLXBackend

        return DecisionMLXBackend(**_spec_options(resolved, kwargs), device=device, **kwargs)
    if resolved in {"qwen35", "lfm25", "qwen35_4b", "lfm25_26b"}:
        from opendecision.backends.decoder import LETTERS
        from opendecision.backends.mlx_decoder import MLXDecoderBackend

        if resolved in {"lfm25", "lfm25_26b"}:
            # LFM2.5's 64k vocabulary splits 3 Greek labels in WIDE_LABELS ('ζ', 'ξ', 'ψ').
            kwargs = {"labels": tuple(LETTERS), **kwargs}
        return MLXDecoderBackend(**_spec_options(resolved, kwargs), device=device, **kwargs)
    from opendecision.backends.bge_reranker import BGERerankerBackend
    from opendecision.backends.deberta import DebertaBackend
    from opendecision.backends.modernbert import ModernBertBackend
    from opendecision.backends.skywork_reward import SkyworkRewardBackend

    constructors = {
        "tiny": DebertaBackend,
        "base": ModernBertBackend,
        "smart": SkyworkRewardBackend,
        "multilingual": BGERerankerBackend,
    }
    return constructors[resolved](device=device, **kwargs)


def pull_model(name: str, device: str = "cpu") -> dict[str, Any]:
    """Explicitly download an audited revision, then load and smoke-test it offline.

    Files use the standard Hugging Face cache (including HF_HOME/HF_HUB_CACHE).
    No user input is ever sent to the Hub; the smoke input is a public fixture.
    """
    resolved = _resolve_name(name, device)
    if resolved == "onnx":
        raise BackendError("ONNX artifacts are local exports. Use scripts/export_onnx.py first.")
    if resolved == "demo":
        return {"name": "demo", "disk_bytes": 0, "verified": True, "infrastructure_only": True}
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise BackendError(
            "Install download/inference support: pip install -e '.[inference]'"
        ) from exc
    spec = MODEL_SPECS[resolved]
    try:
        path = Path(
            snapshot_download(
                repo_id=spec["model_id"],
                revision=spec["revision"],
                allow_patterns=DOWNLOAD_PATTERNS,
            )
        )
    except Exception as exc:
        raise BackendError(
            f"Could not download pinned {resolved}: {type(exc).__name__}. "
            "Check network connectivity and available disk space, then retry."
        ) from exc
    if not any(path.glob("*.safetensors")):
        raise BackendError("Downloaded snapshot contains no safetensors weights.")
    backend = create_backend(resolved, device=device)
    scores = backend.score_choices(
        state="The customer reports a duplicate card charge.",
        question="Which team should handle this?",
        choices=["billing support", "technical support"],
    )
    # Resolve symlinks before counting: HF snapshots refer to shared blob storage.
    files = {file.resolve() for file in path.rglob("*") if file.is_file()}
    return {
        **spec,
        "license_verified_at": VERIFIED_DATE,
        "path": str(path),
        "disk_bytes": sum(file.stat().st_size for file in files),
        "smoke_scores": scores,
        "verified": True,
        "device": backend.device,
        "precision": backend.precision,
    }
