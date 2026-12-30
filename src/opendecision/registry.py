"""Model catalog and explicit, pinned downloads; normal inference stays offline."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
import warnings
from pathlib import Path
from typing import Any

from opendecision import memory
from opendecision.backends.base import DecisionBackend
from opendecision.backends.catalog import (
    MODEL_SPECS,
    OPTIONAL_BACKEND_KEYS,
    VERIFIED_DATE,
    backend_options,
)
from opendecision.errors import BackendError

# Do not fetch pickle weights, Python modules, unrelated ONNX variants, or assets.
DOWNLOAD_PATTERNS = [
    ".gitattributes",
    "config.json",
    "encoder/config.json",
    "rl_agent_config.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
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
    "MODEL_CARD.md",
    "LICENSE*",
    "NOTICE*",
]

# Free VRAM thresholds (bytes) for discrete CUDA auto selection.
CUDA_LIGHTNING_VRAM_BYTES = 10_000_000_000
CUDA_SAIF_VRAM_BYTES = 5_000_000_000


def _cuda_available() -> bool:
    """Detect active CUDA availability without importing ``torch`` on CPU/Mac hosts."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and (
        os.name == "nt"
        or Path("/dev/nvidiactl").exists()
        or Path("/proc/driver/nvidia").exists()
        or Path("/dev/dxg").exists()
        or memory._nvidia_driver_present()
    ):
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch as torch_mod  # type: ignore[no-redef]
            except Exception:
                torch_mod = None
    if torch_mod is None:
        return False
    try:
        cuda = getattr(torch_mod, "cuda", None)
        return bool(cuda is not None and cuda.is_available())
    except Exception:
        return False


def default_model(device: str = "auto") -> str:
    """The model ``auto`` resolves to on this machine and target device.

    - **Apple silicon** (``device`` in ``{"auto", "mps"}``): ``lightning`` -> ``saif``
      -> ``largha`` -> ``tiny`` according to free unified memory.
    - **CUDA** (``device == "cuda"`` / ``"cuda:<idx>"`` or ``device == "auto"`` with
      CUDA available): ``>= 10 GB`` free VRAM -> ``lightning_torch``, ``5–10 GB`` ->
      ``saif_torch``, ``< 5 GB`` -> ``largha`` (falling back to ``tiny`` when free
      VRAM is below ``largha``'s footprint).
    - **CPU / other off-Mac devices**: ``largha`` when free RAM holds it, else ``tiny``.
    """
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    if apple and device in {"auto", "mps"}:
        avail = memory.available_memory_bytes("mps")
        for candidate in ("lightning", "saif", "largha"):
            try:
                memory.check_memory(MODEL_SPECS[candidate], available=avail, device="mps")
                return candidate
            except BackendError:
                continue
        return "tiny"

    is_cuda = (
        device == "cuda"
        or device.startswith("cuda:")
        or (not apple and device == "auto" and _cuda_available())
    )
    if is_cuda:
        if os.environ.get("OPENDECISION_SKIP_MEMORY_CHECK") == "1":
            return "lightning_torch"
        cuda_device = device if (device == "cuda" or device.startswith("cuda:")) else "cuda"
        avail = memory.available_memory_bytes(cuda_device)
        if avail is None:
            return "lightning_torch"
        largha_vram = int(MODEL_SPECS["largha"]["memory_bytes"])
        for candidate, floor in (
            ("lightning_torch", CUDA_LIGHTNING_VRAM_BYTES),
            ("saif_torch", CUDA_SAIF_VRAM_BYTES),
            ("largha", largha_vram),
        ):
            if avail >= floor:
                return candidate
        return "tiny"

    avail = memory.available_memory_bytes("cpu")
    try:
        memory.check_memory(MODEL_SPECS["largha"], available=avail, device="cpu")
        return "largha"
    except BackendError:
        return "tiny"


def _resolve_name(name: str, device: str = "auto", *, _stacklevel: int = 2) -> str:
    aliases = {
        "auto": "largha",
        "bge": "multilingual",
        "modernbert": "base",
        "deberta": "tiny",
        "phocinae": "largha",
        "largha-150m": "largha",
        "qwen": "decoder",
        "qwen3.5": "qwen35",
        "lfm": "lfm25",
        "h2o": "lightning",
        "lightning-torch": "lightning_torch",
        "saif-2b": "saif",
        "saif-2b-r3": "saif",
        "saif-torch": "saif_torch",
    }
    if name == "auto":
        return default_model(device)
    resolved = aliases.get(name, name)
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    use_torch_variant = (
        device in {"cuda", "cpu"} or device.startswith("cuda:") or (not apple and device == "auto")
    )
    if resolved == "saif" and use_torch_variant:
        return "saif_torch"
    if resolved == "lightning" and use_torch_variant:
        return "lightning_torch"
    if resolved not in {*MODEL_SPECS, "demo", "onnx"}:
        raise BackendError(
            f"Unknown model {name!r}. Choose tiny, base, smart, largha, multilingual, decoder, "
            "saif, saif_torch, qwen35, qwen35_4b, lightning, lightning_torch, lightning_vision, "
            "demo, or onnx."
        )
    spec = MODEL_SPECS.get(resolved)
    if spec is not None and spec.get("deprecated"):
        warnings.warn(
            f"Model {resolved!r} ({spec['model_id']}, license {spec['license']}) is deprecated "
            "under the OSI-only model policy; use 'saif' or 'lightning' (Apache-2.0) instead.",
            DeprecationWarning,
            stacklevel=_stacklevel,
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
            "family": "encoder-onnx",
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
    """Construct a lazy backend; auto selects by platform and free memory."""
    from opendecision.backends.decoder import validate_order_options, validate_reread_options

    if name == "auto":
        resolved = default_model(device)
    else:
        resolved = _resolve_name(name, device, _stacklevel=3)
    if "permutations" in kwargs or "order_cutoff" in kwargs:
        resolved_perms, _ = validate_order_options(
            kwargs.get("permutations", 1),
            kwargs.get("order_cutoff"),
        )
        if resolved_perms != 1 and resolved not in DECODERS:
            if resolved == "lightning_vision":
                raise BackendError("Order averaging is not available on the vision backend.")
            raise BackendError(
                f"Order averaging applies to decoder backends ({', '.join(sorted(DECODERS))}); "
                f"{resolved} scores each option on its own and is already order-invariant."
            )
        if resolved not in DECODERS and resolved != "lightning_vision":
            kwargs = {k: v for k, v in kwargs.items() if k not in {"permutations", "order_cutoff"}}
    if "reread_below" in kwargs or "reread_max_tokens" in kwargs:
        resolved_reread, _ = validate_reread_options(
            kwargs.get("reread_below"), kwargs.get("reread_max_tokens")
        )
        if resolved_reread is not None and resolved not in DECODERS:
            if resolved == "lightning_vision":
                raise BackendError(
                    "Conditional prefill re-read is not available on the vision backend."
                )
            raise BackendError(
                f"Conditional prefill re-read applies to decoder backends "
                f"({', '.join(sorted(DECODERS))}); {resolved} is a single-pass non-decoder backend."
            )
        if resolved not in DECODERS and resolved != "lightning_vision":
            kwargs = {
                k: v for k, v in kwargs.items() if k not in {"reread_below", "reread_max_tokens"}
            }
    if "image_reread_below" in kwargs:
        from opendecision.backends.vision_mlx import validate_image_reread_below

        resolved_img_reread = validate_image_reread_below(kwargs.get("image_reread_below"))
        if resolved_img_reread is not None and resolved != "lightning_vision":
            raise BackendError(
                "Adaptive image re-read applies to vision backends (lightning_vision); "
                f"{resolved} does not read images."
            )
        if resolved != "lightning_vision":
            kwargs = {k: v for k, v in kwargs.items() if k != "image_reread_below"}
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

    if resolved == "largha":
        from opendecision.backends.largha import LarghaBackend

        return LarghaBackend(**_spec_options(resolved, kwargs), device=device, **kwargs)
    if resolved in {"decoder", "saif_torch", "lightning_torch"}:
        from opendecision.backends.decoder import DecoderBackend

        if resolved in {"saif_torch", "lightning_torch"} and kwargs.get("max_length") is None:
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


def pull_model(name: str, device: str = "auto") -> dict[str, Any]:
    """Explicitly download an audited revision, then load and smoke-test it offline.

    Files use the standard Hugging Face cache (including HF_HOME/HF_HUB_CACHE).
    No user input is ever sent to the Hub; the smoke input is a public fixture.
    """
    resolved = _resolve_name(name, device, _stacklevel=3)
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
