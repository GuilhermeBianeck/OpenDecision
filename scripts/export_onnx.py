#!/usr/bin/env python3
"""Export a pinned encoder checkpoint to a content-addressed ONNX artifact.

Supports audited encoder checkpoints across ``nli`` (``tiny``, ``base``),
``reranker`` (``multilingual``), and ``largha`` (``Phocinae-Largha-150M-v1``
single-pass marker-gathered decision head).

This is an explicit, optional operation. It requires ``.[inference,onnx]`` and
an already cached model; it never downloads weights or replaces a registered
model. The resulting directory can be passed to ``DecisionModel('onnx',
model_path='...')`` from Python.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

TOKENIZER_ARTIFACTS: tuple[str, ...] = (
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "merges.txt",
    "vocab.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_tokenizer_and_configs(snapshot: Path, output: Path) -> dict[str, Path]:
    """Copy root/subfolder config and tokenizer artifacts into a flat ONNX artifact dir."""
    copied: dict[str, Path] = {}
    cfg_src = snapshot / "config.json"
    if not cfg_src.is_file():
        cfg_src = snapshot / "encoder" / "config.json"
    if cfg_src.is_file():
        shutil.copy2(cfg_src, output / "config.json")
        copied["config.json"] = output / "config.json"

    rl_cfg = snapshot / "rl_agent_config.json"
    if rl_cfg.is_file():
        shutil.copy2(rl_cfg, output / "rl_agent_config.json")
        copied["rl_agent_config.json"] = output / "rl_agent_config.json"

    for filename in TOKENIZER_ARTIFACTS:
        for candidate in (snapshot / filename, snapshot / "tokenizer" / filename):
            if candidate.is_file():
                shutil.copy2(candidate, output / filename)
                copied[filename] = output / filename
                break
    return copied


def _prepare_output_directory(output: Path) -> None:
    """Ensure ``output`` has no unmanifested leftover files before export begins."""
    if not output.exists():
        output.mkdir(parents=True, exist_ok=True)
        return
    if not output.is_dir() or output.is_symlink():
        raise ValueError(f"Output path {output} must be a regular directory.")
    entries = list(output.iterdir())
    if not entries:
        return
    manifest_file = output / "opendecision-manifest.json"
    if not manifest_file.is_file() or manifest_file.is_symlink():
        raise ValueError(
            f"Output directory {output} already exists and contains unmanifested files; "
            "export into an empty directory."
        )
    try:
        prev = json.loads(manifest_file.read_text(encoding="utf-8"))
        prev_files = prev.get("files")
        if not isinstance(prev_files, dict):
            raise ValueError("invalid previous manifest files")
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Output directory {output} contains an invalid manifest; export into an empty directory."
        ) from exc
    allowed_prev = {"opendecision-manifest.json", *prev_files.keys()}
    for entry in entries:
        if entry.is_symlink() or not entry.is_file() or entry.name not in allowed_prev:
            raise ValueError(
                f"Output directory {output} contains unmanifested entry {entry.name!r}; "
                "export into an empty directory."
            )
    for entry in entries:
        entry.unlink()


def _iter_graph_tensors(graph: Any) -> Iterator[Any]:
    """Yield every TensorProto inside ``graph`` and any nested subgraphs."""
    import onnx

    yield from graph.initializer
    for sparse in graph.sparse_initializer:
        yield sparse.values
        yield sparse.indices
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                yield attr.t
            elif attr.type == onnx.AttributeProto.TENSORS:
                yield from attr.tensors
            elif attr.type == onnx.AttributeProto.GRAPH:
                yield from _iter_graph_tensors(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    yield from _iter_graph_tensors(subgraph)


def _consolidate_external_data(output: Path, onnx_path: Path) -> None:
    """Consolidate external ONNX tensor scatter files (>2 GiB models) into ``model.onnx.data``."""
    import onnx
    from onnx.external_data_helper import uses_external_data

    proto = onnx.load(str(onnx_path), load_external_data=False)
    has_external = any(uses_external_data(t) for t in _iter_graph_tensors(proto.graph))
    scatter_files = [
        entry
        for entry in output.iterdir()
        if entry.name != onnx_path.name and entry.is_file() and not entry.is_symlink()
    ]
    if not has_external:
        for stale in scatter_files:
            stale.unlink()
        return
    full_model = onnx.load(str(onnx_path), load_external_data=True)
    onnx_path.unlink()
    for scatter in scatter_files:
        scatter.unlink()
    onnx.save_model(
        full_model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
    )


def export(
    source: str,
    output: Path,
    precision: str = "float32",
    *,
    snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    from opendecision.backends.catalog import MODEL_SPECS
    from opendecision.backends.largha import (
        LARGHA_ALLOW_PATTERNS,
        build_largha_torch_model,
        load_largha_configs,
        parse_largha_temperatures,
    )
    from opendecision.backends.onnx import ENCODER_ONNX_FAMILIES, manifest_identity

    if source not in MODEL_SPECS:
        raise ValueError(f"Unknown source model {source!r}; choose one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[source]
    family = spec["family"]
    if family not in ENCODER_ONNX_FAMILIES:
        raise ValueError(
            f"ONNX export supports encoder families {sorted(ENCODER_ONNX_FAMILIES)}; "
            f"{source!r} has family {family!r}"
        )
    if precision not in {"float32", "int8-dynamic"}:
        raise ValueError("precision must be float32 or int8-dynamic")
    try:
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install optional export dependencies with pip install -e '.[inference,onnx]'"
        ) from exc

    if snapshot_dir is not None:
        snapshot = Path(snapshot_dir).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download

        allow_patterns = (
            [*LARGHA_ALLOW_PATTERNS, "added_tokens.json", "tokenizer/added_tokens.json"]
            if family == "largha"
            else [
                "config.json",
                "encoder/config.json",
                "rl_agent_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "vocab.txt",
                "merges.txt",
                "spm.model",
                "sentencepiece.bpe.model",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/special_tokens_map.json",
                "tokenizer/added_tokens.json",
                "tokenizer/vocab.json",
                "tokenizer/vocab.txt",
                "tokenizer/merges.txt",
                "tokenizer/spm.model",
                "tokenizer/sentencepiece.bpe.model",
                "model.safetensors",
                "model-*.safetensors",
                "model.safetensors.index.json",
                "README.md",
            ]
        )
        snapshot = Path(
            snapshot_download(
                spec["model_id"],
                revision=spec["revision"],
                allow_patterns=allow_patterns,
                local_files_only=True,
            )
        )

    output = output.expanduser().resolve()
    _prepare_output_directory(output)
    onnx_path = output / "model.onnx"

    if family == "largha":
        ecfg, rcfg = load_largha_configs(snapshot)
        temperatures = parse_largha_temperatures(rcfg.get("temperature"))
        model = build_largha_torch_model(ecfg, rcfg, attn_implementation="eager")
        state_dict = load_file(str(snapshot / "model.safetensors"))
        state_dict.pop("temperature", None)
        missing, unexpected = model.load_state_dict(
            {k: v.float() for k, v in state_dict.items()}, strict=False
        )
        if missing or unexpected:
            raise RuntimeError(
                f"Largha safetensors key mismatch (missing={missing}, unexpected={unexpected})"
            )
        model.float().eval()

        vocab_hi = max(8, min(int(ecfg.get("vocab_size", 256)) - 1, 200))
        sample_ids = torch.randint(5, vocab_hi, (2, 16), dtype=torch.long)
        sample_att = torch.ones((2, 16), dtype=torch.long)
        sample_att[1, 12:] = 0
        sample_mpos = torch.tensor([[2, 5, 8], [1, 4, 0]], dtype=torch.long)
        sample_qt = torch.tensor([0, 2], dtype=torch.long)
        torch.onnx.export(
            model,
            (sample_ids, sample_att, sample_mpos, sample_qt),
            onnx_path,
            input_names=["input_ids", "attention_mask", "marker_pos", "qtype"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "marker_pos": {0: "batch", 1: "options"},
                "qtype": {0: "batch"},
                "logits": {0: "batch", 1: "options"},
            },
            opset_version=17,
            dynamo=False,
        )
        readout: dict[str, Any] = {
            "mode": "largha_marker_head",
            "family": "largha",
            "temperatures": list(temperatures),
            "head_layers": int(rcfg.get("head_layers", 2)),
        }
    else:
        from transformers import AutoConfig

        subfolder = "tokenizer" if (snapshot / "tokenizer" / "tokenizer.json").is_file() else ""
        tok_kwargs: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
        if subfolder:
            tok_kwargs["subfolder"] = subfolder
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), **tok_kwargs)
        cfg = AutoConfig.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=False
        )
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        model_kwargs: dict[str, Any] = {
            "config": cfg,
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
            "attn_implementation": "eager",
        }
        seq_model = AutoModelForSequenceClassification.from_pretrained(
            str(snapshot), **model_kwargs
        ).eval()
        sample = tokenizer(
            ["The account has a duplicate payment.", "Short premise."],
            ["This is a billing issue.", "Short."],
            padding=True,
            return_tensors="pt",
        )
        allowed = [
            name for name in ("input_ids", "attention_mask", "token_type_ids") if name in sample
        ]

        class Wrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, *values: Any) -> Any:
                inputs = dict(zip(allowed, values, strict=True))
                return self.inner(**inputs).logits

        wrapper = Wrapper(seq_model).eval()
        dynamic_axes: dict[str, dict[int, str]] = {
            name: {0: "batch", 1: "sequence"} for name in allowed
        }
        dynamic_axes["logits"] = {0: "batch"}
        torch.onnx.export(
            wrapper,
            tuple(sample[name] for name in allowed),
            onnx_path,
            input_names=allowed,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False,
        )
        readout = {
            "mode": "sequence_classification",
            "family": family,
        }

    _consolidate_external_data(output, onnx_path)

    if precision == "int8-dynamic":
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
        except ImportError as exc:
            raise RuntimeError("Install onnxruntime to create an INT8 artifact") from exc
        quantized = output / "model.int8.onnx"
        quant_kwargs: dict[str, Any] = {"weight_type": QuantType.QInt8}
        if (
            output / "model.onnx.data"
        ).is_file() and "use_external_data_format" in inspect.signature(
            quantize_dynamic
        ).parameters:
            quant_kwargs["use_external_data_format"] = True
        quantize_dynamic(str(onnx_path), str(quantized), **quant_kwargs)
        onnx_path.unlink()
        for ext_name in ("model.onnx.data", "model.onnx_data"):
            ext_path = output / ext_name
            if ext_path.is_file():
                ext_path.unlink()
        quantized.rename(onnx_path)
        _consolidate_external_data(output, onnx_path)

    copied = _copy_tokenizer_and_configs(snapshot, output)
    expected_names = {"model.onnx", *copied.keys()}
    if (output / "model.onnx.data").is_file():
        expected_names.add("model.onnx.data")

    files: dict[str, str] = {}
    for entry in sorted(output.iterdir(), key=lambda p: p.name):
        if entry.name == "opendecision-manifest.json":
            continue
        if entry.is_symlink() or not entry.is_file():
            raise RuntimeError(
                f"Unexpected non-regular file in ONNX export directory: {entry.name}"
            )
        if entry.name not in expected_names:
            raise RuntimeError(
                f"Refusing leftover unmanifested file in ONNX export directory: {entry.name}"
            )
        files[entry.name] = _sha256(entry)
    manifest: dict[str, Any] = {
        "format": "opendecision-onnx-v1",
        "source": {
            "name": source,
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "family": family,
        },
        "readout": readout,
        "precision": precision,
        "files": files,
    }
    manifest["artifact_sha256"] = manifest_identity(manifest)
    manifest_path = output / "opendecision-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="tiny")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", default="float32", choices=("float32", "int8-dynamic"))
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.precision), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
