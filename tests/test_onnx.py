"""Generalized ONNX manifest validation, tamper rejection, and toy ModernBERT parity tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from opendecision import DecisionModel
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.backends.largha import DEFAULT_TEMPERATURES
from opendecision.backends.onnx import OnnxBackend, hash_file, manifest_identity, read_manifest
from opendecision.errors import BackendError
from opendecision.registry import create_backend

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def _write_dummy_artifact(
    directory: Path,
    *,
    source_name: str = "tiny",
    include_readout: bool = True,
    precision: str = "float32",
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    spec = MODEL_SPECS[source_name]
    (directory / "model.onnx").write_bytes(b"dummy-onnx-bytes")
    cfg: dict[str, Any] = {"model_type": "modernbert", "num_labels": 1}
    if spec["family"] == "nli":
        cfg["id2label"] = {"0": "entailment", "1": "neutral", "2": "contradiction"}
    (directory / "config.json").write_text(json.dumps(cfg))
    (directory / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<pad>"}))
    (directory / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))

    files = {
        name: hash_file(directory / name)
        for name in ("model.onnx", "config.json", "tokenizer_config.json", "tokenizer.json")
    }
    manifest: dict[str, Any] = {
        "format": "opendecision-onnx-v1",
        "source": {
            "name": source_name,
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "family": spec["family"],
        },
        "precision": precision,
        "files": files,
    }
    if include_readout:
        if spec["family"] == "largha":
            manifest["readout"] = {
                "mode": "largha_marker_head",
                "family": "largha",
                "temperatures": list(DEFAULT_TEMPERATURES),
                "head_layers": 2,
            }
        else:
            manifest["readout"] = {
                "mode": "sequence_classification",
                "family": spec["family"],
            }
    else:
        manifest["source"].pop("family", None)
    manifest["artifact_sha256"] = manifest_identity(manifest)
    (directory / "opendecision-manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@pytest.mark.parametrize(
    ("source_name", "include_readout"),
    [
        ("tiny", False),  # backwards-compatible v1 manifest without readout
        ("tiny", True),
        ("base", True),
        ("multilingual", True),
        ("largha", True),
    ],
)
def test_read_manifest_accepts_all_audited_encoder_sources(tmp_path, source_name, include_readout):
    art_dir = tmp_path / f"{source_name}-{include_readout}"
    written = _write_dummy_artifact(
        art_dir, source_name=source_name, include_readout=include_readout
    )
    loaded = read_manifest(art_dir)
    assert loaded["artifact_sha256"] == written["artifact_sha256"]

    backend = create_backend("onnx", model_path=str(art_dir))
    assert isinstance(backend, OnnxBackend)
    assert backend.name == "onnx"
    assert backend.family == MODEL_SPECS[source_name]["family"]
    assert backend.supports_statements is (source_name in {"tiny", "base", "largha"})
    assert backend.revision == "sha256:" + written["artifact_sha256"]


@pytest.mark.parametrize(
    "mutate,err_match",
    [
        (lambda m: m["source"].update(name="decoder"), "supports encoder families"),
        (lambda m: m["source"].update(revision="0" * 40), "does not match the audited checkpoint"),
        (lambda m: m.update(precision="float16"), "unsupported precision"),
        (lambda m: m["files"].update({"../escape.onnx": "a" * 64}), "plain filenames"),
        (lambda m: m["files"].update({"extra.onnx": "not-hex"}), "invalid file digest"),
        (lambda m: m.update(artifact_sha256="f" * 64), "manifest identity mismatch"),
        (
            lambda m: m.update(readout={"mode": "sequence_classification", "family": "largha"}),
            "largha_marker_head",
        ),
    ],
)
def test_read_manifest_rejects_invalid_or_tampered_metadata(tmp_path, mutate, err_match):
    art_dir = tmp_path / "bad"
    manifest = _write_dummy_artifact(art_dir, source_name="largha")
    mutate(manifest)
    if err_match != "manifest identity mismatch":
        manifest["artifact_sha256"] = manifest_identity(manifest)
    (art_dir / "opendecision-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BackendError, match=err_match):
        read_manifest(art_dir)


def test_onnx_load_rejects_tampered_file_and_symlink_before_inference(tmp_path):
    art_dir = tmp_path / "tampered"
    _write_dummy_artifact(art_dir, source_name="largha")
    backend = create_backend("onnx", model_path=str(art_dir))
    (art_dir / "model.onnx").write_bytes(b"corrupted-weights")
    with pytest.raises(BackendError, match="integrity check failed for model.onnx"):
        backend.load()

    sym_dir = tmp_path / "symlinked"
    _write_dummy_artifact(sym_dir, source_name="base")
    outside = tmp_path / "outside.json"
    outside.write_bytes((sym_dir / "config.json").read_bytes())
    (sym_dir / "config.json").unlink()
    (sym_dir / "config.json").symlink_to(outside)
    sym_backend = create_backend("onnx", model_path=str(sym_dir))
    with pytest.raises(BackendError, match="integrity check failed for config.json"):
        sym_backend.load()


def _write_toy_wordlevel_tokenizer(tok_dir: Path) -> None:
    """Create a tiny self-contained HF fast WordLevel tokenizer JSON on disk."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok_dir.mkdir(parents=True, exist_ok=True)
    words = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "<mask>",
        "choice",
        "score",
        "noul",
        "question",
        ":",
        "false",
        "true",
        "level",
        "0",
        "1",
        "2",
        "allow",
        "ask",
        "deny",
        "billing",
        "technical",
        "The",
        "account",
        "has",
        "a",
        "duplicate",
        "payment",
        ".",
        "This",
        "is",
        "issue",
        "Short",
        "premise",
    ]
    vocab = {w: idx for idx, w in enumerate(words)}
    while len(vocab) < 64:
        vocab[f"tok_{len(vocab)}"] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "cls_token": "<bos>",
                "sep_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
                "mask_token": "<mask>",
                "model_max_length": 512,
            }
        )
    )


def test_end_to_end_toy_modernbert_largha_and_nli_onnx_export_and_parity(tmp_path, monkeypatch):
    """Export tiny 2-layer ModernBertConfig checkpoints (largha & base NLI) and verify ONNX parity."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import export_onnx
    from safetensors.torch import save_file
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    from opendecision.backends.largha import (
        LarghaBackend,
        build_largha_torch_model,
        load_largha_tokenizer,
        stream_safetensors_into_module,
    )

    torch.manual_seed(0)

    # 1. Toy Largha checkpoint (subfolder tokenizer/ + ModernBertModel + 2-layer marker head)
    largha_snap = tmp_path / "toy-largha-snap"
    largha_snap.mkdir()
    _write_toy_wordlevel_tokenizer(largha_snap / "tokenizer")
    ecfg = {
        "architectures": ["ModernBertForMaskedLM"],
        "model_type": "modernbert",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "local_attention": 8,
        "global_attn_every_n_layers": 2,
        "max_position_embeddings": 512,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "cls_token_id": 2,
        "sep_token_id": 1,
        "mask_token_id": 4,
    }
    rcfg = {
        "head_layers": 2,
        "max_len": 512,
        "head_max_len": 192,
        "temperature": [0.85, 0.80, 0.65],
    }
    (largha_snap / "config.json").write_text(json.dumps(ecfg))
    (largha_snap / "rl_agent_config.json").write_text(json.dumps(rcfg))

    toy_largha = build_largha_torch_model(ecfg, rcfg, attn_implementation="eager").eval()
    for p in toy_largha.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.05)
    sd = {k: v.contiguous() for k, v in toy_largha.state_dict().items()}
    sd["temperature"] = torch.ones(3, dtype=torch.float16)
    save_file(sd, str(largha_snap / "model.safetensors"))

    largha_onnx_dir = tmp_path / "toy-largha-onnx"
    manifest = export_onnx.export("largha", largha_onnx_dir, snapshot_dir=largha_snap)
    assert manifest["source"]["name"] == "largha"
    assert manifest["readout"]["mode"] == "largha_marker_head"

    # Build in-memory PyTorch LarghaBackend loaded from the same toy snapshot
    pt_backend = LarghaBackend(device="cpu")
    pt_backend.precision = "float32"
    pt_backend._tokenizer = load_largha_tokenizer(largha_snap)
    pt_backend._temperatures = (0.85, 0.80, 0.65)
    pt_backend._model = build_largha_torch_model(ecfg, rcfg, attn_implementation="eager").eval()
    stream_safetensors_into_module(largha_snap / "model.safetensors", pt_backend._model, torch)
    pt_backend._torch = torch

    pt_dm = DecisionModel(backend=pt_backend, calibration=False)
    ort_dm = DecisionModel("onnx", model_path=str(largha_onnx_dir), device="cpu", calibration=False)

    r_pt = pt_dm.choose(
        state="The account has a duplicate payment.",
        question="Which issue?",
        choices=["allow", "ask", "deny"],
        include_raw_scores=True,
    )
    r_ort = ort_dm.choose(
        state="The account has a duplicate payment.",
        question="Which issue?",
        choices=["allow", "ask", "deny"],
        include_raw_scores=True,
    )
    r_ort_rev = ort_dm.choose(
        state="The account has a duplicate payment.",
        question="Which issue?",
        choices=["deny", "ask", "allow"],
        include_raw_scores=True,
    )
    for key in ("allow", "ask", "deny"):
        assert r_ort.raw_scores[key] == pytest.approx(r_pt.raw_scores[key], abs=1e-4)
        assert r_ort.probabilities[key] == pytest.approx(r_pt.probabilities[key], abs=1e-4)
        assert r_ort_rev.probabilities[key] == pytest.approx(r_ort.probabilities[key], abs=1e-7)

    b_pt = pt_dm.boolean(state="The account has a duplicate payment.", question="duplicate payment")
    b_ort = ort_dm.boolean(
        state="The account has a duplicate payment.", question="duplicate payment"
    )
    assert b_ort.probability == pytest.approx(b_pt.probability, abs=1e-4)

    s_pt = pt_dm.score(state="Short premise.", question="level", levels=["allow", "ask", "deny"])
    s_ort = ort_dm.score(state="Short premise.", question="level", levels=["allow", "ask", "deny"])
    assert s_ort.score == pytest.approx(s_pt.score, abs=1e-4)

    # 2. Toy ModernBERT sequence-classification NLI checkpoint ("base")
    nli_snap = tmp_path / "toy-base-snap"
    nli_snap.mkdir()
    _write_toy_wordlevel_tokenizer(nli_snap)
    nli_cfg = ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        local_attention=8,
        global_attn_every_n_layers=2,
        max_position_embeddings=512,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        cls_token_id=2,
        sep_token_id=1,
        mask_token_id=4,
        num_labels=3,
        id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
        label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
        reference_compile=False,
    )
    toy_nli = ModernBertForSequenceClassification(nli_cfg).eval()
    toy_nli.save_pretrained(str(nli_snap), safe_serialization=True)

    base_onnx_dir = tmp_path / "toy-base-onnx"
    nli_manifest = export_onnx.export("base", base_onnx_dir, snapshot_dir=nli_snap)
    assert nli_manifest["source"]["name"] == "base"
    assert nli_manifest["readout"]["mode"] == "sequence_classification"

    ort_base = DecisionModel("onnx", model_path=str(base_onnx_dir), device="cpu", calibration=False)
    nli_res = ort_base.choose(
        state="The account has a duplicate payment.",
        question="Which team?",
        choices=["billing", "technical"],
    )
    assert set(nli_res.probabilities) == {"billing", "technical"}
    assert sum(nli_res.probabilities.values()) == pytest.approx(1.0)
    nli_bool = ort_base.boolean(
        state="The account has a duplicate payment.", question="duplicate payment"
    )
    assert nli_bool.method == "statement"
    assert nli_bool.unsupported is not None

    # Unsupported non-encoder source fails cleanly
    with pytest.raises(ValueError, match="supports encoder families"):
        export_onnx.export("decoder", tmp_path / "bad-decoder")

    # Confirm artifact_sha256 binds all files
    expected_sha = hashlib.sha256(
        json.dumps(
            {k: manifest[k] for k in ("format", "source", "readout", "precision", "files")},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert manifest["artifact_sha256"] == expected_sha
