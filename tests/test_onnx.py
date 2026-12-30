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
        (
            lambda m: m.pop("readout", None),
            "largha_marker_head",
        ),
        (
            lambda m: m["readout"].pop("temperatures", None),
            "temperatures",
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


def test_onnx_load_rejects_unexpected_files_symlinks_and_checks_cpu_memory(tmp_path, monkeypatch):
    from opendecision import memory

    # 1. Unexpected unmanifested regular file in artifact root (including rl_agent_config.json).
    extra_dir = tmp_path / "extra-root"
    _write_dummy_artifact(extra_dir, source_name="largha")
    (extra_dir / "rl_agent_config.json").write_text(json.dumps({"temperature": [9.9, 9.9, 9.9]}))
    with pytest.raises(BackendError, match="Unexpected unmanifested file.*rl_agent_config.json"):
        create_backend("onnx", model_path=str(extra_dir)).load()

    # 2. Unexpected broken symlink in artifact root.
    broken_sym_dir = tmp_path / "broken-sym"
    _write_dummy_artifact(broken_sym_dir, source_name="tiny")
    (broken_sym_dir / "dangling.json").symlink_to(tmp_path / "does-not-exist.json")
    with pytest.raises(BackendError, match="Unexpected unmanifested file.*dangling.json"):
        create_backend("onnx", model_path=str(broken_sym_dir)).load()

    # 3. Unexpected file inside tokenizer/ subfolder.
    sub_dir = tmp_path / "extra-tokenizer-sub"
    _write_dummy_artifact(sub_dir, source_name="largha")
    (sub_dir / "tokenizer").mkdir()
    (sub_dir / "tokenizer" / "tokenizer.json").write_text("{}")
    with pytest.raises(
        BackendError, match="Unexpected unmanifested file.*tokenizer/tokenizer.json"
    ):
        create_backend("onnx", model_path=str(sub_dir)).load()

    # 4. CPU memory check runs before InferenceSession creation.
    mem_dir = tmp_path / "low-mem"
    _write_dummy_artifact(mem_dir, source_name="tiny")
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    monkeypatch.setattr(memory, "available_bytes", lambda: 1)
    with pytest.raises(BackendError, match="Not enough free memory to load tiny"):
        create_backend("onnx", model_path=str(mem_dir)).load()


def test_onnx_score_mixed_holds_lock_and_accumulates_truncation_counts(tmp_path):
    from opendecision.schemas import DecisionRequest, StatementRequest

    art_dir = tmp_path / "nli-mixed"
    _write_dummy_artifact(art_dir, source_name="tiny")
    backend = OnnxBackend(model_path=str(art_dir), max_length=48)

    class FakeSeries:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def astype(self, _dtype: object) -> FakeSeries:
            return self

        def tolist(self) -> list[float]:
            return self._values

    class FakeMatrix:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows

        def __getitem__(self, key: tuple[object, int]) -> FakeSeries:
            _, col = key
            return FakeSeries([float(r[col]) for r in self._rows])

    class WordNpTokenizer:
        pad_token_id = 0

        def encode(self, text, **kwargs):
            return text.split()

        def decode(self, ids, **kwargs):
            return " ".join(ids)

        def __call__(self, text, text_pair=None, **kwargs):
            if isinstance(text, str):
                return {"input_ids": text.split() + (text_pair or "").split() + ["SEP"]}
            return {"input_ids": [[0] * 4 for _ in range(len(text))]}

    class FakeSession:
        def run(self, _outputs, inputs):
            n = len(inputs["input_ids"])
            return [FakeMatrix([[1.5, -0.5, -1.0] for _ in range(n)])]

    class TrackingRLock:
        def __init__(self) -> None:
            self.depth = 0
            self.enter_events = 0
            self.max_depth = 0

        def __enter__(self) -> TrackingRLock:
            self.depth += 1
            self.enter_events += 1
            self.max_depth = max(self.max_depth, self.depth)
            return self

        def __exit__(self, *exc_info: object) -> None:
            self.depth -= 1

    backend._tokenizer = WordNpTokenizer()
    backend._model = FakeSession()
    backend._input_names = {"input_ids"}
    backend._entailment_index = 0
    backend._neutral_index = 1
    backend._contradiction_index = 2
    tracker = TrackingRLock()
    backend._lock = tracker  # type: ignore[assignment]

    # Empty score_mixed acquires outer lock and resets truncation state cleanly.
    assert backend.score_mixed([], []) == ([], [])
    assert tracker.enter_events == 1 and tracker.depth == 0

    long_state = " ".join(f"tok{i}" for i in range(120))
    short_state = "short clean state"

    # Case 1: truncated decision (2 candidates) + untruncated statement (0) -> count stays 2!
    tracker.enter_events = 0
    tracker.max_depth = 0
    with pytest.warns(UserWarning, match="State truncated for 2"):
        d_rows, s_rows = backend.score_mixed(
            [DecisionRequest(state=long_state, question="Which?", choices=["yes", "no"])],
            [StatementRequest(state=short_state, statement="claim holds")],
        )
    assert len(d_rows) == 1 and len(s_rows) == 1
    assert tracker.max_depth >= 2  # outer score_mixed lock held across inner score_batch/statements
    assert backend._last_truncated == [True]
    assert backend._last_statement_truncated == [False]
    assert backend.metadata["truncated_candidates"] == 2

    # Case 2: truncated decision (2 candidates) + truncated statement (1) -> accumulated to 3!
    with pytest.warns(UserWarning):
        backend.score_mixed(
            [DecisionRequest(state=long_state, question="Which?", choices=["yes", "no"])],
            [StatementRequest(state=long_state, statement="claim holds")],
        )
    assert backend._last_truncated == [True]
    assert backend._last_statement_truncated == [True]
    assert backend.metadata["truncated_candidates"] == 3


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


def test_export_onnx_copies_all_tokenizer_artifacts_refuses_dirty_dir_and_consolidates_external_data(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import export_onnx
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    snap = tmp_path / "full-tok-snap"
    snap.mkdir()
    _write_toy_wordlevel_tokenizer(snap / "tokenizer")
    # Populate optional JSON and non-JSON tokenizer/config artifacts across root and subfolders.
    (snap / "rl_agent_config.json").write_text(json.dumps({"head_layers": 2}))
    for json_extra in ("special_tokens_map.json", "added_tokens.json", "vocab.json"):
        (snap / "tokenizer" / json_extra).write_text("{}")
    for raw_extra in ("spm.model", "sentencepiece.bpe.model", "merges.txt", "vocab.txt"):
        (snap / "tokenizer" / raw_extra).write_text(f"payload-{raw_extra}")

    # Verify _copy_tokenizer_and_configs copies all 11 artifacts directly.
    copy_probe = tmp_path / "copy-probe"
    copy_probe.mkdir()
    (snap / "encoder").mkdir()
    (snap / "encoder" / "config.json").write_text(json.dumps({"model_type": "modernbert"}))
    copied_map = export_onnx._copy_tokenizer_and_configs(snap, copy_probe)
    for expected_art in (
        "config.json",
        "rl_agent_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "spm.model",
        "sentencepiece.bpe.model",
        "vocab.json",
        "merges.txt",
        "vocab.txt",
    ):
        assert expected_art in copied_map and (copy_probe / expected_art).is_file()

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
    ModernBertForSequenceClassification(nli_cfg).eval().save_pretrained(
        str(snap), safe_serialization=True
    )

    # 1. Refuses exporting into a non-empty directory with unmanifested leftover files.
    dirty_out = tmp_path / "dirty-out"
    dirty_out.mkdir()
    (dirty_out / "leftover.bin").write_bytes(b"stale")
    with pytest.raises(ValueError, match="unmanifested"):
        export_onnx.export("base", dirty_out, snapshot_dir=snap)

    # 2. Simulate >2 GiB external tensor scatter during torch.onnx.export and verify consolidation
    #    into a single model.onnx.data + complete manifest hashing of all 11 config/tokenizer files.
    real_torch_export = torch.onnx.export

    def scattered_torch_export(*args, **kwargs):
        result = real_torch_export(*args, **kwargs)
        onnx_file = Path(args[2])
        loaded = onnx.load(str(onnx_file))
        onnx_file.unlink()
        onnx.save_model(
            loaded,
            str(onnx_file),
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
        )
        return result

    monkeypatch.setattr(torch.onnx, "export", scattered_torch_export)
    clean_out = tmp_path / "consolidated-out"
    manifest = export_onnx.export("base", clean_out, snapshot_dir=snap)

    assert "model.onnx" in manifest["files"]
    assert "model.onnx.data" in manifest["files"]
    for artifact_name in (
        "config.json",
        "rl_agent_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "spm.model",
        "sentencepiece.bpe.model",
        "vocab.json",
        "merges.txt",
        "vocab.txt",
    ):
        assert artifact_name in manifest["files"], artifact_name

    # Every file on disk (except opendecision-manifest.json) is in manifest["files"]; zero scatter files left!
    disk_files = {p.name for p in clean_out.iterdir()} - {"opendecision-manifest.json"}
    assert disk_files == set(manifest["files"].keys())

    # Consolidated artifact loads and scores cleanly through OnnxBackend.
    dm = DecisionModel("onnx", model_path=str(clean_out), device="cpu", calibration=False)
    res = dm.choose(
        state="The account has a duplicate payment.",
        question="Which team?",
        choices=["billing", "technical"],
    )
    assert res.choice in {"billing", "technical"}
    assert dm.backend.metadata["model_file_size_bytes"] > (clean_out / "model.onnx").stat().st_size
