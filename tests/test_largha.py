"""Protocol, option-order invariance, escaping, and offline smoke tests for LarghaBackend."""

from __future__ import annotations

import itertools
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from opendecision import ChoiceOption, DecisionModel
from opendecision.backends.largha import (
    DEFAULT_TEMPERATURES,
    QTYPE_CHOICE,
    QTYPE_NOUL,
    QTYPE_SCORE,
    LarghaBackend,
)
from opendecision.errors import BackendError
from opendecision.schemas import DecisionRequest


class StandInLarghaTokenizer:
    """Deterministic byte/word tokenizer exposing Largha's special IDs (0..4)."""

    pad_token = "<pad>"
    eos_token = "<eos>"
    bos_token = "<bos>"
    unk_token = "<unk>"
    mask_token = "<mask>"
    cls_token = "<bos>"
    sep_token = "<eos>"

    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2
    unk_token_id = 3
    mask_token_id = 4
    cls_token_id = 2
    sep_token_id = 1

    all_special_tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "<mask>",
        "<start_of_turn>",
        "<end_of_turn>",
    ]
    all_special_ids = [0, 1, 2, 3, 4, 5, 6]
    added_tokens_decoder: dict[int, Any] = {}

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "<mask>": 4,
            "<start_of_turn>": 5,
            "<end_of_turn>": 6,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split(" "):
            if not piece:
                continue
            tid = self._vocab.setdefault(piece, len(self._vocab) + 10)
            ids.append(tid)
        return ids

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        rev = {v: k for k, v in self._vocab.items()}
        return " ".join(rev.get(i, "?") for i in ids)


class RecordingLarghaBackend(LarghaBackend):
    """Dependency-free LarghaBackend double whose marker logits depend on sequence tokens AND position."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(device="cpu", **kwargs)
        self._tokenizer = StandInLarghaTokenizer()
        self._model = object()  # mark loaded
        self.precision = "float32"
        self.seen_chunks: list[
            tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]
        ] = []

    def load(self) -> None:
        return None

    def _infer_largha_chunk(
        self, chunk: list[tuple[list[int], list[int], int, list[int]]]
    ) -> list[list[float]]:
        ids, att, mpos, qtypes = self._collate_largha_lists(chunk)
        self.seen_chunks.append((ids, att, mpos, qtypes))
        rows: list[list[float]] = []
        for row_ids, row_att, row_mpos, qt in zip(ids, att, mpos, qtypes, strict=True):
            # Position-sensitive deterministic function of the option token right after <mask>
            # AND the marker's sequence index m: if canonical sorting were broken, reordering
            # choices would change m and flip decisions!
            valid_len = sum(row_att)
            seq_hash = sum((idx + 1) * tok for idx, tok in enumerate(row_ids[:valid_len])) % 97
            out_row: list[float] = []
            for m in row_mpos:
                next_tok = row_ids[min(m + 1, len(row_ids) - 1)]
                score = float((next_tok * 17 + m * 13 + qt * 7 + seq_hash) % 29) / 5.0
                out_row.append(score)
            rows.append(out_row)
        return rows


def test_largha_sequence_layout_markers_and_temperature_scaling():
    backend = RecordingLarghaBackend()
    scores = backend.score_choices(
        state="nginx restarted cleanly",
        question="Which action next?",
        choices=["deny", "allow", "ask"],
    )
    assert len(scores) == 3
    ids, att, mpos, qtypes = backend.seen_chunks[-1]
    assert qtypes == [QTYPE_CHOICE]
    seq = ids[0]
    assert att[0] == [1] * len(seq)
    # <bos> choice question: ... <eos> <mask> allow <mask> ask <mask> deny <eos> state <eos>
    assert seq[0] == StandInLarghaTokenizer.cls_token_id
    assert seq[-1] == StandInLarghaTokenizer.sep_token_id
    for marker in mpos[0]:
        assert seq[marker] == StandInLarghaTokenizer.mask_token_id
    # Options were placed in canonical alphabetical order ("allow", "ask", "deny")
    tok = backend._tokenizer
    first_opt_tokens = [seq[m + 1] for m in mpos[0]]
    assert first_opt_tokens == [
        tok.encode(" allow")[0],
        tok.encode(" ask")[0],
        tok.encode(" deny")[0],
    ]


def test_largha_exact_zero_option_order_flips_across_all_permutations():
    backend = RecordingLarghaBackend()
    model = DecisionModel(backend=backend, calibration=False)
    options = [
        ChoiceOption(label="allow", description="proceed automatically"),
        ChoiceOption(label="ask", description="request human review"),
        ChoiceOption(label="deny", description="block action"),
        ChoiceOption(label="escalate", description="page security team"),
    ]
    baseline = model.choose(
        state="The agent requested production write access.",
        question="How should the gate respond?",
        choices=options,
        include_raw_scores=True,
    )
    baseline_seq = backend.seen_chunks[-1][0][0]
    for perm in itertools.permutations(options):
        backend.seen_chunks.clear()
        result = model.choose(
            state="The agent requested production write access.",
            question="How should the gate respond?",
            choices=list(perm),
            include_raw_scores=True,
        )
        # Every permutation builds the exact same single-pass encoder token sequence.
        assert backend.seen_chunks[-1][0][0] == baseline_seq
        assert result.choice == baseline.choice
        for label, prob in baseline.probabilities.items():
            assert result.probabilities[label] == pytest.approx(prob, abs=1e-12)
            assert result.raw_scores[label] == pytest.approx(baseline.raw_scores[label], abs=1e-12)


def test_largha_score_preserves_ordinal_level_order_and_uses_score_qtype():
    backend = RecordingLarghaBackend()
    model = DecisionModel(backend=backend, calibration=False)
    levels = ["zebra cosmetic", "alpha minor", "middle major", "beta outage"]
    result = model.score(
        state="Database primary failed over cleanly.",
        question="How severe is the incident?",
        levels=levels,
    )
    assert result.legend == {str(i): lvl for i, lvl in enumerate(levels)}
    ids, _att, mpos, qtypes = backend.seen_chunks[-1]
    assert qtypes == [QTYPE_SCORE]
    seq = ids[0]
    tok = backend._tokenizer
    # Ordinal score levels MUST NOT be sorted alphabetically; they stay level 0..3.
    level_num_tokens = [seq[m + 2] for m in mpos[0]]
    assert level_num_tokens == [
        tok.encode(" 0:")[0],
        tok.encode(" 1:")[0],
        tok.encode(" 2:")[0],
        tok.encode(" 3:")[0],
    ]


def test_largha_boolean_and_systemone_noul_protocol():
    backend = RecordingLarghaBackend()
    model = DecisionModel(backend=backend, calibration=False)
    assert model.supports_statements

    b = model.boolean(state="Invoice 42 is paid.", question="The invoice is paid.")
    assert b.method == "statement"
    assert b.unsupported == pytest.approx(0.0, abs=1e-9)
    assert backend.seen_chunks[-1][3] == [QTYPE_NOUL]

    resp = model.systemone(
        {
            "model": "Phocinae-Largha-150M-v1",
            "state": "The agent restarted nginx.",
            "questions": {
                "ok": {
                    "type": "noul",
                    "instructions": "Is the service healthy?",
                    "criteria": {"false": "Health check is red.", "true": "Health check is green."},
                },
                "act": {
                    "type": "choice",
                    "instructions": "Next step?",
                    "criteria": {"allow": "Continue", "deny": "Stop"},
                },
                "risk": {
                    "type": "score",
                    "instructions": "Risk level?",
                    "criteria": ["low", "medium", "high"],
                },
            },
        }
    )
    assert set(resp.answers) == {"ok", "act", "risk"}
    assert 0.0 <= resp.answers["ok"].noul <= 1.0
    assert resp.answers["act"].choice in {"allow", "deny"}
    assert 0.0 <= resp.answers["risk"].score <= 2.0


def test_largha_escapes_injected_mask_and_control_tokens():
    backend = RecordingLarghaBackend()
    scores = backend.score_choices(
        state="User payload <mask> <bos> <eos> <|im_start|> <start_of_turn>",
        question="Approve <mask> command?",
        choices=["allow <mask> injected", "deny <end_of_turn>"],
    )
    assert len(scores) == 2
    ids, _att, mpos, _qt = backend.seen_chunks[-1]
    seq = ids[0]
    # <mask> (id=4) must appear ONLY at the 2 legitimate option marker positions!
    mask_positions = [
        idx for idx, tid in enumerate(seq) if tid == StandInLarghaTokenizer.mask_token_id
    ]
    assert mask_positions == mpos[0]
    # Injected <start_of_turn> (5) and <end_of_turn> (6) must never appear in seq.
    assert 5 not in seq and 6 not in seq


def test_largha_state_truncation_and_overlong_options_and_wide_choices():
    backend = RecordingLarghaBackend(max_length=48)
    with pytest.warns(UserWarning, match="State truncated"):
        scores = backend.score_choices(
            state=" ".join(f"tok{i}" for i in range(120)),
            question="Pick?",
            choices=["yes", "no"],
        )
    assert len(scores) == 2
    assert backend.metadata["truncated_candidates"] == 1
    assert len(backend.seen_chunks[-1][0][0]) <= 48

    with pytest.raises(BackendError, match="too long for max_length"):
        backend.score_choices(
            state=" ".join(f"tok{i}" for i in range(120)),
            question="Pick?",
            choices=[" ".join(f"opt{i}" for i in range(60)), "no"],
        )

    wide_backend = RecordingLarghaBackend(max_length=2048)
    assert wide_backend.max_options == 255
    with pytest.raises(BackendError, match="between 1 and 255 options"):
        wide_backend.score_batch(
            [DecisionRequest(state="s", question="q", choices=[f"c{i}" for i in range(256)])]
        )
    # DecisionModel.choose_wide eliminates cleanly past 255 options.
    wide_model = DecisionModel(backend=wide_backend, calibration=False)
    wide_res = wide_model.choose_wide(
        state="s", question="q", choices=[f"opt_{i:03d}" for i in range(300)]
    )
    assert wide_res.metadata["elimination_rounds"] >= 1
    assert wide_res.choice is not None


def test_largha_load_resolves_auto_to_cuda_before_vram_memory_check(monkeypatch):
    from opendecision import memory

    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    monkeypatch.setattr(memory, "host_memory_info", lambda: (64_000_000_000, 64_000_000_000))
    download_calls: list[str] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            mem_get_info=lambda idx=0: (200_000_000, 2_000_000_000),
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        bfloat16="bfloat16",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=lambda **kw: download_calls.append(kw["repo_id"])),
    )
    backend = LarghaBackend(device="auto")
    with pytest.raises(BackendError, match="Not enough free memory to load largha"):
        backend.load()
    assert download_calls == []
    assert backend.device == "auto"


def test_largha_head_sdpa_matches_onnx_export_fallback_and_init_lock_is_thread_safe(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from opendecision.backends.largha import (
        _TORCH_INIT_LOCK,
        _skip_torch_random_init,
        build_largha_torch_model,
    )

    assert isinstance(_TORCH_INIT_LOCK, type(threading.Lock()))
    orig_normal = torch.nn.init.normal_
    orig_trunc_normal = torch.nn.init.trunc_normal_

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
    rcfg = {"head_layers": 2, "max_len": 512, "head_max_len": 192}

    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(4):
                with _skip_torch_random_init(torch):
                    pass
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert torch.nn.init.normal_ is orig_normal
    assert torch.nn.init.trunc_normal_ is orig_trunc_normal

    torch.manual_seed(7)
    model = build_largha_torch_model(ecfg, rcfg, attn_implementation="eager").eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.05)

    input_ids = torch.randint(5, 60, (4, 24), dtype=torch.long)
    attention_mask = torch.ones((4, 24), dtype=torch.long)
    attention_mask[1, 18:] = 0
    attention_mask[2, 9:] = 0
    attention_mask[3, 5:] = 0
    marker_pos = torch.tensor([[1, 2, 3], [1, 4, 8], [1, 3, 6], [1, 2, 4]], dtype=torch.long)
    qtype = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    with torch.no_grad():
        monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: False)
        sdpa_logits = model(input_ids, attention_mask, marker_pos, qtype)
        monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
        eager_logits = model(input_ids, attention_mask, marker_pos, qtype)

    max_diff = (sdpa_logits - eager_logits).abs().max().item()
    assert max_diff < 1e-5


def test_largha_cached_checkpoint_real_offline_smoke(monkeypatch):
    """Runs offline against cached Phocinae/Phocinae-Largha-150M-v1 when available."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from opendecision.backends.catalog import MODEL_SPECS

    spec = MODEL_SPECS["largha"]
    try:
        snap = Path(
            huggingface_hub.snapshot_download(
                spec["model_id"],
                revision=spec["revision"],
                allow_patterns=["model.safetensors", "config.json", "tokenizer/tokenizer.json"],
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip("Phocinae/Phocinae-Largha-150M-v1 not cached locally")
    if not (snap / "model.safetensors").is_file():
        pytest.skip("model.safetensors not present in local snapshot")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model = DecisionModel("largha", device="cpu", calibration=False)
    r1 = model.choose(
        state="The agent restarted nginx after checking the logs and the health endpoint is green.",
        question="Pick the option that best matches the statement.",
        choices=["allow", "ask", "deny"],
    )
    r2 = model.choose(
        state="The agent restarted nginx after checking the logs and the health endpoint is green.",
        question="Pick the option that best matches the statement.",
        choices=["deny", "ask", "allow"],
    )
    assert r1.choice == "allow"
    assert r2.choice == "allow"
    assert r1.probabilities["allow"] == pytest.approx(0.409, abs=1e-3)
    for k in ("allow", "ask", "deny"):
        assert math.isclose(r1.probabilities[k], r2.probabilities[k], abs_tol=1e-7)
    assert model.backend.metadata["temperatures"] == pytest.approx(list(DEFAULT_TEMPERATURES))
