"""Tests for ARCH-2 (#55): 255-label H2O v2.0.6 pool, surface-variant logsumexp, and 2,048-wide elimination."""

from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from opendecision import ChoiceOption, DecisionModel, DecisionRequest
from opendecision.backends.catalog import backend_options
from opendecision.backends.decision_mlx import PREFILL, DecisionMLXBackend
from opendecision.backends.decoder import (
    BPE_SUBWORD_LABELS,
    GREEK_LABELS,
    LETTERS,
    LOWER_LETTERS,
    MAX_OPTIONS,
    WIDE_LABELS,
    DecoderBackend,
    aggregate_group_logprobs,
    build_label_readout,
)
from opendecision.errors import BackendError
from opendecision.registry import create_backend
from opendecision.schemas import MAX_WIDE_CHOICES

# Pinned SHA-256 of json.dumps(list(WIDE_LABELS), ensure_ascii=False) matching
# h2oai/h2o-lightning-4b @ 16910602afefc1ac381cc2a2e6f4fd51856b8ac4 serve_config.json["wide_labels"].
H2O_V206_WIDE_LABELS_SHA256 = "8c736bab596af06ce5ffb1a57c4da43a0e430c09003617ffbe83614f00217fe2"


class SyntheticBPETokenizer:
    """Deterministic BPE stand-in reproducing Qwen3 / Qwen3.5 / LFM2.5 split behaviors."""

    def __init__(
        self,
        *,
        split_surfaces: set[str] | None = None,
        alias_to_same_id: dict[str, str] | None = None,
    ) -> None:
        self.split_surfaces = split_surfaces or set()
        self.alias_to_same_id = alias_to_same_id or {}
        self.vocab: dict[str, int] = {}
        for token in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            self.vocab[token] = len(self.vocab)
        for label in WIDE_LABELS:
            for base in (label, label.lower(), label.upper(), label.capitalize()):
                for surface in (base, f" {base}"):
                    if surface not in self.split_surfaces and surface not in self.vocab:
                        self.vocab[surface] = len(self.vocab)
        for src, dst in self.alias_to_same_id.items():
            self.vocab[src] = self.vocab[dst]

    @property
    def unk_token_id(self) -> int:
        return -1

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.vocab.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.split_surfaces:
            return [900_001, 900_002]
        if text in self.vocab:
            return [self.vocab[text]]
        # Fallback word-ish encoding for full prompt strings in unit tests.
        return [self.vocab.setdefault(part, len(self.vocab)) for part in text.split(" ") if part]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        rev = {idx: tok for tok, idx in self.vocab.items()}
        return " ".join(rev.get(i, f"<{i}>") for i in ids)


# ------------------------------------------------------------------ 1. Verbatim 255-label pool


def test_wide_labels_match_h2o_v206_verbatim_contract() -> None:
    assert MAX_OPTIONS == 255
    assert len(WIDE_LABELS) == 255
    assert len(set(WIDE_LABELS)) == 255
    assert WIDE_LABELS[:26] == tuple(LETTERS)
    assert WIDE_LABELS[26:52] == tuple(LOWER_LETTERS)
    assert WIDE_LABELS[52:75] == GREEK_LABELS
    assert len(GREEK_LABELS) == 23 and "ρ" not in GREEK_LABELS and "ς" not in GREEK_LABELS
    assert all(len(c) == 1 for c in WIDE_LABELS[:75])
    assert WIDE_LABELS[75:] == BPE_SUBWORD_LABELS
    assert len(BPE_SUBWORD_LABELS) == 180
    assert all(2 <= len(sub) <= 3 for sub in BPE_SUBWORD_LABELS)
    assert WIDE_LABELS[75] == "in"
    assert WIDE_LABELS[89] == "the"
    assert WIDE_LABELS[235] == "The"
    assert WIDE_LABELS[254] == "ell"
    digest = hashlib.sha256(
        json.dumps(list(WIDE_LABELS), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert digest == H2O_V206_WIDE_LABELS_SHA256
    assert PREFILL == ""
    assert DecisionMLXBackend.label_prefix == ""


# ------------------------------------------------------------------ 2. Single-token load invariant


def test_startup_single_token_invariant_passes_with_empty_prefix_and_rejects_splits() -> None:
    # Mimics Qwen3-0.6B: all 255 bare labels are 1 token, but leading-space Greek splits (" ζ", " ξ").
    qwen3_like = SyntheticBPETokenizer(split_surfaces={" ζ", " ξ", " ψ"})
    readout = build_label_readout(qwen3_like, WIDE_LABELS, label_prefix="")
    assert len(readout.primary_ids) == 255
    assert len(set(readout.primary_ids)) == 255

    # Greek split trap: label_prefix=" " splits " ζ" into 2 token IDs and must fail load!
    with pytest.raises(BackendError, match=r"' ζ' is not a single token \(got 2 tokens\)"):
        build_label_readout(qwen3_like, WIDE_LABELS, label_prefix=" ")

    # Mimics LFM2.5 64k vocab: bare "ζ" splits into 2 tokens -> WIDE_LABELS rejected, LETTERS accepted.
    lfm_like = SyntheticBPETokenizer(split_surfaces={"ζ", "ξ", "ψ"})
    with pytest.raises(BackendError, match=r"'ζ' is not a single token"):
        build_label_readout(lfm_like, WIDE_LABELS, label_prefix="")
    assert len(build_label_readout(lfm_like, LETTERS, label_prefix="").primary_ids) == 26

    # Duplicate token ID across two configured labels is rejected.
    colliding = SyntheticBPETokenizer(alias_to_same_id={"ell": "div"})
    with pytest.raises(BackendError, match="distinct tokens"):
        build_label_readout(colliding, WIDE_LABELS, label_prefix="")


def _find_cached_tokenizer_json(repo_dir_name: str) -> Path | None:
    hub_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or os.path.join(
            os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
        )
    )
    matches = sorted(
        glob.glob(str(hub_root / repo_dir_name / "snapshots" / "*" / "tokenizer.json"))
    )
    return Path(matches[0]) if matches else None


@pytest.mark.parametrize(
    ("repo_dir", "expect_255_empty", "expect_255_space", "expect_v206_ids"),
    [
        ("models--Ggabc--h2o-lightning-4b-v2.0.6-mlx-4bit", True, True, True),
        ("models--netprojects--h2o-lightning-4b-mlx-q4", True, True, True),
        ("models--mlx-community--Qwen3.5-2B-4bit", True, True, True),
        ("models--mlx-community--Qwen3.5-4B-4bit", True, True, True),
        ("models--Qwen--Qwen3-0.6B", True, False, False),
        ("models--LiquidAI--LFM2.5-1.2B-Instruct-MLX-4bit", False, False, False),
    ],
)
def test_real_cached_tokenizers_against_255_label_pool(
    repo_dir: str,
    expect_255_empty: bool,
    expect_255_space: bool,
    expect_v206_ids: bool,
) -> None:
    transformers = pytest.importorskip("transformers")
    tok_path = _find_cached_tokenizer_json(repo_dir)
    if tok_path is None:
        pytest.skip(f"{repo_dir} not present in local Hugging Face cache")

    tok = transformers.AutoTokenizer.from_pretrained(
        str(tok_path.parent),
        local_files_only=True,
        trust_remote_code=False,
    )
    if expect_255_empty:
        readout = build_label_readout(tok, WIDE_LABELS, label_prefix="")
        assert len(readout.primary_ids) == 255
        if expect_v206_ids:
            # Spot-check exact Qwen3.5 / H2O-Lightning v2.0.6 token IDs from serve_config.json.
            by_label = dict(zip(WIDE_LABELS, readout.primary_ids))
            assert by_label["A"] == 32
            assert by_label["Z"] == 57
            assert by_label["a"] == 64
            assert by_label["α"] == 18374
            assert by_label["ζ"] == 149047
            assert by_label["ξ"] == 149112
            assert by_label["ψ"] == 151339
            assert by_label["in"] == 258
            assert by_label["the"] == 1719
            assert by_label["The"] == 760
            assert by_label["ell"] == 598
    else:
        with pytest.raises(BackendError, match="not a single token"):
            build_label_readout(tok, WIDE_LABELS, label_prefix="")
        # Legacy 26-letter pool still passes cleanly on LFM2.5.
        assert len(build_label_readout(tok, LETTERS, label_prefix="").primary_ids) == 26

    if expect_255_space:
        assert len(build_label_readout(tok, WIDE_LABELS, label_prefix=" ").primary_ids) == 255
    else:
        with pytest.raises(BackendError, match="not a single token"):
            build_label_readout(tok, WIDE_LABELS, label_prefix=" ")


# ------------------------------------------------------------------ 3. Surface-variant logsumexp


def test_surface_variant_logsumexp_and_collision_avoidance() -> None:
    # " ζ" splits into 2 tokens, so it must be skipped while "ζ" and "Ζ" aggregate cleanly.
    tok = SyntheticBPETokenizer(split_surfaces={" ζ", " Ζ"})
    readout = build_label_readout(tok, WIDE_LABELS, label_prefix="")

    # 1) At K=4 ("A", "B", "C", "D"), lowercase "a" is NOT an active option, so "A" aggregates
    #    ["A", " A", "a", " a"].
    groups_k4, flat_k4 = readout.groups_for(4)
    assert len(flat_k4) == len(set(flat_k4))
    assert set(groups_k4[0]) == {
        tok.vocab["A"],
        tok.vocab[" A"],
        tok.vocab["a"],
        tok.vocab[" a"],
    }

    # 2) At K=30 (both "A" at 0 and "a" at 26 are active), "A" and "a" must NOT collide!
    groups_k30, flat_k30 = readout.groups_for(30)
    assert len(flat_k30) == len(set(flat_k30))
    assert set(groups_k30[0]) == {tok.vocab["A"], tok.vocab[" A"]}
    assert set(groups_k30[26]) == {tok.vocab["a"], tok.vocab[" a"]}

    # 3) At K=100 ("the" at 89 is active, "The" at 235 is inactive), "the" claims "The"/"THE".
    groups_k100, flat_k100 = readout.groups_for(100)
    assert len(flat_k100) == len(set(flat_k100))
    assert tok.vocab["The"] in groups_k100[89]
    assert tok.vocab["THE"] in groups_k100[89]
    # Meanwhile "ζ" (index 57) skipped split " ζ"/" Ζ" and kept single-token {"ζ", "Ζ"}.
    assert set(groups_k100[57]) == {tok.vocab["ζ"], tok.vocab["Ζ"]}

    # 4) At K=255 (both "the" at 89 and "The" at 235 are active), neither claims shared "THE"/" THE"!
    groups_k255, flat_k255 = readout.groups_for(255)
    assert len(flat_k255) == len(set(flat_k255)), "zero token-id collisions across all 255 groups"
    assert set(groups_k255[89]) == {tok.vocab["the"], tok.vocab[" the"]}
    assert set(groups_k255[235]) == {tok.vocab["The"], tok.vocab[" The"]}

    # 5) Numerical check: if primary "B" is weak (-8.0) while leading-space " B" (-0.3) and
    #    lowercase "b" (-1.2) carry the mass, surface-variant logsumexp recovers option B as winner!
    vocab_lp = {tid: -12.0 for tid in range(len(tok.vocab))}
    vocab_lp[tok.vocab["A"]] = -1.0
    vocab_lp[tok.vocab["B"]] = -8.0
    vocab_lp[tok.vocab[" B"]] = -0.3
    vocab_lp[tok.vocab["b"]] = -1.2
    groups_k2, flat_k2 = readout.groups_for(2)
    scores = aggregate_group_logprobs([vocab_lp[tid] for tid in flat_k2], groups_k2)
    expected_a = math.log(math.exp(-1.0) + 3 * math.exp(-12.0))
    expected_b = math.log(math.exp(-8.0) + math.exp(-0.3) + math.exp(-1.2) + math.exp(-12.0))
    assert scores[0] == pytest.approx(expected_a)
    assert scores[1] == pytest.approx(expected_b)
    assert scores[1] > scores[0]


# ------------------------------------------------------------------ 4. End-to-end K=255 in 1 pass


class _FakeTensor:
    def __init__(self, values: list[float]) -> None:
        self._values = values
        self.device = "cpu"

    def __getitem__(self, item: object) -> _FakeTensor | list[float]:
        if isinstance(item, tuple) and item == (0, -1):
            return self
        if isinstance(item, _FakeTensor):
            return _FakeTensor([self._values[int(i)] for i in item._values])
        raise TypeError(f"Unsupported index {item!r}")

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> list[float]:
        return list(self._values)


def test_sdk_choose_and_ask_k255_single_pass_with_surface_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = SyntheticBPETokenizer()
    readout = build_label_readout(tok, WIDE_LABELS, label_prefix="")
    backend = DecoderBackend(**backend_options("decoder"), device="cpu", max_length=2048)
    backend._tokenizer = tok
    backend._readout = readout
    backend._letter_ids = list(readout.primary_ids)
    monkeypatch.setattr(backend, "load", lambda: None)

    forward_calls = 0
    prefix_calls = 0

    class _Cache:
        def crop(self, _length: int) -> None:
            return None

    def fake_prefix_cache(_prefix_ids: list[int]) -> _Cache:
        nonlocal prefix_calls
        prefix_calls += 1
        return _Cache()

    # Put winning mass on the LEADING-SPACE variant " ell" of the 255th label ("ell"),
    # proving both K=255 single-pass readout AND surface-variant logsumexp end-to-end!
    logits_vec = [-6.0] * len(tok.vocab)
    logits_vec[tok.vocab[" ell"]] = 5.0

    class _FakeTorchModel:
        def __call__(
            self, input_ids: object, past_key_values: object = None, use_cache: bool = True
        ) -> object:
            nonlocal forward_calls
            forward_calls += 1
            return SimpleNamespace(logits=_FakeTensor(logits_vec))

    def fake_log_softmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        peak = max(tensor._values)
        lse = peak + math.log(math.fsum(math.exp(v - peak) for v in tensor._values))
        return _FakeTensor([v - lse for v in tensor._values])

    backend._prefix_cache = fake_prefix_cache
    backend._model = _FakeTorchModel()
    backend._torch = SimpleNamespace(
        inference_mode=contextlib.nullcontext,
        tensor=lambda data, device=None: _FakeTensor(
            list(data[0]) if isinstance(data[0], list) else list(data)
        ),
        log_softmax=fake_log_softmax,
    )

    engine = DecisionModel(backend=backend, calibration=False)
    choices = [f"candidate_{i:03d}" for i in range(255)]
    result = engine.choose(
        state="shared incident state",
        question="Which candidate resolves the incident?",
        choices=choices,
        include_raw_scores=True,
    )
    assert prefix_calls == 1 and forward_calls == 1
    assert result.choice == "candidate_254"
    assert len(result.probabilities) == 255
    assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in result.probabilities.values())
    assert math.fsum(result.probabilities.values()) == pytest.approx(1.0)
    assert result.metadata["elimination_rounds"] == 1
    assert result.metadata["distribution_scope"] == "all"

    # Also verify DecisionModel.ask with K=255 in 1 forward pass:
    forward_calls = 0
    prefix_calls = 0
    answers = engine.ask(
        state="shared incident state",
        questions={
            "wide_q": {
                "type": "choice",
                "question": "Pick among all 255:",
                "choices": choices,
            }
        },
    )
    wide_ans = answers["wide_q"]
    assert prefix_calls == 1 and forward_calls == 1
    assert wide_ans.choice == "candidate_254"
    assert len(wide_ans.probabilities) == 255
    assert math.fsum(wide_ans.probabilities.values()) == pytest.approx(1.0)
    assert wide_ans.metadata["elimination_rounds"] == 1
    assert wide_ans.metadata["distribution_scope"] == "all"


def test_mlx_and_vision_backends_k255_single_pass_surface_variant_logsumexp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_decision_mlx import _FakeArray, _FakeMX

    tok = SyntheticBPETokenizer()
    readout = build_label_readout(tok, WIDE_LABELS, label_prefix="")

    # Put dominant logit on leading-space " ζ" (Greek index 57) for K=255.
    vocab_logits = [-5.0] * len(tok.vocab)
    vocab_logits[tok.vocab[" ζ"]] = 6.0

    # 1) DecisionMLXBackend._run_group single-pass K=255:
    mlx_backend = create_backend("lightning", device="mps")
    assert isinstance(mlx_backend, DecisionMLXBackend)
    mlx_backend._tokenizer = tok
    mlx_backend._readout = readout
    mlx_backend._letter_ids = list(readout.primary_ids)
    mlx_backend._mx = _FakeMX()
    mlx_backend._make_cache = lambda _lm: []
    monkeypatch.setattr(mlx_backend, "load", lambda: None)

    mlx_passes = 0

    def fake_last_logits(_ids: list[int], _cache: object = None) -> _FakeArray:
        nonlocal mlx_passes
        mlx_passes += 1
        return _FakeArray(vocab_logits)

    monkeypatch.setattr(mlx_backend, "_last_logits", fake_last_logits)
    monkeypatch.setattr(mlx_backend, "_two_way_last_logits", fake_last_logits)
    choices_255 = [f"opt_{i:03d}" for i in range(255)]
    mlx_res = DecisionModel(backend=mlx_backend, calibration=False).choose(
        state="incident telemetry",
        question="Route to which queue?",
        choices=choices_255,
    )
    assert mlx_passes == 1
    assert mlx_res.choice == "opt_057"
    assert len(mlx_res.probabilities) == 255
    assert math.fsum(mlx_res.probabilities.values()) == pytest.approx(1.0)
    assert mlx_res.metadata["elimination_rounds"] == 1
    assert mlx_res.metadata["distribution_scope"] == "all"

    # 2) VisionDecisionBackend._score single-pass K=255 + >255 rejection:
    vision_backend = create_backend("lightning_vision")
    vision_backend._tokenizer = tok
    vision_backend._readout = readout
    vision_backend._letter_ids = list(readout.primary_ids)
    vision_backend._mx = _FakeMX()
    vision_backend._processor = object()
    vision_backend._prepare = lambda *_a, **_kw: {
        "input_ids": _FakeArray([[1, 2, 3]], shape=(1, 3)),
        "attention_mask": _FakeArray([[1, 1, 1]], shape=(1, 3)),
    }
    vision_passes = 0

    class _FakeVLM:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, *_a: object, **_kw: object) -> object:
            nonlocal vision_passes
            vision_passes += 1
            return SimpleNamespace(
                logits=_FakeArray([[vocab_logits]], shape=(1, 1, len(vocab_logits)))
            )

    vision_backend._model = _FakeVLM()
    monkeypatch.setattr(vision_backend, "load", lambda: None)
    vision_engine = DecisionModel(backend=vision_backend, calibration=False)
    vision_res = vision_engine.choose(
        state="visual state",
        question="Pick among 255:",
        choices=choices_255,
    )
    assert vision_passes == 1
    assert vision_res.choice == "opt_057"
    assert len(vision_res.probabilities) == 255
    assert math.fsum(vision_res.probabilities.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at most 255 choices"):
        vision_engine.choose(
            state="visual state",
            question="Too many:",
            choices=[f"opt_{i:03d}" for i in range(256)],
        )
    with pytest.raises(BackendError, match="at most 255 options"):
        vision_backend.score_batch(
            [
                DecisionRequest(
                    state="visual state",
                    question="Too many:",
                    choices=[f"opt_{i:03d}" for i in range(256)],
                )
            ]
        )


# ------------------------------------------------------------------ 5. choose_wide up to 2,048


class _TransitiveWideBackend:
    """Scores each candidate deterministically by embedded numeric rank while enforcing max_options."""

    name = "wide-fixture"
    model_id = "wide-fixture-v2"
    revision = "a" * 40
    device = "cpu"
    precision = "float32"

    def __init__(self, max_options: int = 255) -> None:
        self.max_options = max_options
        self.batch_calls: list[int] = []
        self.group_sizes: list[int] = []

    def score_batch(self, requests: list[object]) -> list[list[float]]:
        self.batch_calls.append(len(requests))
        out: list[list[float]] = []
        for req in requests:
            labels = req.labels
            if len(labels) > self.max_options:
                raise BackendError(f"exceeded max_options={self.max_options}: {len(labels)}")
            self.group_sizes.append(len(labels))
            # Candidate "cand_1742" gets score 17.42 so cand_2047 is uniquely strongest.
            out.append([int(label.split("_")[1]) / 100.0 for label in labels])
        return out


@pytest.mark.parametrize(
    ("max_options", "candidate_count", "expected_rounds"),
    [
        (255, 255, 0),
        (255, 256, 1),
        (255, 2048, 1),
        (26, 2048, 2),
    ],
)
def test_choose_wide_scales_up_to_2048_candidates(
    max_options: int,
    candidate_count: int,
    expected_rounds: int,
) -> None:
    assert MAX_WIDE_CHOICES == 2048
    backend = _TransitiveWideBackend(max_options=max_options)
    engine = DecisionModel(backend=backend, calibration=False)
    assert engine.max_choices == max_options

    # Place the winning candidate in the middle so group order cannot accidentally favor the tail.
    choices = [f"cand_{i:04d}" for i in range(candidate_count)]
    mid = candidate_count // 3
    choices[mid], choices[-1] = choices[-1], choices[mid]
    winner = f"cand_{candidate_count - 1:04d}"

    result = engine.choose_wide(
        state="cluster telemetry state",
        question="Which node is healthiest?",
        choices=[
            ChoiceOption(label=c, description=f"node {c}") if i == 0 else c
            for i, c in enumerate(choices)
        ],
        include_raw_scores=True,
    )
    assert result.choice == winner
    assert result.metadata["candidates_considered"] == candidate_count
    assert result.metadata["elimination_rounds"] == expected_rounds
    assert result.metadata["finalists"] <= max_options
    assert len(result.probabilities) == result.metadata["finalists"]
    assert all(math.isfinite(p) for p in result.probabilities.values())
    assert math.fsum(result.probabilities.values()) == pytest.approx(1.0)
    assert max(backend.group_sizes) <= max_options
    # Each elimination round batches all multi-candidate groups into a single score_batch call.
    assert len(backend.batch_calls) == expected_rounds + 1
    if expected_rounds == 0:
        assert result.metadata["distribution_scope"] == "all"
    else:
        assert "finalists only" in result.metadata["distribution_scope"]


def test_choose_wide_enforces_2048_cap_and_shortlist_bounds() -> None:
    backend = _TransitiveWideBackend(max_options=255)
    engine = DecisionModel(backend=backend, calibration=False)
    with pytest.raises(ValidationError):
        engine.choose_wide(
            state="s",
            question="q?",
            choices=[f"cand_{i:04d}" for i in range(2049)],
        )
    with pytest.raises(ValueError, match="cannot exceed backend max_choices"):
        engine.choose_wide(
            state="s",
            question="q?",
            choices=["cand_0001", "cand_0002"],
            shortlist=256,
        )
