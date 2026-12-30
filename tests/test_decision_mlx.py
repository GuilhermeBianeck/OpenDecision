"""The decision-trained backend's prompt contract, without loading weights."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from opendecision import DecisionModel
from opendecision.backends.decision_mlx import (
    NO_UNKNOWN,
    PREFILL,
    STATEMENT_OPTIONS_V2,
    DecisionMLXBackend,
)
from opendecision.errors import BackendError
from opendecision.registry import create_backend
from opendecision.schemas import ChoiceOption, DecisionRequest, StatementRequest


class Characters:
    """Tokenizer stand-in: one id per character, so prompts round-trip exactly."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


@pytest.fixture
def backend():
    value = create_backend("lightning")
    assert isinstance(value, DecisionMLXBackend)
    value._tokenizer = Characters()
    return value


def test_the_alias_and_catalog_entry_resolve():
    assert create_backend("h2o").model_id == "netprojects/h2o-lightning-4b-mlx-q4"


def test_options_follow_the_training_layout(backend):
    request = DecisionRequest(
        state="s",
        question="Which team?",
        choices=["sales", ChoiceOption(label="billing", description="charges and refunds")],
    )
    options = backend._candidates(request)
    assert options == ["sales: sales", "billing: charges and refunds"]
    assert backend._question_text("Which team?", options) == (
        "question: Which team?\noptions:\nA) sales: sales\nB) billing: charges and refunds"
    )


def test_the_prompt_closes_thinking_with_empty_prefill(backend):
    ids = backend._prompt_ids("the record", "question: q\noptions:\nA) a: a")
    text = "".join(map(chr, ids))
    assert text.startswith("<|im_start|>system\nYou are a decision engine.")
    assert "<|im_start|>user\nrecord: the record\nquestion: q\noptions:\nA) a: a<|im_end|>" in text
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_long_states_are_kept_by_default():
    assert create_backend("lightning").max_length == 8192
    assert create_backend("lightning", max_length=2048).max_length == 2048


def test_labels_use_empty_prefix_and_empty_prefill():
    assert PREFILL == ""
    assert DecisionMLXBackend.label_prefix == ""
    assert create_backend("lightning").max_options == 255


def test_cygnet_trimmed_v2_prompt_contract():
    v2 = create_backend("lightning", prompt_format="cygnet-trimmed-v2")
    assert isinstance(v2, DecisionMLXBackend)
    v2._tokenizer = Characters()
    request = DecisionRequest(
        state="s",
        question="Which team?",
        choices=["sales", ChoiceOption(label="billing", description="charges and refunds")],
    )
    options = v2._candidates(request)
    assert options == ["sales", "billing: charges and refunds"]
    q_text = v2._question_text("Which team?", options)
    assert q_text == (
        "Which team?\n\nA. sales\nB. billing: charges and refunds\n\n"
        "Answer with exactly one letter:"
    )
    prompt = "".join(map(chr, v2._prompt_ids("the record", q_text)))
    assert prompt.startswith("<|im_start|>system\nYou are a calibration engine:")
    assert f"<|im_start|>user\nthe record\n\n{q_text}<|im_end|>\n" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert v2.metadata["prompt_format"] == "cygnet-trimmed-v2"
    assert v2.metadata["statement_options"] == list(STATEMENT_OPTIONS_V2)
    with pytest.raises(BackendError, match="prompt_format"):
        create_backend("lightning", prompt_format="unknown-v3")


def test_statements_are_true_or_false_questions(backend, monkeypatch):
    seen = []
    monkeypatch.setattr(backend, "load", lambda: None)

    def run_group(state_text, suffixes):
        seen.extend(suffixes)
        return [[-0.1, -2.5] for _ in suffixes]

    monkeypatch.setattr(backend, "_run_group", run_group)
    rows = backend.score_statements([StatementRequest(state="s", statement="It is paid.")])
    assert seen == [
        "question: It is paid.\noptions:\nA) true: the statement holds\nB) false: it does not"
    ]
    assert rows == [[-0.1, NO_UNKNOWN, -2.5]]
    result = DecisionModel(backend=backend).statement_batch(
        [StatementRequest(state="s", statement="It is paid.")]
    )[0]
    assert result.probability > 0.9
    assert result.unsupported == pytest.approx(0, abs=1e-6)


def test_images_take_vision_slots_at_the_start_of_the_user_turn():
    text = DecisionMLXBackend._prompt_text("[image 1]", "question: q", images=2)
    slot = "<|vision_start|><|image_pad|><|vision_end|>"
    assert f"<|im_start|>user\n{slot}{slot}record: [image 1]\nquestion: q" in text
    assert DecisionMLXBackend._prompt_text("r", "q") == DecisionMLXBackend._prompt_text("r", "q", 0)


def test_the_vision_backend_is_its_own_opt_in_alias():
    from opendecision.backends.vision_mlx import VisionDecisionBackend
    from opendecision.errors import BackendError

    backend = create_backend("lightning_vision")
    assert isinstance(backend, VisionDecisionBackend)
    assert backend.supports_images and not getattr(
        create_backend("lightning"), "supports_images", False
    )
    assert backend.model_id == create_backend("lightning").model_id
    with pytest.raises(BackendError, match="Order averaging"):
        create_backend("lightning_vision", permutations=2)


class _FakeArray:
    """Minimal MLX array stand-in for shape, [0, -1] slicing, cast, and indexing."""

    def __init__(self, data, shape=None):
        self._data = data
        self.shape = shape if shape is not None else (len(data),)

    def __getitem__(self, item):
        if item == (0, -1):
            return _FakeArray(self._data[0][-1])
        return _FakeArray([self._data[i] for i in item])

    def astype(self, _dtype):
        return _FakeArray([float(x) for x in self._data])

    def __sub__(self, scalar):
        return _FakeArray([x - scalar for x in self._data])

    def tolist(self):
        return list(self._data)


class _FakeMX:
    float32 = float

    @staticmethod
    def array(values):
        return list(values)

    @staticmethod
    def logsumexp(values):
        peak = max(values._data)
        return peak + math.log(sum(math.exp(x - peak) for x in values._data))

    @staticmethod
    def eval(_value):
        return None


def _make_vision_backend(monkeypatch, *, max_length: int = 8192):
    from opendecision.backends.vision_mlx import VisionDecisionBackend

    backend = create_backend("lightning_vision", max_length=max_length)
    assert isinstance(backend, VisionDecisionBackend)
    backend._tokenizer = Characters()
    backend._mx = _FakeMX()
    backend._processor = object()
    backend._letter_ids = [1, 3]
    monkeypatch.setattr(backend, "load", lambda: None)
    return backend


def test_vision_score_passes_logits_to_keep_and_reads_last_token(monkeypatch):
    backend = _make_vision_backend(monkeypatch)
    input_ids = _FakeArray([[1, 2, 3]], shape=(1, 3))
    attention_mask = _FakeArray([[1, 1, 1]], shape=(1, 3))
    backend._prepare = lambda *_args, **_kwargs: {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": "pixels",
    }
    calls = []

    class _FakeModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, ids, **kwargs):
            calls.append((ids, kwargs))
            return SimpleNamespace(logits=_FakeArray([[[0.5, 2.5, -1.0, 0.0]]], shape=(1, 1, 4)))

    backend._model = _FakeModel()
    request = DecisionRequest(state="s", question="Pick one?", choices=["alpha", "beta"])
    result = DecisionModel(backend=backend).choose_batch([request])[0]

    assert len(calls) == 1
    assert calls[0][0] is input_ids
    assert calls[0][1] == {
        "mask": attention_mask,
        "logits_to_keep": 1,
        "pixel_values": "pixels",
    }
    expected_alpha = math.exp(2.5) / (math.exp(2.5) + math.exp(0.0))
    assert result.choice == "alpha"
    assert result.probabilities["alpha"] == pytest.approx(expected_alpha)
    assert result.probabilities["beta"] == pytest.approx(1.0 - expected_alpha)


def test_vision_score_rejects_prompt_expanded_past_max_length(monkeypatch):
    import opendecision.backends.vision_mlx as vision_mlx
    from opendecision.errors import BackendError

    backend = _make_vision_backend(monkeypatch, max_length=400)
    pre_expansion = backend._encode(backend._prompt_text("s", "q", images=1))
    assert len(pre_expansion) <= backend.max_length

    monkeypatch.setattr(vision_mlx, "_pil", lambda _uri: object())
    backend._prepare = lambda *_args, **_kwargs: {
        "input_ids": _FakeArray([[0] * 500], shape=(1, 500)),
        "attention_mask": _FakeArray([[1] * 500], shape=(1, 500)),
    }
    calls = []

    class _FakeModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, *args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("model must not be called when expanded prompt exceeds max_length")

    backend._model = _FakeModel()
    with pytest.raises(BackendError, match=r"expanded to 500 tokens.*max_length=400"):
        backend._score("s", "q", ["stub-image"], 2)
    assert calls == []
