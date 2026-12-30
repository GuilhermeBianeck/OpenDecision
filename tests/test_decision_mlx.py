"""The decision-trained backend's prompt contract, without loading weights."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from opendecision import DecisionModel
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.backends.decision_mlx import (
    ASK_V2,
    NO_UNKNOWN,
    PREFILL,
    STATEMENT_OPTIONS,
    STATEMENT_OPTIONS_V2,
    SYSTEM_V2,
    DecisionMLXBackend,
)
from opendecision.errors import BackendError
from opendecision.registry import create_backend
from opendecision.schemas import ChoiceOption, DecisionRequest, ScoreRequest, StatementRequest


class Characters:
    """Tokenizer stand-in: one id per character, so prompts round-trip exactly."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


@pytest.fixture
def backend():
    value = create_backend("lightning", device="mps", prompt_format="record-question-options-v1")
    assert isinstance(value, DecisionMLXBackend)
    value._tokenizer = Characters()
    return value


def test_the_alias_and_catalog_entry_resolve():
    assert create_backend("h2o", device="mps").model_id == MODEL_SPECS["lightning"]["model_id"]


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
    assert create_backend("lightning", device="mps").max_length == 8192
    assert create_backend("lightning", device="mps", max_length=2048).max_length == 2048


def test_labels_use_empty_prefix_and_empty_prefill():
    assert PREFILL == ""
    assert DecisionMLXBackend.label_prefix == ""
    assert create_backend("lightning", device="mps").max_options == 255


def test_cygnet_trimmed_v2_prompt_contract():
    assert hashlib.sha256(SYSTEM_V2.encode("utf-8")).hexdigest()[:12] == "b9dc99c97a06"
    v2 = create_backend("lightning", device="mps", prompt_format="cygnet-trimmed-v2")
    assert isinstance(v2, DecisionMLXBackend)
    v2._tokenizer = Characters()
    request = DecisionRequest(
        state={"ticket": "dup charge", "orders": 0},
        question="Which team?",
        choices=[
            "sales",
            ChoiceOption(label="billing", description="charges and refunds"),
            ChoiceOption(label="other", description=None),
            ChoiceOption(
                label="fraud",
                description="stolen cards",
                not_for="billing errors",
                examples=["unauthorized purchase"],
            ),
        ],
    )
    assert v2._request_state_text(request) == '{"ticket":"dup charge","orders":0}'
    options = v2._candidates(request)
    assert options == [
        "sales",
        "charges and refunds",
        "other",
        "stolen cards. Not for: billing errors. Examples: unauthorized purchase",
    ]
    q_text = v2._question_text("Which team?", options[:2])
    assert q_text == (f"Which team?\n\nA. sales\nB. charges and refunds\n\n{ASK_V2}")
    prompt = "".join(map(chr, v2._prompt_ids(v2._request_state_text(request), q_text)))
    assert prompt == (
        f"<|im_start|>system\n{SYSTEM_V2}<|im_end|>\n"
        f'<|im_start|>user\n{{"ticket":"dup charge","orders":0}}\n\n{q_text}<|im_end|>\n'
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
    )
    assert v2.metadata["prompt_format"] == "cygnet-trimmed-v2"
    assert v2.metadata["statement_options"] == list(STATEMENT_OPTIONS_V2)
    with pytest.raises(BackendError, match="prompt_format"):
        create_backend("lightning", device="mps", prompt_format="unknown-v3")


def test_cygnet_trimmed_v2_statements_and_score_rubrics(monkeypatch):
    v2 = create_backend("lightning", device="mps", prompt_format="cygnet-trimmed-v2")
    assert isinstance(v2, DecisionMLXBackend)
    v2._tokenizer = Characters()
    monkeypatch.setattr(v2, "load", lambda: None)

    seen_calls: list[tuple[str, list[str]]] = []

    def run_group(state_text, suffixes):
        seen_calls.append((state_text, list(suffixes)))
        # Give option A -2.5 and option B -0.1 so polarity swap on false-first noul is tested
        return [[-2.5, -0.1] + [-5.0] * max(0, len(s.splitlines()) - 4) for s in suffixes]

    monkeypatch.setattr(v2, "_run_group", run_group)
    engine = DecisionModel(backend=v2, calibration=False)

    # 1) Direct boolean statement uses ("the statement holds", "it does not") with true at A:
    b_res = engine.boolean(state={"paid": False}, question="The invoice is paid.")
    assert seen_calls[-1] == (
        '{"paid":false}',
        [f"The invoice is paid.\n\nA. the statement holds\nB. it does not\n\n{ASK_V2}"],
    )
    assert b_res.value is False and b_res.probability < 0.1

    # 2) /v1/systemone noul with {"false": ..., "true": ...} preserves option texts & polarity:
    s1 = engine.systemone(
        {
            "state": {"policy": "receipt required"},
            "model": "lightning",
            "questions": {
                "perm": {
                    "type": "noul",
                    "instructions": "Is the refund permitted?",
                    "criteria": {
                        "false": "A condition is missing.",
                        "true": "Every condition is met.",
                    },
                },
                "urg": {
                    "type": "score",
                    "instructions": "How urgent?",
                    "criteria": ["Low", "Medium", "High"],
                },
            },
        }
    )
    # Option B was "true" and received -0.1 vs -2.5 on option A ("false"), so noul > 0.9!
    assert s1.answers["perm"].noul > 0.9
    # Mixed score + noul questions over one shared state execute in a single _run_group pass!
    assert seen_calls[-1] == (
        '{"policy":"receipt required"}',
        [
            f"How urgent?\n\nA. Low\nB. Medium\nC. High\n\n{ASK_V2}",
            "Is the refund permitted?\n\nA. A condition is missing.\n"
            f"B. Every condition is met.\n\n{ASK_V2}",
        ],
    )
    # Also verify direct ScoreRequest:
    sc = engine.score_batch(
        [ScoreRequest(state="plain record", question="Severity?", levels=["Minor", "Major"])]
    )[0]
    assert sc.legend == {"0": "Minor", "1": "Major"}
    assert seen_calls[-1] == (
        "plain record",
        [f"Severity?\n\nA. Minor\nB. Major\n\n{ASK_V2}"],
    )
    # Legacy v1 metadata check:
    v1 = create_backend("lightning", device="mps", prompt_format="record-question-options-v1")
    assert v1.metadata["statement_options"] == list(STATEMENT_OPTIONS)


def test_saif_di_v1_prompt_contract_and_false_first_statements(monkeypatch):
    from opendecision.backends.decision_mlx import (
        ASK_SAIF_V1,
        STATEMENT_OPTIONS_SAIF_V1,
        SYSTEM_SAIF_V1,
    )

    saif = create_backend("saif", device="mps")
    assert isinstance(saif, DecisionMLXBackend)
    assert saif.prompt_format == "saif-di-v1"
    assert saif.two_way is True
    assert saif.metadata["prompt_format"] == "saif-di-v1"
    assert saif.metadata["statement_options"] == list(STATEMENT_OPTIONS_SAIF_V1)
    saif._tokenizer = Characters()

    req = DecisionRequest(
        state={"ticket": "dup charge"},
        question="Which team?",
        choices=["sales", ChoiceOption(label="billing", description="charges and refunds")],
    )
    opts = saif._candidates(req)
    assert opts == ["sales", "charges and refunds"]
    q_text = saif._question_text("Which team?", opts)
    assert q_text == (
        f"Question:\nWhich team?\n\nOptions:\nA: sales\nB: charges and refunds\n\n{ASK_SAIF_V1}"
    )
    full = "".join(map(chr, saif._prompt_ids(saif._request_state_text(req), q_text)))
    assert full == (
        f"<|im_start|>system\n{SYSTEM_SAIF_V1}<|im_end|>\n"
        f"<|im_start|>user\nState:\nticket: dup charge\n\n{q_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
    )
    empty_prompt = "".join(map(chr, saif._prompt_ids("", q_text)))
    assert "<|im_start|>user\nState:\n(empty)\n\nQuestion:\n" in empty_prompt

    # Verify byte-for-byte prompt match with PyTorch saif_torch DecoderBackend:
    pt = create_backend("saif_torch", device="cpu")
    pt._tokenizer = Characters()
    assert (
        pt._prefix_text(pt._request_state_text(req)) + pt._question_text("Which team?", opts)
        == full
    )

    # Verify false-first statement scoring ("A: No / false", "B: Yes / true"):
    monkeypatch.setattr(saif, "load", lambda: None)
    seen: list[tuple[str, list[str]]] = []

    def run_group(state_text, suffixes):
        seen.append((state_text, list(suffixes)))
        # Option A (false) gets -3.0, Option B (true) gets -0.05 -> statement is true!
        return [[-3.0, -0.05] for _ in suffixes]

    monkeypatch.setattr(saif, "_run_group", run_group)
    engine = DecisionModel(backend=saif, calibration=False)
    res = engine.boolean(state="Invoice #10 is paid.", question="The invoice is paid.")
    assert res.value is True and res.probability > 0.9
    assert seen[-1] == (
        "Invoice #10 is paid.",
        [
            f"Question:\nThe invoice is paid.\n\nOptions:\nA: No / false\nB: Yes / true\n\n{ASK_SAIF_V1}"
        ],
    )
    # /v1/systemone noul with caller criteria maps false -> A and true -> B regardless of input key order:
    s1 = engine.systemone(
        {
            "state": "Receipt attached.",
            "model": "saif",
            "questions": {
                "ok": {
                    "type": "noul",
                    "instructions": "Refund allowed?",
                    "criteria": {"true": "Receipt present.", "false": "Receipt missing."},
                }
            },
        }
    )
    assert s1.answers["ok"].noul > 0.9
    assert seen[-1] == (
        "Receipt attached.",
        [
            "Question:\nRefund allowed?\n\nOptions:\nA: Receipt missing.\n"
            f"B: Receipt present.\n\n{ASK_SAIF_V1}"
        ],
    )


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
        create_backend("lightning", device="mps"), "supports_images", False
    )
    assert backend.model_id == create_backend("lightning", device="mps").model_id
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


def _make_vision_backend(
    monkeypatch,
    *,
    max_length: int = 8192,
    image_reread_below: float | None = 0.80,
):
    from opendecision.backends.vision_mlx import VisionDecisionBackend

    backend = create_backend(
        "lightning_vision",
        max_length=max_length,
        image_reread_below=image_reread_below,
    )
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


def test_vision_score_4096_token_expanded_prompt_bounds_logits_to_single_token(monkeypatch):
    """4,096-token expanded vision prompts must project only (1, 1, V), never (1, 4096, V)."""
    import opendecision.backends.vision_mlx as vision_mlx

    seq_len = 4096
    vocab_size = 16_384
    backend = _make_vision_backend(monkeypatch, max_length=8192)
    monkeypatch.setattr(vision_mlx, "_pil", lambda _uri: object())
    backend._prepare = lambda *_args, **_kwargs: {
        "input_ids": _FakeArray([[7] * seq_len], shape=(1, seq_len)),
        "attention_mask": _FakeArray([[1] * seq_len], shape=(1, seq_len)),
        "pixel_values": "sim_4096_pixels",
    }
    allocated_shapes: list[tuple[int, ...]] = []

    class _MemoryBoundedFakeModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, ids, **kwargs):
            assert ids.shape == (1, seq_len)
            if kwargs.get("logits_to_keep") != 1:
                raise MemoryError(
                    f"Unbounded full-sequence logits (1, {seq_len}, {vocab_size}) requested"
                )
            row = [-2.0] * vocab_size
            row[1] = 3.0  # option A
            row[3] = 1.0  # option B
            out_logits = _FakeArray([[row]], shape=(1, 1, vocab_size))
            allocated_shapes.append(out_logits.shape)
            return SimpleNamespace(logits=out_logits)

    backend._model = _MemoryBoundedFakeModel()
    engine = DecisionModel(backend=backend, calibration=False)

    choice_res = engine.choose_batch(
        [
            DecisionRequest(
                state="long multimodal state",
                question="Which route?",
                choices=["alpha", "beta"],
            )
        ]
    )[0]
    stmt_res = engine.statement_batch(
        [StatementRequest(state="long multimodal state", statement="Route alpha is active.")]
    )[0]

    assert allocated_shapes == [(1, 1, vocab_size), (1, 1, vocab_size)]
    assert all(shape[1] == 1 for shape in allocated_shapes)
    expected_alpha = math.exp(3.0) / (math.exp(3.0) + math.exp(1.0))
    assert choice_res.choice == "alpha"
    assert choice_res.probabilities["alpha"] == pytest.approx(expected_alpha)
    assert stmt_res.probability == pytest.approx(expected_alpha)


def _minimal_png_uri(width: int, height: int) -> str:
    """Construct a valid minimal RGB PNG data URI of arbitrary ``width x height``."""
    import base64
    import struct
    import zlib

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    # Use IHDR header with a small compressed IDAT if Pillow isn't installed, or Pillow if present.
    try:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (width, height), (245, 245, 245)).save(buf, format="PNG", compress_level=1)
        raw = buf.getvalue()
    except ImportError:
        ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        row = b"\x00" + (b"\xf5\xf5\xf5" * width)
        comp = zlib.compressobj(level=1)
        idat_bytes = b"".join(comp.compress(row) for _ in range(height)) + comp.flush()
        raw = b"\x89PNG\r\n\x1a\n" + ihdr + _chunk(b"IDAT", idat_bytes) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_vision_pixel_budgets_and_image_reread_configuration():
    from opendecision.backends.vision_mlx import (
        DEFAULT_IMAGE_REREAD_BELOW,
        HIGH_RES_MAX_PIXELS,
        MAX_IMAGE_PIXELS,
        VisionDecisionBackend,
    )
    from opendecision.cli import build_parser

    assert MAX_IMAGE_PIXELS == 1_638_400
    assert HIGH_RES_MAX_PIXELS == 3_276_800
    assert DEFAULT_IMAGE_REREAD_BELOW == pytest.approx(0.80)

    default_vision = create_backend("lightning_vision")
    assert isinstance(default_vision, VisionDecisionBackend)
    assert default_vision.image_reread_below == pytest.approx(0.80)
    assert default_vision.metadata["image_reread_below"] == pytest.approx(0.80)
    assert default_vision.metadata["image_reread_max_pixels"] == 3_276_800
    assert "up to 8 per request" in default_vision.metadata["images"]

    disabled = DecisionModel("lightning_vision", calibration=False, image_reread_below=0.0)
    assert disabled.backend.image_reread_below is None

    with pytest.raises(ValueError, match="image_reread_below"):
        DecisionModel("lightning_vision", calibration=False, image_reread_below=1.2)
    with pytest.raises(BackendError, match="Adaptive image re-read"):
        DecisionModel("demo", image_reread_below=0.8)

    parsed = build_parser().parse_args(
        ["serve", "--model", "lightning_vision", "--image-reread-below", "0.75"]
    )
    assert parsed.image_reread_below == pytest.approx(0.75)


def test_vision_adaptive_reread_skips_pass2_when_top_probability_at_or_above_080(monkeypatch):
    import opendecision.backends.vision_mlx as vision_mlx
    from opendecision import memory

    backend = _make_vision_backend(monkeypatch, image_reread_below=0.80)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="mps": 8_000_000_000)

    seen_budgets: list[int] = []
    monkeypatch.setattr(
        vision_mlx,
        "_pil",
        lambda _uri, max_pixels=vision_mlx.MAX_IMAGE_PIXELS: (
            seen_budgets.append(max_pixels),
            SimpleNamespace(width=2400, height=1800),
        )[1],
    )
    monkeypatch.setattr(vision_mlx, "_native_image_pixels", lambda _u, _p=None: 2400 * 1800)
    backend._prepare = lambda *_a, **_k: {
        "input_ids": _FakeArray([[1] * 1650], shape=(1, 1650)),
        "attention_mask": _FakeArray([[1] * 1650], shape=(1, 1650)),
    }

    class _ConfidentModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, _ids, **kwargs):
            assert kwargs.get("logits_to_keep") == 1
            # p(A) = exp(2.2) / (exp(2.2) + exp(0.0)) = 0.9002 >= 0.80
            return SimpleNamespace(logits=_FakeArray([[[-5.0, 2.2, -5.0, 0.0]]], shape=(1, 1, 4)))

    backend._model = _ConfidentModel()
    engine = DecisionModel(backend=backend, calibration=False)
    highres_uri = _minimal_png_uri(64, 64)

    res = engine.choose(
        state="[image 1]",
        question="Which badge?",
        choices=["ok", "fail"],
        images=[highres_uri],
    )
    assert seen_budgets == [1_638_400]
    assert res.choice == "ok"
    assert res.metadata["image_reread"] == 1
    assert res.metadata["passes_per_decision"] == 1
    assert "reread_input_tokens" not in res.metadata

    s1 = engine.systemone(
        {
            "state": "[image 1]",
            "model": "lightning_vision",
            "images": [highres_uri],
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Badge?",
                    "criteria": {"ok": "A", "fail": "B"},
                }
            },
        }
    )
    assert s1.usage.processed_input_tokens == s1.usage.input_tokens
    assert s1.usage.output_tokens == 0


def test_vision_adaptive_reread_runs_328mp_pass2_below_080_and_averages_probs(monkeypatch):
    import opendecision.backends.vision_mlx as vision_mlx
    from opendecision import memory

    backend = _make_vision_backend(monkeypatch, image_reread_below=0.80)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="mps": 8_000_000_000)
    backend._mx.get_active_memory = lambda: 3_050_000_000

    seen_budgets: list[int] = []

    def fake_pil(_uri, max_pixels=vision_mlx.MAX_IMAGE_PIXELS):
        seen_budgets.append(max_pixels)
        return SimpleNamespace(width=2600, height=1900, budget=max_pixels)

    monkeypatch.setattr(vision_mlx, "_pil", fake_pil)
    monkeypatch.setattr(vision_mlx, "_native_image_pixels", lambda _u, _p=None: 2600 * 1900)

    def fake_prepare(_proc, *, images, prompts, image_token_index):
        assert image_token_index == 151655
        tok_len = 3280 if images[0].budget == 3_276_800 else 1640
        return {
            "input_ids": _FakeArray([[1] * tok_len], shape=(1, tok_len)),
            "attention_mask": _FakeArray([[1] * tok_len], shape=(1, tok_len)),
            "budget": images[0].budget,
        }

    backend._prepare = fake_prepare

    class _UncertainThenSharpModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, _ids, **kwargs):
            assert kwargs.get("logits_to_keep") == 1
            if kwargs["budget"] == 1_638_400:
                # Pass 1 at 1.64 MP is uncertain and leans slightly wrong: p1 = [0.40, 0.60] (< 0.80)
                a_logit, b_logit = math.log(0.40), math.log(0.60)
            else:
                # Pass 2 at 3.28 MP reads fine print clearly: p2 = [0.96, 0.04]
                a_logit, b_logit = math.log(0.96), math.log(0.04)
            return SimpleNamespace(
                logits=_FakeArray([[[-9.0, a_logit, -9.0, b_logit]]], shape=(1, 1, 4))
            )

    backend._model = _UncertainThenSharpModel()
    engine = DecisionModel(backend=backend, calibration=False)
    img_uri = _minimal_png_uri(64, 64)

    res = engine.choose(
        state="[image 1]",
        question="Total on receipt?",
        choices=["$148.37", "$148.87"],
        images=[img_uri],
    )
    assert seen_budgets == [1_638_400, 3_276_800]
    # Averaged distribution: 0.5 * ([0.40, 0.60] + [0.96, 0.04]) = [0.68, 0.32] -> flips to "$148.37"!
    assert res.choice == "$148.37"
    assert res.probabilities["$148.37"] == pytest.approx(0.68, abs=1e-6)
    assert res.probabilities["$148.87"] == pytest.approx(0.32, abs=1e-6)
    assert res.metadata["image_reread"] == 2
    assert res.metadata["passes_per_decision"] == 2
    assert res.metadata["reread_input_tokens"] == 3280

    # Verify boolean statement re-read + /v1/systemone and /v1/decisions usage.processed_input_tokens!
    seen_budgets.clear()
    b_res = engine.boolean(
        state="[image 1]",
        question="The receipt total is $148.37.",
        images=[img_uri],
    )
    assert seen_budgets == [1_638_400, 3_276_800]
    assert b_res.value is True
    assert b_res.probability == pytest.approx(0.68, abs=1e-6)
    assert b_res.decision.metadata["image_reread"] == 2
    assert b_res.decision.metadata["passes_per_decision"] == 2

    s1 = engine.systemone(
        {
            "state": "[image 1]",
            "model": "lightning_vision",
            "images": [img_uri],
            "questions": {
                "total": {
                    "type": "choice",
                    "instructions": "Total?",
                    "criteria": {"$148.37": "37 cents", "$148.87": "87 cents"},
                }
            },
        }
    )
    assert s1.answers["total"].choice == "$148.37"
    assert s1.usage.processed_input_tokens == s1.usage.input_tokens + 3280
    assert s1.usage.output_tokens == 0

    oa = engine.decisions(
        {
            "model": "lightning_vision",
            "input": [{"type": "input_image", "image_url": img_uri}],
            "questions": [
                {
                    "id": "total",
                    "type": "choice",
                    "question": "Total?",
                    "options": ["$148.37", "$148.87"],
                }
            ],
        }
    )
    assert oa.answers[0].decision == "$148.37"
    assert oa.usage.processed_input_tokens == oa.usage.input_tokens + 3280
    assert oa.usage.output_tokens == 0


def test_vision_adaptive_reread_skips_with_skipped_memory_under_low_headroom(monkeypatch):
    import opendecision.backends.vision_mlx as vision_mlx
    from opendecision import memory

    backend = _make_vision_backend(monkeypatch, image_reread_below=0.80)
    seen_budgets: list[int] = []
    monkeypatch.setattr(
        vision_mlx,
        "_pil",
        lambda _uri, max_pixels=vision_mlx.MAX_IMAGE_PIXELS: (
            seen_budgets.append(max_pixels),
            SimpleNamespace(width=2600, height=1900),
        )[1],
    )
    monkeypatch.setattr(vision_mlx, "_native_image_pixels", lambda _u, _p=None: 2600 * 1900)
    backend._prepare = lambda *_a, **_k: {
        "input_ids": _FakeArray([[1] * 1640], shape=(1, 1640)),
        "attention_mask": _FakeArray([[1] * 1640], shape=(1, 1640)),
    }

    class _UncertainModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, _ids, **_kwargs):
            # p1 = [0.55, 0.45] (< 0.80)
            return SimpleNamespace(
                logits=_FakeArray([[[-9.0, math.log(0.55), -9.0, math.log(0.45)]]], shape=(1, 1, 4))
            )

    backend._model = _UncertainModel()
    engine = DecisionModel(backend=backend, calibration=False)
    img_uri = _minimal_png_uri(64, 64)

    # Case A: Host memory probe reports low free RAM (512 MiB) -> skipped_memory
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="mps": 512 * 1024 * 1024)
    backend._mx.get_active_memory = lambda: 3_050_000_000
    res_host = engine.choose(
        state="[image 1]",
        question="Total?",
        choices=["a", "b"],
        images=[img_uri],
    )
    assert seen_budgets == [1_638_400]
    assert res_host.metadata["image_reread"] == "skipped_memory"
    assert res_host.metadata["passes_per_decision"] == 1
    assert "reread_input_tokens" not in res_host.metadata

    # Case B: Host RAM is ample, but active Metal memory + 3.28 MP exceeds 4.50 GB ceiling -> skipped_memory
    seen_budgets.clear()
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="mps": 10_000_000_000)
    backend._mx.get_active_memory = lambda: 3_900_000_000
    res_metal = engine.choose(
        state="[image 1]",
        question="Total?",
        choices=["a", "b"],
        images=[img_uri],
    )
    assert seen_budgets == [1_638_400]
    assert res_metal.metadata["image_reread"] == "skipped_memory"
    assert res_metal.metadata["passes_per_decision"] == 1

    # Case C: Image native area <= 1.64 MP (e.g. 640x480) -> skips redundant identical-pixel Pass 2
    seen_budgets.clear()
    backend._mx.get_active_memory = lambda: 3_050_000_000
    monkeypatch.setattr(vision_mlx, "_native_image_pixels", lambda _u, _p=None: 640 * 480)
    res_small = engine.choose(
        state="[image 1]",
        question="Total?",
        choices=["a", "b"],
        images=[img_uri],
    )
    assert seen_budgets == [1_638_400]
    assert res_small.metadata["image_reread"] == 1
    assert res_small.metadata["passes_per_decision"] == 1


def test_vision_adaptive_reread_skips_pass2_safely_if_pass2_exceeds_max_length(monkeypatch):
    import opendecision.backends.vision_mlx as vision_mlx
    from opendecision import memory

    backend = _make_vision_backend(monkeypatch, max_length=2400, image_reread_below=0.80)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="mps": 8_000_000_000)
    backend._mx.get_active_memory = lambda: 3_050_000_000
    monkeypatch.setattr(
        vision_mlx,
        "_pil",
        lambda _uri, max_pixels=vision_mlx.MAX_IMAGE_PIXELS: SimpleNamespace(
            width=2600, height=1900, budget=max_pixels
        ),
    )
    monkeypatch.setattr(vision_mlx, "_native_image_pixels", lambda _u, _p=None: 2600 * 1900)
    backend._prepare = lambda _proc, *, images, prompts, image_token_index: {
        "input_ids": _FakeArray(
            [[1] * (3280 if images[0].budget == 3_276_800 else 1640)],
            shape=(1, 3280 if images[0].budget == 3_276_800 else 1640),
        ),
        "attention_mask": _FakeArray(
            [[1] * (3280 if images[0].budget == 3_276_800 else 1640)],
            shape=(1, 3280 if images[0].budget == 3_276_800 else 1640),
        ),
    }

    calls = 0

    class _UncertainModel:
        config = SimpleNamespace(image_token_index=151655)

        def __call__(self, _ids, **_kwargs):
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                logits=_FakeArray([[[-9.0, math.log(0.60), -9.0, math.log(0.40)]]], shape=(1, 1, 4))
            )

    backend._model = _UncertainModel()
    engine = DecisionModel(backend=backend, calibration=False)
    res = engine.choose(
        state="[image 1]",
        question="Route?",
        choices=["alpha", "beta"],
        images=[_minimal_png_uri(64, 64)],
    )
    assert calls == 1
    assert res.choice == "alpha"
    assert res.metadata["image_reread"] == 1
    assert res.probabilities["alpha"] == pytest.approx(0.60)
    assert res.metadata["passes_per_decision"] == 1


def test_pil_downscales_high_res_image_to_164mp_and_328mp_budgets():
    pytest.importorskip("PIL")
    from opendecision.backends.vision_mlx import HIGH_RES_MAX_PIXELS, MAX_IMAGE_PIXELS, _pil

    uri_494mp = _minimal_png_uri(2600, 1900)  # 4,940,000 pixels
    img_base = _pil(uri_494mp)
    img_high = _pil(uri_494mp, HIGH_RES_MAX_PIXELS)
    assert img_base.width * img_base.height <= MAX_IMAGE_PIXELS
    assert img_high.width * img_high.height <= HIGH_RES_MAX_PIXELS
    assert img_high.width * img_high.height > img_base.width * img_base.height


TOKENIZER_CONTRACT_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TOKENIZER_CONTRACT_24_PROBES: tuple[tuple[str, list[int]], ...] = (
    ("The weather is nice today, isn't it?", [760, 8831, 369, 6217, 3242, 11, 4290, 914, 424, 30]),
    ("Résumé naïve café: déjà vu.", [81911, 168699, 91603, 571, 50203, 25, 44311, 31441, 13]),
    (
        "def f(x):\n    return x ** 2  # square",
        [727, 281, 2007, 1590, 198, 262, 460, 830, 2972, 220, 17, 220, 653, 9057],
    ),
    (
        "Revenue rose 12.5% to $3,401m in Q3 2026.",
        [
            94721,
            15537,
            220,
            16,
            17,
            13,
            20,
            4,
            310,
            393,
            18,
            11,
            19,
            15,
            16,
            76,
            303,
            1167,
            18,
            220,
            17,
            15,
            17,
            21,
            13,
        ],
    ),
    ("今天天气很好，我们去公园吧。", [97375, 101618, 98692, 3709, 116450, 99192, 97198, 1710]),
    ("東京は今日とても暑いです。", [115197, 14876, 101621, 155328, 98773, 160806, 1710]),
    ("오늘 날씨가 정말 좋네요.", [215779, 155274, 203823, 175041, 149846, 173616, 13]),
    ("Сегодня очень хорошая погода.", [18727, 153474, 170163, 213573, 240777, 13]),
    (
        "Η σημερινή μέρα είναι όμορφη.",
        [158752, 152831, 219029, 70450, 152446, 148513, 170612, 149670, 150326, 36820, 195528, 13],
    ),
    ("การเมืองในปัจจุบัน", [200828, 198664]),
    (
        "ประเทศไทยมีประชากรประมาณ 70 ล้านคน",
        [156150, 148450, 237971, 159673, 220, 22, 15, 155639, 148731],
    ),
    (
        "आज मौसम बहुत अच्छा है।",
        [154848, 149106, 192958, 75681, 84237, 199638, 212296, 23121, 170046, 154845],
    ),
    (
        "पाठ (फ़ॉर्मैटिंग खो गई)",
        [
            160805,
            151356,
            318,
            151323,
            150502,
            154893,
            194432,
            148978,
            148681,
            184219,
            152361,
            52743,
            188681,
            8,
        ],
    ),
    (
        "இன்று வானிலை மிகவும் நன்றாக உள்ளது.",
        [
            168987,
            164570,
            150360,
            161459,
            161552,
            149115,
            151063,
            156439,
            215019,
            151714,
            152802,
            155936,
            209529,
            155391,
            13,
        ],
    ),
    (
        "எனது பகுதியில் உள்ள கேபிள்",
        [
            169011,
            148807,
            155391,
            149890,
            216113,
            216533,
            153527,
            209529,
            241778,
            149174,
            87485,
            150390,
        ],
    ),
    (
        "గూఢాచారి మంచి మూవీ ఏనా",
        [
            152069,
            158836,
            30275,
            95,
            148846,
            150885,
            233458,
            152601,
            235935,
            152601,
            158836,
            152051,
            154881,
            225423,
            149361,
            148846,
        ],
    ),
    (
        "ఈ రోజు వాతావరణం చాలా బాగుంది.",
        [
            169483,
            162449,
            150515,
            169083,
            148847,
            155751,
            148846,
            150212,
            148846,
            152051,
            149258,
            169349,
            149262,
            156191,
            180279,
            148846,
            183829,
            148846,
            220052,
            178183,
            13,
        ],
    ),
    (
        "আজ আবহাওয়া খুব ভালো।",
        [168955, 149757, 227054, 151318, 39947, 195607, 175340, 214489, 234643, 148885, 154845],
    ),
    ("مرحبا بكم في المدينة", [148739, 28850, 150027, 26942, 149828, 74631, 176424]),
    (
        "كان مؤرخاً ورئيس قضاة في إحدى مقاطعات",
        [
            149672,
            149910,
            162659,
            149798,
            210011,
            75045,
            151177,
            25046,
            74631,
            187649,
            166432,
            151481,
        ],
    ),
    (
        "שלום עולם, מה שלומך?",
        [209565, 173924, 150581, 194176, 11, 174093, 151009, 159952, 150226, 30],
    ),
    ("Hôm nay trời rất đẹp.", [39, 91107, 170074, 171287, 169937, 170159, 13]),
    (
        "Emoji 👍🏽 and flags 🇩🇪 ok",
        [89535, 59720, 235, 9008, 237, 121, 321, 7789, 10838, 229, 102, 9008, 229, 103, 5226],
    ),
    (
        '{"utterance":"การเมืองในปัจจุบัน","task":"Voice assistant request"}',
        [4754, 6013, 663, 3147, 200828, 198664, 2129, 7945, 3147, 49445, 17313, 1622, 8934],
    ),
)


def test_cached_lightning_tokenizer_matches_24_probe_v206_contract():
    transformers = pytest.importorskip("transformers")
    hf_hub = pytest.importorskip("huggingface_hub")

    spec = MODEL_SPECS["lightning"]
    try:
        snap_dir = Path(
            hf_hub.snapshot_download(
                repo_id=spec["model_id"],
                revision=spec["revision"],
                local_files_only=True,
                allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "chat_template.jinja"],
            )
        )
    except Exception:
        pytest.skip(f"Cached lightning snapshot ({spec['model_id']}) is not available locally")

    tok_json = snap_dir / "tokenizer.json"
    if not tok_json.is_file():
        pytest.skip("Cached lightning snapshot does not contain tokenizer.json yet")

    if spec["model_id"] == "Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit":
        assert hashlib.sha256(tok_json.read_bytes()).hexdigest() == TOKENIZER_CONTRACT_SHA256

    tok = transformers.AutoTokenizer.from_pretrained(
        str(snap_dir),
        local_files_only=True,
        trust_remote_code=False,
    )
    assert len(TOKENIZER_CONTRACT_24_PROBES) == 24
    for text, expected_ids in TOKENIZER_CONTRACT_24_PROBES:
        got = list(tok.encode(text, add_special_tokens=False))
        assert got == expected_ids, f"Tokenizer contract mismatch for {text[:32]!r}"


def test_cygnet_v2_leading_and_trailing_whitespace_parity_across_mlx_and_pytorch():
    mlx_v2 = create_backend("lightning", device="mps", prompt_format="cygnet-trimmed-v2")
    pt_v2 = create_backend("lightning_torch", device="cpu", prompt_format="cygnet-trimmed-v2")
    assert isinstance(mlx_v2, DecisionMLXBackend)
    mlx_v2._tokenizer = Characters()
    pt_v2._tokenizer = Characters()

    opts = ["sales", "charges and refunds"]
    for raw_state in (
        "  \n\t  ticket: duplicate charge  \n ",
        "plain state",
        "   \n\t  ",
        "",
    ):
        for raw_question in ("   \n  Which team?  \n\t ", "Which team?"):
            mlx_q = mlx_v2._question_text(raw_question, opts)
            pt_prefix = pt_v2._prefix_text(raw_state)
            pt_suffix = pt_v2._question_text(raw_question, opts)

            mlx_single = "".join(map(chr, mlx_v2._prompt_ids(raw_state, mlx_q, reread=False)))
            pt_single = pt_prefix + pt_suffix
            assert mlx_single == pt_single

            mlx_doubled = "".join(map(chr, mlx_v2._prompt_ids(raw_state, mlx_q, reread=True)))
            pt_doubled = pt_v2._doubled_prompt_text(pt_prefix, pt_suffix)
            assert mlx_doubled == pt_doubled
            assert pt_doubled.startswith(pt_prefix)


def test_saif_wide_labels_on_cached_qwen35_saif_tokenizer_and_k26_bit_identity():
    from opendecision.backends.decision_mlx import SAIF_WIDE_LABELS, WIDE_LABELS
    from opendecision.backends.decoder import LETTERS, build_label_readout

    saif_mlx = create_backend("saif", device="mps")
    saif_pt = create_backend("saif_torch", device="cpu")
    assert saif_mlx.labels == SAIF_WIDE_LABELS
    assert saif_pt.labels == SAIF_WIDE_LABELS
    assert saif_mlx.max_options == 255 and saif_pt.max_options == 255
    assert SAIF_WIDE_LABELS[:26] == tuple(LETTERS)

    transformers = pytest.importorskip("transformers")
    hf_hub = pytest.importorskip("huggingface_hub")
    snap_dir = None
    for spec_name in ("saif", "qwen35", "lightning"):
        spec = MODEL_SPECS[spec_name]
        try:
            candidate = Path(
                hf_hub.snapshot_download(
                    repo_id=spec["model_id"],
                    revision=spec["revision"],
                    local_files_only=True,
                    allow_patterns=["tokenizer*", "vocab.json", "merges.txt"],
                )
            )
            if (candidate / "tokenizer.json").is_file():
                snap_dir = candidate
                break
        except Exception:
            continue
    if snap_dir is None:
        pytest.skip("No cached Saif / Qwen3.5 tokenizer snapshot available locally")

    tok = transformers.AutoTokenizer.from_pretrained(
        str(snap_dir), local_files_only=True, trust_remote_code=False
    )
    saif_readout = build_label_readout(tok, SAIF_WIDE_LABELS, label_prefix="")
    wide_readout = build_label_readout(tok, WIDE_LABELS, label_prefix="")
    assert len(saif_readout.primary_ids) == 255
    assert len(set(saif_readout.primary_ids)) == 255
    for k in (2, 4, 12, 26):
        assert saif_readout.groups_for(k) == wide_readout.groups_for(k)
