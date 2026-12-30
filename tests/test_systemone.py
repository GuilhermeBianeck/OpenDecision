"""The shared /v1/systemone wire format, end to end through the HTTP server."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from test_core import StatementBackend

from opendecision import DecisionModel
from opendecision.server import create_app

# Copied in shape from the public specification: one question of each type.
SPEC_REQUEST = {
    "state": "Hi, I have been trying to connect my Stripe account for 3 days and it keeps failing.",
    "model": "any-model-name-an-sdk-sends",
    "questions": {
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "Charges, refunds and invoices",
                "integrations": "Connecting third-party accounts",
                "sales": None,
            },
        },
        "frustration": {
            "type": "score",
            "instructions": "How frustrated does the customer appear?",
            "criteria": ["calm", "irritated", "angry"],
        },
        "is_urgent": {
            "type": "noul",
            "instructions": "The message conveys urgency or time-sensitivity.",
        },
    },
}


@pytest.fixture
def client():
    with TestClient(create_app("demo")) as value:
        yield value


def test_a_specification_request_succeeds_unmodified(client):
    response = client.post("/v1/systemone", json=SPEC_REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"model", "answers"}
    assert list(body["answers"]) == ["department", "frustration", "is_urgent"]

    choice = body["answers"]["department"]
    assert choice["type"] == "choice"
    assert choice["choice"] in SPEC_REQUEST["questions"]["department"]["criteria"]
    assert set(choice["probabilities"]) == {"billing", "integrations", "sales"}
    assert sum(choice["probabilities"].values()) == pytest.approx(1)
    assert 0 <= choice["confidence"] <= 1

    score = body["answers"]["frustration"]
    assert score["type"] == "score"
    assert score["legend"] == {"0": "calm", "1": "irritated", "2": "angry"}
    assert list(score["probabilities"]) == ["0", "1", "2"]
    assert 0 <= score["score"] <= 2
    assert score["score"] == pytest.approx(
        sum(int(k) * p for k, p in score["probabilities"].items())
    )

    noul = body["answers"]["is_urgent"]
    assert noul == {"type": "noul", "noul": noul["noul"]}
    assert 0 <= noul["noul"] <= 1


def test_the_answering_checkpoint_is_reported_not_the_requested_name(client):
    body = client.post("/v1/systemone", json=SPEC_REQUEST).json()
    assert body["model"] == "opendecision/token-overlap-demo"


def test_option_descriptions_reach_the_model_and_answers_key_by_option_name():
    seen = []

    class Recording(StatementBackend):
        def score_batch(self, requests):
            seen.extend(requests)
            return [[1.0] + [0.0] * (len(r.choices) - 1) for r in requests]

    engine = DecisionModel(backend=Recording())
    with TestClient(create_app("demo", decision_model=engine)) as client:
        body = client.post(
            "/v1/systemone",
            json={
                "state": "s",
                "model": "m",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Pick",
                        "criteria": {"alpha": "the first", "beta": None},
                    }
                },
            },
        ).json()
    assert body["answers"]["q"]["choice"] == "alpha"
    assert seen[0].labels == ["alpha", "beta"]
    assert seen[0].candidate_texts == ["alpha: the first", "beta"]


def test_noul_uses_statement_scoring_when_the_backend_has_it():
    engine = DecisionModel(backend=StatementBackend([3.0, 0.0, -3.0]))
    with TestClient(create_app("demo", decision_model=engine)) as client:
        body = client.post(
            "/v1/systemone",
            json={
                "state": "s",
                "model": "m",
                "questions": {"q": {"type": "noul", "instructions": "It is true."}},
            },
        ).json()
    assert body["answers"]["q"]["noul"] > 0.99
    assert engine.backend.statements[0].statement == "It is true."


def test_structured_state_is_accepted(client):
    request = {**SPEC_REQUEST, "state": {"message": "billing issue", "order_id": "A-104"}}
    assert client.post("/v1/systemone", json=request).status_code == 200
    request = {**SPEC_REQUEST, "state": ["first message", "second message"]}
    assert client.post("/v1/systemone", json=request).status_code == 200


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.pop("questions"),
        lambda r: r.pop("model"),
        lambda r: r.update(questions={}),
        lambda r: r["questions"]["department"].update(type="pick"),
        lambda r: r["questions"]["department"].update(criteria={"only": None}),
        lambda r: r["questions"]["frustration"].update(criteria=["one"]),
        lambda r: r["questions"]["is_urgent"].update(instructions="  "),
    ],
)
def test_malformed_requests_are_rejected_with_422(client, mutation):
    import copy

    request = copy.deepcopy(SPEC_REQUEST)
    mutation(request)
    assert client.post("/v1/systemone", json=request).status_code == 422


def test_the_route_is_documented(client):
    assert "/v1/systemone" in client.get("/openapi.json").json()["paths"]


def _recorded(question):
    """Send one question and return what the backend was asked."""
    seen = []

    class Recording(StatementBackend):
        def score_batch(self, requests):
            seen.extend(requests)
            return [[1.0] + [0.0] * (len(r.choices) - 1) for r in requests]

    engine = DecisionModel(backend=Recording())
    with TestClient(create_app("demo", decision_model=engine)) as client:
        response = client.post(
            "/v1/systemone", json={"state": "s", "model": "m", "questions": {"q": question}}
        )
    assert response.status_code == 200, response.text
    return seen, engine.backend.statements


def test_structured_option_criteria_keep_their_field_names():
    seen, _ = _recorded(
        {
            "type": "choice",
            "instructions": {"task": "Route the ticket", "audience": "support"},
            "criteria": {
                "billing": {
                    "what": "Charges and refunds",
                    "not_for": "Login problems",
                    "examples": ["double charge", "refund request"],
                },
                "other": ["anything", "else"],
            },
        }
    )
    request = seen[0]
    assert request.labels == ["billing", "other"]
    assert request.candidate_texts[0] == (
        "billing: what: Charges and refunds\n"
        "not_for: Login problems\n"
        "examples:\n  - double charge\n  - refund request"
    )
    assert request.candidate_texts[1] == "other: - anything\n- else"
    assert "task: Route the ticket" in request.question
    assert "audience: support" in request.question


def test_score_levels_may_be_records():
    seen, _ = _recorded(
        {
            "type": "score",
            "instructions": "How severe?",
            "criteria": [{"level": "minor", "means": "cosmetic"}, "major", "critical"],
        }
    )
    assert any("level: minor" in text for text in seen[0].candidate_texts)


def test_noul_definitions_are_folded_into_the_statement():
    _, statements = _recorded(
        {
            "type": "noul",
            "instructions": "The customer wants a refund.",
            "criteria": {"true": "They ask for money back", "false": {"not": ["store credit"]}},
        }
    )
    assert statements[0].statement == (
        "The customer wants a refund.\n"
        "It counts as true when: They ask for money back\n"
        "It counts as false when: not:\n  - store credit"
    )


@pytest.mark.parametrize("instructions", [{}, [], "", "   "])
def test_blank_structured_instructions_are_rejected(client, instructions):
    import copy

    request = copy.deepcopy(SPEC_REQUEST)
    request["questions"]["is_urgent"]["instructions"] = instructions
    assert client.post("/v1/systemone", json=request).status_code == 422


def test_usage_counts_what_the_model_reads_and_generates_nothing(client):
    usage = client.post("/v1/systemone", json=SPEC_REQUEST).json()["usage"]
    assert usage["output_tokens"] == 0
    # The demo backend has no tokenizer, so it counts words: the state, each
    # instruction, each option as presented and each score level.
    words = [
        SPEC_REQUEST["state"],
        "Which team should handle this?",
        "billing: Charges, refunds and invoices",
        "integrations: Connecting third-party accounts",
        "sales",
        "How frustrated does the customer appear?",
        "calm irritated angry",
        "The message conveys urgency or time-sensitivity.",
    ]
    assert usage["input_tokens"] == sum(len(text.split()) for text in words)


def test_usage_uses_the_backend_tokenizer_when_there_is_one():
    class Counting(StatementBackend):
        def count_tokens(self, text):
            return 1

    engine = DecisionModel(backend=Counting())
    with TestClient(create_app("demo", decision_model=engine)) as client:
        body = client.post(
            "/v1/systemone",
            json={
                "state": "s",
                "model": "m",
                "questions": {
                    "q": {"type": "choice", "instructions": "i", "criteria": {"a": None, "b": None}}
                },
            },
        ).json()
    # One state, one instruction, two options.
    assert body["usage"] == {"input_tokens": 4, "processed_input_tokens": 4, "output_tokens": 0}


def test_usage_counts_box_question_instructions():
    from test_images import PNG_URI

    class BoxCounting(StatementBackend):
        supports_images = True

        def count_tokens(self, text):
            return len(text.split())

        def locate(self, state, target, image):
            return [0.1, 0.2, 0.4, 0.5], (100, 100), 9

    engine = DecisionModel(backend=BoxCounting())
    res = engine.systemone(
        {
            "state": "two words",
            "model": "lightning_vision",
            "images": [PNG_URI],
            "questions": {"where": {"type": "box", "instructions": "find red cup"}},
        }
    )
    # 2 words in state + 3 words in box instructions = 5 input tokens
    assert res.usage.input_tokens == 5
    assert res.usage.processed_input_tokens == 5
    assert res.usage.output_tokens == 9


def test_systemone_serves_255_options_in_single_pass_on_decoder_backend(monkeypatch):
    from opendecision.backends.decoder import WIDE_LABELS
    from opendecision.registry import create_backend

    backend = create_backend("lightning")
    monkeypatch.setattr(backend, "load", lambda: None)
    monkeypatch.setattr(backend, "count_tokens", lambda text: len(text.split()))
    backend._tokenizer = object()
    calls = []

    def single_pass_group(state_text, suffixes):
        calls.append((state_text, suffixes))
        rows = []
        for _ in suffixes:
            scores = [-4.0] * 255
            scores[254] = -0.05  # 255th label ("ell") wins
            rows.append(scores)
        return rows

    monkeypatch.setattr(backend, "_run_group", single_pass_group)
    engine = DecisionModel(backend=backend, calibration=False)
    criteria = {f"opt_{i:03d}": f"candidate description {i}" for i in range(255)}
    with TestClient(create_app("demo", decision_model=engine)) as http:
        response = http.post(
            "/v1/systemone",
            json={
                "state": "invoice #778 has duplicate billing",
                "model": "lightning",
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Select the best route",
                        "criteria": criteria,
                    }
                },
            },
        )
    assert response.status_code == 200, response.text
    assert len(calls) == 1 and len(calls[0][1]) == 1
    assert f"{WIDE_LABELS[254]}. candidate description 254" in calls[0][1][0]
    answer = response.json()["answers"]["route"]
    assert answer["choice"] == "opt_254"
    assert len(answer["probabilities"]) == 255
    assert sum(answer["probabilities"].values()) == pytest.approx(1.0)
