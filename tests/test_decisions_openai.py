"""OpenAI POST /v1/decisions wire format, security limits, and Python clients."""

from __future__ import annotations

import base64
import copy
import gzip
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from test_core import StatementBackend

from opendecision import DecisionModel, OpenAIDecisionsRequest, OpenAIDecisionsResponse
from opendecision.client import COMPRESS_ABOVE_BYTES, Client, OpenDecisionHTTPError
from opendecision.decisions_openai import DECISIONS_MAX_BODY_BYTES, DECISIONS_PATH
from opendecision.server import create_app
from opendecision.server.body import MAX_BODY_BYTES, MAX_JSON_DEPTH

JSON_HEADERS = {"content-type": "application/json"}

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
PNG_B64 = base64.b64encode(PNG).decode("ascii")
PNG_URI = f"data:image/png;base64,{PNG_B64}"

OPENAI_SPEC_REQUEST = {
    "model": "gpt-6-luna",
    "input": "Customer card was charged twice for invoice #778 and their launch is blocked today.",
    "questions": [
        {
            "id": "is_urgent",
            "type": "predicate",
            "statement": "The ticket describes an urgent production or billing blocker.",
        },
        {
            "id": "department",
            "type": "choice",
            "question": "Which department should own this ticket?",
            "options": [
                {"id": "billing", "description": "Duplicate charges, refunds, and invoices"},
                {"id": "technical", "description": "API outages and SDK bugs"},
                {"id": "sales", "description": "Pricing quotes and enterprise contracts"},
            ],
        },
        {
            "id": "severity",
            "type": "score",
            "question": "How severe is the customer impact?",
            "levels": ["low", "medium", "high"],
        },
    ],
}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app("demo")) as http:
        yield http


def post_raw(client: TestClient, body: bytes, **headers: str):
    return client.post(DECISIONS_PATH, content=body, headers={**JSON_HEADERS, **headers})


def encoded(payload: dict = OPENAI_SPEC_REQUEST) -> bytes:
    return json.dumps(payload).encode("utf-8")


# 1. Core OpenAI /v1/decisions Wire Format & Single ask() Pass ----------------


def test_openai_decisions_spec_request_and_response_envelope(client):
    response = client.post(DECISIONS_PATH, json=OPENAI_SPEC_REQUEST)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["id"].startswith("dec_")
    assert len(body["id"]) == 28
    assert body["object"] == "decision"
    assert body["model"] == "opendecision/token-overlap-demo"
    assert [ans["id"] for ans in body["answers"]] == ["is_urgent", "department", "severity"]
    assert [ans["type"] for ans in body["answers"]] == ["predicate", "choice", "score"]

    pred = body["answers"][0]
    assert isinstance(pred["decision"], bool)
    assert set(pred["probabilities"]) == {"true", "false"}
    assert sum(pred["probabilities"].values()) == pytest.approx(1.0)
    assert 0.0 <= pred["confidence"] <= 1.0

    choice = body["answers"][1]
    assert choice["decision"] in {"billing", "technical", "sales"}
    assert set(choice["probabilities"]) == {"billing", "technical", "sales"}
    assert sum(choice["probabilities"].values()) == pytest.approx(1.0)
    assert 0.0 <= choice["confidence"] <= 1.0

    score = body["answers"][2]
    assert score["level"] in {0, 1, 2}
    assert list(score["probabilities"]) == ["0", "1", "2"]
    assert sum(score["probabilities"].values()) == pytest.approx(1.0)
    assert score["score"] == pytest.approx(
        sum(int(k) * p for k, p in score["probabilities"].items())
    )
    assert 0.0 <= score["confidence"] <= 1.0

    usage = body["usage"]
    assert usage["input_tokens"] > 0
    assert usage["processed_input_tokens"] == usage["input_tokens"]
    assert usage["output_tokens"] == 0
    assert usage["total_tokens"] == usage["input_tokens"]
    assert usage["output_tokens_details"] == {"reasoning_tokens": 0}


def test_alpha_decisions_route_is_permanently_dropped_and_returns_404(client):
    assert client.post("/api/alpha/decisions", json=OPENAI_SPEC_REQUEST).status_code == 404
    openapi_paths = client.get("/openapi.json").json()["paths"]
    assert DECISIONS_PATH in openapi_paths
    assert "/api/alpha/decisions" not in openapi_paths


def test_mixed_questions_execute_in_a_single_ask_call(monkeypatch):
    engine = DecisionModel("demo")
    ask_calls = []
    original_ask = engine.ask

    def spy_ask(*args, **kwargs):
        ask_calls.append((args, kwargs))
        return original_ask(*args, **kwargs)

    monkeypatch.setattr(engine, "ask", spy_ask)
    with TestClient(create_app("demo", decision_model=engine)) as http:
        res = http.post(DECISIONS_PATH, json=OPENAI_SPEC_REQUEST)
    assert res.status_code == 200
    assert len(ask_calls) == 1
    assert list(ask_calls[0][1]["questions"]) == ["is_urgent", "department", "severity"]


def test_default_question_ids_aliases_and_structured_inputs(client):
    # Unnumbered OpenAI questions default to "0", "1", "2" and accept OpenAI field aliases.
    payload = {
        "model": "any-local-alias",
        "safety_identifier": "team-triage-prod",
        "input": {
            "order_id": "ORD-992",
            "events": ["charge_captured", "duplicate_charge_captured"],
            "amount_usd": 149.0,
        },
        "questions": [
            {"type": "predicate", "instructions": "Is a refund due?"},
            {
                "type": "choice",
                "prompt": "Route ticket",
                "choices": ["billing", {"value": "fraud", "description": "Stolen cards"}],
            },
            {
                "type": "score",
                "prompt": "Rate customer priority",
                "rubric": {"min": 1, "max": 5, "descriptions": {"1": "low", "5": "critical"}},
            },
        ],
    }
    res = client.post(DECISIONS_PATH, json=payload)
    assert res.status_code == 200, res.text
    answers = res.json()["answers"]
    assert [a["id"] for a in answers] == ["0", "1", "2"]
    assert answers[1]["decision"] in {"billing", "fraud"}
    assert list(answers[2]["probabilities"]) == ["1", "2", "3", "4", "5"]
    assert 1.0 <= answers[2]["score"] <= 5.0
    assert answers[2]["level"] in {1, 2, 3, 4, 5}
    assert answers[2]["score"] == pytest.approx(
        sum(int(k) * p for k, p in answers[2]["probabilities"].items())
    )

    # Also supports list-of-records JSON input, keyed rubric descriptions, and "boolean" alias:
    list_records_payload = {
        "model": "m",
        "input": [{"step": 1, "msg": "timeout"}, {"step": 2, "msg": "retry failed"}],
        "questions": {
            "retry_exhausted": {"type": "boolean", "question": "Retries failed."},
            "quality": {
                "type": "score",
                "question": "Service health?",
                "rubric": {"poor": "failing", "ok": "degraded", "great": "healthy"},
            },
        },
    }
    res2 = client.post(DECISIONS_PATH, json=list_records_payload)
    assert res2.status_code == 200, res2.text
    ans2 = res2.json()["answers"]
    assert [a["id"] for a in ans2] == ["retry_exhausted", "quality"]
    assert ans2[0]["type"] == "predicate"
    assert list(ans2[1]["probabilities"]) == ["0", "1", "2"]


def test_predicate_uses_statement_scoring_on_nli_backend():
    engine = DecisionModel(backend=StatementBackend([3.0, 0.0, -3.0]))
    with TestClient(create_app("demo", decision_model=engine)) as http:
        body = http.post(
            DECISIONS_PATH,
            json={
                "model": "nli",
                "input": "Refund issued.",
                "questions": [{"id": "refunded", "type": "predicate", "statement": "Refunded."}],
            },
        ).json()
    ans = body["answers"][0]
    assert ans["decision"] is True
    assert ans["probabilities"]["true"] > 0.99
    assert ans["probabilities"]["false"] < 0.01
    assert engine.backend.statements[0].statement == "Refunded."


def test_choice_explicit_fallback_with_idk_cutoff():
    class AmbiguousBackend(StatementBackend):
        supports_statements = False

        def score_batch(self, requests):
            # Equal real options (0.45 each after fallback renormalization < 0.80 idk_cutoff)
            return [[1.0, 1.0, -1.0] for _ in requests]

    engine = DecisionModel(backend=AmbiguousBackend(), calibration=False)
    with TestClient(create_app("demo", decision_model=engine)) as http:
        res = http.post(
            DECISIONS_PATH,
            json={
                "model": "m",
                "input": "Unclear short message.",
                "questions": [
                    {
                        "id": "route",
                        "type": "choice",
                        "question": "Which team?",
                        "idk_cutoff": 0.80,
                        "options": [
                            {"label": "billing", "description": "Invoices"},
                            {"label": "technical", "description": "Bugs"},
                            {"label": "needs_triage", "is_fallback": True},
                        ],
                    }
                ],
            },
        )
    assert res.status_code == 200, res.text
    ans = res.json()["answers"][0]
    assert ans["decision"] == "needs_triage"
    assert sum(ans["probabilities"].values()) == pytest.approx(1.0)


def test_decisions_serves_255_options_in_single_pass_on_decoder_backend(monkeypatch):
    from opendecision.backends.decoder import WIDE_LABELS
    from opendecision.registry import create_backend

    backend = create_backend("lightning")
    monkeypatch.setattr(backend, "load", lambda: None)
    monkeypatch.setattr(backend, "count_tokens", lambda text: len(text.split()))
    backend._tokenizer = object()
    calls = []

    def single_pass_group(state_text, suffixes):
        calls.append((state_text, suffixes))
        return [[-4.0] * 254 + [-0.05] for _ in suffixes]

    monkeypatch.setattr(backend, "_run_group", single_pass_group)
    engine = DecisionModel(backend=backend, calibration=False)
    options = [{"id": f"opt_{i:03d}", "description": f"candidate {i}"} for i in range(255)]
    with TestClient(create_app("demo", decision_model=engine)) as http:
        response = http.post(
            DECISIONS_PATH,
            json={
                "model": "lightning",
                "input": "invoice #778 has duplicate billing",
                "questions": [
                    {"id": "route", "type": "choice", "question": "Best route?", "options": options}
                ],
            },
        )
    assert response.status_code == 200, response.text
    assert len(calls) == 1 and len(calls[0][1]) == 1
    assert f"{WIDE_LABELS[254]}. candidate 254" in calls[0][1][0]
    answer = response.json()["answers"][0]
    assert answer["decision"] == "opt_254"
    assert len(answer["probabilities"]) == 255
    assert sum(answer["probabilities"].values()) == pytest.approx(1.0)


# 2. Vision Content Blocks & Strict Offline Remote URL Rejection --------------


def test_base64_input_image_content_blocks_succeed_on_vision_backend():
    seen_requests = []

    class VisionRecordingBackend(StatementBackend):
        supports_images = True
        supports_statements = False

        def score_batch(self, requests):
            seen_requests.extend(requests)
            return [[2.0, 0.0] for _ in requests]

    engine = DecisionModel(backend=VisionRecordingBackend(), calibration=False)
    with TestClient(create_app("vision", decision_model=engine)) as http:
        res = http.post(
            DECISIONS_PATH,
            json={
                "model": "lightning_vision",
                "input": [
                    {"type": "input_text", "text": "Inspect the attached receipt."},
                    {"type": "input_image", "image_url": PNG_URI, "detail": "high"},
                ],
                "questions": [
                    {"id": "valid_receipt", "type": "predicate", "statement": "Total is visible."},
                    {
                        "id": "category",
                        "type": "choice",
                        "question": "Expense type?",
                        "options": ["meals", "travel"],
                    },
                ],
            },
        )
    assert res.status_code == 200, res.text
    assert len(seen_requests) == 2
    assert seen_requests[0].images == [PNG_URI]
    assert "[image 1]" in seen_requests[0].state_text

    # Also supports OpenAI user-message wrapper and {"image_url": {"url": ...}}:
    seen_requests.clear()
    with TestClient(create_app("vision", decision_model=engine)) as http:
        res2 = http.post(
            DECISIONS_PATH,
            json={
                "model": "lightning_vision",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Second receipt:"},
                            {"type": "image_url", "image_url": {"url": PNG_URI}},
                        ],
                    }
                ],
                "questions": [{"type": "predicate", "statement": "Has date."}],
            },
        )
    assert res2.status_code == 200, res2.text
    assert seen_requests[0].images == [PNG_URI]


def test_text_only_backend_rejects_input_image_with_422(client):
    res = client.post(
        DECISIONS_PATH,
        json={
            "model": "demo",
            "input": [
                {"type": "input_text", "text": "Receipt"},
                {"type": "input_image", "image_url": PNG_URI},
            ],
            "questions": [{"type": "predicate", "statement": "Readable."}],
        },
    )
    assert res.status_code == 422
    assert "lightning_vision" in res.json()["detail"]


@pytest.mark.parametrize(
    "bad_input",
    [
        [
            {"type": "input_text", "text": "Remote image"},
            {"type": "input_image", "image_url": "https://example.com/receipt.png"},
        ],
        [
            {"type": "image_url", "image_url": {"url": "http://example.com/receipt.jpg"}},
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "https://cdn.example.org/doc.webp"}
                ],
            }
        ],
        {
            "nested": {"type": "input_image", "image_url": "https://example.com/nested.png"},
        },
    ],
)
def test_remote_http_image_urls_are_strictly_rejected_with_422(client, bad_input):
    res = client.post(
        DECISIONS_PATH,
        json={
            "model": "lightning_vision",
            "input": bad_input,
            "questions": [{"type": "predicate", "statement": "Is valid?"}],
        },
    )
    assert res.status_code == 422
    assert "not fetched" in json.dumps(res.json())


# 3. Body, Security Limits & HTTP Status-Code Suite ---------------------------


def _nested_input(depth: int) -> dict:
    """Build a request whose deepest JSON container sits at exact ``depth``."""
    node: object = {"leaf": "value"}
    for _ in range(depth - 2):  # top-level request dict is depth 1
        node = {"inner": node}
    return {**OPENAI_SPEC_REQUEST, "input": node}


@pytest.mark.parametrize("raw_body", [b"{", b"not json", b'{"input": NaN}', b"\xff\xfe"])
def test_400_for_malformed_json_or_nan_literals(client, raw_body):
    assert post_raw(client, raw_body).status_code == 400


def test_400_for_corrupt_or_truncated_gzip(client):
    assert post_raw(client, b"not-a-gzip-stream", **{"content-encoding": "gzip"}).status_code == 400
    truncated = gzip.compress(encoded())[:-10]
    assert post_raw(client, truncated, **{"content-encoding": "gzip"}).status_code == 400


def test_422_for_deep_nesting_over_64_and_non_finite_numbers(client):
    assert post_raw(client, encoded(_nested_input(MAX_JSON_DEPTH))).status_code == 200
    too_deep = post_raw(client, encoded(_nested_input(MAX_JSON_DEPTH + 1)))
    assert too_deep.status_code == 422
    assert "nesting" in too_deep.json()["detail"]

    overflow_num = encoded().replace(b'"model": "', b'"extra_num": 1e999, "model": "', 1)
    non_finite = post_raw(client, overflow_num)
    assert non_finite.status_code == 422
    assert "finite" in non_finite.json()["detail"]


def test_413_body_cap_is_32_mib_raw_and_decompressed(client):
    over_1mib = encoded() + b" " * (2 * MAX_BODY_BYTES)
    assert post_raw(client, over_1mib).status_code == 200

    over_32mib = encoded() + b" " * DECISIONS_MAX_BODY_BYTES
    res_raw = post_raw(client, over_32mib)
    assert res_raw.status_code == 413
    assert "32 MiB" in res_raw.json()["detail"]

    bomb = gzip.compress(b" " * (DECISIONS_MAX_BODY_BYTES + 1))
    assert len(bomb) < MAX_BODY_BYTES
    res_bomb = post_raw(client, bomb, **{"content-encoding": "gzip"})
    assert res_bomb.status_code == 413
    assert "Decompressed" in res_bomb.json()["detail"]


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", ""])
def test_415_for_wrong_content_type(client, content_type):
    res = client.post(DECISIONS_PATH, content=encoded(), headers={"content-type": content_type})
    assert res.status_code == 415


@pytest.mark.parametrize("coding", ["br", "deflate", "gzip, gzip", "gzip, zstd"])
def test_415_for_unsupported_or_stacked_content_encoding(client, coding):
    assert post_raw(client, encoded(), **{"content-encoding": coding}).status_code == 415


def test_valid_gzip_identity_and_json_media_parameters(client):
    for media in ("application/json; charset=utf-8", "application/vnd.openai+json"):
        res = client.post(DECISIONS_PATH, content=encoded(), headers={"content-type": media})
        assert res.status_code == 200

    for coding in ("gzip", "x-gzip", "GZIP"):
        res = post_raw(client, gzip.compress(encoded()), **{"content-encoding": coding})
        assert res.status_code == 200

    assert post_raw(client, encoded(), **{"content-encoding": "identity"}).status_code == 200


def test_valid_zstd_body(client):
    try:
        from compression import zstd

        zstd_bytes = zstd.compress(encoded())
    except ImportError:
        zstandard = pytest.importorskip("zstandard")
        zstd_bytes = zstandard.ZstdCompressor().compress(encoded())
    assert post_raw(client, zstd_bytes, **{"content-encoding": "zstd"}).status_code == 200


@pytest.mark.parametrize(
    "bad_request",
    [
        {"input": "missing model", "questions": [{"type": "predicate", "statement": "ok"}]},
        {
            "model": "   ",
            "input": "blank model",
            "questions": [{"type": "predicate", "statement": "ok"}],
        },
        {"model": "m", "questions": [{"type": "predicate", "statement": "missing input"}]},
        {
            "model": "m",
            "input": [],
            "questions": [{"type": "predicate", "statement": "empty list"}],
        },
        {"model": "m", "input": "s", "questions": []},
        {
            "model": "m",
            "input": "s",
            "unexpected_field": True,
            "questions": [{"type": "predicate", "statement": "ok"}],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [
                {"id": "dup", "type": "predicate", "statement": "first"},
                {"id": "dup", "type": "predicate", "statement": "second"},
            ],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [
                {"id": "1", "type": "predicate", "statement": "collides with index 1 default"},
                {"type": "predicate", "statement": "gets default id 1"},
            ],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [{"type": "choice", "question": "Too few", "options": ["only_one"]}],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [
                {
                    "type": "choice",
                    "question": "Too many (>255)",
                    "options": [f"opt_{i}" for i in range(256)],
                }
            ],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [{"type": "score", "question": "Too few", "levels": ["only_one"]}],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [
                {
                    "type": "score",
                    "question": "Too many (>10)",
                    "levels": [f"lvl_{i}" for i in range(11)],
                }
            ],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [
                {"type": "score", "question": "Bad range", "rubric": {"min": 1, "max": 12}}
            ],
        },
        {
            "model": "m",
            "input": "s",
            "questions": [{"type": "predicate", "statement": "   "}],
        },
    ],
)
def test_422_for_schema_and_limit_violations(client, bad_request):
    assert client.post(DECISIONS_PATH, json=bad_request).status_code == 422


def test_422_on_input_too_long_error_under_strict_error_truncation():
    from test_decoder import fake_backend

    engine = DecisionModel(
        backend=fake_backend(max_length=96),
        truncation="error",
        calibration=False,
    )
    over_tokens = " ".join(f"token_{i}" for i in range(180))
    over_strict_chars = "a" * 262_200

    with TestClient(create_app("decoder", decision_model=engine, truncation="error")) as http:
        res_tokens = http.post(
            DECISIONS_PATH,
            json={
                "model": "decoder",
                "input": over_tokens,
                "questions": [
                    {"type": "choice", "question": "Team?", "options": ["billing", "support"]}
                ],
            },
        )
        assert res_tokens.status_code == 422
        assert "max_length" in res_tokens.json()["detail"]

        res_chars = http.post(
            DECISIONS_PATH,
            json={
                "model": "decoder",
                "input": over_strict_chars,
                "truncation": "error",
                "questions": [{"type": "predicate", "statement": "Too long."}],
            },
        )
        assert res_chars.status_code == 422


def test_429_when_concurrency_slots_are_saturated():
    entered, release = Event(), Event()
    real_engine = DecisionModel("demo")

    class SlowEngine:
        backend = real_engine.backend

        def ask(self, **kwargs):
            entered.set()
            assert release.wait(5)
            return real_engine.ask(**kwargs)

    with TestClient(create_app("demo", decision_model=SlowEngine(), max_concurrency=1)) as http:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(http.post, DECISIONS_PATH, json=OPENAI_SPEC_REQUEST)
            try:
                assert entered.wait(5)
                assert http.get("/health").status_code == 200
                second = http.post(DECISIONS_PATH, json=OPENAI_SPEC_REQUEST)
                assert second.status_code == 429
                assert second.headers["retry-after"] == "1"
            finally:
                release.set()
            assert first.result(timeout=5).status_code == 200


# 4. In-Process DecisionModel.decisions() & Python Loopback Client ------------


def test_in_process_and_loopback_python_client_decisions_parity():
    uvicorn = pytest.importorskip("uvicorn")

    in_proc_model = DecisionModel("demo")
    typed_req = OpenAIDecisionsRequest.model_validate(OPENAI_SPEC_REQUEST)
    typed_res = in_proc_model.decisions(typed_req)
    assert isinstance(typed_res, OpenAIDecisionsResponse)
    assert typed_res == in_proc_model.decisions(OPENAI_SPEC_REQUEST)

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app("demo"), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "loopback server did not start"
        time.sleep(0.02)
    try:
        http_client = Client(f"http://127.0.0.1:{port}")
        wire_res = http_client.decisions(OPENAI_SPEC_REQUEST)
        assert wire_res == typed_res.model_dump()

        # Large (> 64 KiB) body exercises automatic gzip compression in Client._request:
        large_req = {
            **copy.deepcopy(OPENAI_SPEC_REQUEST),
            "input": "billing duplicate charge " * (COMPRESS_ABOVE_BYTES // 12),
        }
        large_res = http_client.decisions(large_req)
        assert large_res["object"] == "decision"
        assert large_res["usage"]["output_tokens"] == 0

        with pytest.raises(OpenDecisionHTTPError) as exc_info:
            http_client.decisions({"model": "m", "input": "x", "questions": []})
        assert exc_info.value.status == 422
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_nested_image_blocks_validated_before_asset_rewrite_and_bare_option_ids_preserved(client):
    # 1) Nested image blocks with remote URLs in image_url / image / url or invalid detail/extra
    #    fields on asset:IMG_1 blocks must be rejected with 422 before AssetBinder rewrites them.
    bad_inputs = [
        {"nested": {"type": "image", "url": "https://example.com/x.png"}},
        {"nested": {"type": "image", "image": "http://example.com/x.png"}},
        {"nested": {"type": "input_image", "url": "https://example.com/x.png"}},
        {"nested": {"type": "input_image", "image_url": "asset:IMG_1", "detail": "bogus"}},
        {"nested": {"type": "input_image", "image_url": "asset:IMG_1", "extra": 123}},
        [{"record": 1}, {"type": "image_url", "image_url": "asset:IMG_1", "extra": True}],
    ]
    for bad_inp in bad_inputs:
        res = client.post(
            DECISIONS_PATH,
            json={
                "model": "lightning_vision",
                "assets": {"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
                "input": bad_inp,
                "questions": [{"id": "q", "type": "predicate", "statement": "Check IMG_1."}],
            },
        )
        assert res.status_code == 422, (bad_inp, res.text)

    # 2) Bare str options referencing assets preserve caller option IDs and fallback="IMG_1":
    req = OpenAIDecisionsRequest.model_validate(
        {
            "model": "lightning_vision",
            "assets": {
                "IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64},
                "IMG_2": {"type": "image", "format": "png", "data_base64": PNG_B64},
            },
            "input": "Compare [IMG_1] and [IMG_2]",
            "questions": [
                {
                    "id": "match",
                    "type": "choice",
                    "question": "Which panel?",
                    "options": ["IMG_1", "IMG_2", "neither"],
                    "fallback": "IMG_1",
                    "idk_cutoff": 0.75,
                }
            ],
        }
    )
    native = req.questions[0].to_native_choices()
    assert [c.label if hasattr(c, "label") else c for c in native] == ["IMG_1", "IMG_2", "neither"]
    assert native[0].description == "[image 1]" and native[0].is_fallback is True
    assert native[1].description == "[image 2]" and native[1].is_fallback is False
    assert native[2] == "neither"


def test_decision_id_includes_idk_cutoff_and_truncation_and_rubric_double_dash_keys(client):
    engine = DecisionModel("demo")
    base_req = {
        "model": "demo",
        "input": "ambiguous ticket",
        "questions": [
            {
                "id": "route",
                "type": "choice",
                "question": "Which team?",
                "options": ["billing", "support", {"id": "unknown", "is_fallback": True}],
            },
            {
                "id": "flags",
                "type": "score",
                "question": "Flag tier?",
                "rubric": {"--1": "first flag", "--2": "second flag"},
            },
        ],
    }
    r_default = engine.decisions(base_req)
    r_cutoff = engine.decisions({**base_req, "idk_cutoff": 0.80})
    r_trunc = engine.decisions({**base_req, "truncation": "prefix"})
    assert len({r_default.id, r_cutoff.id, r_trunc.id}) == 3
    assert list(r_default.answers[1].probabilities) == ["0", "1"]

    # Extreme nesting returns 422 instead of 500 RecursionError:
    deep_res = post_raw(client, b"[" * 2000 + b"]" * 2000)
    assert deep_res.status_code == 422
