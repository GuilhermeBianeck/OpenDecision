"""Limits, status codes and compressed bodies on /v1/systemone."""

from __future__ import annotations

import copy
import gzip
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from test_systemone import SPEC_REQUEST

from opendecision.server import create_app
from opendecision.server.app import SYSTEMONE_MAX_BODY_BYTES
from opendecision.server.body import MAX_BODY_BYTES, MAX_JSON_DEPTH

JSON = {"content-type": "application/json"}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app("demo")) as value:
        yield value


def post(client, body: bytes, **headers):
    return client.post("/v1/systemone", content=body, headers={**JSON, **headers})


def encoded(request=SPEC_REQUEST) -> bytes:
    return json.dumps(request).encode()


def with_choices(n: int) -> dict:
    request = copy.deepcopy(SPEC_REQUEST)
    request["questions"]["department"]["criteria"] = {f"option {i}": None for i in range(n)}
    return request


def with_levels(n: int) -> dict:
    request = copy.deepcopy(SPEC_REQUEST)
    request["questions"]["frustration"]["criteria"] = [f"level {i}" for i in range(n)]
    return request


def nested_state(depth: int) -> dict:
    """A request whose deepest container sits ``depth`` levels down."""
    state: object = {"leaf": "value"}
    for _ in range(depth - 2):  # the request object itself is level 1
        state = {"inner": state}
    return {**SPEC_REQUEST, "state": state}


# Limits ---------------------------------------------------------------------


def test_up_to_255_choice_options(client):
    assert post(client, encoded(with_choices(255))).status_code == 200
    assert post(client, encoded(with_choices(256))).status_code == 422


def test_two_to_ten_score_levels(client):
    assert post(client, encoded(with_levels(10))).status_code == 200
    assert post(client, encoded(with_levels(11))).status_code == 422
    assert post(client, encoded(with_levels(1))).status_code == 422


def test_nesting_is_capped(client):
    assert post(client, encoded(nested_state(MAX_JSON_DEPTH))).status_code == 200
    response = post(client, encoded(nested_state(MAX_JSON_DEPTH + 1)))
    assert response.status_code == 422
    assert "nesting" in response.json()["detail"]


def test_numbers_must_be_finite(client):
    body = encoded().replace(b'"state": "', b'"extra_number": 1e999, "state": "', 1)
    response = post(client, body)
    assert response.status_code == 422
    assert "finite" in response.json()["detail"]


def test_body_cap_is_32_mib_here_and_1_mib_elsewhere(client):
    # Whitespace is valid JSON, so padding grows the body without changing it.
    padded = encoded() + b" " * (2 * MAX_BODY_BYTES)
    assert post(client, padded).status_code == 200
    decide_padded = json.dumps(
        {"state": "s", "question": "q?", "choices": ["a", "b"]}
    ).encode() + b" " * (2 * MAX_BODY_BYTES)
    assert client.post("/v1/decide", content=decide_padded, headers=JSON).status_code == 200
    assert client.post("/v1/models", content=padded, headers=JSON).status_code == 413
    too_big = encoded() + b" " * SYSTEMONE_MAX_BODY_BYTES
    response = post(client, too_big)
    assert response.status_code == 413
    assert "32 MiB" in response.json()["detail"]


# Status codes ---------------------------------------------------------------


@pytest.mark.parametrize("body", [b"{", b"not json", b'{"state": NaN}', b"\xff\xfe"])
def test_400_for_bodies_that_are_not_json(client, body):
    assert post(client, body).status_code == 400


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", ""])
def test_415_for_bodies_that_are_not_declared_json(client, content_type):
    response = client.post(
        "/v1/systemone", content=encoded(), headers={"content-type": content_type}
    )
    assert response.status_code == 415


def test_json_media_type_parameters_and_suffixes_are_accepted(client):
    for content_type in ["application/json; charset=utf-8", "application/vnd.api+json"]:
        response = client.post(
            "/v1/systemone", content=encoded(), headers={"content-type": content_type}
        )
        assert response.status_code == 200


def test_422_for_valid_json_that_is_not_a_request(client):
    assert post(client, b'{"state": "s"}').status_code == 422


# Compression ----------------------------------------------------------------


@pytest.mark.parametrize("coding", ["gzip", "x-gzip", "GZIP"])
def test_gzip_bodies(client, coding):
    response = post(client, gzip.compress(encoded()), **{"content-encoding": coding})
    assert response.status_code == 200


def test_zstd_bodies(client):
    try:
        from compression import zstd

        compressed = zstd.compress(encoded())
    except ImportError:
        zstandard = pytest.importorskip("zstandard")
        compressed = zstandard.ZstdCompressor().compress(encoded())
    assert post(client, compressed, **{"content-encoding": "zstd"}).status_code == 200


def test_identity_encoding_is_a_no_op(client):
    assert post(client, encoded(), **{"content-encoding": "identity"}).status_code == 200


@pytest.mark.parametrize("coding", ["br", "deflate", "gzip, gzip", "gzip, zstd"])
def test_415_for_unknown_or_stacked_encodings(client, coding):
    assert post(client, encoded(), **{"content-encoding": coding}).status_code == 415


def test_400_for_corrupt_or_truncated_gzip(client):
    assert post(client, b"not gzip", **{"content-encoding": "gzip"}).status_code == 400
    truncated = gzip.compress(encoded())[:-12]
    assert post(client, truncated, **{"content-encoding": "gzip"}).status_code == 400


def test_413_when_a_small_body_inflates_past_the_cap(client):
    bomb = gzip.compress(b" " * (SYSTEMONE_MAX_BODY_BYTES + 1))
    assert len(bomb) < MAX_BODY_BYTES
    response = post(client, bomb, **{"content-encoding": "gzip"})
    assert response.status_code == 413
    assert "Decompressed" in response.json()["detail"]


def test_extreme_json_nesting_returns_422_instead_of_500_recursion_error(client):
    deep_arrays = b"[" * 2000 + b"]" * 2000
    res = post(client, deep_arrays)
    assert res.status_code == 422
    assert "nesting" in res.json()["detail"]


def test_depth_64_guards_in_render_asset_binder_and_image_lift():
    from opendecision.images import AssetBinder, extract_images
    from opendecision.systemone import render

    def make_depth(n: int) -> dict:
        node: dict = {"leaf": "ok"}
        for _ in range(n - 1):
            node = {"inner": node}
        return node

    d64 = make_depth(64)
    assert "leaf: ok" in render(d64)
    assert AssetBinder({}).walk(d64) == d64
    assert extract_images(d64) == (d64, [])

    d65 = make_depth(65)
    for fn in (
        lambda: render(d65),
        lambda: AssetBinder({}).walk(d65),
        lambda: extract_images(d65),
    ):
        with pytest.raises(ValueError, match="JSON nesting exceeds 64 levels"):
            fn()


def test_multi_member_gzip_and_trailing_garbage_enforcement(client):
    raw = encoded()
    mid = len(raw) // 2
    multi_gzip = gzip.compress(raw[:mid]) + gzip.compress(raw[mid:])
    res = post(client, multi_gzip, **{"content-encoding": "gzip"})
    assert res.status_code == 200

    # Trailing garbage after a valid gzip member must return 400, never be ignored.
    with_garbage = gzip.compress(raw) + b"trailing-garbage"
    assert post(client, with_garbage, **{"content-encoding": "gzip"}).status_code == 400

    # Truncated second gzip member must return 400.
    with_truncated_second = gzip.compress(raw[:mid]) + gzip.compress(raw[mid:])[:-8]
    assert post(client, with_truncated_second, **{"content-encoding": "gzip"}).status_code == 400

    # Cumulative max_bytes across multiple gzip members must return 413.
    half_cap = (SYSTEMONE_MAX_BODY_BYTES // 2) + 1024
    multi_bomb = gzip.compress(b" " * half_cap) + gzip.compress(b" " * half_cap)
    res_bomb = post(client, multi_bomb, **{"content-encoding": "gzip"})
    assert res_bomb.status_code == 413


def test_multi_frame_zstd_and_trailing_garbage_enforcement(monkeypatch):
    import sys
    from types import SimpleNamespace

    from opendecision.server.body import BodyError, decode_body

    # Frame format for deterministic RFC-8878 multi-frame unit testing: b"ZFRAME:<len>:<payload>"
    def make_frame(payload: bytes) -> bytes:
        return f"ZFRAME:{len(payload)}:".encode("ascii") + payload

    class FakeZstdDecompressor:
        def __init__(self) -> None:
            self.eof = False
            self.unused_data = b""
            self.needs_input = True
            self._pending = b""

        def decompress(self, data: bytes, max_length: int = -1) -> bytes:
            buf = bytes(data) if data else b""
            if self._pending:
                out = self._pending
                self._pending = b""
            else:
                if not buf.startswith(b"ZFRAME:"):
                    raise ValueError("invalid zstd frame magic")
                parts = buf.split(b":", 2)
                if len(parts) < 3 or not parts[1].isdigit():
                    raise ValueError("corrupt zstd header")
                expected_len = int(parts[1])
                rest = parts[2]
                if len(rest) < expected_len:
                    self.eof = False
                    self.needs_input = True
                    out = rest
                    self.unused_data = b""
                    if 0 <= max_length < len(out):
                        return out[:max_length]
                    return out
                out = rest[:expected_len]
                self.unused_data = rest[expected_len:]
                self.eof = True
            if 0 <= max_length < len(out):
                head, tail = out[:max_length], out[max_length:]
                if self.eof:
                    self._pending = tail
                    self.eof = False
                    self.needs_input = False
                return head
            if not self._pending and not self.needs_input:
                self.eof = True
                self.needs_input = True
            return out

    fake_mod = SimpleNamespace(ZstdDecompressor=FakeZstdDecompressor)
    monkeypatch.setitem(sys.modules, "compression", SimpleNamespace(zstd=fake_mod))
    monkeypatch.setitem(sys.modules, "compression.zstd", fake_mod)

    stream = make_frame(b'{"hello": ') + make_frame(b'"world"}')
    assert decode_body(stream, "zstd", 1024) == b'{"hello": "world"}'

    with pytest.raises(BodyError) as err_garbage:
        decode_body(make_frame(b"{}") + b"garbage", "zstd", 1024)
    assert err_garbage.value.status == 400

    with pytest.raises(BodyError) as err_trunc:
        decode_body(make_frame(b'{"a":') + make_frame(b"12345")[:-2], "zstd", 1024)
    assert err_trunc.value.status == 400

    with pytest.raises(BodyError) as err_bomb:
        decode_body(make_frame(b"a" * 600) + make_frame(b"b" * 600), "zstd", 1000)
    assert err_bomb.value.status == 413
