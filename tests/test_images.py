"""Images in requests: accepted forms, assets reference maps, 8-image cap and refusals."""

from __future__ import annotations

import base64

import pytest

from opendecision import DecisionModel
from opendecision.decisions_openai import OpenAIDecisionsRequest
from opendecision.images import MAX_IMAGES, extract_images, image_type, resolve_assets, to_data_uri
from opendecision.schemas import ChoiceOption, DecisionRequest, QuestionsRequest, StatementRequest
from opendecision.systemone import SystemOneRequest

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG = b"\xff\xd8\xff" + b"\x00" * 64
GIF = b"GIF89a" + b"\x00" * 64
WEBP = b"RIFF" + b"\x24\x00\x00\x00" + b"WEBP" + b"\x00" * 64

PNG_B64 = base64.b64encode(PNG).decode()
JPEG_B64 = base64.b64encode(JPEG).decode()
GIF_B64 = base64.b64encode(GIF).decode()
WEBP_B64 = base64.b64encode(WEBP).decode()

PNG_URI = f"data:image/png;base64,{PNG_B64}"
JPEG_URI = f"data:image/jpeg;base64,{JPEG_B64}"
GIF_URI = f"data:image/gif;base64,{GIF_B64}"
WEBP_URI = f"data:image/webp;base64,{WEBP_B64}"


def test_max_images_budget_is_eight():
    assert MAX_IMAGES == 8


def test_signatures_decide_the_type_not_the_claim():
    assert image_type(PNG) == "image/png"
    assert image_type(JPEG) == "image/jpeg"
    assert image_type(GIF) == "image/gif"
    assert image_type(WEBP) == "image/webp"
    assert image_type(b"plain text") is None
    # A JPEG labelled as PNG in an inline data URI is still a JPEG.
    lying = "data:image/png;base64," + JPEG_B64
    _, images = extract_images("s", [lying])
    assert images[0].startswith("data:image/jpeg;base64,")


def test_images_inside_state_become_placeholders():
    state = {
        "note": "see attached",
        "photo": PNG_URI,
        "parts": [{"type": "image_url", "image_url": {"url": PNG_URI}}, "text stays"],
        "raw": PNG_B64,  # bare base64 of image bytes, one unbroken token
    }
    lifted, images = extract_images(state)
    assert lifted == {
        "note": "see attached",
        "photo": "[image 1]",
        "parts": ["[image 2]", "text stays"],
        "raw": "[image 3]",
    }
    assert all(uri.startswith("data:image/png;base64,") for uri in images)


def test_top_level_images_are_numbered_first():
    lifted, images = extract_images(f"before {PNG_URI}", [PNG_URI])
    assert len(images) == 1  # text containing a URI mid-sentence is not an image
    lifted, images = extract_images([PNG_URI], [{"type": "base64", "data": PNG_B64}])
    assert lifted == ["[image 2]"] and len(images) == 2


def test_ordinary_text_and_links_inside_state_are_left_alone():
    state = {
        "link": "https://example.com/a.png",
        "word": "iVBORw0KGgo",
        "brackets": "See [IMG_1], {{IMG_2}} and asset:server-1 in plain text.",
    }
    assert extract_images(state) == (state, [])
    req = DecisionRequest(state=state, question="Keep [IMG_1]?", choices=["yes", "no"])
    assert req.state == state
    assert req.question == "Keep [IMG_1]?"
    assert req.images == []


@pytest.mark.parametrize(
    ("images", "message"),
    [
        (["https://example.com/a.png"], "not fetched"),
        (["not base64 at all!"], "data URI or base64"),
        ([base64.b64encode(b"GIF? no").decode()], "data URI or base64"),
        ([PNG_URI] * (MAX_IMAGES + 1), f"at most {MAX_IMAGES}"),
    ],
)
def test_bad_images_are_rejected(images, message):
    with pytest.raises(ValueError, match=message):
        extract_images("s", images)


def test_eight_images_pass_and_nine_fail():
    eight = [
        f"data:image/png;base64,{base64.b64encode(PNG + bytes([idx])).decode()}" for idx in range(8)
    ]
    _, extracted = extract_images("s", eight)
    assert len(extracted) == 8
    req = DecisionRequest(state="s", question="q", choices=["a", "b"], images=eight)
    assert len(req.images) == 8

    nine = [*eight, PNG_URI]
    with pytest.raises(ValueError, match="at most 8 images"):
        DecisionRequest(state="s", question="q", choices=["a", "b"], images=nine)


def test_oversized_images_are_rejected():
    from opendecision import images

    with pytest.raises(ValueError, match="byte limit"):
        to_data_uri(PNG + b"\x00" * images.MAX_IMAGE_BYTES)


def test_requests_carry_validated_images():
    request = DecisionRequest(state="s", question="q", choices=["a", "b"], images=[PNG_URI])
    assert request.images == [PNG_URI]
    with pytest.raises(ValueError):
        DecisionRequest(state="s", question="q", choices=["a", "b"], images=["data:x"])


def test_assets_map_supports_png_jpg_jpeg_webp_gif_and_payload_aliases():
    assets = {
        "A_PNG": {"type": "image", "format": "png", "data_base64": PNG_B64},
        "A_JPG": {"type": "image", "format": "jpg", "data_base64": JPEG_B64},
        "A_JPEG": {"type": "image", "format": "jpeg", "data": JPEG_URI},
        "A_WEBP": {"type": "image", "format": "webp", "url": WEBP_URI},
        "A_GIF": {"type": "image", "format": "gif", "data_base64": GIF_B64},
    }
    resolved = resolve_assets(assets)
    assert resolved["A_PNG"].startswith("data:image/png;base64,")
    assert resolved["A_JPG"].startswith("data:image/jpeg;base64,")
    assert resolved["A_JPEG"].startswith("data:image/jpeg;base64,")
    assert resolved["A_WEBP"].startswith("data:image/webp;base64,")
    assert resolved["A_GIF"].startswith("data:image/gif;base64,")


def test_assets_deduplication_and_placeholder_conventions_across_apis():
    assets = {
        "IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64},
        "IMG_2": {"type": "image", "format": "webp", "data_base64": WEBP_B64},
    }
    # 1) /v1/systemone: IMG_1 referenced 4 times across state, instructions, and criteria -> 1 image!
    s1 = SystemOneRequest.model_validate(
        {
            "state": {
                "primary": "IMG_1",
                "notes": "Compare [IMG_1] against {{IMG_2}} and asset:IMG_1",
                "part": {"type": "asset", "asset": "IMG_2"},
            },
            "model": "lightning_vision",
            "assets": assets,
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Is IMG_2 consistent with IMG_1?",
                    "criteria": {
                        "IMG_1": "matches IMG_1 closely",  # dict key 'IMG_1' stays untouched!
                        "other": "differs from [IMG_2]",
                    },
                }
            },
        }
    )
    assert len(s1.images) == 2
    assert s1.images[0] == PNG_URI
    assert s1.images[1] == WEBP_URI
    assert s1.state == {
        "primary": "[image 1]",
        "notes": "Compare [image 1] against [image 2] and [image 1]",
        "part": "[image 2]",
    }
    q_spec = s1.questions["q"]
    assert q_spec.instructions == "Is [image 2] consistent with [image 1]?"
    assert q_spec.criteria == {
        "IMG_1": "matches [image 1] closely",
        "other": "differs from [image 2]",
    }

    # 2) OpenAI /v1/decisions: repeated IMG_1 across input_text, input_image asset:IMG_1, and question
    oa = OpenAIDecisionsRequest.model_validate(
        {
            "model": "lightning_vision",
            "assets": {"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
            "input": [
                {"type": "input_text", "text": "Header view: [IMG_1]"},
                {"type": "input_image", "image_url": "asset:IMG_1"},
            ],
            "questions": [
                {
                    "id": "check",
                    "type": "choice",
                    "question": "Does {{IMG_1}} show an error?",
                    "options": [
                        {"id": "IMG_1", "description": "Matches IMG_1"},
                        {"id": "clean", "description": "No error"},
                    ],
                }
            ],
        }
    )
    assert oa.images == [PNG_URI]
    assert oa.state == "Header view: [image 1]\n[image 1]"
    assert oa.questions[0].question == "Does [image 1] show an error?"
    assert oa.questions[0].options[0].id == "IMG_1"
    assert oa.questions[0].options[0].description == "Matches [image 1]"

    # 3) Native DecisionRequest, StatementRequest, and QuestionsRequest
    d_req = DecisionRequest(
        state="Inspect IMG_1 and [IMG_1]",
        question="Does {{IMG_1}} match?",
        choices=[ChoiceOption(label="IMG_1", description="Same as IMG_1"), "no"],
        assets={"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
    )
    assert d_req.images == [PNG_URI]
    assert d_req.state == "Inspect [image 1] and [image 1]"
    assert d_req.question == "Does [image 1] match?"
    assert d_req.labels == ["IMG_1", "no"]
    assert d_req.candidate_texts[0] == "IMG_1: Same as [image 1]"
    assert "assets" not in d_req.model_dump()

    st_req = StatementRequest(
        state={"scan": "IMG_1"},
        statement="The receipt in IMG_1 is signed.",
        assets={"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
    )
    assert st_req.images == [PNG_URI]
    assert st_req.state == {"scan": "[image 1]"}
    assert st_req.statement == "The receipt in [image 1] is signed."

    qs_req = QuestionsRequest(
        state="Compare IMG_1",
        questions={
            "c": {"type": "choice", "question": "See IMG_1?", "choices": ["yes", "no"]},
            "b": {"type": "boolean", "statement": "IMG_1 is legible."},
        },
        assets={"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
    )
    assert qs_req.images == [PNG_URI]
    assert qs_req.questions["c"].question == "See [image 1]?"
    assert qs_req.questions["b"].statement == "[image 1] is legible."


def test_eight_distinct_assets_pass_and_nine_distinct_assets_fail():
    eight_assets = {
        f"IMG_{i}": {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(PNG + bytes([i])).decode(),
        }
        for i in range(1, 9)
    }
    # Referencing each of the 8 assets twice (16 placeholders total) still counts as 8 images!
    refs = " ".join(f"[IMG_{i}] IMG_{i}" for i in range(1, 9))
    s1 = SystemOneRequest.model_validate(
        {
            "state": refs,
            "model": "lightning_vision",
            "assets": eight_assets,
            "questions": {"q": {"type": "noul", "instructions": "All 8 panels are green."}},
        }
    )
    assert len(s1.images) == 8

    nine_assets = {
        **eight_assets,
        "IMG_9": {"type": "image", "format": "png", "data_base64": PNG_B64},
    }
    with pytest.raises(ValueError, match="at most 8 images"):
        SystemOneRequest.model_validate(
            {
                "state": refs + " [IMG_9]",
                "model": "lightning_vision",
                "assets": nine_assets,
                "questions": {"q": {"type": "noul", "instructions": "All 9 panels are green."}},
            }
        )


@pytest.mark.parametrize(
    ("assets", "state", "match"),
    [
        # Remote http:// and https:// URLs inside assets rejected offline
        (
            {"IMG_1": {"type": "image", "format": "png", "url": "https://example.com/x.png"}},
            "IMG_1",
            "not fetched",
        ),
        (
            {
                "IMG_1": {
                    "type": "image",
                    "format": "png",
                    "data_base64": "http://169.254.169.254/latest/meta-data",
                }
            },
            "IMG_1",
            "not fetched",
        ),
        # Declared format mismatches actual magic bytes
        (
            {"IMG_1": {"type": "image", "format": "png", "data_base64": JPEG_B64}},
            "IMG_1",
            "image/jpeg.*not 'png'",
        ),
        # Corrupt / non-image bytes
        (
            {
                "IMG_1": {
                    "type": "image",
                    "format": "png",
                    "data_base64": base64.b64encode(b"not an image").decode(),
                }
            },
            "IMG_1",
            "valid PNG, JPEG, GIF or WebP",
        ),
        # Malformed base64
        (
            {"IMG_1": {"type": "image", "format": "png", "data_base64": "%%%not-base64%%%"}},
            "IMG_1",
            "not valid base64",
        ),
        # Unsupported format label
        (
            {"IMG_1": {"type": "image", "format": "bmp", "data_base64": PNG_B64}},
            "IMG_1",
            "format must be one of",
        ),
        # Unused asset in map
        (
            {"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
            "no reference here",
            "not referenced anywhere",
        ),
        # Dangling unknown asset key via asset: URI or {"type": "asset"} object
        (
            {"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
            "Compare IMG_1 with asset:IMG_MISSING",
            "unknown image asset 'IMG_MISSING'",
        ),
        (
            {"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
            {"a": "IMG_1", "b": {"type": "image_asset", "name": "IMG_MISSING"}},
            "unknown image asset 'IMG_MISSING'",
        ),
    ],
)
def test_invalid_or_offline_violating_assets_are_rejected(assets, state, match):
    with pytest.raises(ValueError, match=match):
        SystemOneRequest.model_validate(
            {
                "state": state,
                "model": "lightning_vision",
                "assets": assets,
                "questions": {"q": {"type": "noul", "instructions": "Check."}},
            }
        )


def test_a_text_only_backend_refuses_images_and_assets_clearly():
    with pytest.raises(ValueError, match="cannot read images.*lightning_vision"):
        DecisionModel("demo").choose(state="s", question="q", choices=["a", "b"], images=[PNG_URI])
    with pytest.raises(ValueError, match="cannot read images.*lightning_vision"):
        DecisionModel("demo").choose(
            state="See IMG_1",
            question="q",
            choices=["a", "b"],
            assets={"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
        )
    with pytest.raises(ValueError, match="cannot read images.*lightning_vision"):
        DecisionModel("demo").boolean(
            state="See IMG_1",
            question="Legible?",
            assets={"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
        )


def test_http_endpoints_return_422_on_bad_assets_remote_urls_and_nine_images():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from opendecision.server import create_app

    request = SystemOneRequest.model_validate(
        {
            "state": {"receipt": PNG_URI, "note": "lunch"},
            "model": "m",
            "questions": {"q": {"type": "noul", "instructions": "It is a receipt."}},
        }
    )
    assert request.state == {"receipt": "[image 1]", "note": "lunch"}
    assert request.images == [PNG_URI]

    nine_assets = {
        f"IMG_{i}": {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(PNG + bytes([i])).decode(),
        }
        for i in range(1, 10)
    }

    with TestClient(create_app("demo")) as client:
        # Text backend refuses resolved assets with 422 naming lightning_vision
        r_text = client.post(
            "/v1/systemone",
            json={
                "state": "Inspect [IMG_1]",
                "model": "m",
                "assets": {"IMG_1": {"type": "image", "format": "png", "data_base64": PNG_B64}},
                "questions": {"q": {"type": "noul", "instructions": "x"}},
            },
        )
        assert r_text.status_code == 422
        assert "lightning_vision" in r_text.text

        # Remote https:// URL inside assets returns 422 offline on both /v1/systemone and /v1/decisions
        for path, body in (
            (
                "/v1/systemone",
                {
                    "state": "IMG_1",
                    "model": "m",
                    "assets": {
                        "IMG_1": {
                            "type": "image",
                            "format": "png",
                            "url": "https://example.com/receipt.png",
                        }
                    },
                    "questions": {"q": {"type": "noul", "instructions": "x"}},
                },
            ),
            (
                "/v1/decisions",
                {
                    "model": "m",
                    "input": "IMG_1",
                    "assets": {
                        "IMG_1": {
                            "type": "image",
                            "format": "png",
                            "data_base64": "http://example.com/receipt.png",
                        }
                    },
                    "questions": [{"id": "q", "type": "predicate", "statement": "x"}],
                },
            ),
        ):
            r_url = client.post(path, json=body)
            assert r_url.status_code == 422
            assert "not fetched" in r_url.text

        # 9 distinct assets rejected with 422
        r_nine = client.post(
            "/v1/systemone",
            json={
                "state": " ".join(f"IMG_{i}" for i in range(1, 10)),
                "model": "m",
                "assets": nine_assets,
                "questions": {"q": {"type": "noul", "instructions": "x"}},
            },
        )
        assert r_nine.status_code == 422
        assert "at most 8 images" in r_nine.text

        # Wrong magic bytes vs declared format rejected with 422
        r_magic = client.post(
            "/v1/decisions",
            json={
                "model": "m",
                "input": "Check [IMG_1]",
                "assets": {"IMG_1": {"type": "image", "format": "webp", "data_base64": PNG_B64}},
                "questions": [{"id": "q", "type": "predicate", "statement": "x"}],
            },
        )
        assert r_magic.status_code == 422
        assert "image/png" in r_magic.text
