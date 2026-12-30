from __future__ import annotations

import subprocess
import sys

import pytest

from opendecision.backends.base import DecisionBackend
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.errors import BackendError
from opendecision.registry import DOWNLOAD_PATTERNS, create_backend, list_models, pull_model


def test_catalog_uses_immutable_unique_revisions_and_has_no_shared_mutation():
    models = list_models()
    assert {model["name"] for model in models} >= {
        "tiny",
        "base",
        "smart",
        "multilingual",
        "decoder",
        "demo",
        "onnx",
        "saif",
        "saif_torch",
        "qwen35",
        "lfm25",
        "qwen35_4b",
        "lfm25_26b",
        "lightning",
    }
    for model in models:
        if model["name"] not in {"demo", "onnx"}:
            assert len(model["revision"]) == 40
            int(model["revision"], 16)
            assert model["license"] in {"Apache-2.0", "LFM-1.0"}
    models[0]["revision"] = "changed"
    assert list_models()[0]["revision"] != "changed"


def test_creating_backend_does_not_import_heavy_dependencies():
    script = (
        "import sys; from opendecision.registry import create_backend; "
        "b=create_backend('base'); "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; "
        "assert b._model is None"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("system", "machine", "available", "expected"),
    [
        ("Darwin", "arm64", 64e9, "lightning"),
        ("Darwin", "arm64", 4.5e9, "saif"),
        ("Darwin", "arm64", 3e9, "base"),
        ("Darwin", "arm64", 2e9, "tiny"),
        ("Linux", "x86_64", 64e9, "base"),
    ],
)
def test_auto_follows_the_evidence_and_free_memory(
    monkeypatch, system, machine, available, expected
):
    from opendecision import memory, registry

    monkeypatch.setattr(registry.platform, "system", lambda: system)
    monkeypatch.setattr(registry.platform, "machine", lambda: machine)
    monkeypatch.setattr(memory, "available_bytes", lambda: int(available))
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    backend = create_backend("auto")
    assert backend.name == expected
    assert backend.model_id == MODEL_SPECS[expected]["model_id"]
    assert isinstance(backend, DecisionBackend)


def test_explicit_qwen35_and_saif_device_routing():
    from opendecision.backends.decision_mlx import DecisionMLXBackend
    from opendecision.backends.decoder import DecoderBackend

    q35 = create_backend("qwen35")
    assert q35.name == "qwen35"
    assert q35.model_id == MODEL_SPECS["qwen35"]["model_id"]
    assert create_backend("qwen3.5").model_id == q35.model_id

    saif_mlx = create_backend("saif")
    assert isinstance(saif_mlx, DecisionMLXBackend)
    assert saif_mlx.name == "saif"
    assert saif_mlx.model_id == MODEL_SPECS["saif"]["model_id"]
    assert saif_mlx.two_way is True
    assert saif_mlx.prompt_format == "saif-di-v1"
    assert create_backend("saif-2b").model_id == saif_mlx.model_id
    assert create_backend("saif-2b-r3").model_id == saif_mlx.model_id

    for dev in ("cpu", "cuda"):
        saif_pt = create_backend("saif", device=dev)
        assert isinstance(saif_pt, DecoderBackend)
        assert not isinstance(saif_pt, DecisionMLXBackend)
        assert saif_pt.name == "saif_torch"
        assert saif_pt.model_id == MODEL_SPECS["saif_torch"]["model_id"]
        assert saif_pt.max_length == 8192
        assert saif_pt.two_way is True
        assert saif_pt.prompt_format == "saif-di-v1"

    explicit_pt = create_backend("saif_torch", device="mps")
    assert isinstance(explicit_pt, DecoderBackend)
    assert explicit_pt.name == "saif_torch"
    assert explicit_pt.model_id == "GyrTech/saif-2b-r3"


def test_unknown_backend_is_actionable():
    with pytest.raises(BackendError, match="Choose tiny, base, smart"):
        create_backend("unknown")


def test_demo_is_explicit_infrastructure_only_and_order_equivariant():
    demo = create_backend("demo")
    choices = ["billing", "technical"]
    forward = demo.score_choices(state="billing", question="Which team?", choices=choices)
    reverse = demo.score_choices(state="billing", question="Which team?", choices=choices[::-1])
    assert forward == reverse[::-1]
    assert demo.metadata["infrastructure_only"]
    assert pull_model("demo")["disk_bytes"] == 0


def test_download_allowlist_excludes_pickle_and_code():
    assert "model.safetensors" in DOWNLOAD_PATTERNS
    assert "chat_template.jinja" in DOWNLOAD_PATTERNS
    assert "processor_config.json" in DOWNLOAD_PATTERNS
    assert "preprocessor_config.json" in DOWNLOAD_PATTERNS
    assert not any(pattern.endswith((".bin", ".py", ".onnx")) for pattern in DOWNLOAD_PATTERNS)
