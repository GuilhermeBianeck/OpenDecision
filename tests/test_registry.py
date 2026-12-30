from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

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
        "largha",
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
        "lightning_torch",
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
        "b1=create_backend('base'); b2=create_backend('largha'); b3=create_backend('lightning_torch'); "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; "
        "assert b1._model is None and b2._model is None and b3._model is None"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("system", "machine", "device", "cuda_on", "available", "expected"),
    [
        # Apple Silicon MPS / MLX profiles (>= 5.9 GB, 4.1-5.8 GB, 2.5-4.0 GB, < 2.4 GB)
        ("Darwin", "arm64", "auto", False, 64e9, "lightning"),
        ("Darwin", "arm64", "mps", False, 6.0e9, "lightning"),
        ("Darwin", "arm64", "auto", False, 4.5e9, "saif"),
        ("Darwin", "arm64", "mps", False, 4.1e9, "saif"),
        ("Darwin", "arm64", "auto", False, 3.5e9, "largha"),
        ("Darwin", "arm64", "mps", False, 2.6e9, "largha"),
        ("Darwin", "arm64", "auto", False, 2.3e9, "tiny"),
        ("Darwin", "arm64", "mps", False, 2.0e9, "tiny"),
        # Apple Silicon explicit CPU device bypasses MLX
        ("Darwin", "arm64", "cpu", False, 64e9, "largha"),
        ("Darwin", "arm64", "cpu", False, 2.0e9, "tiny"),
        # Off-Mac CUDA profiles (>= 10 GB, 5-10 GB, < 5 GB, < 0.83 GB)
        ("Linux", "x86_64", "cuda", True, 24e9, "lightning_torch"),
        ("Linux", "x86_64", "cuda", True, 10e9, "lightning_torch"),
        ("Linux", "x86_64", "auto", True, 12e9, "lightning_torch"),
        ("Linux", "x86_64", "cuda", True, 8e9, "saif_torch"),
        ("Linux", "x86_64", "cuda", True, 5e9, "saif_torch"),
        ("Windows", "AMD64", "auto", True, 6e9, "saif_torch"),
        ("Linux", "x86_64", "cuda", True, 4e9, "largha"),
        ("Linux", "x86_64", "cuda:0", True, 1.5e9, "largha"),
        ("Linux", "x86_64", "cuda", True, 0.5e9, "tiny"),
        # Off-Mac CPU profiles
        ("Linux", "x86_64", "auto", False, 64e9, "largha"),
        ("Linux", "x86_64", "cpu", False, 3.0e9, "largha"),
        ("Windows", "AMD64", "auto", False, 8.0e9, "largha"),
        ("Linux", "x86_64", "auto", False, 2.0e9, "tiny"),
    ],
)
def test_auto_follows_the_evidence_and_free_memory(
    monkeypatch, system, machine, device, cuda_on, available, expected
):
    from opendecision import memory, registry

    monkeypatch.setattr(registry.platform, "system", lambda: system)
    monkeypatch.setattr(registry.platform, "machine", lambda: machine)
    monkeypatch.setattr(registry, "_cuda_available", lambda: cuda_on)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda dev="auto": int(available))
    monkeypatch.setattr(memory, "available_bytes", lambda: int(available))
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    backend = create_backend("auto", device=device)
    assert backend.name == expected
    assert backend.model_id == MODEL_SPECS[expected]["model_id"]
    assert isinstance(backend, DecisionBackend)


def test_auto_cuda_uses_torch_cuda_mem_get_info_when_available(monkeypatch):
    from opendecision import registry

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda idx=0: (6_200_000_000, 8_000_000_000),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(registry.platform, "system", lambda: "Linux")
    monkeypatch.setattr(registry.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    backend = create_backend("auto", device="auto")
    assert backend.name == "saif_torch"


def test_explicit_largha_qwen35_saif_and_lightning_device_routing(monkeypatch):
    from opendecision import registry
    from opendecision.backends.decision_mlx import DecisionMLXBackend
    from opendecision.backends.decoder import DecoderBackend
    from opendecision.backends.largha import LarghaBackend

    monkeypatch.setattr(registry.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(registry.platform, "machine", lambda: "arm64")

    largha = create_backend("largha", device="cpu")
    assert isinstance(largha, LarghaBackend)
    assert largha.name == "largha"
    assert largha.model_id == "Phocinae/Phocinae-Largha-150M-v1"
    assert largha.revision == "a57030322df13c8c55ab7a99b8b7b176e2c5aa85"
    assert create_backend("phocinae").model_id == largha.model_id
    assert create_backend("largha-150m").model_id == largha.model_id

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

    lightning_mlx = create_backend("lightning")
    assert isinstance(lightning_mlx, DecisionMLXBackend)
    assert lightning_mlx.name == "lightning"
    assert lightning_mlx.model_id == MODEL_SPECS["lightning"]["model_id"]

    for dev in ("cpu", "cuda", "cuda:0"):
        saif_pt = create_backend("saif", device=dev)
        assert isinstance(saif_pt, DecoderBackend)
        assert not isinstance(saif_pt, DecisionMLXBackend)
        assert saif_pt.name == "saif_torch"
        assert saif_pt.model_id == MODEL_SPECS["saif_torch"]["model_id"]
        assert saif_pt.max_length == 8192
        assert saif_pt.two_way is True
        assert saif_pt.prompt_format == "saif-di-v1"

        lightning_pt = create_backend("lightning", device=dev)
        assert isinstance(lightning_pt, DecoderBackend)
        assert not isinstance(lightning_pt, DecisionMLXBackend)
        assert lightning_pt.name == "lightning_torch"
        assert lightning_pt.model_id == "h2oai/h2o-lightning-4b"
        assert lightning_pt.revision == "16910602afefc1ac381cc2a2e6f4fd51856b8ac4"
        assert lightning_pt.max_length == 8192
        assert lightning_pt.two_way is True
        assert lightning_pt.prompt_format == "cygnet-trimmed-v2"
    assert create_backend("lightning-torch", device="cuda").model_id == "h2oai/h2o-lightning-4b"

    # Off-Mac device="auto" routes saif and lightning (and aliases) to PyTorch variants.
    for system, machine in (("Linux", "x86_64"), ("Windows", "AMD64"), ("Darwin", "x86_64")):
        monkeypatch.setattr(registry.platform, "system", lambda s=system: s)
        monkeypatch.setattr(registry.platform, "machine", lambda m=machine: m)
        off_mac_saif = create_backend("saif")
        assert isinstance(off_mac_saif, DecoderBackend)
        assert off_mac_saif.name == "saif_torch"
        assert create_backend("saif-2b").name == "saif_torch"

        off_mac_lightning = create_backend("lightning")
        assert isinstance(off_mac_lightning, DecoderBackend)
        assert off_mac_lightning.name == "lightning_torch"
        assert create_backend("h2o").name == "lightning_torch"

    explicit_pt = create_backend("saif_torch", device="mps")
    assert isinstance(explicit_pt, DecoderBackend)
    assert explicit_pt.name == "saif_torch"
    assert explicit_pt.model_id == "GyrTech/saif-2b-r3"


def test_pull_model_defaults_to_auto_and_resolves_mlx_on_apple_and_torch_off_mac(
    monkeypatch, tmp_path
):
    import inspect

    from opendecision import registry

    assert inspect.signature(pull_model).parameters["device"].default == "auto"

    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    (snap_dir / "model.safetensors").write_bytes(b"weights")
    downloads: list[tuple[str, str]] = []
    created: list[tuple[str, str]] = []

    def fake_snapshot_download(*, repo_id, revision, allow_patterns):
        downloads.append((repo_id, revision))
        return str(snap_dir)

    def fake_create_backend(name, device="auto", **kwargs):
        created.append((name, device))
        return SimpleNamespace(
            device="mps" if device == "auto" else device,
            precision="float16",
            score_choices=lambda **kw: [1.25, -0.5],
        )

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fake_snapshot_download),
    )
    monkeypatch.setattr(registry, "create_backend", fake_create_backend)

    # Apple Silicon default pull("saif") / pull("lightning") pulls MLX checkpoints on device="auto".
    monkeypatch.setattr(registry.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(registry.platform, "machine", lambda: "arm64")
    res_saif = pull_model("saif")
    assert res_saif["name"] == "saif"
    assert res_saif["model_id"] == MODEL_SPECS["saif"]["model_id"]
    assert created[-1] == ("saif", "auto")

    res_lightning = pull_model("lightning")
    assert res_lightning["name"] == "lightning"
    assert res_lightning["model_id"] == MODEL_SPECS["lightning"]["model_id"]
    assert created[-1] == ("lightning", "auto")

    # Explicit CPU on Apple Silicon pulls PyTorch variants.
    res_cpu = pull_model("lightning", device="cpu")
    assert res_cpu["name"] == "lightning_torch"
    assert created[-1] == ("lightning_torch", "cpu")

    # Off-Mac default pull("saif") / pull("lightning") pulls PyTorch variants on device="auto".
    monkeypatch.setattr(registry.platform, "system", lambda: "Linux")
    monkeypatch.setattr(registry.platform, "machine", lambda: "x86_64")
    res_linux_saif = pull_model("saif")
    assert res_linux_saif["name"] == "saif_torch"
    assert downloads[-1][0] == MODEL_SPECS["saif_torch"]["model_id"]
    assert created[-1] == ("saif_torch", "auto")


def test_cuda_available_detects_wsl2_dev_dxg_before_torch_is_imported(monkeypatch):
    import builtins

    from opendecision import memory, registry

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(registry.os, "name", "posix")
    monkeypatch.setattr(memory.sys, "platform", "linux")

    def fake_exists(self):
        return str(self) == "/dev/dxg"

    monkeypatch.setattr(registry.Path, "exists", fake_exists)
    monkeypatch.setattr(registry.importlib.util, "find_spec", lambda name: object())

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            sys.modules["torch"] = fake_torch
            return fake_torch
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert registry._cuda_available() is True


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


def test_download_allowlist_includes_subfolder_tokenizers_and_excludes_pickle_and_code():
    assert "model.safetensors" in DOWNLOAD_PATTERNS
    assert "rl_agent_config.json" in DOWNLOAD_PATTERNS
    assert "encoder/config.json" in DOWNLOAD_PATTERNS
    assert "tokenizer/tokenizer.json" in DOWNLOAD_PATTERNS
    assert "tokenizer/tokenizer_config.json" in DOWNLOAD_PATTERNS
    assert "chat_template.jinja" in DOWNLOAD_PATTERNS
    assert "processor_config.json" in DOWNLOAD_PATTERNS
    assert "preprocessor_config.json" in DOWNLOAD_PATTERNS
    assert not any(pattern.endswith((".bin", ".py", ".onnx")) for pattern in DOWNLOAD_PATTERNS)
