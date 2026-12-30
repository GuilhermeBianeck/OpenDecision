"""Cross-platform host RAM and CUDA VRAM probes, plus load-time memory guards."""

from __future__ import annotations

import builtins
import ctypes
import io
import subprocess
import sys
from types import SimpleNamespace

import pytest

from opendecision import memory
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.errors import BackendError
from opendecision.memory import (
    MEMORYSTATUSEX,
    RESERVE_BYTES,
    check_memory,
    cuda_memory_info,
    host_memory_info,
    memory_snapshot,
    require_memory,
    required_bytes,
    total_bytes,
    windows_memory_info,
)
from opendecision.registry import create_backend


def test_measured_peaks_take_precedence_over_the_weight_estimate():
    spec = MODEL_SPECS["qwen35_4b"]
    assert required_bytes(spec) == spec["memory_bytes"] + memory.PROCESS_OVERHEAD_BYTES
    unmeasured = {"name": "x", "weights_bytes": 1_000}
    assert required_bytes(unmeasured) == 2_000 + memory.PROCESS_OVERHEAD_BYTES


def test_every_mlx_backend_that_was_measured_fits_a_16_gb_machine():
    for spec in MODEL_SPECS.values():
        if spec["family"] in {"decoder-mlx", "decision-mlx", "decision-vlm"} and (
            spec.get("memory_bytes") is not None
        ):
            assert required_bytes(spec) + RESERVE_BYTES < 8e9


def test_available_memory_bytes_and_cuda_memory_info_query_vram_by_device_index(monkeypatch):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            mem_get_info=lambda idx=0: (
                (7_500_000_000, 12_000_000_000) if idx == 0 else (11_000_000_000, 24_000_000_000)
            ),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(memory, "host_memory_info", lambda: (32_000_000_000, 64_000_000_000))

    assert cuda_memory_info("cuda") == (7_500_000_000, 12_000_000_000)
    assert cuda_memory_info("cuda:0") == (7_500_000_000, 12_000_000_000)
    assert cuda_memory_info("cuda:1") == (11_000_000_000, 24_000_000_000)
    assert cuda_memory_info("cuda:2") is None
    assert cuda_memory_info("cuda:-1") is None
    assert cuda_memory_info("cuda:bad") is None
    assert cuda_memory_info("cpu") is None

    assert memory.available_memory_bytes("cuda") == 7_500_000_000
    assert memory.available_memory_bytes("cuda:1") == 11_000_000_000
    assert memory.available_memory_bytes("cpu") == 32_000_000_000
    assert memory.available_memory_bytes("mps") == 32_000_000_000

    assert memory_snapshot("cuda") == {
        "device": "cuda:0",
        "available_bytes": 7_500_000_000,
        "total_bytes": 12_000_000_000,
    }
    assert memory_snapshot("cuda:1") == {
        "device": "cuda:1",
        "available_bytes": 11_000_000_000,
        "total_bytes": 24_000_000_000,
    }


def test_cuda_probe_handles_unavailable_runtime_errors_and_avoids_eager_cpu_imports(monkeypatch):
    monkeypatch.setattr(memory, "host_memory_info", lambda: (16_000_000_000, 32_000_000_000))
    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory.platform, "machine", lambda: "x86_64")

    # 1. CUDA present in torch module, but is_available() == False -> None on explicit CUDA,
    #    host RAM fallback on "auto".
    unavailable_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            mem_get_info=lambda idx=0: (8_000_000_000, 8_000_000_000),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", unavailable_torch)
    assert cuda_memory_info("cuda") is None
    assert cuda_memory_info("cuda:1") is None
    assert memory.available_memory_bytes("cuda") is None
    assert memory.available_memory_bytes("auto") == 16_000_000_000

    # 2. CUDA driver raises RuntimeError inside mem_get_info -> None / host fallback.
    def _raise_driver_error(idx=0):
        raise RuntimeError(f"CUDA driver error on device {idx}")

    broken_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=_raise_driver_error,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", broken_torch)
    assert cuda_memory_info("cuda") is None
    assert cuda_memory_info("cuda:1") is None
    assert memory.available_memory_bytes("cuda:1") is None
    assert memory.available_memory_bytes("auto") == 16_000_000_000
    assert memory_snapshot("cuda") == {
        "device": "cuda:0",
        "available_bytes": None,
        "total_bytes": None,
    }

    # 3. torch not loaded: CPU/MPS probes never touch importlib.util.find_spec("torch"),
    #    and explicit CUDA handles missing torch (find_spec -> None) cleanly.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    find_spec_calls: list[str] = []

    def _fake_find_spec(name: str):
        find_spec_calls.append(name)
        return None

    monkeypatch.setattr(memory.importlib.util, "find_spec", _fake_find_spec)
    assert memory.available_memory_bytes("cpu") == 16_000_000_000
    assert memory.available_memory_bytes("mps") == 16_000_000_000
    assert find_spec_calls == []

    assert cuda_memory_info("cuda") is None
    assert memory.available_memory_bytes("cuda") is None
    assert find_spec_calls == ["torch", "torch"]

    # 4. find_spec finds a broken installation whose import raises ImportError -> None.
    monkeypatch.setattr(memory.importlib.util, "find_spec", lambda _name: object())
    real_import = builtins.__import__

    def _fail_torch_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("libcuda.so.1 missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_torch_import)
    assert cuda_memory_info("cuda") is None
    assert memory.available_memory_bytes("cuda") is None


def test_windows_global_memory_status_ex_detects_available_and_total_ram(monkeypatch):
    assert ctypes.sizeof(MEMORYSTATUSEX) == 64
    monkeypatch.setattr(memory.sys, "platform", "win32")

    seen_lengths: list[int] = []

    def _fake_global_memory_status_ex(arg) -> int:
        struct_obj = getattr(arg, "contents", getattr(arg, "_obj", arg))
        seen_lengths.append(int(struct_obj.dwLength))
        struct_obj.dwMemoryLoad = 45
        struct_obj.ullTotalPhys = 17_179_869_184
        struct_obj.ullAvailPhys = 9_448_928_051
        return 1

    fake_windll = SimpleNamespace(
        kernel32=SimpleNamespace(GlobalMemoryStatusEx=_fake_global_memory_status_ex)
    )
    monkeypatch.setattr(memory.ctypes, "windll", fake_windll, raising=False)

    assert windows_memory_info() == (9_448_928_051, 17_179_869_184)
    assert host_memory_info() == (9_448_928_051, 17_179_869_184)
    assert memory.available_bytes() == 9_448_928_051
    assert total_bytes() == 17_179_869_184
    assert memory_snapshot("cpu") == {
        "device": "cpu",
        "available_bytes": 9_448_928_051,
        "total_bytes": 17_179_869_184,
    }
    assert seen_lengths and all(length == 64 for length in seen_lengths)

    # Failure return 0 from Win32 API yields None safely.
    fake_windll_fail = SimpleNamespace(
        kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda _arg: 0)
    )
    monkeypatch.setattr(memory.ctypes, "windll", fake_windll_fail, raising=False)
    assert windows_memory_info() is None
    assert memory.available_bytes() is None
    assert total_bytes() is None


def test_linux_proc_meminfo_parses_memavailable_and_reclaimable_fallback(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "linux")
    real_open = builtins.open

    meminfo_modern = (
        "MemTotal:       16384000 kB\n"
        "MemFree:         2048000 kB\n"
        "MemAvailable:   10485760 kB\n"
        "Buffers:          512000 kB\n"
        "Cached:          4096000 kB\n"
    )

    def _open_modern(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return io.StringIO(meminfo_modern)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _open_modern)
    assert memory.available_bytes() == 10_485_760 * 1024
    assert total_bytes() == 16_384_000 * 1024

    meminfo_legacy = (
        "MemTotal:        8192000 kB\n"
        "MemFree:         1000000 kB\n"
        "Buffers:          250000 kB\n"
        "Cached:          1750000 kB\n"
    )
    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, *a, **kw: (
            io.StringIO(meminfo_legacy)
            if str(path) == "/proc/meminfo"
            else real_open(path, *a, **kw)
        ),
    )
    assert memory.available_bytes() == 3_000_000 * 1024
    assert total_bytes() == 8_192_000 * 1024


def test_macos_sysctl_and_vm_stat_fallback_paths(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "darwin")

    # 1. Direct sysctl memorystatus_level path.
    def _run_sysctl_ok(cmd, **_kwargs):
        assert cmd[:2] == ["sysctl", "-n"]
        return SimpleNamespace(stdout="60\n17179869184\n")

    monkeypatch.setattr(memory.subprocess, "run", _run_sysctl_ok)
    assert memory.available_bytes() == 17_179_869_184 * 60 // 100
    assert total_bytes() == 17_179_869_184

    # 2. Fallback to vm_stat when memorystatus_level is 0 or unavailable.
    vm_stat_sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                              120000.\n"
        "Pages active:                            300000.\n"
        "Pages inactive:                          180000.\n"
        "Pages speculative:                        10000.\n"
        "Pages throttled:                              0.\n"
        "Pages wired down:                        200000.\n"
        "Pages purgeable:                          40000.\n"
    )

    def _run_vm_stat_fallback(cmd, **_kwargs):
        if cmd == ["sysctl", "-n", "kern.memorystatus_level", "hw.memsize"]:
            raise subprocess.CalledProcessError(1, cmd)
        if cmd == ["vm_stat"]:
            return SimpleNamespace(stdout=vm_stat_sample)
        if cmd == ["sysctl", "-n", "hw.memsize"]:
            return SimpleNamespace(stdout="17179869184\n")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(memory.subprocess, "run", _run_vm_stat_fallback)
    expected_reclaimable = 16384 * (120_000 + 180_000 + 10_000 + 40_000)
    assert memory.available_bytes() == expected_reclaimable
    assert total_bytes() == 17_179_869_184


def test_enough_memory_loads_and_too_little_refuses_with_osi_alternatives(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(memory.platform, "machine", lambda: "arm64")
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)

    spec = MODEL_SPECS["qwen35_4b"]
    check_memory(spec, available=required_bytes(spec) + RESERVE_BYTES)
    with pytest.raises(BackendError) as raised:
        check_memory(spec, available=required_bytes(MODEL_SPECS["qwen35"]) + RESERVE_BYTES)
    message = str(raised.value)
    assert "Not enough free memory to load qwen35_4b" in message
    fit_now = message.split("fit now:")[1]
    assert "qwen35" in fit_now
    assert "lfm25" not in fit_now
    assert "lfm25_26b" not in fit_now
    assert "OPENDECISION_SKIP_MEMORY_CHECK=1" in message

    # Discrete CUDA VRAM check uses GPU budget without desktop OS reserve.
    cuda_spec = MODEL_SPECS["lightning_torch"]
    require_memory(cuda_spec, available=10_000_000_000, device="cuda")
    with pytest.raises(BackendError, match="Not enough free memory to load lightning_torch"):
        require_memory(cuda_spec, available=6_000_000_000, device="cuda")


def test_check_memory_auto_probes_cuda_vram_and_filters_mlx_suggestions(monkeypatch):
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    mlx_names = {
        name
        for name, spec in MODEL_SPECS.items()
        if spec["family"] in {"decoder-mlx", "decision-mlx", "decision-vlm"}
    }

    # 1. Linux CUDA host with 64 GB host RAM but only 6 GB free VRAM on device="auto":
    #    must compare against 6 GB CUDA VRAM (not 64 GB host RAM) and never suggest MLX models.
    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory.platform, "system", lambda: "Linux")
    monkeypatch.setattr(memory.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(memory, "host_memory_info", lambda: (64_000_000_000, 64_000_000_000))
    fake_cuda_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            mem_get_info=lambda idx=0: (6_000_000_000, 8_000_000_000),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_torch)

    with pytest.raises(BackendError) as cuda_err:
        check_memory(MODEL_SPECS["lightning_torch"], device="auto")
    cuda_msg = str(cuda_err.value)
    assert "6.0 GB is available" in cuda_msg
    assert "kept free for the rest of the system" not in cuda_msg
    cuda_fit = {
        s.strip().rstrip(".") for s in cuda_msg.split("fit now:")[1].split(".")[0].split(",")
    }
    assert "saif_torch" in cuda_fit
    assert not (cuda_fit & mlx_names)

    # 2. Linux CPU host (no CUDA) with 5 GB free RAM: MLX models must still be excluded.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(memory, "_nvidia_driver_present", lambda: False)
    monkeypatch.setattr(memory, "host_memory_info", lambda: (5_000_000_000, 16_000_000_000))
    with pytest.raises(BackendError) as linux_cpu_err:
        check_memory(MODEL_SPECS["lightning_torch"], device="auto")
    linux_fit = {
        s.strip().rstrip(".")
        for s in str(linux_cpu_err.value).split("fit now:")[1].split(".")[0].split(",")
    }
    assert linux_fit
    assert not (linux_fit & mlx_names)

    # 3. Apple Silicon with explicit device="cpu": MLX models do not run on CPU and must be excluded.
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(memory.platform, "machine", lambda: "arm64")
    with pytest.raises(BackendError) as mac_cpu_err:
        check_memory(MODEL_SPECS["lightning_torch"], available=5_000_000_000, device="cpu")
    mac_cpu_fit = {
        s.strip().rstrip(".")
        for s in str(mac_cpu_err.value).split("fit now:")[1].split(".")[0].split(",")
    }
    assert mac_cpu_fit
    assert not (mac_cpu_fit & mlx_names)


def test_nothing_fits_suggests_closing_applications():
    with pytest.raises(BackendError, match="Close other applications"):
        check_memory(MODEL_SPECS["tiny"], available=1)


def test_unknown_availability_and_the_override_do_not_block(monkeypatch):
    monkeypatch.setattr(memory, "available_bytes", lambda: None)
    check_memory(MODEL_SPECS["qwen35_4b"])
    monkeypatch.setattr(memory, "available_bytes", lambda: 1)
    monkeypatch.setenv("OPENDECISION_SKIP_MEMORY_CHECK", "1")
    check_memory(MODEL_SPECS["qwen35_4b"])


def test_this_machine_reports_available_memory():
    value = memory.available_bytes()
    if value is None:
        pytest.skip("No available-memory source on this platform")
    assert value > 0


def test_a_backend_refuses_before_loading_weights(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(memory, "available_bytes", lambda: 1)
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)
    backend = create_backend("tiny", device="cpu")
    with pytest.raises(BackendError, match="Not enough free memory to load tiny"):
        backend.load()
