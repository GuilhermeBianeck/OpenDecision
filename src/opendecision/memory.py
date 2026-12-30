"""Refuse to load a model the machine cannot hold alongside a desktop session.

Each catalog entry carries ``memory_bytes``, the peak measured while scoring
benchmark states at the checkpoint's configured context. Entries without a
measurement fall back to twice the weight size. Loading is refused when
available memory is below that requirement plus a reserve kept for the rest of
the machine, with an error that names smaller OSI-licensed alternatives.

Set ``OPENDECISION_SKIP_MEMORY_CHECK=1`` to load anyway.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from opendecision.errors import BackendError

# Left free for the operating system and the user's other applications.
RESERVE_BYTES = 1 << 30
# Python, tokenizer and framework overhead outside the measured model peak.
PROCESS_OVERHEAD_BYTES = 512 << 20
# MLX keeps freed GPU buffers for reuse; without a limit that cache grew by
# about 1.3 GB per long request and was never returned. 256 MiB keeps reuse
# for short prompts and holds total memory flat on long ones.
MLX_CACHE_LIMIT_BYTES = 256 << 20
MLX_FAMILIES = frozenset({"decoder-mlx", "decision-mlx", "decision-vlm"})

_HOST_SYS_PLATFORM = sys.platform


class MEMORYSTATUSEX(ctypes.Structure):
    """Win32 ``MEMORYSTATUSEX`` layout (64 bytes across LP64 and LLP64 hosts)."""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _detect_os() -> str:
    """Resolve active OS name while respecting either ``sys.platform`` or ``platform.system`` mocks."""
    cur_sys = sys.platform
    if cur_sys != _HOST_SYS_PLATFORM:
        if cur_sys == "win32":
            return "Windows"
        if cur_sys.startswith("linux"):
            return "Linux"
        if cur_sys == "darwin":
            return "Darwin"
        return cur_sys
    system = platform.system()
    if system in {"Windows", "Linux", "Darwin"}:
        return system
    if cur_sys == "win32":
        return "Windows"
    if cur_sys.startswith("linux"):
        return "Linux"
    if cur_sys == "darwin":
        return "Darwin"
    return system


def windows_memory_info() -> tuple[int, int] | None:
    """Return ``(ullAvailPhys, ullTotalPhys)`` in bytes on Windows via ``GlobalMemoryStatusEx``."""
    try:
        windll = getattr(ctypes, "windll", None)
        kernel32 = getattr(windll, "kernel32", None)
        fn = getattr(kernel32, "GlobalMemoryStatusEx", None)
        if fn is None:
            return None
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not fn(ctypes.byref(status)):
            return None
        avail = int(status.ullAvailPhys)
        total = int(status.ullTotalPhys)
        if total <= 0 or avail < 0:
            return None
        return avail, total
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def _linux_memory_info() -> tuple[int, int | None] | None:
    """Parse ``/proc/meminfo`` for ``(available_bytes, total_bytes)``."""
    fields: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            key, sep, rest = line.partition(":")
            if not sep:
                continue
            parts = rest.split()
            if parts and parts[0].isdigit():
                fields[key.strip()] = int(parts[0]) * 1024
    total = fields.get("MemTotal")
    if "MemAvailable" in fields:
        return fields["MemAvailable"], total
    if "MemFree" in fields:
        reclaimable = fields["MemFree"] + fields.get("Buffers", 0) + fields.get("Cached", 0)
        return reclaimable, total
    return None


def _darwin_memory_info() -> tuple[int, int | None] | None:
    """Query macOS memory availability via ``sysctl`` with ``vm_stat`` fallback."""
    total: int | None = None
    try:
        parts = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_level", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.split()
        if len(parts) >= 2:
            level = int(parts[0])
            total = int(parts[1])
            if 0 < level <= 100 and total > 0:
                return total * level // 100, total
    except (OSError, ValueError, subprocess.SubprocessError):
        pass

    output = subprocess.run(
        ["vm_stat"], capture_output=True, text=True, timeout=5, check=True
    ).stdout
    match = re.search(r"page size of (\d+) bytes", output)
    if match is None:
        return None
    page = int(match.group(1))
    counts = {
        name.strip().lower(): int(value)
        for name, value in re.findall(r"^(Pages [^:]+):\s+(\d+)\.", output, re.M)
    }
    if not counts:
        return None
    # Free pages plus those macOS reclaims without writing anything out.
    reclaimable = ("pages free", "pages inactive", "pages speculative", "pages purgeable")
    avail = page * sum(counts.get(name, 0) for name in reclaimable)
    if total is None:
        try:
            raw_total = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
            if raw_total:
                total = int(raw_total)
        except (OSError, ValueError, subprocess.SubprocessError):
            total = None
    return avail, total


def host_memory_info() -> tuple[int, int | None] | None:
    """Return ``(available_bytes, total_bytes)`` for host physical RAM, or ``None``."""
    system = _detect_os()
    try:
        if system == "Windows":
            return windows_memory_info()
        if system == "Linux":
            return _linux_memory_info()
        if system == "Darwin":
            return _darwin_memory_info()
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None
    return None


def available_bytes() -> int | None:
    """Memory the OS can hand out now without swapping, or None if unknown."""
    info = host_memory_info()
    return None if info is None else info[0]


def total_bytes() -> int | None:
    """Total physical host RAM in bytes, or None if unknown."""
    info = host_memory_info()
    if info is not None and info[1] is not None:
        return info[1]
    return None


def _parse_cuda_index(device: str) -> int | None:
    if device in {"cuda", "auto"}:
        return 0
    if device.startswith("cuda:"):
        suffix = device.split(":", 1)[1].strip()
        if not suffix or not suffix.isdigit():
            return None
        return int(suffix)
    return None


def _nvidia_driver_present() -> bool:
    return (
        _detect_os() == "Windows"
        or Path("/dev/nvidiactl").exists()
        or Path("/proc/driver/nvidia").exists()
        or Path("/dev/dxg").exists()
    )


def _load_torch_for_cuda(*, explicit_cuda: bool) -> Any | None:
    """Return the ``torch`` module without eager imports on CPU or Apple-silicon paths."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        return torch_mod
    if not explicit_cuda and (_detect_os() == "Darwin" or not _nvidia_driver_present()):
        return None
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError, AttributeError):
        spec = None
    if spec is None:
        return None
    try:
        import torch as imported_torch

        return imported_torch
    except Exception:
        return None


def cuda_memory_info(device: str = "cuda") -> tuple[int, int] | None:
    """Return ``(free_vram_bytes, total_vram_bytes)`` for ``device`` via ``torch.cuda.mem_get_info``.

    Accepts ``"cuda"``, ``"cuda:<idx>"``, or ``"auto"`` (probing device ``0`` only when
    ``torch`` is already loaded or an NVIDIA driver is present on a non-Apple host).
    Returns ``None`` on ``ImportError``, ``torch.cuda.is_available() == False``,
    malformed device strings, or runtime driver errors.
    """
    index = _parse_cuda_index(device)
    if index is None:
        return None
    explicit = device == "cuda" or device.startswith("cuda:")
    if not explicit and _detect_os() == "Darwin" and platform.machine() == "arm64":
        return None
    torch_mod = _load_torch_for_cuda(explicit_cuda=explicit)
    if torch_mod is None:
        return None
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None or not cuda.is_available() or not hasattr(cuda, "mem_get_info"):
            return None
        if hasattr(cuda, "device_count") and not 0 <= index < int(cuda.device_count()):
            return None
        free_vram, total_vram = cuda.mem_get_info(index)
        free_int, total_int = int(free_vram), int(total_vram)
        if free_int < 0 or total_int <= 0:
            return None
        return free_int, total_int
    except Exception:
        return None


def available_memory_bytes(device: str = "auto") -> int | None:
    """Available bytes on ``device`` (free CUDA VRAM when on CUDA, else host RAM).

    For explicit ``"cuda"`` / ``"cuda:<idx>"`` targets, returns ``None`` if CUDA
    VRAM cannot be queried so callers never mistake host RAM for GPU VRAM. For
    ``"auto"``, queries active CUDA VRAM on non-Apple hosts and falls back to
    host RAM otherwise.
    """
    if device == "cuda" or device.startswith("cuda:"):
        vram = cuda_memory_info(device)
        return None if vram is None else vram[0]
    if device == "auto":
        vram = cuda_memory_info("auto")
        if vram is not None:
            return vram[0]
    return available_bytes()


def memory_snapshot(device: str = "auto") -> dict[str, int | str | None]:
    """Structured free and total memory probe for ``device``."""
    if device == "cuda" or device.startswith("cuda:"):
        index = _parse_cuda_index(device)
        label = device if index is None else f"cuda:{index}"
        vram = cuda_memory_info(device)
        return {
            "device": label,
            "available_bytes": None if vram is None else vram[0],
            "total_bytes": None if vram is None else vram[1],
        }
    if device == "auto":
        vram = cuda_memory_info("auto")
        if vram is not None:
            return {
                "device": "cuda:0",
                "available_bytes": vram[0],
                "total_bytes": vram[1],
            }
    host = host_memory_info()
    resolved = "host" if device == "auto" else device
    return {
        "device": resolved,
        "available_bytes": None if host is None else host[0],
        "total_bytes": None if host is None else host[1],
    }


def required_bytes(spec: dict[str, Any]) -> int:
    """Measured peak plus process overhead, or an estimate from the weights."""
    measured = spec.get("memory_bytes")
    if measured is not None:
        return int(measured) + PROCESS_OVERHEAD_BYTES
    return 2 * int(spec.get("weights_bytes") or 0) + PROCESS_OVERHEAD_BYTES


def _required_vram_bytes(spec: dict[str, Any]) -> int:
    measured = spec.get("memory_bytes")
    if measured is not None:
        return int(measured)
    return 2 * int(spec.get("weights_bytes") or 0)


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def check_memory(
    spec: dict[str, Any],
    *,
    available: int | None = None,
    device: str = "auto",
) -> None:
    """Raise :class:`BackendError` when ``spec`` does not fit in free memory."""
    if os.environ.get("OPENDECISION_SKIP_MEMORY_CHECK") == "1":
        return
    is_cuda = device == "cuda" or device.startswith("cuda:")
    if not is_cuda and device == "auto":
        vram = cuda_memory_info("auto")
        if vram is not None:
            is_cuda = True
            if available is None:
                available = vram[0]
    if available is None:
        available = available_memory_bytes(device) if is_cuda else available_bytes()
    if available is None:
        return
    model_need = _required_vram_bytes(spec) if is_cuda else required_bytes(spec)
    reserve = 0 if is_cuda else RESERVE_BYTES
    needed = model_need + reserve
    if available >= needed:
        return
    from opendecision.backends.catalog import MODEL_SPECS

    allow_mlx = (
        not is_cuda
        and device in {"auto", "mps"}
        and _detect_os() == "Darwin"
        and platform.machine() == "arm64"
    )
    smaller = sorted(
        ((_required_vram_bytes(other) if is_cuda else required_bytes(other)), name)
        for name, other in MODEL_SPECS.items()
        if not other.get("deprecated")
        and (allow_mlx or other.get("family") not in MLX_FAMILIES)
        and ((_required_vram_bytes(other) if is_cuda else required_bytes(other)) + reserve)
        <= available
    )
    hint = (
        f" Models that fit now: {', '.join(name for _, name in smaller[-3:])}."
        if smaller
        else " Close other applications first."
    )
    reserve_clause = (
        "" if is_cuda else f" plus {_gb(RESERVE_BYTES)} kept free for the rest of the system"
    )
    raise BackendError(
        f"Not enough free memory to load {spec['name']}: it needs about "
        f"{_gb(model_need)}{reserve_clause}, and {_gb(available)} is available.{hint} "
        "Set OPENDECISION_SKIP_MEMORY_CHECK=1 to load anyway."
    )


require_memory = check_memory
