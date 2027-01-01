#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real Windows Hardware Probe & Local AI Tier Recommender (`src/ai/hardware_probe.py`).

Inspects real machine capabilities (RAM via `GlobalMemoryStatusEx`, logical CPU cores,
and GPU via `nvidia-smi` / `Win32_VideoController`) and recommends:
- `"LIGHT"` (*Gói Nhẹ cho laptop văn phòng* -> `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`) when `total_ram_gb < 8.0`.
- `"STANDARD"` (*Gói Chuẩn* -> `Qwen2.5-3B-Instruct-Q4_K_M.gguf`) when `total_ram_gb >= 8.0`.

All teacher-facing strings are clean Vietnamese with ZERO internal technical jargon.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, Optional, Tuple

try:
    from cv_engine.app_paths import get_app_logger

    _LOGGER = get_app_logger("ai.hardware_probe")
except Exception:
    _LOGGER = logging.getLogger("airteach.ai.hardware_probe")


TIER_LIGHT = "LIGHT"
TIER_STANDARD = "STANDARD"

LIGHT_PACKAGE_LABEL_VI = "Gói Nhẹ cho laptop văn phòng"
STANDARD_PACKAGE_LABEL_VI = "Gói Chuẩn"

LIGHT_MODEL_ID = "qwen2.5-1.5b-instruct-q4_k_m"
STANDARD_MODEL_ID = "qwen2.5-3b-instruct-q4_k_m"

LIGHT_MODEL_FILENAME = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
STANDARD_MODEL_FILENAME = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"


class _MemoryStatusEx(ctypes.Structure):
    """Win32 `MEMORYSTATUSEX` structure for `kernel32.GlobalMemoryStatusEx`."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@dataclass(frozen=True)
class HardwareProfile:
    """Verified hardware capability snapshot for a teacher's computer."""

    total_ram_gb: float
    available_ram_gb: float
    cpu_logical_cores: int
    cpu_name: str
    gpu_name: str
    gpu_vram_gb: float
    has_discrete_gpu: bool
    recommended_tier: str  # "LIGHT" | "STANDARD"
    recommended_package_label_vi: str
    recommended_model_id: str
    recommended_model_filename: str
    summary_vi: str

    @property
    def cpu_cores(self) -> int:
        return self.cpu_logical_cores

    @property
    def cpu_count(self) -> int:
        return self.cpu_logical_cores

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["cpu_cores"] = self.cpu_logical_cores
        data["cpu_count"] = self.cpu_logical_cores
        return data


def probe_ram_gb() -> Tuple[float, float]:
    """
    Query real physical RAM `(total_ram_gb, available_ram_gb)` on Windows via
    `ctypes.windll.kernel32.GlobalMemoryStatusEx`.
    """
    if sys.platform == "win32":
        try:
            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
            if ok:
                gb = float(1024 ** 3)
                total_gb = round(float(mem.ullTotalPhys) / gb, 2)
                avail_gb = round(float(mem.ullAvailPhys) / gb, 2)
                return (total_gb, avail_gb)
        except Exception as exc:
            _LOGGER.warning("GlobalMemoryStatusEx failed: %s", exc)

    # Non-Windows fallback reading /proc/meminfo if available
    try:
        meminfo = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].isdigit():
                        meminfo[k.strip()] = int(parts[0])
        if "MemTotal" in meminfo:
            total_gb = round(meminfo["MemTotal"] / (1024.0 * 1024.0), 2)
            avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            avail_gb = round(avail_kb / (1024.0 * 1024.0), 2)
            return (total_gb, avail_gb)
    except OSError as exc:
        _LOGGER.debug("Non-Windows /proc/meminfo unavailable: %s", exc)

    return (8.0, 4.0)


def probe_cpu_info() -> Tuple[int, str]:
    """Return `(logical_core_count, processor_name)` using OS-native interfaces."""
    cores = max(1, int(os.cpu_count() or 1))
    cpu_name = ""

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                cpu_name = str(val or "").strip()
        except Exception as exc:
            _LOGGER.debug("Registry CPU name lookup skipped: %s", exc)

    if not cpu_name:
        cpu_name = (platform.processor() or "Bộ xử lý đa nhân").strip()
    return (cores, cpu_name)


def _is_discrete_gpu_name(gpu_name: str, vram_gb: float) -> bool:
    low = (gpu_name or "").lower()
    if not low:
        return False
    discrete_markers = (
        "nvidia",
        "geforce",
        "rtx",
        "gtx",
        "quadro",
        "tesla",
        "radeon rx",
        "radeon pro",
        "intel arc",
    )
    if any(marker in low for marker in discrete_markers):
        return True
    integrated_markers = ("uhd graphics", "iris", "hd graphics", "microsoft basic", "vmware", "virtualbox")
    if any(marker in low for marker in integrated_markers):
        return False
    return vram_gb >= 3.5


def probe_gpu_info(timeout_sec: float = 2.5) -> Tuple[str, float, bool]:
    """
    Probe real GPU name, VRAM (GB), and whether a discrete GPU is installed.
    Uses bounded timeouts and `CREATE_NO_WINDOW` so no terminal window flashes.
    """
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    # 1. Fast NVIDIA probe when nvidia-smi is installed
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                creationflags=creation_flags,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                gpu_name = parts[0] if parts else "NVIDIA"
                vram_mb = float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0.0
                vram_gb = round(vram_mb / 1024.0, 2)
                return (gpu_name, vram_gb, True)
        except Exception as exc:
            _LOGGER.debug("nvidia-smi probe failed: %s", exc)

    # 2. Windows Win32_VideoController query (bounded timeout)
    if sys.platform == "win32":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                creationflags=creation_flags,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip())
                items = parsed if isinstance(parsed, list) else [parsed]
                best_name = ""
                best_vram = 0.0
                best_discrete = False
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("Name") or "").strip()
                    raw_ram = item.get("AdapterRAM")
                    vram_gb = 0.0
                    if isinstance(raw_ram, (int, float)) and raw_ram > 0:
                        vram_gb = round(float(raw_ram) / float(1024 ** 3), 2)
                    discrete = _is_discrete_gpu_name(name, vram_gb)
                    if not best_name or (discrete and not best_discrete) or (discrete == best_discrete and vram_gb > best_vram):
                        best_name = name
                        best_vram = vram_gb
                        best_discrete = discrete
                if best_name:
                    return (best_name, best_vram, best_discrete)
        except Exception as exc:
            _LOGGER.debug("Win32_VideoController probe skipped: %s", exc)

    return ("Đồ họa tích hợp", 0.0, False)


def recommend_ai_tier(total_ram_gb: float, has_discrete_gpu: bool = False) -> Tuple[str, str, str, str]:
    """
    Determine recommended offline AI package tier from real system RAM.

    Rule:
    - `total_ram_gb < 8.0` -> `"LIGHT"` (*Gói Nhẹ cho laptop văn phòng*, Qwen 2.5 1.5B)
    - `total_ram_gb >= 8.0` -> `"STANDARD"` (*Gói Chuẩn*, Qwen 2.5 3B)
    """
    ram = float(total_ram_gb)
    if ram < 8.0:
        return (
            TIER_LIGHT,
            LIGHT_PACKAGE_LABEL_VI,
            LIGHT_MODEL_ID,
            LIGHT_MODEL_FILENAME,
        )
    _LOGGER.debug("Recommending STANDARD tier (RAM=%.2f GB, discrete_gpu=%s)", ram, has_discrete_gpu)
    return (
        TIER_STANDARD,
        STANDARD_PACKAGE_LABEL_VI,
        STANDARD_MODEL_ID,
        STANDARD_MODEL_FILENAME,
    )


def format_hardware_summary_vi(
    total_ram_gb: float,
    cpu_cores: int,
    gpu_name: str,
    recommended_label_vi: str,
) -> str:
    """Build a warm, teacher-friendly Vietnamese hardware summary with zero technical jargon."""
    gpu_display = gpu_name if gpu_name else "Đồ họa tích hợp"
    return (
        f"Máy tính có {total_ram_gb:.1f} GB bộ nhớ RAM, {cpu_cores} luồng xử lý, "
        f"đồ họa {gpu_display}. Đề xuất phù hợp nhất: {recommended_label_vi}."
    )


def probe_hardware(*, gpu_timeout_sec: float = 2.5) -> HardwareProfile:
    """Run a full real hardware scan and return a `HardwareProfile`."""
    total_ram_gb, avail_ram_gb = probe_ram_gb()
    cpu_cores, cpu_name = probe_cpu_info()
    gpu_name, gpu_vram_gb, has_discrete = probe_gpu_info(timeout_sec=gpu_timeout_sec)

    tier, label_vi, model_id, filename = recommend_ai_tier(total_ram_gb, has_discrete_gpu=has_discrete)
    summary_vi = format_hardware_summary_vi(total_ram_gb, cpu_cores, gpu_name, label_vi)

    return HardwareProfile(
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
        cpu_logical_cores=cpu_cores,
        cpu_name=cpu_name,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        has_discrete_gpu=has_discrete,
        recommended_tier=tier,
        recommended_package_label_vi=label_vi,
        recommended_model_id=model_id,
        recommended_model_filename=filename,
        summary_vi=summary_vi,
    )
