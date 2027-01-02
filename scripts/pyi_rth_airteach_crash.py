# -*- mode: python ; coding: utf-8 -*-
"""
Early PyInstaller runtime hook (`scripts/pyi_rth_airteach_crash.py`).
Executes BEFORE `main.py` and BEFORE importing PySide6, OpenCV, MediaPipe, ONNX, or Rust:
1. Creates `%LOCALAPPDATA%\\AirTeachAI\\logs\\crash.log` and enables `faulthandler` on all threads
   so any C++/Qt/OpenGL/Rust segfault (`0xC0000005`) or abort is captured instead of silent exit.
2. Pre-registers `_internal\\sherpa_onnx\\lib` ahead of `onnxruntime\\capi` on Windows so
   `sherpa-onnx-c-api.dll` always loads its ABI-matched `onnxruntime.dll`.
3. Installs an early startup `sys.excepthook` that records tracebacks to `crash.log` and
   displays a concise Vietnamese `MessageBoxW` when interactive startup fails.
"""

from datetime import datetime
import faulthandler
import os
from pathlib import Path
import sys
import traceback

_EARLY_CRASH_FH = None
_EARLY_DLL_HANDLES = []


def _get_early_crash_log() -> Path:
    override = os.environ.get("AIRTEACH_USER_DATA_DIR", "").strip()
    if override:
        base = Path(override).expanduser()
    elif sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        base = root / "AirTeachAI"
    else:
        base = Path.home() / ".local" / "share" / "AirTeachAI"
    log_dir = base / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "crash.log"


def _prepare_early_dll_order() -> None:
    if sys.platform != "win32":
        return
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    exe_dir = Path(sys.executable).resolve().parent
    roots.extend([exe_dir / "_internal", exe_dir])

    add_dll = getattr(os, "add_dll_directory", None)
    prepend = []
    for r in roots:
        for rel in ("sherpa_onnx/lib", "mediapipe/tasks/c"):
            cand = r / rel
            if cand.exists() and cand.is_dir():
                c_str = str(cand.resolve())
                if add_dll is not None:
                    try:
                        _EARLY_DLL_HANDLES.append(add_dll(c_str))
                    except OSError:
                        pass
                if c_str not in prepend:
                    prepend.append(c_str)
    if prepend:
        cur = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(prepend + ([cur] if cur else []))

    for r in roots:
        sherpa_ort = r / "sherpa_onnx" / "lib" / "onnxruntime.dll"
        if sherpa_ort.exists():
            try:
                import ctypes

                ctypes.WinDLL(str(sherpa_ort))
            except OSError:
                pass
            break


def _install_early_faulthandler() -> None:
    global _EARLY_CRASH_FH
    try:
        crash_file = _get_early_crash_log()
        _EARLY_CRASH_FH = open(crash_file, "a", encoding="utf-8", errors="replace", buffering=1)
        faulthandler.enable(file=_EARLY_CRASH_FH, all_threads=True)
    except Exception:
        pass


def _airteach_early_excepthook(exc_type, exc_value, exc_tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        return
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    crash_file = None
    try:
        crash_file = _get_early_crash_log()
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with crash_file.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(f"\n[{stamp}] [EARLY_STARTUP_CRITICAL] Unhandled startup exception:\n{tb_text}\n")
            fh.flush()
    except Exception:
        pass
    try:
        if sys.stderr is not None:
            sys.stderr.write(tb_text + "\n")
            sys.stderr.flush()
    except Exception:
        pass
    headless = (
        "--smoke-test" in sys.argv
        or "--self-test" in sys.argv
        or os.environ.get("QT_QPA_PLATFORM", "").strip().lower() in ("offscreen", "minimal")
        or bool(os.environ.get("PYTEST_CURRENT_TEST"))
    )
    if sys.platform == "win32" and not headless:
        try:
            import ctypes

            log_display = str(crash_file) if crash_file is not None else "%LOCALAPPDATA%\\AirTeachAI\\logs\\crash.log"
            msg = (
                "AirTeach AI gặp lỗi nghiêm trọng khi khởi động.\n\n"
                f"Chi tiết đã được ghi tại:\n{log_display}"
            )
            ctypes.windll.user32.MessageBoxW(0, msg, "AirTeach AI — Báo cáo Sự cố Khởi động", 0x10)
        except Exception:
            pass


_prepare_early_dll_order()
_install_early_faulthandler()
sys.excepthook = _airteach_early_excepthook
