#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Resource, Crash Guard, Single-Instance Lock & User Data Path Resolution
(`cv_engine/app_paths.py`) for AirTeach AI:
- `get_resource_path(rel)` / `resource_path(rel)`: resolves read-only bundled assets
  across Dev source, PyInstaller (`sys._MEIPASS` / `_internal`), and Nuitka standalone.
- `get_user_data_dir()`: stores 100% of writable user config, SQLite WAL DBs, logs,
  AI models, cache, and lockfiles inside `%LOCALAPPDATA%/AirTeachAI` on Windows
  (never inside `C:\\Program Files\\...`).
- `enable_low_level_crash_guard()`: enables `faulthandler` across all threads writing to
  `%LOCALAPPDATA%/AirTeachAI/logs/crash.log` BEFORE importing Qt/OpenCV/MediaPipe/Rust,
  and installs `sys.excepthook`, `threading.excepthook`, and `qInstallMessageHandler`.
- `SingleInstanceGuard`: cleans stale PID lockfiles automatically and activates the
  existing AirTeach AI window via loopback IPC if an instance is already running.
"""

from __future__ import annotations

from datetime import datetime
import faulthandler
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import socket
import sys
import threading
import traceback
from typing import Any, Callable, Dict, List, Optional, TextIO, Union


APP_NAME = "AirTeachAI"
APP_USER_MODEL_ID = "AirTeachAI.Studio.3.0"

_CRASH_LOG_HANDLE: Optional[TextIO] = None
_CRASH_GUARD_LOCK = threading.RLock()
_CRASH_GUARD_INSTALLED = False
_QT_MSG_HANDLER_INSTALLED = False
_PREV_QT_MSG_HANDLER: Any = None
_STARTUP_COMPLETED = False
_RUNTIME_TOAST_CALLBACK: Optional[Callable[[str], None]] = None
_DLL_DIR_HANDLES: List[Any] = []
_LEGACY_MIGRATION_DONE = False


def is_headless_or_automated_env() -> bool:
    """Return True during `--smoke-test`, `pytest`, or headless `offscreen` Qt runs."""
    if "--smoke-test" in sys.argv or "--self-test" in sys.argv:
        return True
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("AIRTEACH_HEADLESS_TEST"):
        return True
    qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    return qpa in ("offscreen", "minimal", "linuxfb", "vnc")


def get_bundle_root() -> Path:
    """Return read-only bundle root (`sys._MEIPASS` for PyInstaller, exe dir for Nuitka/frozen, or repo root)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    if getattr(sys, "frozen", False) or "__compiled__" in globals():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_path(relative_path: Union[str, Path]) -> Path:
    """
    Resolve a bundled read-only asset/model/config path cleanly across:
    1. Source Python (`<repo_root>/<rel>`)
    2. PyInstaller `--onedir` / `--onefile` (`sys._MEIPASS/<rel>`, `<exe_dir>/_internal/<rel>`, `<exe_dir>/<rel>`)
    3. Nuitka standalone (`<exe_dir>/<rel>`)
    """
    rel = Path(relative_path)
    if rel.is_absolute():
        return rel

    roots: List[Path] = [get_bundle_root()]
    if getattr(sys, "frozen", False) or "__compiled__" in globals():
        exe_dir = Path(sys.executable).resolve().parent
        for candidate_base in (exe_dir / "_internal", exe_dir):
            if candidate_base not in roots:
                roots.append(candidate_base)
    else:
        repo_root = Path(__file__).resolve().parent.parent
        if repo_root not in roots:
            roots.append(repo_root)

    for base in roots:
        candidate = base / rel
        if candidate.exists():
            return candidate
    return roots[0] / rel


# Alias preserved for full backward compatibility across modules and test suites
resource_path = get_resource_path


def _get_legacy_roaming_dir() -> Optional[Path]:
    if sys.platform != "win32":
        return None
    roaming = os.environ.get("APPDATA", "").strip()
    base = Path(roaming) if roaming else (Path.home() / "AppData" / "Roaming")
    cand = base / APP_NAME
    return cand if cand.exists() else None


def _migrate_legacy_roaming_once(target_dir: Path) -> None:
    """
    Non-destructively copy lightweight config/vault files from legacy `%APPDATA%\\AirTeachAI`
    into `%LOCALAPPDATA%\\AirTeachAI` once so existing teacher PIN/Face vaults and settings persist.
    """
    global _LEGACY_MIGRATION_DONE
    if _LEGACY_MIGRATION_DONE or sys.platform != "win32":
        return
    _LEGACY_MIGRATION_DONE = True
    if os.environ.get("AIRTEACH_USER_DATA_DIR"):
        return
    legacy = _get_legacy_roaming_dir()
    if legacy is None or legacy.resolve() == target_dir.resolve():
        return
    for fname in (
        "config.json",
        "vision_config.json",
        "users_db.json",
        "security_vault.sqlite",
        "sessions.sqlite3",
        "local_ai_cache.sqlite",
    ):
        src = legacy / fname
        dst = target_dir / fname
        if src.exists() and not dst.exists():
            try:
                shutil.copy2(src, dst)
            except OSError:
                continue


def get_user_data_dir() -> Path:
    """
    Return writable per-user data directory (`%LOCALAPPDATA%\\AirTeachAI` on Windows).
    Never writes to `C:\\Program Files\\...`.
    Ensures `logs/`, `doc_cache/`, `face_embeddings/`, `recordings/`, `models/`, and `locks/` exist.
    """
    override = os.environ.get("AIRTEACH_USER_DATA_DIR", "").strip()
    if override:
        data_dir = Path(override).expanduser()
    elif sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        data_dir = base / APP_NAME
    elif sys.platform == "darwin":
        data_dir = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        data_dir = base / APP_NAME

    for sub in ("", "logs", "doc_cache", "face_embeddings", "recordings", "models", "locks"):
        (data_dir / sub if sub else data_dir).mkdir(parents=True, exist_ok=True)
    _migrate_legacy_roaming_once(data_dir)
    return data_dir


def get_user_models_dir() -> Path:
    """Return writable `%LOCALAPPDATA%\\AirTeachAI\\models` directory for runtime model downloads."""
    override = os.environ.get("AIRTEACH_MODELS_DIR", "").strip()
    if override:
        models_dir = Path(override).expanduser()
    else:
        models_dir = get_user_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_model_search_dirs() -> List[Path]:
    """
    Return ordered read directories for AI/Voice models:
    1. `%LOCALAPPDATA%\\AirTeachAI\\models` (primary writable user models dir)
    2. Legacy `%APPDATA%\\AirTeachAI\\models` (read-only fallback if previously downloaded there)
    3. Bundled `models/` and `assets/models/`
    """
    dirs: List[Path] = [get_user_models_dir()]
    legacy = _get_legacy_roaming_dir()
    if legacy is not None and (legacy / "models").exists():
        legacy_models = legacy / "models"
        if legacy_models not in dirs:
            dirs.append(legacy_models)
    for rel in ("models", "assets/models"):
        bundled = get_resource_path(rel)
        if bundled.exists() and bundled not in dirs:
            dirs.append(bundled)
    return dirs


def get_crash_log_path() -> Path:
    """Return `%LOCALAPPDATA%\\AirTeachAI\\logs\\crash.log`."""
    log_dir = get_user_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "crash.log"


def get_user_vision_config_path() -> Path:
    """Return writable `%LOCALAPPDATA%\\AirTeachAI\\vision_config.json` user override path."""
    return get_user_data_dir() / "vision_config.json"


def get_config_file_path() -> Path:
    """
    Return `%LOCALAPPDATA%\\AirTeachAI\\config.json` for API key & user preferences.
    If legacy `data/api_settings.json` exists in dev and `config.json` does not yet exist,
    transparently copy it once to preserve existing developer keys.
    """
    cfg_path = get_user_data_dir() / "config.json"
    if not cfg_path.exists() and not getattr(sys, "frozen", False):
        legacy = get_bundle_root() / "data" / "api_settings.json"
        if legacy.exists():
            try:
                cfg_path.write_text(legacy.read_text(encoding="utf-8"), encoding="utf-8")
            except OSError as exc:
                logging.getLogger("airteach.paths").warning("Failed migrating legacy api_settings.json: %s", exc)
    return cfg_path


def setup_app_logging() -> Path:
    """Configure rotating file logger at `%LOCALAPPDATA%\\AirTeachAI\\logs\\app.log`."""
    log_path = get_user_data_dir() / "logs" / "app.log"
    root_logger = logging.getLogger("airteach")
    if not root_logger.handlers:
        root_logger.setLevel(logging.INFO)
        root_logger.propagate = False
        try:
            handler = RotatingFileHandler(
                str(log_path),
                maxBytes=2 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            root_logger.addHandler(handler)
        except OSError as exc:
            if sys.stderr is not None:
                sys.stderr.write(f"[AirTeachAI] Cannot open log file {log_path}: {exc}\n")
    return log_path


def get_app_logger(module_name: str = "airteach") -> logging.Logger:
    """Return a child logger under `airteach` writing to `%LOCALAPPDATA%\\AirTeachAI\\logs\\app.log`."""
    setup_app_logging()
    if module_name == "airteach" or module_name.startswith("airteach."):
        return logging.getLogger(module_name)
    return logging.getLogger(f"airteach.{module_name}")


def get_local_cache_db_path() -> Path:
    """Return `%LOCALAPPDATA%\\AirTeachAI\\local_ai_cache.sqlite`."""
    return get_user_data_dir() / "local_ai_cache.sqlite"


def get_doc_cache_dir() -> Path:
    """Return `%LOCALAPPDATA%\\AirTeachAI\\doc_cache` for SHA-256 cached converted PDF/PPTX decks."""
    cache_dir = get_user_data_dir() / "doc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def write_crash_record(category: str, detail: str, exc_info: Any = None) -> Path:
    """Append a structured timestamped crash/error entry directly to `crash.log` and flush to disk."""
    crash_path = get_crash_log_path()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    tb_block = ""
    if exc_info is not None:
        if isinstance(exc_info, tuple) and len(exc_info) == 3:
            tb_block = "".join(traceback.format_exception(*exc_info))
        elif isinstance(exc_info, BaseException):
            tb_block = "".join(traceback.format_exception(type(exc_info), exc_info, exc_info.__traceback__))
    entry = f"\n[{stamp}] [{category}] pid={os.getpid()} thread={threading.current_thread().name}\n{detail}\n"
    if tb_block:
        entry += tb_block + "\n"
    with _CRASH_GUARD_LOCK:
        global _CRASH_LOG_HANDLE
        if _CRASH_LOG_HANDLE is None or _CRASH_LOG_HANDLE.closed:
            _CRASH_LOG_HANDLE = open(crash_path, "a", encoding="utf-8", errors="replace", buffering=1)
        _CRASH_LOG_HANDLE.write(entry)
        _CRASH_LOG_HANDLE.flush()
        try:
            os.fsync(_CRASH_LOG_HANDLE.fileno())
        except OSError:
            pass
    return crash_path


def show_windows_startup_error_dialog(message_vi: str, crash_path: Optional[Path] = None) -> None:
    """Display native Windows `MessageBoxW` in Vietnamese when a fatal startup error occurs."""
    if is_headless_or_automated_env():
        return
    cpath = crash_path or get_crash_log_path()
    full_msg = (
        f"{message_vi}\n\n"
        f"Nhật ký lỗi chi tiết đã được lưu tại:\n{cpath}"
    )
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                0,
                full_msg,
                "AirTeach AI — Báo cáo Sự cố Khởi động",
                0x00000010,  # MB_ICONERROR
            )
            return
        except Exception as exc:
            get_app_logger("crash_guard").error("MessageBoxW fallback failed: %s", exc)
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is not None:
            QMessageBox.critical(None, "AirTeach AI — Báo cáo Sự cố Khởi động", full_msg)
    except Exception as exc:
        get_app_logger("crash_guard").error("QMessageBox fallback failed: %s", exc)


def mark_startup_completed(completed: bool = True) -> None:
    """Transition crash handler from Startup fatal-dialog mode into Runtime command-isolation mode."""
    global _STARTUP_COMPLETED
    _STARTUP_COMPLETED = bool(completed)


def register_runtime_error_toast_callback(callback: Optional[Callable[[str], None]]) -> None:
    """Register Main-Thread toast notifier used when isolating non-fatal runtime errors."""
    global _RUNTIME_TOAST_CALLBACK
    _RUNTIME_TOAST_CALLBACK = callback


def notify_isolated_runtime_error(toast_vi: str, detail: str, exc: Optional[BaseException] = None) -> None:
    """Isolate a runtime command error: record full traceback in `crash.log` & `app.log` and show soft toast."""
    write_crash_record("RUNTIME_ISOLATED_ERROR", detail, exc_info=exc)
    get_app_logger("runtime").error("%s (%s)", detail, exc, exc_info=exc is not None)
    cb = _RUNTIME_TOAST_CALLBACK
    if cb is not None:
        try:
            cb(toast_vi)
        except Exception as cb_exc:
            get_app_logger("runtime").warning("Toast callback failed during error isolation: %s", cb_exc)


def prepare_native_dll_search_order() -> None:
    """
    Prevent PyInstaller `onnxruntime.dll` (1.32+) from hijacking `sherpa_onnx`'s bundled
    `sherpa_onnx/lib/onnxruntime.dll` (1.28) before any C++/Cython extension loads.
    """
    if sys.platform != "win32":
        return
    candidates: List[Path] = []
    bundle_root = get_bundle_root()
    candidates.append(bundle_root / "sherpa_onnx" / "lib")
    candidates.append(bundle_root / "mediapipe" / "tasks" / "c")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "_internal" / "sherpa_onnx" / "lib")
        candidates.append(exe_dir / "_internal" / "mediapipe" / "tasks" / "c")

    add_dll = getattr(os, "add_dll_directory", None)
    cur_path = os.environ.get("PATH", "")
    prepend_dirs: List[str] = []
    for folder in candidates:
        if folder.exists() and folder.is_dir():
            f_str = str(folder.resolve())
            if add_dll is not None:
                try:
                    _DLL_DIR_HANDLES.append(add_dll(f_str))
                except OSError:
                    pass
            if f_str.lower() not in cur_path.lower():
                prepend_dirs.append(f_str)
    if prepend_dirs:
        os.environ["PATH"] = os.pathsep.join(prepend_dirs + ([cur_path] if cur_path else []))

    # Preload sherpa_onnx's exact onnxruntime.dll into process module table when frozen
    if getattr(sys, "frozen", False):
        for folder in candidates:
            sherpa_ort = folder / "onnxruntime.dll"
            if "sherpa_onnx" in str(folder).lower() and sherpa_ort.exists():
                try:
                    import ctypes

                    ctypes.WinDLL(str(sherpa_ort))
                except OSError:
                    pass
                break


def enable_low_level_crash_guard() -> Path:
    """
    Enable `faulthandler` across ALL threads to `%LOCALAPPDATA%\\AirTeachAI\\logs\\crash.log`
    and install global Python + Thread exception hooks BEFORE importing Qt/OpenCV/MediaPipe/Rust.
    """
    global _CRASH_LOG_HANDLE, _CRASH_GUARD_INSTALLED
    prepare_native_dll_search_order()
    crash_path = get_crash_log_path()
    with _CRASH_GUARD_LOCK:
        if _CRASH_LOG_HANDLE is None or _CRASH_LOG_HANDLE.closed:
            _CRASH_LOG_HANDLE = open(crash_path, "a", encoding="utf-8", errors="replace", buffering=1)
        if not _CRASH_GUARD_INSTALLED:
            try:
                faulthandler.enable(file=_CRASH_LOG_HANDLE, all_threads=True)
            except Exception as exc:
                if sys.stderr is not None:
                    sys.stderr.write(f"[AirTeachAI] faulthandler enable note: {exc}\n")
            install_global_excepthook()
            _CRASH_GUARD_INSTALLED = True
    return crash_path


def install_global_excepthook() -> None:
    """Route unhandled main-thread and worker-thread exceptions to `crash.log` & `app.log`."""
    logger = get_app_logger("runtime")

    def _sys_hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        crash_path = write_crash_record(
            "STARTUP_UNHANDLED" if not _STARTUP_COMPLETED else "MAIN_THREAD_UNHANDLED",
            f"{exc_type.__name__}: {exc_value}",
            exc_info=(exc_type, exc_value, exc_tb),
        )
        logger.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
        if sys.stderr is not None:
            try:
                sys.__excepthook__(exc_type, exc_value, exc_tb)
            except Exception:
                pass
        if not _STARTUP_COMPLETED:
            show_windows_startup_error_dialog(
                "Ứng dụng gặp lỗi nghiêm trọng khi khởi động và không thể mở giao diện.",
                crash_path=crash_path,
            )
        else:
            cb = _RUNTIME_TOAST_CALLBACK
            if cb is not None:
                try:
                    cb("Đã cô lập một lỗi thao tác để bảo vệ phiên dạy học.")
                except Exception as cb_exc:
                    logger.warning("Runtime toast hook error: %s", cb_exc)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:  # type: ignore[name-defined]
        if args.exc_type is SystemExit:
            return
        t_name = getattr(args.thread, "name", "unknown")
        write_crash_record(
            "WORKER_THREAD_UNHANDLED",
            f"Thread '{t_name}' raised {getattr(args.exc_type, '__name__', args.exc_type)}: {args.exc_value}",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        logger.critical(
            "Unhandled thread exception in %s",
            t_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        if _STARTUP_COMPLETED and _RUNTIME_TOAST_CALLBACK is not None:
            try:
                _RUNTIME_TOAST_CALLBACK("Đã cô lập lỗi luồng nền; ứng dụng vẫn hoạt động bình thường.")
            except Exception as cb_exc:
                logger.warning("Worker toast hook error: %s", cb_exc)

    sys.excepthook = _sys_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook


def install_qt_message_handler() -> None:
    """Capture C++ `QtCriticalMsg` / `QtFatalMsg` and cross-thread Qt warnings into `crash.log`."""
    global _QT_MSG_HANDLER_INSTALLED, _PREV_QT_MSG_HANDLER
    if _QT_MSG_HANDLER_INSTALLED:
        return
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except Exception as exc:
        get_app_logger("crash_guard").warning("Unable to install Qt message handler: %s", exc)
        return

    logger = get_app_logger("qt")

    def _qt_handler(mode: QtMsgType, context: Any, message: str) -> None:
        msg = (message or "").strip()
        if not msg:
            return
        loc = ""
        if context is not None and getattr(context, "file", None):
            loc = f" ({context.file}:{getattr(context, 'line', 0)})"
        if mode == QtMsgType.QtFatalMsg:
            write_crash_record("QT_FATAL", f"{msg}{loc}")
            logger.critical("QtFatal: %s%s", msg, loc)
        elif mode == QtMsgType.QtCriticalMsg:
            write_crash_record("QT_CRITICAL", f"{msg}{loc}")
            logger.error("QtCritical: %s%s", msg, loc)
        elif mode == QtMsgType.QtWarningMsg:
            if any(
                tok in msg
                for tok in (
                    "different thread",
                    "outside the gui thread",
                    "QOpenGLContext",
                    "QThread: Destroyed",
                    "Timers cannot be",
                )
            ):
                write_crash_record("QT_THREAD_WARNING", f"{msg}{loc}")
            logger.warning("QtWarning: %s%s", msg, loc)

    _PREV_QT_MSG_HANDLER = qInstallMessageHandler(_qt_handler)
    _QT_MSG_HANDLER_INSTALLED = True


def flush_all_logs() -> None:
    """Flush all Python loggers and `crash.log` file descriptor prior to process exit."""
    for handler in logging.getLogger("airteach").handlers:
        try:
            handler.flush()
        except Exception:
            pass
    with _CRASH_GUARD_LOCK:
        if _CRASH_LOG_HANDLE is not None and not _CRASH_LOG_HANDLE.closed:
            try:
                _CRASH_LOG_HANDLE.flush()
            except Exception:
                pass


def _is_airteach_pid_alive(pid: int) -> bool:
    """Return True if `pid` is currently alive and belongs to an AirTeach AI / Python process."""
    if pid <= 0 or pid == os.getpid():
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                if exit_code.value != STILL_ACTIVE:
                    return False
                buf_len = wintypes.DWORD(1024)
                buf = ctypes.create_unicode_buffer(1024)
                if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                    exe_low = buf.value.lower()
                    return ("airteach" in exe_low) or ("python" in exe_low)
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    else:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


class SingleInstanceGuard:
    """
    Single-instance coordinator using `%LOCALAPPDATA%\\AirTeachAI\\locks\\instance.lock` + loopback IPC:
    - Automatically cleans up stale lockfiles when a previous PID has died.
    - When a real instance is already running, sends `ACTIVATE` so the existing window calls
      `showNormal()`, `raise_()`, and `activateWindow()` (never fails mysteriously).
    """

    def __init__(self, lock_path: Optional[Path] = None) -> None:
        self.lock_path = lock_path or (get_user_data_dir() / "locks" / "instance.lock")
        self._server_sock: Optional[socket.socket] = None
        self._listener_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._on_activate: Optional[Callable[[], None]] = None
        self._on_e2e_command: Optional[Callable[[str], str]] = None
        self._acquired = False
        self.port: int = 0

    def set_activate_callback(self, callback: Optional[Callable[[], None]]) -> None:
        self._on_activate = callback

    def set_e2e_command_callback(self, callback: Optional[Callable[[str], str]]) -> None:
        self._on_e2e_command = callback

    def try_acquire_or_activate_existing(self) -> bool:
        """
        Return `True` if this process owns the single-instance lock and should start normally.
        Return `False` if an active AirTeach AI instance is already running and was signaled to activate.
        """
        if is_headless_or_automated_env():
            return True

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                data: Dict[str, Any] = json.loads(self.lock_path.read_text(encoding="utf-8"))
                old_pid = int(data.get("pid") or 0)
                old_port = int(data.get("port") or 0)
            except Exception:
                old_pid, old_port = 0, 0

            if _is_airteach_pid_alive(old_pid) and old_port > 0:
                if self._notify_existing_instance(old_port, old_pid):
                    get_app_logger("instance").info(
                        "Activated existing AirTeach AI instance (pid=%d, port=%d).", old_pid, old_port
                    )
                    return False
            # Stale lock (old PID dead or unreachable dead socket) -> clean up automatically
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError as exc:
                get_app_logger("instance").warning("Failed removing stale lock %s: %s", self.lock_path, exc)

        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(4)
            srv.settimeout(0.5)
            self._server_sock = srv
            self.port = int(srv.getsockname()[1])

            payload = {
                "pid": os.getpid(),
                "port": self.port,
                "started_at": datetime.now().isoformat(),
            }
            self.lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._acquired = True
            self._stop_event.clear()
            self._listener_thread = threading.Thread(
                target=self._accept_loop,
                name="AirTeachSingleInstanceIPC",
                daemon=True,
            )
            self._listener_thread.start()
        except OSError as exc:
            get_app_logger("instance").warning("SingleInstanceGuard bind warning (continuing): %s", exc)
        return True

    @staticmethod
    def _notify_existing_instance(port: int, pid: int) -> bool:
        if sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.user32.AllowSetForegroundWindow(int(pid))
            except Exception:
                pass
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=1.2) as conn:
                conn.sendall(b"ACTIVATE\n")
                resp = conn.recv(32)
                return b"OK" in resp
        except OSError:
            return False

    def _accept_loop(self) -> None:
        srv = self._server_sock
        while not self._stop_event.is_set() and srv is not None:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                try:
                    conn.settimeout(2.0)
                    raw_bytes = conn.recv(4096)
                    text = raw_bytes.decode("utf-8", errors="replace").strip()
                    if text == "ACTIVATE" or text.startswith("ACTIVATE"):
                        conn.sendall(b"OK\n")
                        cb = self._on_activate
                        if cb is not None:
                            cb()
                    elif (
                        os.environ.get("AIRTEACH_E2E_IPC") == "1"
                        and self._on_e2e_command is not None
                        and text
                    ):
                        reply = self._on_e2e_command(text)
                        conn.sendall((reply + "\n").encode("utf-8"))
                except Exception as exc:
                    get_app_logger("instance").debug("IPC client handling note: %s", exc)

    def release(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._listener_thread is not None and self._listener_thread.is_alive():
            if self._listener_thread is not threading.current_thread():
                self._listener_thread.join(timeout=0.8)
        self._listener_thread = None
        if self._acquired:
            self._acquired = False
            try:
                if self.lock_path.exists():
                    data = json.loads(self.lock_path.read_text(encoding="utf-8"))
                    if int(data.get("pid") or 0) == os.getpid():
                        self.lock_path.unlink(missing_ok=True)
            except Exception:
                try:
                    self.lock_path.unlink(missing_ok=True)
                except OSError:
                    pass


def set_windows_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """Ensure Windows Taskbar displays AirTeach AI's custom `.ico` instead of generic Python icon."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        return True
    except Exception as exc:
        get_app_logger("app_paths").warning("SetCurrentProcessExplicitAppUserModelID failed: %s", exc)
        return False


def ensure_concurrent_futures_eager() -> None:
    """
    Ensure `ThreadPoolExecutor` and `ProcessPoolExecutor` are eagerly bound onto
    `concurrent.futures` before MediaPipe `SerialDispatcher` creates worker pools.
    """
    import concurrent.futures
    from concurrent.futures.process import ProcessPoolExecutor as _RealProcessPoolExecutor
    from concurrent.futures.thread import ThreadPoolExecutor as _RealThreadPoolExecutor

    concurrent.futures.ThreadPoolExecutor = _RealThreadPoolExecutor
    concurrent.futures.ProcessPoolExecutor = _RealProcessPoolExecutor
