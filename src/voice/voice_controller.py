#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified 3-Tier Offline Vietnamese Voice Controller & Strict Main-Thread CommandDispatcher
(`src/voice/voice_controller.py`).

Connects:
- Tier 1 (`LocalWakeWordDetector`): 24/7 `<5%` CPU wake word + Push-to-Talk + Gesture Mic Tap.
- Tier 2 (`ClassroomVadAsrEngine`): Soft wake chime, adaptive 6-8s listening window,
  Silero VAD, offline Vietnamese Zipformer ASR, and resilient mic disconnect recovery.
- Tier 3 (`VoiceCommandExecutor`): Lecture-vs-Command Gate (`SILENT_DROP`) + `<50ms` instant
  commands + Local LLM / deterministic offline multi-step executor.
- Main-Thread `CommandDispatcher(QObject)`: Enforces the Strict Main-Thread UI Rule —
  background threads NEVER touch `QWidget`, `QPixmap`, `QOpenGLWidget`, or UI callbacks;
  every parsed command batch is marshaled as an immutable `FrozenVoiceCommandBatch`
  exclusively over `QtCore.Signal` with `Qt.ConnectionType.QueuedConnection` and executed
  inside an isolated fault-tolerant Main-Thread boundary.
"""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import QApplication

from src.voice.command_executor import (
    ExecutionOutcome,
    FrozenVoiceCommand,
    FrozenVoiceCommandBatch,
    VoiceCommandExecutor,
)
from src.voice.vad_asr import AsrTranscriptionResult, ClassroomVadAsrEngine
from src.voice.wake_word import LocalWakeWordDetector, VoiceWakeState

try:
    from cv_engine.app_paths import get_app_logger, notify_isolated_runtime_error

    _LOGGER = get_app_logger("voice.controller")
except Exception:
    _LOGGER = logging.getLogger("airteach.voice.controller")

    def notify_isolated_runtime_error(toast_vi: str, detail: str, exc: Optional[BaseException] = None) -> None:
        _LOGGER.error("%s: %s", detail, exc, exc_info=exc is not None)


class CommandDispatcher(QObject):
    """
    Single authoritative Main-Thread UI Command Dispatcher.

    - Guarantees 100% of UI / Canvas / 3D Viewport mutations execute on the Qt Main UI Thread
      via `Qt.ConnectionType.QueuedConnection`.
    - Accepts immutable `FrozenVoiceCommandBatch` objects from background threads (`Voice`,
      `Audio`, `LLM`, or keyboard worker).
    - Isolates any runtime command exception: records full traceback into `crash.log` & `app.log`
      and emits a gentle Vietnamese toast (`error_isolated`) — NEVER allowing a bad command
      to crash the application.
    """

    _batch_marshaled = Signal(object)
    batch_completed = Signal(list, str)
    error_isolated = Signal(str)

    def __init__(
        self,
        *,
        ui_handler: Callable[[Dict[str, Any]], Dict[str, Any]],
        on_feedback_toast: Optional[Callable[[str], None]] = None,
        on_error_toast: Optional[Callable[[str], None]] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._ui_handler = ui_handler
        self._on_feedback_toast = on_feedback_toast
        self._on_error_toast = on_error_toast
        self._batch_marshaled.connect(
            self._execute_batch_on_main_thread,
            Qt.ConnectionType.QueuedConnection,
        )

    def is_on_main_thread(self) -> bool:
        app = QApplication.instance()
        target_thread = app.thread() if app is not None else self.thread()
        return QThread.currentThread() == target_thread

    def enqueue_batch(self, batch: FrozenVoiceCommandBatch) -> None:
        """
        Execute an immutable command batch strictly on the Qt Main UI Thread.
        - If invoked from a background thread, marshals via `_batch_marshaled` (`QueuedConnection`).
        - If already delivered onto the Main UI Thread via `QueuedConnection` (e.g. from
          `ThreeTierVoiceController.command_batch_ready`), runs immediately in 1 event-loop hop.
        """
        if not isinstance(batch, FrozenVoiceCommandBatch):
            return
        if self.is_on_main_thread():
            self._run_batch_isolated(batch)
        else:
            self._batch_marshaled.emit(batch)

    def dispatch_now_or_queue(
        self,
        commands: Sequence[Dict[str, Any]],
        *,
        feedback_vi: str = "",
        transcript: str = "",
        source: str = "ui",
    ) -> List[Dict[str, Any]]:
        """
        If already on the Qt Main UI Thread (e.g. dock button click), execute safely in-place
        inside the isolated error boundary; if called from ANY background thread, queue via
        `Qt.ConnectionType.QueuedConnection` without touching Qt widgets on the caller thread.
        """
        frozen_cmds = tuple(FrozenVoiceCommand.from_dict(dict(c)) for c in commands if isinstance(c, dict))
        batch = FrozenVoiceCommandBatch(
            commands=frozen_cmds,
            feedback_vi=str(feedback_vi or ""),
            transcript=str(transcript or ""),
            source=str(source or "ui"),
        )
        if self.is_on_main_thread():
            return self._run_batch_isolated(batch)
        self._batch_marshaled.emit(batch)
        return [{"ok": True, "queued_to_main_thread": True, "action": fc.action} for fc in frozen_cmds]

    def __call__(self, cmd_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Callable adapter: never executes UI mutations off the Main Thread even if called directly."""
        res_list = self.dispatch_now_or_queue([cmd_dict], source="callable")
        return res_list[0] if res_list else {"ok": False, "action": str(cmd_dict.get("action", ""))}

    def _execute_batch_on_main_thread(self, batch_obj: object) -> None:
        if not isinstance(batch_obj, FrozenVoiceCommandBatch):
            return
        self._run_batch_isolated(batch_obj)

    def _run_batch_isolated(self, batch: FrozenVoiceCommandBatch) -> List[Dict[str, Any]]:
        if not self.is_on_main_thread():
            # Defense-in-depth: re-queue if thread affinity ever mismatches
            self._batch_marshaled.emit(batch)
            return [{"ok": True, "queued_to_main_thread": True, "action": fc.action} for fc in batch.commands]

        results: List[Dict[str, Any]] = []
        had_exception = False
        for frozen_cmd in batch.commands:
            cmd = frozen_cmd.to_dict()
            try:
                res = self._ui_handler(cmd)
                if isinstance(res, dict):
                    results.append(res)
                else:
                    results.append({"ok": True, "action": frozen_cmd.action, "result": res})
            except Exception as exc:
                had_exception = True
                toast_msg = "Không thể thực hiện thao tác vẽ hình vừa rồi. Ứng dụng vẫn hoạt động an toàn."
                notify_isolated_runtime_error(
                    toast_msg,
                    f"CommandDispatcher isolated error while executing {frozen_cmd.action} ({frozen_cmd.params_json})",
                    exc=exc,
                )
                self.error_isolated.emit(toast_msg)
                if self._on_error_toast is not None:
                    try:
                        self._on_error_toast(toast_msg)
                    except Exception as toast_exc:
                        _LOGGER.warning("Error toast display warning: %s", toast_exc)
                results.append({"ok": False, "action": frozen_cmd.action, "error": str(exc)})

        if not had_exception and batch.feedback_vi and self._on_feedback_toast is not None:
            try:
                self._on_feedback_toast(batch.feedback_vi)
            except Exception as fb_exc:
                _LOGGER.warning("Feedback toast display warning: %s", fb_exc)

        self.batch_completed.emit(results, batch.feedback_vi)
        return results


class ThreeTierVoiceController(QObject):
    """
    Qt-integrated controller orchestrating Tier 1 + Tier 2 + Tier 3 on background threads.

    Signals:
    - `wake_state_changed(str)`: `"SLEEPING"` or `"AWAKE"` (UI indicator state).
    - `transcript_recognized(str)`: Recognized command utterance (never spams lecture text!).
    - `command_executed(dict, str)`: Emits `(command_dict, teacher_feedback_vi)` for every parsed step.
    - `command_batch_ready(object)`: Emits immutable `FrozenVoiceCommandBatch` for `CommandDispatcher`
      via `Qt.ConnectionType.QueuedConnection`.
    - `device_notice(str)`: Calm Vietnamese microphone disconnect / reconnect notice.
    """

    wake_state_changed = Signal(str)
    transcript_recognized = Signal(str)
    command_executed = Signal(dict, str)
    command_batch_ready = Signal(object)
    device_notice = Signal(str)

    def __init__(
        self,
        *,
        command_dispatcher: Optional[Callable[[Dict[str, Any]], Any]] = None,
        main_thread_dispatcher: Optional[CommandDispatcher] = None,
        local_llm_base_url: str = "http://127.0.0.1:8080/v1",
        enable_local_llm: bool = True,
        enable_chime: bool = True,
        defer_asr_load: bool = False,
        kws_model_dir: Optional[Path] = None,
        vad_model_path: Optional[Path] = None,
        asr_model_dir: Optional[Path] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._task_queue: "queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]" = queue.Queue(maxsize=64)
        self._worker_thread: Optional[threading.Thread] = None
        self._last_ui_wake_state: str = "SLEEPING"
        self._main_dispatcher: Optional[CommandDispatcher] = None

        # If caller supplied a `CommandDispatcher` (QObject), wire via strict QueuedConnection
        # and keep `VoiceCommandExecutor.command_dispatcher=None` so worker threads NEVER call UI!
        if isinstance(command_dispatcher, CommandDispatcher) and main_thread_dispatcher is None:
            main_thread_dispatcher = command_dispatcher
            executor_cb = None
        else:
            executor_cb = command_dispatcher

        self.tier1_wake = LocalWakeWordDetector(
            kws_model_dir=kws_model_dir,
            on_state_change=self._handle_wake_state_change,
        )
        self.tier2_vad_asr = ClassroomVadAsrEngine(
            vad_model_path=vad_model_path,
            asr_model_dir=asr_model_dir,
            on_audio_chunk=self._on_background_audio_chunk,
            on_transcript=self._on_background_asr_result,
            on_device_notice=self._on_device_notice,
            enable_chime=enable_chime,
            defer_asr_load=defer_asr_load,
        )
        self.tier3_executor = VoiceCommandExecutor(
            command_dispatcher=executor_cb,
            local_llm_base_url=local_llm_base_url,
            enable_local_llm=enable_local_llm,
        )
        if main_thread_dispatcher is not None:
            self.bind_main_thread_dispatcher(main_thread_dispatcher)

    def bind_main_thread_dispatcher(self, dispatcher: CommandDispatcher) -> None:
        """Bind `CommandDispatcher` strictly via `Qt.ConnectionType.QueuedConnection`."""
        self._main_dispatcher = dispatcher
        self.tier3_executor.set_dispatcher(None)
        self.command_batch_ready.connect(
            dispatcher.enqueue_batch,
            Qt.ConnectionType.QueuedConnection,
        )

    @property
    def wake_state(self) -> VoiceWakeState:
        return self.tier1_wake.state

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def set_command_dispatcher(self, dispatcher: Optional[Callable[[Dict[str, Any]], Any]]) -> None:
        if isinstance(dispatcher, CommandDispatcher):
            self.bind_main_thread_dispatcher(dispatcher)
        else:
            self.tier3_executor.set_dispatcher(dispatcher)

    def _emit_ui_wake_state(self, state: VoiceWakeState) -> None:
        ui_state = "AWAKE" if state == VoiceWakeState.AWAKE else "SLEEPING"
        with self._lock:
            if ui_state == self._last_ui_wake_state:
                return
            self._last_ui_wake_state = ui_state
        self.wake_state_changed.emit(ui_state)

    def _handle_wake_state_change(self, new_state: VoiceWakeState) -> None:
        self._emit_ui_wake_state(new_state)
        if new_state != VoiceWakeState.AWAKE and self.tier2_vad_asr.is_listening:
            self.tier2_vad_asr.cancel_listening_window()

    def _on_device_notice(self, message_vi: str) -> None:
        if message_vi:
            self.device_notice.emit(message_vi)

    def _on_background_audio_chunk(self, chunk: np.ndarray, sample_rate: int) -> None:
        """Runs on capture thread: feeds Tier 1 KWS while sleeping, extends Tier 2 while speaking."""
        wake_ev = self.tier1_wake.feed_audio_chunk(chunk, sample_rate=sample_rate)
        if wake_ev.triggered and not self.tier2_vad_asr.is_listening:
            self.tier2_vad_asr.begin_listening_window()

    def _on_background_asr_result(self, asr_result: AsrTranscriptionResult) -> None:
        """Runs on capture thread when Tier-2 finishes capturing teacher utterance."""
        if not asr_result.text.strip():
            self.tier1_wake.enter_cooldown()
            return
        try:
            self._task_queue.put_nowait(
                (
                    "transcript",
                    {
                        "text": asr_result.text,
                        "wake_triggered": True,
                        "confidence": asr_result.confidence,
                    },
                )
            )
        except queue.Full:
            _LOGGER.warning("Voice worker queue full; dropping stale transcript.")

    def _worker_loop(self) -> None:
        """Dedicated background worker thread keeping Tier-3 parsing/LLM off the Qt Main Thread."""
        while not self._stop_event.is_set():
            try:
                item = self._task_queue.get(timeout=0.25)
            except queue.Empty:
                self.tier1_wake.poll_state()
                continue

            if item is None:
                break

            kind, payload = item
            try:
                if kind == "transcript":
                    self.process_transcript(
                        str(payload.get("text", "")),
                        wake_triggered=bool(payload.get("wake_triggered", False)),
                        confidence=float(payload.get("confidence", 0.95)),
                    )
                elif kind == "text_command":
                    self.process_text_command(
                        str(payload.get("text", "")),
                        from_keyboard=bool(payload.get("from_keyboard", True)),
                    )
            except Exception as exc:
                notify_isolated_runtime_error(
                    "Trợ lý giọng nói tạm bỏ qua câu lệnh lỗi để bảo vệ ứng dụng.",
                    f"Voice background worker error on kind={kind}",
                    exc=exc,
                )
            finally:
                self._task_queue.task_done()

    def start(self, *, enable_microphone: bool = True) -> bool:
        """Start background voice worker thread and (optionally) resilient mic capture."""
        with self._lock:
            if self._running:
                return True
            self._stop_event.clear()
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="AirTeachVoiceWorker",
                daemon=True,
            )
            self._worker_thread.start()

        if enable_microphone:
            self.tier2_vad_asr.start_capture()
        return True

    def stop(self, timeout_sec: float = 2.0) -> None:
        """Guarantee clean teardown of audio streams and worker threads."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            worker = self._worker_thread
            self._worker_thread = None

        self.tier2_vad_asr.stop_capture(timeout_sec=timeout_sec)
        self.tier1_wake.sleep_now()

        try:
            self._task_queue.put_nowait(None)
        except queue.Full:
            _LOGGER.debug("Voice queue full during shutdown; proceeding to thread join.")

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=timeout_sec)

    def trigger_push_to_talk(self) -> None:
        """Auxiliary wake trigger: keyboard Push-to-Talk shortcut."""
        self.tier1_wake.trigger_push_to_talk()
        self.tier2_vad_asr.begin_listening_window()

    def trigger_gesture_mic_tap(self) -> None:
        """Auxiliary wake trigger: teacher hand tapping the on-screen Mic icon."""
        self.tier1_wake.trigger_gesture_mic_tap()
        self.tier2_vad_asr.begin_listening_window()

    def enqueue_text_command(self, text: str, *, from_keyboard: bool = True) -> bool:
        """Submit a command to the background worker thread (non-blocking for Main UI Thread)."""
        if not self.is_running:
            self.start(enable_microphone=False)
        try:
            self._task_queue.put_nowait(
                ("text_command", {"text": text, "from_keyboard": bool(from_keyboard)})
            )
            return True
        except queue.Full:
            _LOGGER.warning("Voice command queue full; cannot enqueue command.")
            return False

    def _emit_immutable_command_signals(
        self,
        transcript_text: str,
        outcome: ExecutionOutcome,
        *,
        source: str,
    ) -> None:
        frozen_cmds = tuple(FrozenVoiceCommand.from_dict(cmd) for cmd in outcome.commands)
        batch = FrozenVoiceCommandBatch(
            commands=frozen_cmds,
            feedback_vi=str(outcome.ui_feedback_vi or ""),
            transcript=str(transcript_text or ""),
            source=source,
        )
        self.transcript_recognized.emit(str(transcript_text or ""))
        self.command_batch_ready.emit(batch)
        for fc in frozen_cmds:
            self.command_executed.emit(fc.to_dict(), str(outcome.ui_feedback_vi or ""))

    def process_transcript(
        self,
        text: str,
        *,
        wake_triggered: bool,
        confidence: float = 0.95,
    ) -> ExecutionOutcome:
        """
        Process a recognized speech transcript through Tier 1 -> Tier 3.
        Emits immutable command payloads strictly via Qt signals (`command_batch_ready` &
        `command_executed`) without ever touching Qt Widgets on background threads.
        """
        raw = (text or "").strip()
        effective_wake = bool(wake_triggered)
        command_text = raw

        if not effective_wake:
            wake_ev = self.tier1_wake.check_transcript_for_wake(raw)
            if not wake_ev.triggered:
                return ExecutionOutcome(
                    decision="SILENT_DROP",
                    dropped_silently=True,
                    commands=[],
                    executed_results=[],
                    ui_feedback_vi="",
                    show_error=False,
                    latency_ms=0.0,
                    used_local_llm=False,
                    reason="tier1_sleeping_no_wake_word",
                )
            effective_wake = True
            command_text = wake_ev.remaining_text
            if not command_text:
                self.tier2_vad_asr.begin_listening_window()
                return ExecutionOutcome(
                    decision="SILENT_DROP",
                    dropped_silently=True,
                    commands=[],
                    executed_results=[],
                    ui_feedback_vi="",
                    show_error=False,
                    latency_ms=0.0,
                    used_local_llm=False,
                    reason="wake_only_listening_opened",
                )

        outcome = self.tier3_executor.execute(
            command_text,
            wake_triggered=effective_wake,
            asr_confidence=float(confidence),
            from_keyboard=False,
        )

        if outcome.dropped_silently:
            self.tier1_wake.enter_cooldown()
            return outcome

        self._emit_immutable_command_signals(command_text, outcome, source="voice")
        self.tier1_wake.enter_cooldown()
        return outcome

    def process_text_command(
        self,
        text: str,
        *,
        from_keyboard: bool = False,
    ) -> ExecutionOutcome:
        """
        Process a text command.
        - `from_keyboard=True`: bypasses Tier-1 wake word safely for quiet classroom typing.
        - `from_keyboard=False`: enforces Tier-1 wake word gating identical to live voice.
        """
        raw = (text or "").strip()
        if not from_keyboard:
            return self.process_transcript(raw, wake_triggered=False, confidence=0.98)

        outcome = self.tier3_executor.execute(
            raw,
            wake_triggered=True,
            asr_confidence=1.0,
            from_keyboard=True,
        )
        if outcome.dropped_silently:
            return outcome

        self._emit_immutable_command_signals(raw, outcome, source="keyboard")
        return outcome
