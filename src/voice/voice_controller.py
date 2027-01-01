#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified 3-Tier Offline Vietnamese Voice Controller (`src/voice/voice_controller.py`).

Connects:
- Tier 1 (`LocalWakeWordDetector`): 24/7 `<5%` CPU wake word + Push-to-Talk + Gesture Mic Tap.
- Tier 2 (`ClassroomVadAsrEngine`): Soft wake chime, adaptive 6-8s listening window,
  Silero VAD, offline Vietnamese Zipformer ASR, and resilient mic disconnect recovery.
- Tier 3 (`VoiceCommandExecutor`): Lecture-vs-Command Gate (`SILENT_DROP`) + `<50ms` instant
  commands + Local LLM / deterministic offline multi-step executor.

All audio capture, VAD, ASR, and multi-step execution run off the Qt Main Thread and communicate
strictly via Qt Signals (`wake_state_changed`, `transcript_recognized`, `command_executed`,
`device_notice`).
"""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal

from src.voice.command_executor import ExecutionOutcome, VoiceCommandExecutor
from src.voice.vad_asr import AsrTranscriptionResult, ClassroomVadAsrEngine
from src.voice.wake_word import LocalWakeWordDetector, VoiceWakeState

try:
    from cv_engine.app_paths import get_app_logger

    _LOGGER = get_app_logger("voice.controller")
except Exception:
    _LOGGER = logging.getLogger("airteach.voice.controller")


class ThreeTierVoiceController(QObject):
    """
    Qt-integrated controller orchestrating Tier 1 + Tier 2 + Tier 3 on background threads.

    Signals:
    - `wake_state_changed(str)`: `"SLEEPING"` or `"AWAKE"` (UI indicator state).
    - `transcript_recognized(str)`: Recognized command utterance (never spams lecture text!).
    - `command_executed(dict, str)`: Emits `(command_dict, teacher_feedback_vi)` for every executed step.
    - `device_notice(str)`: Calm Vietnamese microphone disconnect / reconnect notice.
    """

    wake_state_changed = Signal(str)
    transcript_recognized = Signal(str)
    command_executed = Signal(dict, str)
    device_notice = Signal(str)

    def __init__(
        self,
        *,
        command_dispatcher: Optional[Callable[[Dict[str, Any]], Any]] = None,
        local_llm_base_url: str = "http://127.0.0.1:8080/v1",
        enable_local_llm: bool = True,
        enable_chime: bool = True,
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
        )
        self.tier3_executor = VoiceCommandExecutor(
            command_dispatcher=command_dispatcher,
            local_llm_base_url=local_llm_base_url,
            enable_local_llm=enable_local_llm,
        )

    @property
    def wake_state(self) -> VoiceWakeState:
        return self.tier1_wake.state

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def set_command_dispatcher(self, dispatcher: Optional[Callable[[Dict[str, Any]], Any]]) -> None:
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
        """Dedicated background worker thread keeping Tier-3 execution off the Qt Main Thread."""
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
                _LOGGER.warning("Voice background worker error: %s", exc)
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

    def stop(self, timeout_sec: float = 2.5) -> None:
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

    def process_transcript(
        self,
        text: str,
        *,
        wake_triggered: bool,
        confidence: float = 0.95,
    ) -> ExecutionOutcome:
        """
        Process a recognized speech transcript through Tier 1 -> Tier 3.

        - If `wake_triggered=False` and Tier 1 is `SLEEPING` without a valid wake phrase
          (`AirTeach ơi` / `Trợ lý ơi`), drops silently with ZERO signals emitted!
        - If awake or wake phrase present, emits `transcript_recognized` and `command_executed`
          for each valid executed step, then returns cleanly to cooldown/sleeping.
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
                # Teacher said only "AirTeach ơi" -> open Tier-2 listening window!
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

        self.transcript_recognized.emit(command_text)
        for cmd in outcome.commands:
            self.command_executed.emit(cmd, outcome.ui_feedback_vi)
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

        self.transcript_recognized.emit(raw)
        for cmd in outcome.commands:
            self.command_executed.emit(cmd, outcome.ui_feedback_vi)
        return outcome
