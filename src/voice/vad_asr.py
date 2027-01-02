#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tier 2 — Classroom Voice Activity Detection (Silero) + Offline Vietnamese ASR (`src/voice/vad_asr.py`).

Features:
- Soft classroom wake chime (`play_soft_chime`) using a gentle 880Hz -> 1174.66Hz sine
  envelope played asynchronously via `sounddevice` (zero main-thread blocking).
- Dynamic 6.0–8.0s active listening window that automatically extends while the teacher
  continues speaking and finalizes smoothly after trailing silence.
- Real `silero-vad` powered by `sherpa_onnx.VoiceActivityDetector` (or `onnxruntime` on
  `silero_vad.onnx`), with a classroom-calibrated spectral-flux + adaptive noise-floor
  fallback when `silero_vad.onnx` has not yet been downloaded.
- Real `sherpa-onnx` Vietnamese Zipformer (`OnlineRecognizer` / `OfflineRecognizer`)
  reporting exact wall-clock inference latency in milliseconds (`<300ms` target).
- Resilient microphone capture & hot-swap auto-reconnection: unplugging a USB mic or
  encountering `PortAudioError` NEVER crashes the app, emits a calm Vietnamese teacher
  notice, and retries cleanly in the background.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from cv_engine.app_paths import get_app_logger, get_model_search_dirs, get_user_models_dir, resource_path

    _LOGGER = get_app_logger("voice.vad_asr")
except Exception:
    _LOGGER = logging.getLogger("airteach.voice.vad_asr")

    def get_user_models_dir() -> Path:
        return Path.home() / "AppData" / "Local" / "AirTeachAI" / "models"

    def resource_path(relative_path: str | Path) -> Path:
        return Path(relative_path)

    def get_model_search_dirs() -> List[Path]:
        return [get_user_models_dir(), resource_path("models")]


try:
    import sounddevice as sd  # type: ignore

    HAS_SOUNDDEVICE = True
except Exception as _exc:
    sd = None  # type: ignore[assignment]
    HAS_SOUNDDEVICE = False
    _LOGGER.warning("sounddevice unavailable: %s", _exc)

try:
    import sherpa_onnx  # type: ignore

    HAS_SHERPA_ONNX = True
except Exception as _exc:
    sherpa_onnx = None  # type: ignore[assignment]
    HAS_SHERPA_ONNX = False
    _LOGGER.warning("sherpa_onnx unavailable: %s", _exc)

try:
    import onnxruntime as ort  # type: ignore

    HAS_ONNXRUNTIME = True
except Exception as _exc:
    ort = None  # type: ignore[assignment]
    HAS_ONNXRUNTIME = False
    _LOGGER.warning("onnxruntime unavailable: %s", _exc)


# Clean, warm Vietnamese notices for classroom teachers (zero technical jargon)
MIC_DISCONNECT_NOTICE_VI = (
    "Micro tạm thời bị ngắt kết nối. Thầy/cô kiểm tra dây cắm, ứng dụng sẽ tự kết nối lại."
)
MIC_RECONNECTED_NOTICE_VI = (
    "Đã kết nối lại micro thành công. Trợ lý giọng nói đã sẵn sàng lắng nghe."
)
MIC_NOT_FOUND_NOTICE_VI = (
    "Chưa tìm thấy micro trên máy tính. Thầy/cô vẫn có thể nhập lệnh nhanh bằng bàn phím."
)


@dataclass(frozen=True)
class VadFrameResult:
    """Voice activity decision for a single 16 kHz audio frame."""

    is_speech: bool
    probability: float
    rms: float
    noise_floor: float
    backend: str


@dataclass(frozen=True)
class AsrTranscriptionResult:
    """Offline Vietnamese speech recognition output with measured latency."""

    text: str
    confidence: float
    latency_ms: float
    backend: str
    is_final: bool = True
    duration_ms: float = 0.0


@dataclass(frozen=True)
class ListeningWindowSnapshot:
    """Current state of the 6.0-8.0s adaptive classroom listening window."""

    active: bool
    elapsed_sec: float
    window_sec: float
    extended_count: int
    speech_detected: bool
    buffered_duration_sec: float


def synthesize_soft_chime(sample_rate: int = 24000) -> np.ndarray:
    """
    Generate a gentle two-note classroom chime (880 Hz -> 1174.66 Hz, ~220ms total)
    with smooth raised-cosine envelope so it sounds calm and non-intrusive.
    """
    sr = max(8000, int(sample_rate))
    t1 = np.linspace(0.0, 0.095, int(sr * 0.095), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0.0, 0.135, int(sr * 0.135), endpoint=False, dtype=np.float32)

    env1 = np.sin(np.pi * t1 / 0.095).astype(np.float32) ** 1.4
    env2 = (np.sin(np.pi * np.minimum(t2 / 0.03, 1.0) * 0.5) * np.exp(-t2 * 14.0)).astype(np.float32)

    note1 = 0.13 * env1 * np.sin(2.0 * math.pi * 880.0 * t1).astype(np.float32)
    note2 = 0.14 * env2 * np.sin(2.0 * math.pi * 1174.66 * t2).astype(np.float32)
    gap = np.zeros(int(sr * 0.015), dtype=np.float32)
    return np.concatenate([note1, gap, note2]).astype(np.float32)


def play_soft_chime(sample_rate: int = 24000, *, blocking: bool = False) -> bool:
    """
    Play the soft wake chime without blocking the UI thread.
    Returns True if playback was dispatched (or synthesized cleanly when audio device exists).
    """
    waveform = synthesize_soft_chime(sample_rate=sample_rate)
    if not HAS_SOUNDDEVICE or sd is None:
        return False

    def _play_worker() -> None:
        try:
            sd.play(waveform, samplerate=sample_rate, blocking=True)
        except Exception as exc:
            _LOGGER.debug("Soft chime playback skipped (no audio output or headless): %s", exc)

    if blocking:
        _play_worker()
        return True

    t = threading.Thread(target=_play_worker, name="AirTeachSoftChime", daemon=True)
    t.start()
    return True


def _locate_silero_vad_model(explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Find `silero_vad.onnx` or `silero_vad.int8.onnx` across user and bundled directories."""
    candidates: List[Path] = []
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p
        if p.is_dir():
            candidates.extend([p / "silero_vad.onnx", p / "silero_vad.int8.onnx"])

    for base in get_model_search_dirs():
        if base and base.exists():
            candidates.extend(
                [
                    base / "silero_vad.onnx",
                    base / "silero_vad.int8.onnx",
                    base / "vad" / "silero_vad.onnx",
                ]
            )

    for c in candidates:
        if c.exists() and c.is_file() and c.stat().st_size > 10_000:
            return c
    return None


def _locate_vietnamese_asr_dir(explicit_dir: Optional[Path] = None) -> Optional[Tuple[Path, Path, Path, Path, bool]]:
    """
    Locate installed sherpa-onnx Vietnamese Zipformer files (`encoder`, `decoder`, `joiner`, `tokens`).
    Returns `(encoder, decoder, joiner, tokens, is_streaming)`.
    """
    roots: List[Path] = []
    if explicit_dir is not None:
        roots.append(Path(explicit_dir))
    for cand_dir in get_model_search_dirs():
        if cand_dir not in roots:
            roots.append(cand_dir)

    for root in roots:
        if not root or not root.exists():
            continue
        subdirs = [
            p
            for p in sorted(root.iterdir())
            if p.is_dir()
            and "kws" not in p.name.lower()
            and "keyword" not in p.name.lower()
            and ("zipformer" in p.name.lower() or "vi" in p.name.lower())
        ]
        # Prefer explicit Vietnamese ASR folders ahead of generic Zipformer folders.
        subdirs.sort(key=lambda p: (0 if ("-vi" in p.name.lower() or "_vi" in p.name.lower() or "viet" in p.name.lower()) else 1, p.name.lower()))
        dirs = ([root] if "kws" not in root.name.lower() and "keyword" not in root.name.lower() else []) + subdirs
        for folder in dirs:
            tokens = folder / "tokens.txt"
            if not tokens.exists():
                continue
            encoders = sorted(folder.glob("encoder*.onnx"))
            decoders = sorted(folder.glob("decoder*.onnx"))
            joiners = sorted(folder.glob("joiner*.onnx"))
            if not (encoders and decoders and joiners):
                continue
            # Extra safety: skip KWS bundles even if renamed (they contain keywords*.txt).
            if explicit_dir is None and (folder / "keywords.txt").exists():
                continue
            enc = next((p for p in encoders if "int8" in p.name.lower()), encoders[0])
            dec = next((p for p in decoders if "int8" in p.name.lower()), decoders[0])
            joi = next((p for p in joiners if "int8" in p.name.lower()), joiners[0])
            is_streaming = "streaming" in folder.name.lower() or "online" in folder.name.lower()
            return (enc, dec, joi, tokens, is_streaming)
    return None


class ClassroomSileroVad:
    """
    Classroom-grade Voice Activity Detector:
    1. Real `sherpa_onnx.VoiceActivityDetector` with `silero_vad.onnx` when installed.
    2. Direct `onnxruntime.InferenceSession` on `silero_vad.onnx` as secondary neural path.
    3. Calibrated voice-band (300-3400 Hz) spectral-flux + adaptive noise-floor fallback
       so offline classroom speech endpointing still works cleanly before model download.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.50,
        min_silence_duration: float = 0.45,
        min_speech_duration: float = 0.18,
        model_path: Optional[Path] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.min_silence_duration = float(min_silence_duration)
        self.min_speech_duration = float(min_speech_duration)

        self._sherpa_vad = None
        self._ort_session = None
        self._ort_state: Optional[np.ndarray] = None
        self._backend: str = "spectral-adaptive"

        # Adaptive noise floor state for calibrated fallback
        self._noise_floor: float = 0.008
        self._prev_band_spec: Optional[np.ndarray] = None

        self._init_neural_vad(model_path)

    def _init_neural_vad(self, explicit_path: Optional[Path]) -> None:
        model_file = _locate_silero_vad_model(explicit_path)
        if model_file is None:
            _LOGGER.info("silero_vad.onnx not installed yet; using calibrated classroom spectral VAD.")
            return

        if HAS_SHERPA_ONNX and sherpa_onnx is not None:
            try:
                silero_cfg = sherpa_onnx.SileroVadModelConfig(
                    model=str(model_file),
                    threshold=self.threshold,
                    min_silence_duration=self.min_silence_duration,
                    min_speech_duration=self.min_speech_duration,
                    window_size=512,
                )
                vad_cfg = sherpa_onnx.VadModelConfig(
                    silero_vad=silero_cfg,
                    sample_rate=self.sample_rate,
                    num_threads=1,
                    provider="cpu",
                    debug=False,
                )
                self._sherpa_vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30.0)
                self._backend = "sherpa-silero-vad"
                _LOGGER.info("ClassroomSileroVad loaded via sherpa-onnx from %s", model_file)
                return
            except Exception as exc:
                _LOGGER.warning("sherpa-onnx Silero VAD init failed (%s); trying onnxruntime direct.", exc)

        if HAS_ONNXRUNTIME and ort is not None:
            try:
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 1
                sess_opts.inter_op_num_threads = 1
                self._ort_session = ort.InferenceSession(
                    str(model_file), sess_options=sess_opts, providers=["CPUExecutionProvider"]
                )
                self._ort_state = np.zeros((2, 1, 128), dtype=np.float32)
                self._backend = "onnxruntime-silero-vad"
                _LOGGER.info("ClassroomSileroVad loaded via onnxruntime from %s", model_file)
            except Exception as exc:
                self._ort_session = None
                _LOGGER.warning("onnxruntime Silero VAD init failed (%s); using spectral fallback.", exc)

    @property
    def backend(self) -> str:
        return self._backend

    def reset(self) -> None:
        self._prev_band_spec = None
        self._noise_floor = 0.008
        if self._sherpa_vad is not None:
            try:
                self._sherpa_vad.reset()
            except Exception as exc:
                _LOGGER.debug("Silero VAD reset warning: %s", exc)
        if self._ort_state is not None:
            self._ort_state.fill(0.0)

    def process_chunk(self, pcm_f32: np.ndarray) -> VadFrameResult:
        """Evaluate whether a 16 kHz float32 audio chunk contains teacher speech."""
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return VadFrameResult(False, 0.0, 0.0, self._noise_floor, self._backend)

        rms = float(np.sqrt(np.mean(np.square(arr), dtype=np.float64)))

        if self._sherpa_vad is not None:
            try:
                self._sherpa_vad.accept_waveform(arr.tolist())
                detected = bool(self._sherpa_vad.is_speech_detected())
                prob = 0.92 if detected else min(0.35, rms * 10.0)
                return VadFrameResult(detected, prob, rms, self._noise_floor, self._backend)
            except Exception as exc:
                _LOGGER.warning("sherpa-onnx Silero VAD chunk error: %s", exc)

        if self._ort_session is not None and arr.size >= 512:
            try:
                frame = arr[:512].reshape(1, 512)
                input_names = {inp.name for inp in self._ort_session.get_inputs()}
                feeds = {"input": frame, "sr": np.array(self.sample_rate, dtype=np.int64)}
                if "state" in input_names and self._ort_state is not None:
                    feeds["state"] = self._ort_state
                    outputs = self._ort_session.run(None, feeds)
                    prob = float(np.asarray(outputs[0]).reshape(-1)[0])
                    if len(outputs) > 1:
                        self._ort_state = np.asarray(outputs[1], dtype=np.float32)
                    return VadFrameResult(prob >= self.threshold, prob, rms, self._noise_floor, self._backend)
            except Exception as exc:
                _LOGGER.warning("onnxruntime Silero VAD chunk error: %s", exc)

        # Calibrated classroom spectral-flux + speech-band energy ratio + adaptive noise floor
        window = np.hanning(arr.size).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(arr * window))
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(self.sample_rate))

        speech_mask = (freqs >= 250.0) & (freqs <= 3600.0)
        total_energy = float(np.sum(spectrum * spectrum)) + 1e-12
        speech_band = spectrum[speech_mask]
        speech_energy = float(np.sum(speech_band * speech_band))
        band_ratio = speech_energy / total_energy

        if self._prev_band_spec is not None and self._prev_band_spec.shape == speech_band.shape:
            diff = np.maximum(0.0, speech_band - self._prev_band_spec)
            spectral_flux = float(np.mean(diff)) / (float(np.mean(speech_band)) + 1e-6)
        else:
            spectral_flux = 0.0
        self._prev_band_spec = speech_band.copy()

        # Track steady classroom fan/projector noise slowly upwards, quickly downwards
        if rms < self._noise_floor:
            self._noise_floor = 0.85 * self._noise_floor + 0.15 * max(rms, 0.002)
        elif band_ratio < 0.45:
            self._noise_floor = 0.98 * self._noise_floor + 0.02 * min(rms, 0.08)

        snr_ratio = rms / max(self._noise_floor, 0.003)
        energy_score = min(1.0, max(0.0, (snr_ratio - 1.35) / 3.0))
        band_score = min(1.0, max(0.0, (band_ratio - 0.35) / 0.45))
        flux_bonus = min(0.25, spectral_flux * 0.18)

        prob = min(1.0, max(0.0, 0.65 * energy_score + 0.35 * band_score + flux_bonus))
        is_speech = rms >= max(0.012, self._noise_floor * 1.85) and band_ratio >= 0.42 and prob >= self.threshold
        return VadFrameResult(is_speech, prob, rms, self._noise_floor, self._backend)


class OfflineVietnameseAsr:
    """
    Offline Vietnamese Zipformer ASR powered by `sherpa-onnx` (`<300ms` latency target).
    Automatically loads either streaming (`OnlineRecognizer`) or offline (`OfflineRecognizer`)
    Vietnamese transducer models when installed in `%APPDATA%/AirTeachAI/models`.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        model_dir: Optional[Path] = None,
        num_threads: int = 2,
        defer_load: bool = False,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_threads = max(1, int(num_threads))
        self._explicit_model_dir = model_dir
        self._load_lock = threading.RLock()
        self._load_attempted: bool = False
        self._online_recognizer = None
        self._offline_recognizer = None
        self._backend: str = "model-not-installed"
        self._model_dir: Optional[Path] = None

        if not defer_load:
            self.ensure_loaded()

    def ensure_loaded(self) -> bool:
        with self._load_lock:
            if not self._load_attempted:
                self._load_attempted = True
                self._load_model(self._explicit_model_dir)
            return self._online_recognizer is not None or self._offline_recognizer is not None

    def _load_model(self, explicit_dir: Optional[Path]) -> None:
        if not HAS_SHERPA_ONNX or sherpa_onnx is None:
            return
        found = _locate_vietnamese_asr_dir(explicit_dir)
        if found is None:
            _LOGGER.info("Offline Vietnamese Zipformer model not yet downloaded.")
            return

        enc, dec, joi, tokens, is_streaming = found
        self._model_dir = enc.parent
        try:
            if is_streaming:
                self._online_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(tokens),
                    encoder=str(enc),
                    decoder=str(dec),
                    joiner=str(joi),
                    num_threads=self.num_threads,
                    sample_rate=self.sample_rate,
                    feature_dim=80,
                    decoding_method="greedy_search",
                    provider="cpu",
                )
                self._backend = "sherpa-zipformer-online-vi"
            else:
                self._offline_recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(enc),
                    decoder=str(dec),
                    joiner=str(joi),
                    tokens=str(tokens),
                    num_threads=self.num_threads,
                    sample_rate=self.sample_rate,
                    feature_dim=80,
                    decoding_method="greedy_search",
                    provider="cpu",
                )
                self._backend = "sherpa-zipformer-offline-vi"
            _LOGGER.info("OfflineVietnameseAsr initialized (%s) from %s", self._backend, self._model_dir)
        except Exception as exc:
            self._online_recognizer = None
            self._offline_recognizer = None
            self._backend = "model-load-error"
            _LOGGER.warning("Failed to load Vietnamese Zipformer ASR model: %s", exc)

    @property
    def is_model_ready(self) -> bool:
        return self.ensure_loaded()

    @property
    def backend(self) -> str:
        self.ensure_loaded()
        return self._backend

    def transcribe(self, pcm_f32: np.ndarray, *, sample_rate: Optional[int] = None) -> AsrTranscriptionResult:
        """Transcribe a mono float32 Vietnamese utterance and report real inference latency (ms)."""
        t0 = time.perf_counter()
        sr = int(sample_rate or self.sample_rate)
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        duration_ms = (float(arr.size) / float(max(sr, 1))) * 1000.0

        if arr.size == 0 or not self.is_model_ready:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return AsrTranscriptionResult(
                text="",
                confidence=0.0,
                latency_ms=round(latency_ms, 2),
                backend=self._backend,
                is_final=True,
                duration_ms=round(duration_ms, 2),
            )

        try:
            text = ""
            if self._offline_recognizer is not None:
                stream = self._offline_recognizer.create_stream()
                stream.accept_waveform(sr, arr.tolist())
                self._offline_recognizer.decode_stream(stream)
                text = str(stream.result.text or "").strip()
            elif self._online_recognizer is not None:
                stream = self._online_recognizer.create_stream()
                stream.accept_waveform(sr, arr.tolist())
                tail = np.zeros(int(sr * 0.35), dtype=np.float32)
                stream.accept_waveform(sr, tail.tolist())
                stream.input_finished()
                while self._online_recognizer.is_ready(stream):
                    self._online_recognizer.decode_stream(stream)
                text = str(self._online_recognizer.get_result(stream) or "").strip()

            latency_ms = (time.perf_counter() - t0) * 1000.0
            confidence = 0.90 if text else 0.0
            return AsrTranscriptionResult(
                text=text,
                confidence=confidence,
                latency_ms=round(latency_ms, 2),
                backend=self._backend,
                is_final=True,
                duration_ms=round(duration_ms, 2),
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            _LOGGER.warning("OfflineVietnameseAsr inference error: %s", exc)
            return AsrTranscriptionResult(
                text="",
                confidence=0.0,
                latency_ms=round(latency_ms, 2),
                backend=f"{self._backend}-error",
                is_final=True,
                duration_ms=round(duration_ms, 2),
            )


class ClassroomVadAsrEngine:
    """
    Tier-2 Classroom VAD + Offline Vietnamese ASR Engine with:
    - Soft wake chime
    - Adaptive 6.0-8.0s listening window with speech-activity auto-extension
    - Resilient background microphone capture and automatic hot-swap reconnection
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        base_window_sec: float = 7.0,
        extension_step_sec: float = 2.0,
        max_extended_window_sec: float = 14.0,
        trailing_silence_sec: float = 0.85,
        vad_model_path: Optional[Path] = None,
        asr_model_dir: Optional[Path] = None,
        on_audio_chunk: Optional[Callable[[np.ndarray, int], None]] = None,
        on_transcript: Optional[Callable[[AsrTranscriptionResult], None]] = None,
        on_device_notice: Optional[Callable[[str], None]] = None,
        enable_chime: bool = True,
        defer_asr_load: bool = False,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.chunk_samples = max(256, int(chunk_samples))
        self.base_window_sec = max(6.0, min(8.0, float(base_window_sec)))
        self.extension_step_sec = max(1.0, float(extension_step_sec))
        self.max_extended_window_sec = max(self.base_window_sec, float(max_extended_window_sec))
        self.trailing_silence_sec = max(0.35, float(trailing_silence_sec))
        self.enable_chime = bool(enable_chime)

        self.vad = ClassroomSileroVad(sample_rate=self.sample_rate, model_path=vad_model_path)
        self.asr = OfflineVietnameseAsr(
            sample_rate=self.sample_rate,
            model_dir=asr_model_dir,
            defer_load=defer_asr_load,
        )

        self._on_audio_chunk = on_audio_chunk
        self._on_transcript = on_transcript
        self._on_device_notice = on_device_notice

        self._lock = threading.RLock()
        self._listening_active: bool = False
        self._listen_started_at: float = 0.0
        self._listen_deadline: float = 0.0
        self._extended_count: int = 0
        self._speech_detected: bool = False
        self._last_speech_at: float = 0.0
        self._speech_buffer: List[np.ndarray] = []

        # Resilient background capture state
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._mic_connected: bool = False
        self._disconnect_notified: bool = False
        self._reconnect_delay_sec: float = 1.5

    @property
    def is_listening(self) -> bool:
        with self._lock:
            return self._listening_active

    @property
    def mic_connected(self) -> bool:
        with self._lock:
            return self._mic_connected

    def begin_listening_window(self, *, play_chime: Optional[bool] = None, now: Optional[float] = None) -> ListeningWindowSnapshot:
        """Open a 6.0-8.0s classroom listening window after Tier-1 wake."""
        ts = time.monotonic() if now is None else float(now)
        should_chime = self.enable_chime if play_chime is None else bool(play_chime)
        with self._lock:
            self._listening_active = True
            self._listen_started_at = ts
            self._listen_deadline = ts + self.base_window_sec
            self._extended_count = 0
            self._speech_detected = False
            self._last_speech_at = 0.0
            self._speech_buffer.clear()
            self.vad.reset()
            snap = self._snapshot_locked(ts)

        if should_chime:
            play_soft_chime(blocking=False)
        return snap

    def cancel_listening_window(self) -> None:
        with self._lock:
            self._listening_active = False
            self._speech_buffer.clear()
            self._speech_detected = False

    def get_window_snapshot(self, now: Optional[float] = None) -> ListeningWindowSnapshot:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            return self._snapshot_locked(ts)

    def _snapshot_locked(self, ts: float) -> ListeningWindowSnapshot:
        elapsed = max(0.0, ts - self._listen_started_at) if self._listening_active else 0.0
        window_sec = max(0.0, self._listen_deadline - self._listen_started_at) if self._listening_active else self.base_window_sec
        buffered_samples = sum(chunk.size for chunk in self._speech_buffer)
        return ListeningWindowSnapshot(
            active=self._listening_active,
            elapsed_sec=round(elapsed, 3),
            window_sec=round(window_sec, 3),
            extended_count=self._extended_count,
            speech_detected=self._speech_detected,
            buffered_duration_sec=round(buffered_samples / float(max(self.sample_rate, 1)), 3),
        )

    def process_pcm_chunk(
        self,
        pcm_f32: np.ndarray,
        *,
        now: Optional[float] = None,
    ) -> Tuple[VadFrameResult, Optional[AsrTranscriptionResult]]:
        """
        Feed a single PCM chunk through Tier-2 VAD and active listening window.
        When the teacher finishes speaking or the window closes, automatically runs
        offline Vietnamese ASR and returns `(vad_result, asr_result_or_none)`.
        """
        ts = time.monotonic() if now is None else float(now)
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        vad_res = self.vad.process_chunk(arr)

        audio_to_transcribe: Optional[np.ndarray] = None
        with self._lock:
            if not self._listening_active:
                return (vad_res, None)

            if vad_res.is_speech:
                self._speech_detected = True
                self._last_speech_at = ts
                self._speech_buffer.append(arr.copy())
                # Auto-extend listening window if teacher is still speaking near deadline
                remaining = self._listen_deadline - ts
                max_deadline = self._listen_started_at + self.max_extended_window_sec
                if remaining < 1.8 and self._listen_deadline < max_deadline:
                    self._listen_deadline = min(max_deadline, self._listen_deadline + self.extension_step_sec)
                    self._extended_count += 1
            elif self._speech_detected:
                # Keep trailing silence padding so final syllable is never clipped
                self._speech_buffer.append(arr.copy())

            trailing_done = (
                self._speech_detected
                and self._last_speech_at > 0.0
                and (ts - self._last_speech_at) >= self.trailing_silence_sec
            )
            window_expired = ts >= self._listen_deadline

            if trailing_done or window_expired:
                self._listening_active = False
                if self._speech_buffer:
                    audio_to_transcribe = np.concatenate(self._speech_buffer).astype(np.float32)
                self._speech_buffer.clear()

        if audio_to_transcribe is not None and audio_to_transcribe.size > 0:
            asr_res = self.asr.transcribe(audio_to_transcribe, sample_rate=self.sample_rate)
            if self._on_transcript is not None:
                try:
                    self._on_transcript(asr_res)
                except Exception as exc:
                    _LOGGER.warning("Transcript callback error: %s", exc)
            return (vad_res, asr_res)

        return (vad_res, None)

    def _emit_device_notice(self, message_vi: str) -> None:
        if self._on_device_notice is not None:
            try:
                self._on_device_notice(message_vi)
            except Exception as exc:
                _LOGGER.warning("Device notice callback error: %s", exc)

    def handle_audio_device_error(self, exc: BaseException) -> str:
        """
        Handle microphone unplug / PortAudioError cleanly without crashing.
        Marks mic disconnected and emits the calm Vietnamese notice once per outage.
        """
        _LOGGER.warning("Audio input device error (recovering cleanly): %s", exc)
        should_notify = False
        with self._lock:
            self._mic_connected = False
            if not self._disconnect_notified:
                self._disconnect_notified = True
                should_notify = True
        if should_notify:
            self._emit_device_notice(MIC_DISCONNECT_NOTICE_VI)
        return MIC_DISCONNECT_NOTICE_VI

    def _mark_mic_connected(self) -> None:
        should_notify_reconnect = False
        with self._lock:
            was_disconnected = self._disconnect_notified
            self._mic_connected = True
            self._disconnect_notified = False
            self._reconnect_delay_sec = 1.5
            if was_disconnected:
                should_notify_reconnect = True
        if should_notify_reconnect:
            self._emit_device_notice(MIC_RECONNECTED_NOTICE_VI)

    @staticmethod
    def _has_input_microphone() -> bool:
        if not HAS_SOUNDDEVICE or sd is None:
            return False
        try:
            devices = sd.query_devices()
            for dev in devices:
                if int(dev.get("max_input_channels", 0)) > 0:
                    return True
            return False
        except Exception:
            return False

    def start_capture(self) -> bool:
        """Start resilient non-blocking microphone capture on a daemon background thread."""
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return True
        if not HAS_SOUNDDEVICE or sd is None:
            self._emit_device_notice(MIC_NOT_FOUND_NOTICE_VI)
            return False

        self._stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="AirTeachMicCapture",
            daemon=True,
        )
        self._capture_thread.start()
        return True

    def stop_capture(self, timeout_sec: float = 2.0) -> None:
        """Stop microphone capture cleanly and join the background thread."""
        self._stop_event.set()
        self.cancel_listening_window()
        thread = self._capture_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout_sec)
        self._capture_thread = None
        with self._lock:
            self._mic_connected = False

    def _capture_loop(self) -> None:
        """Background resilient `sounddevice.InputStream` loop with hot-swap auto-reconnect."""
        try:
            self.asr.ensure_loaded()
        except Exception as warm_exc:
            _LOGGER.warning("Background ASR warmup warning: %s", warm_exc)
        while not self._stop_event.is_set():
            if not self._has_input_microphone():
                self.handle_audio_device_error(RuntimeError("No active audio input device detected"))
                self._stop_event.wait(self._reconnect_delay_sec)
                self._reconnect_delay_sec = min(5.0, self._reconnect_delay_sec * 1.4)
                continue

            stream = None
            try:
                stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=self.chunk_samples,
                )
                stream.start()
                self._mark_mic_connected()

                while not self._stop_event.is_set():
                    data, overflowed = stream.read(self.chunk_samples)
                    if overflowed:
                        _LOGGER.debug("Audio input buffer overflowed; continuing smoothly.")
                    chunk = np.asarray(data, dtype=np.float32).reshape(-1)
                    if self._on_audio_chunk is not None:
                        try:
                            self._on_audio_chunk(chunk, self.sample_rate)
                        except Exception as cb_exc:
                            _LOGGER.warning("Audio chunk consumer error: %s", cb_exc)
                    if self.is_listening:
                        self.process_pcm_chunk(chunk)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.handle_audio_device_error(exc)
                    self._stop_event.wait(self._reconnect_delay_sec)
                    self._reconnect_delay_sec = min(5.0, self._reconnect_delay_sec * 1.5)
            finally:
                if stream is not None:
                    try:
                        stream.stop()
                    except Exception as stop_exc:
                        _LOGGER.debug("InputStream stop cleanup warning: %s", stop_exc)
                    try:
                        stream.close()
                    except Exception as close_exc:
                        _LOGGER.debug("InputStream close cleanup warning: %s", close_exc)
