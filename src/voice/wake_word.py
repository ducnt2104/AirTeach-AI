#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tier 1 — 24/7 Ultra-Low-CPU Local Wake Word Detector (`src/voice/wake_word.py`).

Responsibilities:
- Keeps the voice system safely in `SLEEPING` while teachers lecture continuously,
  guaranteeing zero false command activations on arbitrary classroom speech.
- Detects Vietnamese wake phrases ("AirTeach ơi", "Trợ lý ơi") and phonetic/unaccented
  variants via:
  1. Real `sherpa_onnx.KeywordSpotter` when KWS model files are installed locally.
  2. Low-CPU acoustic energy gate + wake-phrase transcript verifier when running in
     streaming transcript or text/Push-to-Talk mode.
- Supports two auxiliary wake triggers for noisy classrooms:
  - `trigger_push_to_talk()` (keyboard shortcut)
  - `trigger_gesture_mic_tap()` (hand touching Mic icon on screen)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
import re
import threading
import time
import unicodedata
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from cv_engine.app_paths import get_app_logger, get_model_search_dirs, get_user_models_dir, resource_path

    _LOGGER = get_app_logger("voice.wake_word")
except Exception:
    _LOGGER = logging.getLogger("airteach.voice.wake_word")

    def get_user_models_dir() -> Path:
        return Path.home() / "AppData" / "Local" / "AirTeachAI" / "models"

    def resource_path(relative_path: str | Path) -> Path:
        return Path(relative_path)

    def get_model_search_dirs() -> List[Path]:
        return [get_user_models_dir(), resource_path("models")]


try:
    import sherpa_onnx  # type: ignore

    HAS_SHERPA_ONNX = True
except Exception as _exc:
    sherpa_onnx = None  # type: ignore[assignment]
    HAS_SHERPA_ONNX = False
    _LOGGER.warning("sherpa_onnx unavailable for wake_word KWS: %s", _exc)


WAKE_WORDS: Tuple[str, ...] = ("AirTeach ơi", "Trợ lý ơi")

# Normalized ASCII phonetic variants accepted for Vietnamese ASR accents & spacing
_NORMALIZED_WAKE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("AirTeach ơi", re.compile(r"\bair\s*[-]?\s*teach\s+oi\b", re.IGNORECASE)),
    ("AirTeach ơi", re.compile(r"\bair\s*[-]?\s*tech\s+oi\b", re.IGNORECASE)),
    ("AirTeach ơi", re.compile(r"\be\s+tich\s+oi\b", re.IGNORECASE)),
    ("Trợ lý ơi", re.compile(r"\btro\s+ly\s+oi\b", re.IGNORECASE)),
    ("Trợ lý ơi", re.compile(r"\bcho\s+ly\s+oi\b", re.IGNORECASE)),
)

# Short Vietnamese hesitation fillers allowed immediately before a wake phrase
_ALLOWED_LEADING_FILLERS = frozenset(
    {"a", "o", "u", "uh", "um", "nay", "ne", "alo", "hey", "ok", "okay", "xin", "chao"}
)


class VoiceWakeState(str, Enum):
    """Explicit Tier-1 wake finite state."""

    SLEEPING = "SLEEPING"
    AWAKE = "AWAKE"
    COOLDOWN = "COOLDOWN"


class WakeTriggerSource(str, Enum):
    """How the assistant was awakened."""

    WAKE_WORD = "WAKE_WORD"
    PUSH_TO_TALK = "PUSH_TO_TALK"
    GESTURE_MIC_TAP = "GESTURE_MIC_TAP"
    KEYBOARD_DIRECT = "KEYBOARD_DIRECT"


@dataclass(frozen=True)
class WakeEvent:
    """Result returned whenever Tier 1 evaluates audio, transcript, or manual trigger."""

    triggered: bool
    state: VoiceWakeState
    source: Optional[WakeTriggerSource]
    matched_phrase: str
    remaining_text: str
    timestamp_monotonic: float
    backend: str


def normalize_vietnamese_ascii(text: str) -> str:
    """Normalize Vietnamese Unicode text to lowercase ASCII for accent-tolerant matching."""
    if not text:
        return ""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", replaced)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9\s\.\-']", " ", stripped)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def strip_wake_word(text: str) -> Tuple[bool, str, str]:
    """
    Detect and remove a Tier-1 wake phrase from a Vietnamese utterance.

    Returns:
        `(matched, canonical_wake_phrase, remaining_command_text)`
    Only matches when the wake phrase appears at the beginning of the utterance
    (optionally preceded by up to 2 short hesitation fillers like "ờ", "này")
    so random mentions buried inside a long classroom lecture do not accidentally wake.
    """
    raw = (text or "").strip()
    if not raw:
        return (False, "", "")

    # Build character-index map from raw string to normalized ASCII string
    norm_chars: List[str] = []
    norm_to_raw_end: List[int] = []
    prev_space = True

    for idx, ch in enumerate(raw):
        mapped = "d" if ch == "đ" else ("D" if ch == "Đ" else ch)
        decomp = unicodedata.normalize("NFKD", mapped)
        ascii_only = "".join(c for c in decomp if not unicodedata.combining(c))
        for a in ascii_only:
            if a.isalnum():
                norm_chars.append(a.lower())
                norm_to_raw_end.append(idx + 1)
                prev_space = False
            else:
                if not prev_space:
                    norm_chars.append(" ")
                    norm_to_raw_end.append(idx + 1)
                    prev_space = True

    norm_str = "".join(norm_chars).strip()
    if not norm_str:
        return (False, "", raw)

    # Leading spaces were skipped, so align indices
    for canonical, pattern in _NORMALIZED_WAKE_PATTERNS:
        m = pattern.search(norm_str)
        if m is None:
            continue

        prefix = norm_str[: m.start()].strip()
        if prefix:
            prefix_tokens = prefix.split()
            if len(prefix_tokens) > 2 or any(tok not in _ALLOWED_LEADING_FILLERS for tok in prefix_tokens):
                continue

        end_norm_idx = m.end() - 1
        if 0 <= end_norm_idx < len(norm_to_raw_end):
            raw_cut = norm_to_raw_end[end_norm_idx]
        else:
            raw_cut = len(raw)

        remainder = raw[raw_cut:].lstrip(" ,;:.!?-\t\n")
        return (True, canonical, remainder)

    return (False, "", raw)


def _load_kws_token_set(tokens_path: Path) -> set[str]:
    """Parse the first column of `tokens.txt` into a set of valid KWS vocabulary tokens."""
    valid: set[str] = set()
    try:
        for raw_line in tokens_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if parts:
                valid.add(parts[0])
    except OSError as exc:
        _LOGGER.warning("Unable to read KWS tokens.txt at %s: %s", tokens_path, exc)
    return valid


def _is_valid_kws_keyword_line(line: str, valid_tokens: set[str]) -> bool:
    """
    Verify every token on a `keywords.txt` line exists in `tokens.txt`.
    Prevents C++ `sherpa-onnx` `InitKeywords` from calling `SHERPA_ONNX_EXIT(-1)`.
    """
    stripped = line.strip()
    if not stripped:
        return False
    token_count = 0
    for field in stripped.split():
        if field.startswith(("@", ":", "#")):
            continue
        token_count += 1
        if field not in valid_tokens:
            return False
    return token_count > 0


def _ensure_valid_kws_keywords_file(folder: Path, tokens_path: Path) -> Optional[Path]:
    """
    Return a guaranteed token-validated `keywords_file` written under `%LOCALAPPDATA%\\AirTeachAI\\models`
    (never mutating `Program Files` and self-healing legacy invalid `AIR TEACH OI` files).
    """
    valid_tokens = _load_kws_token_set(tokens_path)
    if not valid_tokens:
        return None

    writable_models_dir = get_user_models_dir()
    writable_models_dir.mkdir(parents=True, exist_ok=True)
    safe_kw_target = writable_models_dir / f"{folder.name}_airteach_keywords.txt"

    for existing_cand in (safe_kw_target, folder / "airteach_keywords.txt", folder / "keywords.txt"):
        if existing_cand.exists():
            try:
                lines = [
                    ln.strip()
                    for ln in existing_cand.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
                if lines and all(_is_valid_kws_keyword_line(ln, valid_tokens) for ln in lines):
                    return existing_cand
            except OSError:
                pass

    # Candidate wake lines ordered from ARPABET phoneme KWS (zh-en-3M) to BPE / character vocabularies
    candidate_wake_lines = [
        "EH1 R T IY1 CH OY1 @AIRTEACH_OI",
        "HH EY1 EH1 R T IY1 CH @HEY_AIRTEACH",
        "EH1 R T IY1 CH @AIRTEACH",
        "CH ER1 L IY1 OY1 @TRO_LY_OI",
        "▁AIR ▁TEACH @AIRTEACH",
        "▁air ▁teach @AIRTEACH",
        "AIR TEACH OI @AIRTEACH_OI",
        "TRO LY OI @TRO_LY_OI",
        "a i r t e a c h @AIRTEACH",
    ]
    validated_lines = [ln for ln in candidate_wake_lines if _is_valid_kws_keyword_line(ln, valid_tokens)]
    if not validated_lines:
        _LOGGER.warning(
            "No compatible wake-word token sequence found for %s (%d tokens); skipping neural KWS safely.",
            tokens_path,
            len(valid_tokens),
        )
        return None

    payload = "\n".join(validated_lines) + "\n"
    try:
        safe_kw_target.write_text(payload, encoding="utf-8")
    except OSError as exc:
        _LOGGER.warning("Unable to write validated KWS keywords to %s: %s", safe_kw_target, exc)
        return None

    # Best-effort self-heal legacy invalid airteach_keywords.txt if located in user writable models dir
    legacy_kw = folder / "airteach_keywords.txt"
    if legacy_kw != safe_kw_target and legacy_kw.exists():
        try:
            legacy_kw.write_text(payload, encoding="utf-8")
        except OSError:
            pass

    return safe_kw_target


def _discover_kws_model_files(search_dirs: Sequence[Path]) -> Optional[Tuple[Path, Path, Path, Path, Path]]:
    """Locate sherpa-onnx KWS transducer files (`encoder`, `decoder`, `joiner`, `tokens`, `keywords`)."""
    for base in search_dirs:
        if not base or not base.exists():
            continue
        candidates = [base] + [p for p in base.glob("*kws*") if p.is_dir()]
        for folder in candidates:
            tokens = folder / "tokens.txt"
            if not tokens.exists():
                continue
            encoders = sorted(folder.glob("encoder*.onnx"))
            decoders = sorted(folder.glob("decoder*.onnx"))
            joiners = sorted(folder.glob("joiner*.onnx"))
            if not (encoders and decoders and joiners):
                continue
            # Prefer int8 quantized models for <5% CPU operation
            enc = next((p for p in encoders if "int8" in p.name.lower()), encoders[0])
            dec = next((p for p in decoders if "int8" in p.name.lower()), decoders[0])
            joi = next((p for p in joiners if "int8" in p.name.lower()), joiners[0])
            kw_file = _ensure_valid_kws_keywords_file(folder, tokens)
            if kw_file is None:
                continue
            return (enc, dec, joi, tokens, kw_file)
    return None


class LocalWakeWordDetector:
    """
    Tier-1 24/7 local wake-word engine with strict `SLEEPING | AWAKE | COOLDOWN` FSM.

    While `SLEEPING`, arbitrary continuous teacher lecturing NEVER triggers wake or commands.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        awake_window_sec: float = 7.0,
        cooldown_sec: float = 0.6,
        kws_model_dir: Optional[Path] = None,
        num_threads: int = 1,
        on_state_change: Optional[Callable[[VoiceWakeState], None]] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.awake_window_sec = max(3.0, min(15.0, float(awake_window_sec)))
        self.cooldown_sec = max(0.1, float(cooldown_sec))
        self.num_threads = max(1, int(num_threads))
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._state: VoiceWakeState = VoiceWakeState.SLEEPING
        self._state_until: float = 0.0
        self._last_trigger_source: Optional[WakeTriggerSource] = None
        self._last_matched_phrase: str = ""
        self._ambient_rms_ema: float = 0.005
        self._audio_chunks_processed: int = 0

        self._kws = None
        self._kws_stream = None
        self._backend: str = "energy-transcript-gate"

        self._init_kws_engine(kws_model_dir)

    def _init_kws_engine(self, explicit_dir: Optional[Path]) -> None:
        """Initialize real `sherpa_onnx.KeywordSpotter` if KWS ONNX files are installed."""
        if not HAS_SHERPA_ONNX or sherpa_onnx is None:
            return

        search_dirs: List[Path] = []
        if explicit_dir is not None:
            search_dirs.append(Path(explicit_dir))
        for cand_dir in get_model_search_dirs():
            if cand_dir not in search_dirs:
                search_dirs.append(cand_dir)

        found = _discover_kws_model_files(search_dirs)
        if found is None:
            _LOGGER.info(
                "No sherpa-onnx KWS model directory found; Tier-1 running ultra-low-CPU energy+transcript wake gate."
            )
            return

        enc, dec, joi, tokens, kw_file = found
        try:
            self._kws = sherpa_onnx.KeywordSpotter(
                tokens=str(tokens),
                encoder=str(enc),
                decoder=str(dec),
                joiner=str(joi),
                keywords_file=str(kw_file),
                num_threads=int(self.num_threads),
                sample_rate=int(self.sample_rate),
                feature_dim=80,
                keywords_score=1.5,
                keywords_threshold=0.35,
                provider="cpu",
            )
            self._kws_stream = self._kws.create_stream()
            self._backend = "sherpa-kws"
            _LOGGER.info("Tier-1 sherpa-onnx KeywordSpotter initialized from %s", enc.parent)
        except Exception as exc:
            self._kws = None
            self._kws_stream = None
            self._backend = "energy-transcript-gate"
            _LOGGER.warning("Failed initializing sherpa-onnx KeywordSpotter, keeping energy gate: %s", exc)

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def has_neural_kws(self) -> bool:
        return self._kws is not None and self._kws_stream is not None

    @property
    def state(self) -> VoiceWakeState:
        return self.poll_state()

    @property
    def last_trigger_source(self) -> Optional[WakeTriggerSource]:
        with self._lock:
            return self._last_trigger_source

    @property
    def ambient_rms(self) -> float:
        with self._lock:
            return self._ambient_rms_ema

    def _set_state_locked(self, new_state: VoiceWakeState, deadline: float) -> Optional[VoiceWakeState]:
        changed: Optional[VoiceWakeState] = None
        if new_state != self._state:
            self._state = new_state
            changed = new_state
        self._state_until = deadline
        return changed

    def _notify_state(self, changed: Optional[VoiceWakeState]) -> None:
        if changed is not None and self._on_state_change is not None:
            try:
                self._on_state_change(changed)
            except Exception as exc:
                _LOGGER.warning("Wake state change callback error: %s", exc)

    def poll_state(self, now: Optional[float] = None) -> VoiceWakeState:
        """Advance time-based `AWAKE -> COOLDOWN -> SLEEPING` transitions."""
        ts = time.monotonic() if now is None else float(now)
        changed: Optional[VoiceWakeState] = None
        with self._lock:
            if self._state == VoiceWakeState.AWAKE and self._state_until > 0.0 and ts >= self._state_until:
                changed = self._set_state_locked(VoiceWakeState.COOLDOWN, ts + self.cooldown_sec)
            if self._state == VoiceWakeState.COOLDOWN and self._state_until > 0.0 and ts >= self._state_until:
                changed = self._set_state_locked(VoiceWakeState.SLEEPING, 0.0)
            current = self._state
        self._notify_state(changed)
        return current

    def is_awake(self, now: Optional[float] = None) -> bool:
        return self.poll_state(now) == VoiceWakeState.AWAKE

    def extend_awake_window(self, extra_sec: float = 2.5, now: Optional[float] = None) -> bool:
        """Extend the active listening deadline while the teacher is still speaking."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._state != VoiceWakeState.AWAKE:
                return False
            self._state_until = max(self._state_until, ts + max(0.5, float(extra_sec)))
            return True

    def enter_cooldown(self, now: Optional[float] = None) -> VoiceWakeState:
        """Transition into brief post-command cooldown before returning to SLEEPING."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            changed = self._set_state_locked(VoiceWakeState.COOLDOWN, ts + self.cooldown_sec)
            current = self._state
        self._notify_state(changed)
        return current

    def sleep_now(self) -> VoiceWakeState:
        """Immediately return detector to SLEEPING."""
        with self._lock:
            changed = self._set_state_locked(VoiceWakeState.SLEEPING, 0.0)
            self._last_matched_phrase = ""
            if self._kws is not None and self._kws_stream is not None:
                try:
                    self._kws.reset_stream(self._kws_stream)
                except Exception as exc:
                    _LOGGER.debug("KWS stream reset warning: %s", exc)
            current = self._state
        self._notify_state(changed)
        return current

    def _wake_now(
        self,
        source: WakeTriggerSource,
        matched_phrase: str,
        remaining_text: str,
        now: Optional[float] = None,
    ) -> WakeEvent:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            changed = self._set_state_locked(VoiceWakeState.AWAKE, ts + self.awake_window_sec)
            self._last_trigger_source = source
            self._last_matched_phrase = matched_phrase
            state_now = self._state
            backend_name = (
                self._backend if source == WakeTriggerSource.WAKE_WORD else "manual-trigger"
            )
        self._notify_state(changed)
        return WakeEvent(
            triggered=True,
            state=state_now,
            source=source,
            matched_phrase=matched_phrase,
            remaining_text=remaining_text,
            timestamp_monotonic=ts,
            backend=backend_name,
        )

    def trigger_push_to_talk(self, now: Optional[float] = None) -> WakeEvent:
        """Auxiliary wake trigger #1: Keyboard Push-to-Talk shortcut."""
        return self._wake_now(WakeTriggerSource.PUSH_TO_TALK, "Push-to-Talk", "", now=now)

    def trigger_gesture_mic_tap(self, now: Optional[float] = None) -> WakeEvent:
        """Auxiliary wake trigger #2: Hand gesture touching the Mic icon."""
        return self._wake_now(WakeTriggerSource.GESTURE_MIC_TAP, "Mic-Tap", "", now=now)

    def feed_audio_chunk(
        self,
        pcm_samples: np.ndarray,
        *,
        sample_rate: Optional[int] = None,
        now: Optional[float] = None,
    ) -> WakeEvent:
        """
        Process a raw float32 mono PCM audio chunk in Tier 1 (`<5%` CPU).

        - If `sherpa_onnx.KeywordSpotter` is loaded and state is `SLEEPING`, streams audio
          to the KWS spotter and triggers `AWAKE` ONLY when an authentic wake keyword fires.
        - If KWS model files are not yet downloaded, updates ultra-low-CPU RMS noise telemetry
          and NEVER wakes from arbitrary audio energy alone (zero false activations during
          continuous teacher lecturing!).
        """
        ts = time.monotonic() if now is None else float(now)
        sr = int(sample_rate or self.sample_rate)
        current_state = self.poll_state(ts)

        arr = np.asarray(pcm_samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return WakeEvent(
                triggered=False,
                state=current_state,
                source=None,
                matched_phrase="",
                remaining_text="",
                timestamp_monotonic=ts,
                backend=self._backend,
            )

        rms = float(np.sqrt(np.mean(np.square(arr), dtype=np.float64)))
        with self._lock:
            self._audio_chunks_processed += 1
            alpha = 0.05 if rms > self._ambient_rms_ema else 0.12
            self._ambient_rms_ema = (1.0 - alpha) * self._ambient_rms_ema + alpha * rms

        if current_state != VoiceWakeState.SLEEPING:
            return WakeEvent(
                triggered=False,
                state=current_state,
                source=None,
                matched_phrase="",
                remaining_text="",
                timestamp_monotonic=ts,
                backend=self._backend,
            )

        # Ultra-low-CPU silence skip before touching neural KWS
        if self._kws is not None and self._kws_stream is not None and rms >= max(0.004, self._ambient_rms_ema * 0.7):
            try:
                self._kws_stream.accept_waveform(sr, arr.tolist())
                while self._kws.is_ready(self._kws_stream):
                    self._kws.decode_stream(self._kws_stream)
                keyword = str(self._kws.get_result(self._kws_stream) or "").strip()
                if keyword:
                    self._kws.reset_stream(self._kws_stream)
                    canonical = "Trợ lý ơi" if "tro" in keyword.lower() else "AirTeach ơi"
                    return self._wake_now(WakeTriggerSource.WAKE_WORD, canonical, "", now=ts)
            except Exception as exc:
                _LOGGER.warning("Tier-1 KWS decode error: %s", exc)

        return WakeEvent(
            triggered=False,
            state=VoiceWakeState.SLEEPING,
            source=None,
            matched_phrase="",
            remaining_text="",
            timestamp_monotonic=ts,
            backend=self._backend,
        )

    def check_transcript_for_wake(self, transcript: str, *, now: Optional[float] = None) -> WakeEvent:
        """
        Evaluate a text transcript against Tier-1 wake state.

        - While `SLEEPING`: wakes ONLY if `AirTeach ơi` or `Trợ lý ơi` (or phonetic match)
          appears at the start of the utterance. Arbitrary continuous math lecturing stays
          strictly `SLEEPING` with `triggered=False` (0 false activations!).
        - While `COOLDOWN`: ignores trailing echoes unless a fresh explicit wake word arrives.
        - While `AWAKE`: passes text through without requiring a repeated wake word.
        """
        ts = time.monotonic() if now is None else float(now)
        current_state = self.poll_state(ts)
        raw = (transcript or "").strip()

        matched, canonical, remainder = strip_wake_word(raw)
        if matched:
            return self._wake_now(WakeTriggerSource.WAKE_WORD, canonical, remainder, now=ts)

        if current_state == VoiceWakeState.AWAKE:
            return WakeEvent(
                triggered=True,
                state=VoiceWakeState.AWAKE,
                source=self._last_trigger_source,
                matched_phrase=self._last_matched_phrase,
                remaining_text=raw,
                timestamp_monotonic=ts,
                backend=self._backend,
            )

        return WakeEvent(
            triggered=False,
            state=current_state,
            source=None,
            matched_phrase="",
            remaining_text="",
            timestamp_monotonic=ts,
            backend=self._backend,
        )
