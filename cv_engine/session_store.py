#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Persistent Local-First Auto-Save Session Store (`cv_engine/session_store.py`)
for AirTeach AI.

Uses SQLite in WAL mode (`PRAGMA journal_mode=WAL; synchronous=NORMAL; foreign_keys=ON`)
stored under `%APPDATA%/AirTeachAI/sessions.sqlite3` to periodically auto-save
board strokes (including Dynamic Calligraphy widths), text/sticky notes, shapes,
board background mode, and active slide index without blocking the UI thread.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from cv_engine.app_paths import get_app_logger, get_user_data_dir

_LOGGER = get_app_logger("session_store")


def get_session_db_path() -> Path:
    return get_user_data_dir() / "sessions.sqlite3"


class WhiteboardSessionStore:
    """Thread-safe SQLite WAL-mode local session persistence for automatic crash recovery."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_session_db_path()
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=3.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS board_sessions (
                            session_key TEXT PRIMARY KEY,
                            updated_at REAL NOT NULL,
                            payload_json TEXT NOT NULL
                        )
                        """
                    )
            except Exception as exc:
                _LOGGER.warning("Cannot initialize session store DB at %s: %s", self.db_path, exc)

    def save_session(self, payload: Dict[str, Any], session_key: str = "latest") -> bool:
        """Persist serialized whiteboard snapshot atomically."""
        try:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except Exception as exc:
            _LOGGER.warning("Failed serializing whiteboard session: %s", exc)
            return False

        now = time.time()
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO board_sessions (session_key, updated_at, payload_json)
                        VALUES (?, ?, ?)
                        ON CONFLICT(session_key) DO UPDATE SET
                            updated_at = excluded.updated_at,
                            payload_json = excluded.payload_json
                        """,
                        (str(session_key), now, raw),
                    )
                return True
            except Exception as exc:
                _LOGGER.warning("Failed saving whiteboard session: %s", exc)
                return False

    def load_session(self, session_key: str = "latest") -> Optional[Dict[str, Any]]:
        """Load the most recently auto-saved whiteboard snapshot, or None if empty."""
        with self._lock:
            try:
                if not self.db_path.exists():
                    return None
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT updated_at, payload_json FROM board_sessions WHERE session_key = ?",
                        (str(session_key),),
                    ).fetchone()
                if not row:
                    return None
                data = json.loads(str(row[1]))
                if isinstance(data, dict):
                    data["_saved_at"] = float(row[0])
                    return data
            except Exception as exc:
                _LOGGER.warning("Failed loading whiteboard session: %s", exc)
        return None

    def clear_session(self, session_key: str = "latest") -> None:
        with self._lock:
            try:
                if not self.db_path.exists():
                    return
                with self._connect() as conn:
                    conn.execute(
                        "DELETE FROM board_sessions WHERE session_key = ?",
                        (str(session_key),),
                    )
            except Exception as exc:
                _LOGGER.debug("Session clear skipped: %s", exc)


def serialize_scene_objects(objects: List[Any]) -> List[Dict[str, Any]]:
    """Serialize non-image `CanvasObject` items cleanly into JSON-safe dictionaries."""
    out: List[Dict[str, Any]] = []
    for obj in objects:
        otype = str(getattr(obj, "obj_type", "stroke"))
        if otype == "image":
            src = str(getattr(obj, "source_path", "") or "")
            if not src:
                continue
        out.append(
            {
                "id": str(getattr(obj, "id", "")),
                "obj_type": otype,
                "x": round(float(getattr(obj, "x", 0.0)), 2),
                "y": round(float(getattr(obj, "y", 0.0)), 2),
                "w": round(float(getattr(obj, "w", 24.0)), 2),
                "h": round(float(getattr(obj, "h", 24.0)), 2),
                "rotation": round(float(getattr(obj, "rotation", 0.0)), 2),
                "z_index": int(getattr(obj, "z_index", 0)),
                "layer": int(getattr(obj, "layer", 0)),
                "locked": bool(getattr(obj, "locked", False)),
                "points": [
                    [round(float(p[0]), 2), round(float(p[1]), 2)]
                    for p in (getattr(obj, "points", None) or [])
                ],
                "widths": [round(float(w), 2) for w in (getattr(obj, "widths", None) or [])],
                "color": str(getattr(obj, "color", "#00F5D4")),
                "fill_color": str(getattr(obj, "fill_color", "")),
                "thickness": round(float(getattr(obj, "thickness", 4.0)), 2),
                "is_highlighter": bool(getattr(obj, "is_highlighter", False)),
                "is_beautified": bool(getattr(obj, "is_beautified", False)),
                "shape_type": str(getattr(obj, "shape_type", "FREEHAND")),
                "shape_label_vi": str(getattr(obj, "shape_label_vi", "")),
                "text": str(getattr(obj, "text", "")),
                "raw_text": str(getattr(obj, "raw_text", "")),
                "font_size": int(getattr(obj, "font_size", 15)),
                "bg_color": str(getattr(obj, "bg_color", "")),
                "border_color": str(getattr(obj, "border_color", "")),
                "name": str(getattr(obj, "name", "")),
                "source_path": str(getattr(obj, "source_path", "")),
                "is_ai": bool(getattr(obj, "is_ai", False)),
            }
        )
    return out
