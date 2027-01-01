"""Phase 2 Verification Suite — Rust PyO3 Kernel (`airteach_core_rs`).

Covers all 5 standardized Phase 2 modules AND verifies Phase 1 compatibility:
1. `vision_sync`: Phase 1 exports + `preprocess_camera_frame_rs` (mirror flip,
   luminance diagnosis, tile-based CLAHE, adaptive gamma LUT).
2. `gesture_fsm`: Phase 1 exports + `compute_3d_hand_interaction_rs` (all 8 modes,
   orbit/zoom/pan/extend deltas, 5 fingertip neon pairs, state continuity).
3. `geometry_3d`: `RustGeometry3DScene` (all 8 solids, hidden-line solid vs dashed,
   special points/segments/lines/extensions, cutting planes & 3-point planes,
   automatic cross-section polygon & 64-point sphere circle, camera & JSON commands).
4. `voice_router`: `RustVoiceCommandRouter` & `route_vietnamese_voice_rs` (wake stripping,
   strict lecture gate `SILENT_DROP`, <10ms latency, complete command catalog,
   multi-clause `LLM_DECOMPOSE` + full offline `fallback_commands` applied end-to-end).
5. `security_store`: real Windows DPAPI (`dpapi:v1:`), Argon2id PIN hashing,
   256KB streaming SHA-256 verification (1-byte corruption rejection + auto-delete),
   bundled SQLite WAL `RustSecurityStore` (API keys, encrypted face embeddings,
   legacy plaintext config.json + users_db.json + .npy migration).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import airteach_core_rs as rs  # noqa: E402


def _make_hand_3d(cx: float, pose: str) -> List[List[float]]:
    """Build a synthetic 21-landmark 3D hand in normalized camera coordinates."""
    lm = [[cx, 0.80, 0.0] for _ in range(21)]
    mcps = [
        (5, cx - 0.06, 0.60),
        (9, cx, 0.60),
        (13, cx + 0.05, 0.61),
        (17, cx + 0.10, 0.63),
    ]
    if pose in ("OPEN", "PINCH"):
        extended = [True, True, True, True]
    elif pose == "INDEX":
        extended = [True, False, False, False]
    else:
        extended = [False, False, False, False]

    for k, (mcp, mx, my) in enumerate(mcps):
        lm[mcp] = [mx, my, 0.0]
        if extended[k]:
            lm[mcp + 1] = [mx, my - 0.05, 0.0]
            lm[mcp + 2] = [mx, my - 0.09, 0.0]
            lm[mcp + 3] = [mx, my - 0.13, 0.0]
        else:
            lm[mcp + 1] = [mx, my - 0.04, -0.02]
            lm[mcp + 2] = [mx, my, -0.05]
            lm[mcp + 3] = [mx, my + 0.03, -0.03]

    lm[1] = [cx - 0.06, 0.76, 0.0]
    lm[2] = [cx - 0.11, 0.71, 0.0]
    if pose == "OPEN":
        lm[3] = [cx - 0.15, 0.66, 0.0]
        lm[4] = [cx - 0.19, 0.62, 0.0]
    elif pose == "PINCH":
        lm[3] = [cx - 0.10, 0.55, 0.0]
        lm[4] = [lm[8][0] + 0.01, lm[8][1], 0.0]
    else:
        lm[3] = [cx - 0.13, 0.69, 0.0]
        lm[4] = [cx - 0.15, 0.66, 0.0]
    return lm


# ---------------------------------------------------------------------------
# 1. Phase 1 Legacy Exports Preservation + vision_sync.preprocess_camera_frame_rs
# ---------------------------------------------------------------------------


def test_phase1_legacy_exports_preserved() -> None:
    required_symbols = (
        "version",
        "backend_info",
        "RustAtomicFrameSlot",
        "map_landmark_to_canvas",
        "map_landmarks_batch_to_canvas",
        "compute_camera_viewport_rect",
        "apply_dpi_deadzone_rs",
        "preprocess_camera_frame_rs",
        "RustOneEuroFilter1D",
        "RustOneEuroFilter2D",
        "RustOneEuroFilter3D",
        "RustDualProfileOneEuro2D",
        "RustVelocityDampedTracker2D",
        "RustKinematic60HzExtrapolator",
        "RustKalmanVelocityPredictor2D",
        "RustSwipeDetector",
        "RustGestureStateMachine",
        "RustDrawingStrokeFsm",
        "RustDualHandStateMachine",
        "classify_hand_3d_rs",
        "compute_dual_hand_kinematics_rs",
        "select_primary_teacher_hand_rs",
        "joint_angle_3d_deg",
        "cosine_similarity_vec",
        "compute_3d_hand_interaction_rs",
        "RustGeometry3DScene",
        "RustVoiceCommandRouter",
        "route_vietnamese_voice_rs",
        "RustSecurityStore",
        "dpapi_encrypt_string_rs",
        "dpapi_decrypt_string_rs",
        "hash_pin_argon2id_rs",
        "verify_pin_argon2id_rs",
        "verify_file_sha256_streaming_rs",
        "RustSpatialIndex",
        "RustModelDownloader",
    )
    for sym in required_symbols:
        assert hasattr(rs, sym), f"Missing required export airteach_core_rs.{sym}"
    assert "2.0.0" in rs.version()


def test_preprocess_camera_frame_mirror_clahe_and_lighting() -> None:
    # 1. Exact horizontal mirror without CLAHE or gamma change
    w, h, ch = 16, 8, 3
    rng = np.random.default_rng(7)
    arr = rng.integers(80, 180, size=(h, w, ch), dtype=np.uint8)
    out_bytes, mode, gamma = rs.preprocess_camera_frame_rs(
        arr.tobytes(), w, h, ch, mirror_flip=True, enable_clahe=False, gamma=1.0
    )
    out_arr = np.frombuffer(out_bytes, dtype=np.uint8).reshape(h, w, ch)
    np.testing.assert_array_equal(out_arr, arr[:, ::-1, :])
    assert gamma == pytest.approx(1.0)
    assert mode in ("NORMAL", "LOW_CONTRAST")

    # 2. Dark classroom frame -> LOW_LIGHT + CLAHE + adaptive gamma boosts mean luma & contrast
    dw, dh = 320, 240
    grad_x = np.linspace(15, 48, dw, dtype=np.uint8)[None, :, None]
    grad_y = np.linspace(0, 12, dh, dtype=np.uint8)[:, None, None]
    dark = np.broadcast_to((grad_x + grad_y).astype(np.uint8), (dh, dw, 3)).copy()
    t0 = time.perf_counter()
    bright_bytes, dark_mode, dark_gamma = rs.preprocess_camera_frame_rs(
        dark.tobytes(), dw, dh, 3, mirror_flip=True, enable_clahe=True, gamma=0.0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    bright = np.frombuffer(bright_bytes, dtype=np.uint8).reshape(dh, dw, 3)

    assert dark_mode == "LOW_LIGHT"
    assert dark_gamma < 0.90
    assert float(bright.mean()) > float(dark.mean()) + 25.0
    assert float(bright.std()) > float(dark.std())
    assert elapsed_ms < 40.0, f"Single-pass Rust CLAHE took too long: {elapsed_ms:.2f}ms"


# ---------------------------------------------------------------------------
# 2. gesture_fsm.compute_3d_hand_interaction_rs
# ---------------------------------------------------------------------------


def test_compute_3d_hand_interaction_all_modes() -> None:
    # IDLE
    idle = json.loads(rs.compute_3d_hand_interaction_rs(None, None, "{}", 0.016))
    assert idle["mode"] == "IDLE"
    assert idle["neon_finger_pairs"] == []

    # Single-hand modes
    s_ptr = json.loads(rs.compute_3d_hand_interaction_rs(None, _make_hand_3d(0.6, "INDEX"), "{}", 0.016))
    assert s_ptr["mode"] == "SINGLE_POINTER"

    s_draw = json.loads(rs.compute_3d_hand_interaction_rs(None, _make_hand_3d(0.6, "PINCH"), "{}", 0.016))
    assert s_draw["mode"] == "SINGLE_DRAW"

    s_erase = json.loads(rs.compute_3d_hand_interaction_rs(_make_hand_3d(0.4, "OPEN"), None, "{}", 0.016))
    assert s_erase["mode"] == "SINGLE_ERASE"

    # Two open palms -> NEON_STRINGS with 5 fingertip pairs (4, 8, 12, 16, 20)
    left_open = _make_hand_3d(0.28, "OPEN")
    right_open = _make_hand_3d(0.72, "OPEN")
    neon = json.loads(rs.compute_3d_hand_interaction_rs(left_open, right_open, "{}", 0.016))
    assert neon["mode"] == "NEON_STRINGS"
    assert len(neon["neon_finger_pairs"]) == 5
    for idx_in_list, tip_idx in enumerate((4, 8, 12, 16, 20)):
        lp, rp = neon["neon_finger_pairs"][idx_in_list]
        assert lp[0] == pytest.approx(left_open[tip_idx][0], abs=1e-6)
        assert rp[0] == pytest.approx(right_open[tip_idx][0], abs=1e-6)

    # Two fists translating right -> TWO_HAND_ORBIT_3D with positive yaw
    fl1, fr1 = _make_hand_3d(0.30, "FIST"), _make_hand_3d(0.70, "FIST")
    o1_raw = rs.compute_3d_hand_interaction_rs(fl1, fr1, "{}", 0.016)
    o1 = json.loads(o1_raw)
    assert o1["mode"] == "TWO_HAND_ORBIT_3D"
    fl2, fr2 = _make_hand_3d(0.36, "FIST"), _make_hand_3d(0.76, "FIST")
    o2 = json.loads(rs.compute_3d_hand_interaction_rs(fl2, fr2, o1_raw, 0.016))
    assert o2["mode"] == "TWO_HAND_ORBIT_3D"
    assert o2["orbit_yaw_deg"] > 6.0

    # Two pinches spreading apart -> TWO_HAND_ZOOM_3D with scale_factor > 1.05
    pl1, pr1 = _make_hand_3d(0.30, "PINCH"), _make_hand_3d(0.65, "PINCH")
    z1_raw = rs.compute_3d_hand_interaction_rs(pl1, pr1, "{}", 0.016)
    z2 = json.loads(
        rs.compute_3d_hand_interaction_rs(pl1, _make_hand_3d(0.80, "PINCH"), z1_raw, 0.016)
    )
    assert z2["mode"] == "TWO_HAND_ZOOM_3D"
    assert z2["scale_factor"] > 1.05

    # Pinch + Index spreading -> TWO_HAND_EXTEND_EDGE with positive ray_extend_delta
    e1_raw = rs.compute_3d_hand_interaction_rs(pl1, _make_hand_3d(0.65, "INDEX"), "{}", 0.016)
    e2 = json.loads(
        rs.compute_3d_hand_interaction_rs(pl1, _make_hand_3d(0.82, "INDEX"), e1_raw, 0.016)
    )
    assert e2["mode"] == "TWO_HAND_EXTEND_EDGE"
    assert e2["ray_extend_delta"] > 0.02


# ---------------------------------------------------------------------------
# 3. geometry_3d.RustGeometry3DScene
# ---------------------------------------------------------------------------


def test_geometry_3d_scene_solids_hidden_lines_planes_sphere_and_commands() -> None:
    scene = rs.RustGeometry3DScene()

    # Starts with PYRAMID_SABCD ready to teach, with both visible (solid) and hidden (dashed) edges
    snap0 = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))
    assert snap0["solid_kind"] == "PYRAMID_SABCD"
    assert "S.ABCD" in snap0["solid_label_vi"]
    vis_edges = [e for e in snap0["edges"] if e["visible"]]
    hid_edges = [e for e in snap0["edges"] if not e["visible"]]
    assert len(vis_edges) >= 4
    assert len(hid_edges) >= 2

    # Special points: midpoint, ratio point, centroid, segment, infinite line, extend, remove
    mx, my, mz = scene.add_midpoint("M", "S", "B")
    assert mx == pytest.approx(-0.55, abs=1e-4)
    assert my == pytest.approx(0.225, abs=1e-4)
    assert mz == pytest.approx(0.45, abs=1e-4)

    nx, ny, nz = scene.add_ratio_point("N", "S", "C", 0.25)
    assert all(np.isfinite([nx, ny, nz]))
    gx, gy, gz = scene.add_centroid("G", "A", "B", "C")
    assert gy == pytest.approx(-0.9, abs=1e-4)

    assert scene.connect_segment("M", "D") is True
    assert scene.add_infinite_line("D", "M") is True
    assert scene.extend_edge("C", "N", 1.8) is True

    # 3-point cutting plane (MCD) -> convex 4-vertex cross-section MNCD with color change
    assert scene.set_plane_from_points("MCD", "M", "C", "D") is True
    scene.set_cross_section_color("xanh dương")
    snap_cs = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))
    assert len(snap_cs["planes"]) == 1
    assert len(snap_cs["cross_sections"]) == 1
    cs0 = snap_cs["cross_sections"][0]
    assert cs0["plane_name"] == "MCD"
    assert len(cs0["points2d"]) == 4
    assert len(cs0["points3d"]) == 4
    assert cs0["area"] > 0.5
    assert cs0["color_rgba"][2] > cs0["color_rgba"][0]  # Blue dominant

    # Remove plane & custom element
    assert scene.remove_element("DM") is True
    assert scene.remove_plane("MCD") is True

    # Switch through every supported solid and validate snapshots
    for kind in ("BOX", "CUBE", "PYRAMID_SABC", "PRISM_ABC", "CYLINDER", "CONE", "SPHERE"):
        assert scene.set_solid(kind) == kind
        s = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.25))
        assert s["solid_kind"] == kind
        assert len(s["vertices"]) >= 1

    # CUBE + horizontal plane (P) + dynamic sphere (S) -> square cross-section (area=4) + 64-pt circle
    scene.set_solid("CUBE")
    scene.add_default_plane("P")
    scene.add_sphere(1.0)
    scene.set_cross_section_color("vàng")
    snap_sp = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))
    assert snap_sp["cross_sections"][0]["area"] == pytest.approx(4.0, abs=1e-2)
    assert snap_sp["sphere"] is not None
    assert len(snap_sp["sphere"]["circle_intersections2d"]) == 1
    assert len(snap_sp["sphere"]["circle_intersections2d"][0]) == 64

    # Sphere scale / move / remove + plane translate / tilt
    r_before = snap_sp["sphere"]["radius3d"]
    scene.scale_sphere(0.75)
    scene.move_sphere("LEFT", 2)
    scene.translate_plane("P", "DOWN", 0.2)
    scene.tilt_plane("P", 15.0, 10.0)
    snap_moved = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))
    assert snap_moved["sphere"]["radius3d"] == pytest.approx(r_before * 0.75, abs=1e-4)
    assert snap_moved["sphere"]["center3d"][0] == pytest.approx(-0.5, abs=1e-4)
    scene.remove_sphere()
    assert json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))["sphere"] is None

    # Camera orbit, auto-rotate, stop, zoom
    scene.rotate_camera(12.0, -5.0)
    yaw_before = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))["camera_yaw_deg"]
    scene.set_auto_rotate(40.0, 0.0)
    scene.step_animation(0.25)
    yaw_after = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))["camera_yaw_deg"]
    assert yaw_after == pytest.approx(yaw_before + 10.0, abs=1e-2)
    scene.stop_motion()
    scene.step_animation(0.25)
    assert json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))["camera_yaw_deg"] == pytest.approx(
        yaw_after, abs=1e-3
    )
    scene.zoom_camera(1.25)
    assert json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))["camera_zoom"] == pytest.approx(
        1.25, abs=1e-3
    )

    # Atomic JSON command execution
    res = json.loads(
        scene.apply_command_json(json.dumps({"action": "SET_SOLID", "params": {"kind": "PYRAMID_SABCD"}}))
    )
    assert res["ok"] is True
    assert res["action"] == "SET_SOLID"
    assert "S.ABCD" in res["message_vi"]


# ---------------------------------------------------------------------------
# 4. voice_router.RustVoiceCommandRouter & route_vietnamese_voice_rs
# ---------------------------------------------------------------------------


def test_voice_router_lecture_gate_commands_and_multistep_execution() -> None:
    router = rs.RustVoiceCommandRouter()

    # Strict Lecture Gate: unawakened, low confidence, explanatory lecture -> SILENT_DROP
    silent_inputs = [
        ("vẽ hình chóp S.ABCD", False, 0.99),
        ("AirTeach ơi, vẽ hình chóp S.ABCD", True, 0.35),
        ("ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé", True, 0.96),
        ("AirTeach ơi, các em xem mặt phẳng này cắt hình chóp theo giao tuyến nào", True, 0.95),
        ("AirTeach ơi, như vậy ta thấy hai đường thẳng song song với nhau", True, 0.95),
        ("AirTeach ơi, theo định lý về giao tuyến của ba mặt phẳng ta suy ra", True, 0.95),
        ("Trợ lý ơi, hôm nay lớp mình làm bài kiểm tra mười lăm phút nhé", True, 0.95),
    ]
    for txt, wake, conf in silent_inputs:
        out = json.loads(rs.route_vietnamese_voice_rs(txt, wake_triggered=wake, asr_confidence=conf))
        assert out["decision"] == "SILENT_DROP", f"Expected SILENT_DROP for {txt!r}, got {out}"
        assert out["commands"] == []
        assert out["feedback_vi"] == ""

    # Complete single-command catalog + <10ms latency budget
    single_cases = [
        ("AirTeach ơi, chuyển sang hình không gian", "SWITCH_MODE", {"mode": "GEOMETRY_3D"}),
        ("Trợ lý ơi, chế độ bảng trắng", "SWITCH_MODE", {"mode": "WHITEBOARD"}),
        ("airteach oi chế độ vẽ", "SWITCH_MODE", {"mode": "DRAW"}),
        ("tro ly oi dây neon", "SWITCH_MODE", {"mode": "NEON_STRINGS"}),
        ("AirTeach ơi, trình chiếu tài liệu", "SWITCH_MODE", {"mode": "DOCUMENT"}),
        ("AirTeach ơi, đổi hình", "CYCLE_SOLID", {}),
        ("AirTeach ơi, vẽ hình hộp", "SET_SOLID", {"kind": "BOX"}),
        ("AirTeach ơi, vẽ hình lập phương", "SET_SOLID", {"kind": "CUBE"}),
        ("AirTeach ơi, vẽ hình chóp S.ABCD", "SET_SOLID", {"kind": "PYRAMID_SABCD"}),
        ("AirTeach ơi, vẽ hình chóp S.ABC", "SET_SOLID", {"kind": "PYRAMID_SABC"}),
        ("AirTeach ơi, vẽ lăng trụ", "SET_SOLID", {"kind": "PRISM_ABC"}),
        ("AirTeach ơi, vẽ hình trụ", "SET_SOLID", {"kind": "CYLINDER"}),
        ("AirTeach ơi, vẽ hình nón", "SET_SOLID", {"kind": "CONE"}),
        ("AirTeach ơi, thêm mặt cầu", "ADD_SPHERE", {}),
        ("AirTeach ơi, mặt cầu nhỏ lại", "SCALE_SPHERE", {}),
        ("AirTeach ơi, mặt cầu to lên", "SCALE_SPHERE", {}),
        ("AirTeach ơi, mặt cầu sang phải 4 lần", "MOVE_SPHERE", {"dir": "RIGHT", "steps": 4}),
        ("AirTeach ơi, thêm mặt phẳng", "ADD_PLANE", {"name": "P"}),
        ("AirTeach ơi, hạ thấp mặt phẳng P", "MOVE_PLANE", {"dir": "DOWN"}),
        ("AirTeach ơi, nâng cao mặt phẳng P", "MOVE_PLANE", {"dir": "UP"}),
        ("AirTeach ơi, xuống nữa", "MOVE_PLANE", {"dir": "DOWN"}),
        ("AirTeach ơi, lên nữa", "MOVE_PLANE", {"dir": "UP"}),
        ("AirTeach ơi, nghiêng mặt phẳng P", "TILT_PLANE", {}),
        ("AirTeach ơi, vẽ mặt phẳng MCD", "DEFINE_PLANE_3PTS", {"name": "MCD", "p1": "M", "p2": "C", "p3": "D"}),
        ("AirTeach ơi, xóa mặt phẳng MCD", "REMOVE_PLANE", {"name": "MCD"}),
        ("AirTeach ơi, tô màu thiết diện", "FILL_CROSS_SECTION", {"visible": True}),
        ("AirTeach ơi, thiết diện màu xanh lá", "FILL_CROSS_SECTION", {"color": "green"}),
        ("AirTeach ơi, thiết diện màu cam", "FILL_CROSS_SECTION", {"color": "orange"}),
        ("AirTeach ơi, M là trung điểm SB", "ADD_MIDPOINT", {"name": "M", "p1": "S", "p2": "B"}),
        ("AirTeach ơi, nối MD", "CONNECT_SEGMENT", {"p1": "M", "p2": "D"}),
        ("AirTeach ơi, kéo dài AQ", "EXTEND_EDGE", {"p1": "A", "p2": "Q"}),
        ("AirTeach ơi, nối đường thẳng DM", "ADD_INFINITE_LINE", {"p1": "D", "p2": "M"}),
        ("AirTeach ơi, xóa đường thẳng DM", "REMOVE_ELEMENT", {"target": "DM"}),
        ("AirTeach ơi, xoay sang trái", "ROTATE_VIEW", {"dir": "LEFT"}),
        ("AirTeach ơi, dừng", "STOP_VIEW", {}),
        ("AirTeach ơi, phóng to", "ZOOM_VIEW", {"dir": "IN"}),
        ("AirTeach ơi, thu nhỏ", "ZOOM_VIEW", {"dir": "OUT"}),
        ("AirTeach ơi, trang tiếp theo", "NEXT_SLIDE", {}),
        ("AirTeach ơi, quay lại trang trước", "PREV_SLIDE", {}),
        ("AirTeach ơi, hoàn tác", "UNDO", {}),
        ("AirTeach ơi, xóa bảng", "CLEAR_BOARD", {}),
    ]
    for phrase, expected_action, expected_subset in single_cases:
        res: Dict[str, Any] = json.loads(router.route(phrase, wake_triggered=True, asr_confidence=0.95))
        assert res["decision"] == "INSTANT_EXEC", f"{phrase!r} -> {res}"
        assert res["latency_us"] < 10_000, f"Latency exceeded 10ms: {res['latency_us']}us"
        cmd = res["commands"][0]
        assert cmd["action"] == expected_action, f"{phrase!r} -> {cmd}"
        for k, v in expected_subset.items():
            assert cmd["params"][k] == v, f"{phrase!r}: param {k} expected {v!r}, got {cmd['params']}"

    # Multi-clause prompt -> LLM_DECOMPOSE + complete ordered offline fallback_commands
    multi_phrase = (
        "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, "
        "vẽ mặt phẳng MCD và tô màu thiết diện xanh"
    )
    multi = json.loads(rs.route_vietnamese_voice_rs(multi_phrase, wake_triggered=True, asr_confidence=0.94))
    assert multi["decision"] == "LLM_DECOMPOSE"
    assert multi["latency_us"] < 10_000
    fb = multi["fallback_commands"]
    assert [c["action"] for c in fb] == [
        "SET_SOLID",
        "ADD_MIDPOINT",
        "DEFINE_PLANE_3PTS",
        "FILL_CROSS_SECTION",
    ]

    # End-to-end offline execution onto RustGeometry3DScene
    scene = rs.RustGeometry3DScene()
    for step in fb:
        applied = json.loads(scene.apply_command_json(json.dumps(step)))
        assert applied["ok"] is True, f"Failed step {step}: {applied}"
    snap = json.loads(scene.build_render_snapshot(1280.0, 720.0, 1.0))
    assert snap["solid_kind"] == "PYRAMID_SABCD"
    assert len(snap["cross_sections"]) == 1
    assert len(snap["cross_sections"][0]["points3d"]) == 4
    assert snap["cross_sections"][0]["color_name"] == "blue"


# ---------------------------------------------------------------------------
# 5. security_store: DPAPI, Argon2id, Streaming SHA-256, SQLite Store & Migration
# ---------------------------------------------------------------------------


def test_security_store_dpapi_argon2_sha256_and_legacy_migration(tmp_path: Path) -> None:
    # 1. Real Windows DPAPI round-trip
    secret = "AIzaSy-test-dpapi-secret-việt-nam-2026"
    token = rs.dpapi_encrypt_string_rs(secret)
    assert token.startswith("dpapi:v1:")
    assert secret not in token
    assert rs.dpapi_decrypt_string_rs(token) == secret
    with pytest.raises(ValueError):
        rs.dpapi_decrypt_string_rs("not-a-dpapi-token")

    # 2. Argon2id PIN hashing
    phc = rs.hash_pin_argon2id_rs("482910")
    assert phc.startswith("$argon2id$")
    assert rs.verify_pin_argon2id_rs("482910", phc) is True
    assert rs.verify_pin_argon2id_rs("482911", phc) is False

    # 3. Streaming 256KB SHA-256 verification & auto-delete on 1-byte corruption or empty hash
    payload = bytes((i % 251) for i in range(600_000))
    expected_sha = hashlib.sha256(payload).hexdigest()

    good_file = tmp_path / "model_valid.gguf"
    good_file.write_bytes(payload)
    ok, actual = rs.verify_file_sha256_streaming_rs(str(good_file), expected_sha, True)
    assert ok is True
    assert actual == expected_sha
    assert good_file.exists()

    corrupted = bytearray(payload)
    corrupted[300_000] ^= 0xFF
    bad_file = tmp_path / "model_corrupted.gguf"
    bad_file.write_bytes(bytes(corrupted))
    ok_bad, actual_bad = rs.verify_file_sha256_streaming_rs(str(bad_file), expected_sha, True)
    assert ok_bad is False
    assert actual_bad != expected_sha
    assert not bad_file.exists(), "1-byte corrupted file must be deleted when delete_on_mismatch=True"

    empty_hash_file = tmp_path / "model_empty_sha.gguf"
    empty_hash_file.write_bytes(payload)
    ok_empty, _ = rs.verify_file_sha256_streaming_rs(str(empty_hash_file), "", True)
    assert ok_empty is False
    assert not empty_hash_file.exists(), "Empty expected SHA-256 must fail and delete file"

    # 4. Bundled SQLite WAL RustSecurityStore
    db_path = tmp_path / "secure" / "vault.sqlite3"
    store = rs.RustSecurityStore(str(db_path))
    store.store_api_key("gemini", "AIza-vault-secret-999")
    assert store.load_api_key("gemini") == "AIza-vault-secret-999"
    # Plaintext key must never appear anywhere inside SQLite DB or WAL files
    for p in (db_path, tmp_path / "secure" / "vault.sqlite3-wal"):
        if p.exists():
            assert b"AIza-vault-secret-999" not in p.read_bytes()
    assert store.delete_api_key("gemini") is True
    assert store.load_api_key("gemini") is None

    emb = [float(i) / 128.0 - 0.5 for i in range(128)]
    store.upsert_teacher_account("Co_Mai", "Cô Mai", "1357", emb)
    store.upsert_teacher_account("Thay_Hung", "Thầy Hùng", "2468", None)
    assert store.verify_teacher_pin("co_mai", "1357") is True
    assert store.verify_teacher_pin("co_mai", "9999") is False
    loaded_emb = store.load_teacher_face_embedding("co_mai")
    assert loaded_emb is not None and len(loaded_emb) == 128
    np.testing.assert_allclose(loaded_emb, emb, rtol=1e-6, atol=1e-6)
    assert store.load_teacher_face_embedding("thay_hung") is None

    accounts = store.list_teacher_accounts()
    assert ("co_mai", "Cô Mai", True) in accounts
    assert ("thay_hung", "Thầy Hùng", False) in accounts

    # 5. Legacy plaintext migration: config.json + users_db.json (PBKDF2) + real NumPy .npy
    legacy_dir = tmp_path / "legacy_appdata"
    emb_dir = legacy_dir / "face_embeddings"
    emb_dir.mkdir(parents=True)

    (legacy_dir / "config.json").write_text(
        json.dumps({"ui_gemini_api_key": "AIza-legacy-plaintext-key", "theme": "dark"}),
        encoding="utf-8",
    )
    legacy_npy = emb_dir / "co_thao.npy"
    legacy_arr = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)
    np.save(str(legacy_npy), legacy_arr)

    salt = "00112233445566778899aabbccddeeff"
    dk = hashlib.pbkdf2_hmac("sha256", b"7788", salt.encode("ascii"), 120_000).hex()
    (legacy_dir / "users_db.json").write_text(
        json.dumps(
            [
                {
                    "username": "co_thao",
                    "full_name": "Cô Thảo",
                    "pin_hash": f"pbkdf2_sha256${salt}${dk}",
                    "face_embedding_path": str(legacy_npy).replace("\\", "/"),
                }
            ]
        ),
        encoding="utf-8",
    )

    migrated = store.migrate_legacy_plaintext_files(str(legacy_dir))
    assert migrated == 2
    assert store.load_api_key("gemini") == "AIza-legacy-plaintext-key"
    cfg_after = json.loads((legacy_dir / "config.json").read_text(encoding="utf-8"))
    assert "ui_gemini_api_key" not in cfg_after
    assert cfg_after["theme"] == "dark"
    assert not legacy_npy.exists()
    assert not (legacy_dir / "users_db.json").exists()
    assert store.verify_teacher_pin("co_thao", "7788") is True
    assert store.verify_teacher_pin("co_thao", "1111") is False
    migrated_emb = store.load_teacher_face_embedding("co_thao")
    assert migrated_emb is not None
    np.testing.assert_allclose(migrated_emb, legacy_arr.flatten(), rtol=1e-6, atol=1e-6)
