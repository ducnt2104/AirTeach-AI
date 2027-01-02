mod downloader;
mod ffi_guard;
mod filters;
mod geometry_3d;
mod gesture_fsm;
mod image_prep;
mod security_store;
mod spatial_index;
mod stroke_engine;
mod vision_sync;
mod voice_router;

use pyo3::prelude::*;

use downloader::{
    build_mirror_urls_rs, check_free_disk_space_rs, compute_sha256_file_rs, verify_gguf_header_rs,
    RustModelDownloader,
};
use filters::{
    map_workspace_with_sensitivity_rs, RustDualProfileOneEuro2D, RustKalmanVelocityPredictor2D,
    RustKinematic60HzExtrapolator, RustOneEuroFilter1D, RustOneEuroFilter2D, RustOneEuroFilter3D,
    RustVelocityDampedTracker2D,
};
use vision_sync::{
    apply_dpi_deadzone_rs, compute_camera_viewport_rect, map_landmark_to_canvas,
    map_landmarks_batch_to_canvas, preprocess_camera_frame_rs, RustAtomicFrameSlot,
};
use gesture_fsm::{
    classify_hand_3d_rs, compute_3d_hand_interaction_rs, compute_dual_hand_kinematics_rs,
    cosine_similarity_vec, joint_angle_3d_deg, select_primary_teacher_hand_rs,
    RustDrawingStrokeFsm, RustDualHandStateMachine, RustGestureStateMachine, RustSwipeDetector,
};
use geometry_3d::RustGeometry3DScene;
use security_store::{
    dpapi_decrypt_string_rs, dpapi_encrypt_string_rs, hash_pin_argon2id_rs,
    verify_file_sha256_streaming_rs, verify_pin_argon2id_rs, RustSecurityStore,
};
use voice_router::{route_vietnamese_voice_rs, RustVoiceCommandRouter};
use image_prep::{
    analyze_frame_luma_rs, apply_gamma_contrast_rs, auto_balance_classroom_frame_rs,
    compute_roi_crop_box_rs, preprocess_image_resize_sharpen_rs,
};
use spatial_index::RustSpatialIndex;
use stroke_engine::{
    catmull_rom_spline_rs, compute_calligraphy_widths_rs, hit_test_objects_rs,
    hit_test_polyline_rs, interpolate_bridge_points_rs, marquee_select_objects_rs,
    process_smart_ink_rs, rdp_simplify_2d, rdp_simplify_rs, resample_arc_length_rs,
    snap_geometric_shape_rs,
};

#[pyfunction]
fn version() -> &'static str {
    "airteach_core_rs 2.0.0"
}

#[pyfunction]
fn backend_info() -> &'static str {
    "airteach_core_rs 2.0.0 (Rust PyO3 native: One-Euro + VelocityDampedTracker + GestureFSM + StrokeFSM + SmartInk + Quadtree + ImagePrep + ResumableDownloader + CameraCLAHE + Hand3D + Geometry3D + VoiceRouter + SecurityStore)"
}

#[pymodule]
fn airteach_core_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Filters & 1:1 tracking
    m.add_class::<RustOneEuroFilter1D>()?;
    m.add_class::<RustOneEuroFilter2D>()?;
    m.add_class::<RustOneEuroFilter3D>()?;
    m.add_class::<RustDualProfileOneEuro2D>()?;
    m.add_class::<RustVelocityDampedTracker2D>()?;
    m.add_class::<RustKinematic60HzExtrapolator>()?;
    m.add_class::<RustKalmanVelocityPredictor2D>()?;
    m.add_function(wrap_pyfunction!(map_workspace_with_sensitivity_rs, m)?)?;

    // Vision Frame-Overlay Sync & Unified 1:1 Coordinate Mapping
    m.add_class::<RustAtomicFrameSlot>()?;
    m.add_function(wrap_pyfunction!(map_landmark_to_canvas, m)?)?;
    m.add_function(wrap_pyfunction!(map_landmarks_batch_to_canvas, m)?)?;
    m.add_function(wrap_pyfunction!(compute_camera_viewport_rect, m)?)?;
    m.add_function(wrap_pyfunction!(apply_dpi_deadzone_rs, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess_camera_frame_rs, m)?)?;

    // Gesture FSM & dual-hand
    m.add_class::<RustSwipeDetector>()?;
    m.add_class::<RustGestureStateMachine>()?;
    m.add_class::<RustDrawingStrokeFsm>()?;
    m.add_class::<RustDualHandStateMachine>()?;
    m.add_function(wrap_pyfunction!(classify_hand_3d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dual_hand_kinematics_rs, m)?)?;
    m.add_function(wrap_pyfunction!(select_primary_teacher_hand_rs, m)?)?;
    m.add_function(wrap_pyfunction!(joint_angle_3d_deg, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_similarity_vec, m)?)?;
    m.add_function(wrap_pyfunction!(compute_3d_hand_interaction_rs, m)?)?;

    // Phase 2: 3D Geometry Scene (glam), Vietnamese Voice Router, Security Store
    m.add_class::<RustGeometry3DScene>()?;
    m.add_class::<RustVoiceCommandRouter>()?;
    m.add_function(wrap_pyfunction!(route_vietnamese_voice_rs, m)?)?;
    m.add_class::<RustSecurityStore>()?;
    m.add_function(wrap_pyfunction!(dpapi_encrypt_string_rs, m)?)?;
    m.add_function(wrap_pyfunction!(dpapi_decrypt_string_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hash_pin_argon2id_rs, m)?)?;
    m.add_function(wrap_pyfunction!(verify_pin_argon2id_rs, m)?)?;
    m.add_function(wrap_pyfunction!(verify_file_sha256_streaming_rs, m)?)?;

    // Smart Ink, geometry & hit-testing
    m.add_function(wrap_pyfunction!(rdp_simplify_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rdp_simplify_2d, m)?)?;
    m.add_function(wrap_pyfunction!(resample_arc_length_rs, m)?)?;
    m.add_function(wrap_pyfunction!(catmull_rom_spline_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_calligraphy_widths_rs, m)?)?;
    m.add_function(wrap_pyfunction!(process_smart_ink_rs, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_bridge_points_rs, m)?)?;
    m.add_function(wrap_pyfunction!(snap_geometric_shape_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hit_test_polyline_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hit_test_objects_rs, m)?)?;
    m.add_function(wrap_pyfunction!(marquee_select_objects_rs, m)?)?;

    // Spatial Index (Quadtree / AABB)
    m.add_class::<RustSpatialIndex>()?;

    // Image preprocessing & classroom lighting balance
    m.add_function(wrap_pyfunction!(analyze_frame_luma_rs, m)?)?;
    m.add_function(wrap_pyfunction!(apply_gamma_contrast_rs, m)?)?;
    m.add_function(wrap_pyfunction!(auto_balance_classroom_frame_rs, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess_image_resize_sharpen_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_roi_crop_box_rs, m)?)?;

    // Production Local AI Resumable Downloader
    m.add_class::<RustModelDownloader>()?;
    m.add_function(wrap_pyfunction!(build_mirror_urls_rs, m)?)?;
    m.add_function(wrap_pyfunction!(check_free_disk_space_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_sha256_file_rs, m)?)?;
    m.add_function(wrap_pyfunction!(verify_gguf_header_rs, m)?)?;

    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use downloader::{
        build_mirror_urls_core, check_free_disk_space_core, compute_sha256_file_core,
        download_model_core, verify_gguf_header_core,
    };
    use filters::{
        map_workspace_with_sensitivity_core, RustKinematic60HzExtrapolator, RustOneEuroFilter2D,
        RustVelocityDampedTracker2D,
    };
    use gesture_fsm::{select_primary_teacher_hand_core, RustDrawingStrokeFsm, RustSwipeDetector};
    use image_prep::{analyze_frame_luma_core, auto_balance_classroom_core};
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicBool;
    use stroke_engine::{
        compute_calligraphy_widths_core, deadzone_filter_core, interpolate_bridge_points_core,
        process_smart_ink_core, snap_geometric_shape_core,
    };

    #[test]
    fn test_one_euro_and_velocity_damped_tracker_zero_overshoot() {
        let mut tracker = RustVelocityDampedTracker2D::new_inner(
            1.8, 4.2, 1.0, 0.001, 0.62, 0.96, 0.65, 0.12, 0.88, 1.0,
        );
        // Move quickly from 0.2 -> 0.6 then suddenly stop at 0.6
        let mut last = (0.0, 0.0);
        for i in 0..10 {
            let x = 0.2 + (i as f64) * 0.04;
            last = tracker.update_inner(x, 0.5, (i as f64) * 0.016, false);
            assert!(
                last.0 <= x + 1e-6,
                "Tracker must never overshoot target x={x}, got {}",
                last.0
            );
        }
        // Hold steady at 0.6 -> must converge smoothly without exceeding 0.6
        for i in 10..20 {
            let p = tracker.update_inner(0.6, 0.5, (i as f64) * 0.016, false);
            assert!(p.0 <= 0.6 + 1e-6, "Stop overshoot detected: {}", p.0);
            last = p;
        }
        assert!((last.0 - 0.6).abs() < 0.02);

        // NaN/Inf resilience on OneEuroFilter2D
        let mut f2 = RustOneEuroFilter2D::new_inner(2.0, 4.0, 1.0);
        let p0 = f2.filter_inner(0.3, 0.4, 0.0);
        let p_bad = f2.filter_inner(f64::NAN, f64::INFINITY, 0.016);
        assert!(p_bad.0.is_finite() && p_bad.1.is_finite());
        assert!((p_bad.0 - p0.0).abs() < 1e-6);
    }

    #[test]
    fn test_causal_extrapolator_never_overshoots() {
        let mut ex = RustKinematic60HzExtrapolator::new_inner(8.0, 6.5, 1.0, 0.16);
        ex.ingest_vision_inner(Some((0.2, 0.5)), 0.0);
        ex.ingest_vision_inner(Some((0.35, 0.5)), 0.033);
        let (pt, ok) = ex.sample_60hz_inner(0.050);
        assert!(ok);
        let p = pt.unwrap();
        assert!(p.0 >= 0.2 && p.0 <= 0.35 + 1e-6);
    }

    #[test]
    fn test_safe_active_margin_and_sensitivity_mapping() {
        let center = map_workspace_with_sensitivity_core(0.5, 0.5, 0.12, 0.88, 1.4, 0.5, 0.5);
        assert!((center.0 - 0.5).abs() < 1e-6);
        assert!((center.1 - 0.5).abs() < 1e-6);

        let low_sens = map_workspace_with_sensitivity_core(0.7, 0.5, 0.12, 0.88, 0.6, 0.5, 0.5);
        let high_sens = map_workspace_with_sensitivity_core(0.7, 0.5, 0.12, 0.88, 1.5, 0.5, 0.5);
        assert!(high_sens.0 > low_sens.0);
        assert!(high_sens.0 <= 1.0 && low_sens.0 >= 0.5);
    }

    #[test]
    fn test_stroke_fsm_hysteresis_occlusion_grace_and_gap_bridging() {
        // Hysteresis: Pinch-In < 0.42, Pinch-Out > 0.62, Occlusion Grace = 220ms
        let mut fsm = RustDrawingStrokeFsm::new_inner(0.42, 0.62, 2, 220.0, 100.0, 260.0, 10.0, 200.0);

        // 1. Enter drawing after 2 frames below 0.42
        let u1 = fsm.step_inner(0.0, true, Some((100.0, 100.0)), Some(0.35), "PINCH");
        assert_eq!(u1.action, "NONE");
        let u2 = fsm.step_inner(16.0, true, Some((105.0, 102.0)), Some(0.34), "PINCH");
        assert_eq!(u2.action, "BEGIN_STROKE");
        assert_eq!(u2.hud_mode, "DRAWING");

        // 2. Loosen slightly to 0.55 (between 0.42 and 0.62) -> hysteresis keeps DRAWING alive!
        let u3 = fsm.step_inner(32.0, true, Some((120.0, 106.0)), Some(0.55), "PINCH");
        assert_eq!(u3.action, "APPEND_POINT");
        assert_eq!(u3.hud_mode, "DRAWING");

        // 3. Hand occluded for 180ms (within 220ms grace period) -> HOLD_GRACE without breaking stroke
        let u_drop1 = fsm.step_inner(100.0, false, None, None, "IDLE");
        assert_eq!(u_drop1.action, "HOLD_GRACE");
        assert!(u_drop1.in_grace_period);
        let u_drop2 = fsm.step_inner(210.0, false, None, None, "IDLE");
        assert_eq!(u_drop2.action, "HOLD_GRACE");
        assert!(u_drop2.in_grace_period);

        // 4. Hand reappears 70px away -> seamlessly bridges gap with Hermite points!
        let u_resume = fsm.step_inner(230.0, true, Some((190.0, 120.0)), Some(0.48), "PINCH");
        assert_eq!(u_resume.action, "APPEND_POINT");
        assert!(u_resume.gap_bridged);
        assert!(u_resume.active_points.len() >= 7);

        // 5. Add more points > 100ms tail window then lift finger (`pinch_ratio = 0.72 > 0.62`) -> COMMIT_STROKE
        let _ = fsm.step_inner(360.0, true, Some((210.0, 125.0)), Some(0.45), "PINCH");
        let u_end = fsm.step_inner(390.0, true, Some((215.0, 126.0)), Some(0.72), "HOVER");
        assert_eq!(u_end.action, "COMMIT_STROKE");
        assert!(u_end.committed_points.len() >= 2);
    }

    #[test]
    fn test_heavy_gesture_debounce_and_primary_teacher_hand_lock() {
        let mut fsm = RustDrawingStrokeFsm::new_inner(0.42, 0.62, 2, 220.0, 100.0, 260.0, 10.0, 200.0);
        // Brief 80ms accidental OPEN_PALM flash does NOT fire ERASE
        let a1 = fsm.step_inner(1000.0, true, Some((200.0, 200.0)), Some(0.9), "OPEN_PALM");
        assert_eq!(a1.action, "NONE");
        let a2 = fsm.step_inner(1080.0, true, Some((200.0, 200.0)), Some(0.9), "OPEN_PALM");
        assert_eq!(a2.action, "NONE");
        // Holding >= 200ms fires ERASE reliably
        let a3 = fsm.step_inner(1220.0, true, Some((200.0, 200.0)), Some(0.9), "OPEN_PALM");
        assert_eq!(a3.action, "ERASE");

        // Primary Teacher Lock: small student hand in back vs large teacher hand in front
        let hands = vec![
            (0.02, 0.05, 0.08, 0.12, 0.92), // tiny background student hand near edge
            (0.35, 0.30, 0.55, 0.55, 0.88), // large teacher hand in teaching zone
        ];
        assert_eq!(
            select_primary_teacher_hand_core(&hands, (0.05, 0.05, 0.95, 0.95)),
            Some(1)
        );

        // Swipe detector blocks drawing poses
        let mut sw = RustSwipeDetector::new_inner(0.6, 0.16, 0.85, 0.28, 0.45, 0.14, 0.75);
        for i in 0..6 {
            let (ev, _, _) = sw.push_and_check_inner(0.8 - (i as f64) * 0.08, 0.5, (i as f64) * 0.03, "INDEX");
            assert!(ev.is_none());
        }
    }

    #[test]
    fn test_smart_ink_4_tier_pipeline_and_shape_snap() {
        // Micro-jitter + curve + sharp corner ('L')
        let raw = vec![
            (0.0, 0.0),
            (0.5, 0.4), // micro jitter < 1.75px
            (0.0, 25.0),
            (0.2, 50.0),
            (0.0, 100.0), // sharp 90-deg corner
            (40.0, 100.0),
            (80.0, 100.0),
            (120.0, 100.0),
        ];
        let dz = deadzone_filter_core(&raw, 1.75);
        assert!(dz.len() < raw.len());

        // Straight 'L' legs compress cleanly via RDP while pinning the sharp 90-deg corner
        let (pts, widths) = process_smart_ink_core(&raw, 4.0, 1.75, 1.0, 38.0, 3);
        assert_eq!(pts.len(), widths.len());
        assert!(pts.len() >= 3);
        assert!(widths.iter().all(|&w| w >= 2.5 && w <= 5.5));
        assert!(pts.iter().any(|p| p.0.abs() < 2.0 && (p.1 - 100.0).abs() < 2.0));

        // Curved handwriting stroke densifies smoothly via Centripetal Catmull-Rom
        let curved = vec![
            (0.0, 0.0),
            (18.0, -24.0),
            (46.0, -28.0),
            (72.0, -10.0),
            (86.0, 22.0),
            (64.0, 50.0),
        ];
        let (c_pts, c_widths) = process_smart_ink_core(&curved, 4.0, 1.75, 1.0, 38.0, 3);
        assert_eq!(c_pts.len(), c_widths.len());
        assert!(c_pts.len() >= 12);

        // Hermite gap bridging
        let bridge = interpolate_bridge_points_core(Some((0.0, 0.0)), (10.0, 0.0), (90.0, 0.0), 10.0);
        assert!(bridge.len() >= 6);
        assert!((bridge.last().unwrap().0 - 90.0).abs() < 1e-6);

        // Calligraphy width variation on slow vs fast segments
        let var_pts = vec![
            (0.0, 0.0),
            (2.0, 0.0),
            (4.0, 0.0),
            (28.0, 0.0),
            (56.0, 0.0),
            (84.0, 0.0),
        ];
        let cw = compute_calligraphy_widths_core(&var_pts, 5.0, 0.72, 1.18);
        assert_eq!(cw.len(), var_pts.len());
        assert!(cw[1] > cw[4], "Slow section should be thicker than fast sweep");

        // Circle snapping
        let circle: Vec<(f64, f64)> = (0..=40)
            .map(|k| {
                let a = 2.0 * std::f64::consts::PI * (k as f64) / 40.0;
                (200.0 + 60.0 * a.cos(), 200.0 + 60.0 * a.sin())
            })
            .collect();
        let (stype, conf, closed, _) = snap_geometric_shape_core(circle, 0.18, 0.78);
        assert_eq!(stype, "CIRCLE");
        assert!(closed && conf >= 0.85);
    }

    #[test]
    fn test_spatial_index_5000_strokes_and_eraser_circle() {
        let mut idx = RustSpatialIndex::new_inner(0.0, 0.0, 4000.0, 4000.0, 12, 8);
        for i in 0..5000usize {
            let x = ((i % 100) * 35) as f64;
            let y = ((i / 100) * 35) as f64;
            idx.upsert_inner(format!("s_{}", i), x, y, x + 20.0, y + 20.0, i as i64);
        }
        assert_eq!(idx.len_inner(), 5000);
        let hits = idx.query_eraser_circle_inner(360.0, 360.0, 25.0);
        assert!(!hits.is_empty() && hits.len() < 20);
        assert!(idx.remove_by_key(&hits[0]));
        assert_eq!(idx.len_inner(), 4999);
    }

    #[test]
    fn test_classroom_auto_balance_and_luma() {
        // Dark classroom frame (luma ~ 35) -> must trigger LOW_LIGHT gamma boost
        let dark = vec![35u8; 64 * 64 * 3];
        let (mean0, _, _) = analyze_frame_luma_core(&dark, 64, 64, 3, false, 2);
        assert!((mean0 - 35.0).abs() < 2.0);
        let (out, mode, gamma, enhanced) = auto_balance_classroom_core(&dark, 64, 64, 3, false);
        assert_eq!(mode, "LOW_LIGHT");
        assert!(enhanced && gamma < 0.9);
        let (mean1, _, _) = analyze_frame_luma_core(&out, 64, 64, 3, false, 2);
        assert!(mean1 > mean0 + 25.0);
    }

    #[test]
    fn test_downloader_mirrors_sha256_disk_and_range_resume() {
        let mirrors = build_mirror_urls_core(
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        )
        .unwrap();
        assert_eq!(mirrors.len(), 2);
        assert!(mirrors[0].contains("/resolve/main/"));
        assert!(mirrors[1].starts_with("https://hf-mirror.com/"));

        let tmp_dir = std::env::temp_dir().join(format!("airteach_rs_dl_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        assert!(check_free_disk_space_core(&tmp_dir).unwrap() > 1024);

        // Build synthetic GGUF payload + partial `.part` file and serve over local HTTP Range server
        let mut payload = b"GGUF".to_vec();
        for i in 0..32768u32 {
            payload.push((i % 251) as u8);
        }
        let expected_sha = hex::encode(Sha256::digest(&payload));
        let part_file = tmp_dir.join("unit_test.gguf.part");
        std::fs::write(&part_file, &payload[..8192]).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let payload_srv = payload.clone();
        let server_th = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 2048];
                let n = stream.read(&mut req_buf).unwrap_or(0);
                let req_txt = String::from_utf8_lossy(&req_buf[..n]);
                let start = req_txt
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("range:"))
                    .and_then(|l| l.split("bytes=").nth(1))
                    .and_then(|s| s.split('-').next())
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let slice = &payload_srv[start..];
                let hdr = if start > 0 {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        start,
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        slice.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    )
                };
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(slice);
                let _ = stream.flush();
            }
        });

        let pause = AtomicBool::new(false);
        let cancel = AtomicBool::new(false);
        let mut saw_resume = false;
        let outcome = download_model_core(
            &format!("http://{}/unit_test.gguf", addr),
            &tmp_dir,
            "unit_test.gguf",
            &expected_sha,
            payload.len() as u64,
            true,
            2,
            50,
            10,
            &pause,
            &cancel,
            |snap| {
                if snap.resumed {
                    saw_resume = true;
                }
            },
        )
        .expect("resumable download should succeed");

        let _ = server_th.join();
        assert!(outcome.resumed && saw_resume);
        assert_eq!(outcome.sha256, expected_sha);
        assert!(outcome.final_path.exists());
        assert!(verify_gguf_header_core(&outcome.final_path));
        assert_eq!(
            compute_sha256_file_core(&outcome.final_path).unwrap(),
            expected_sha
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_map_landmark_to_canvas_center_and_four_corners_dpi() {
        use vision_sync::{
            apply_dpi_deadzone_core, compute_camera_viewport_rect_core,
            map_landmark_to_canvas_core,
        };

        // 1. 16:9 camera (1280x720) -> 16:9 view (1920x1080) at 100% DPI (mirror=true)
        let center = map_landmark_to_canvas_core(0.5, 0.5, 1280.0, 720.0, 1920.0, 1080.0, true, 1.0);
        assert!((center.0 - 960.0).abs() < 1e-6 && (center.1 - 540.0).abs() < 1e-6);
        let tl = map_landmark_to_canvas_core(1.0, 0.0, 1280.0, 720.0, 1920.0, 1080.0, true, 1.0);
        let tr = map_landmark_to_canvas_core(0.0, 0.0, 1280.0, 720.0, 1920.0, 1080.0, true, 1.0);
        let bl = map_landmark_to_canvas_core(1.0, 1.0, 1280.0, 720.0, 1920.0, 1080.0, true, 1.0);
        let br = map_landmark_to_canvas_core(0.0, 1.0, 1280.0, 720.0, 1920.0, 1080.0, true, 1.0);
        assert!((tl.0 - 0.0).abs() < 1e-6 && (tl.1 - 0.0).abs() < 1e-6);
        assert!((tr.0 - 1920.0).abs() < 1e-6 && (tr.1 - 0.0).abs() < 1e-6);
        assert!((bl.0 - 0.0).abs() < 1e-6 && (bl.1 - 1080.0).abs() < 1e-6);
        assert!((br.0 - 1920.0).abs() < 1e-6 && (br.1 - 1080.0).abs() < 1e-6);

        // 2. 4:3 camera (640x480) -> 16:9 physical 1920x1080 @ Windows 125% DPI (logical 1536x864)
        let (rx, ry, rw, rh) =
            compute_camera_viewport_rect_core(640.0, 480.0, 1920.0, 1080.0, 1.25);
        assert!((rx - 0.0).abs() < 1e-6 && (rw - 1536.0).abs() < 1e-6);
        assert!((ry - (-144.0)).abs() < 1e-6 && (rh - 1152.0).abs() < 1e-6);
        // Center matches logical center (768, 432)
        let c125 = map_landmark_to_canvas_core(0.5, 0.5, 640.0, 480.0, 1920.0, 1080.0, false, 1.25);
        assert!((c125.0 - 768.0).abs() < 1e-6 && (c125.1 - 432.0).abs() < 1e-6);
        // Visible 4 corners in camera-cover crop (y_norm = 0.125 and 0.875) match exact 4 logical corners
        let v_tl = map_landmark_to_canvas_core(0.0, 0.125, 640.0, 480.0, 1920.0, 1080.0, false, 1.25);
        let v_br = map_landmark_to_canvas_core(1.0, 0.875, 640.0, 480.0, 1920.0, 1080.0, false, 1.25);
        assert!((v_tl.0 - 0.0).abs() < 1e-6 && (v_tl.1 - 0.0).abs() < 1e-6);
        assert!((v_br.0 - 1536.0).abs() < 1e-6 && (v_br.1 - 864.0).abs() < 1e-6);

        // 3. DPI-normalized 2.5px micro-jitter deadzone
        let (dx1, dy1, sup1) = apply_dpi_deadzone_core(101.5, 101.0, 100.0, 100.0, 2.5, 1.5, false);
        assert!(sup1 && (dx1 - 100.0).abs() < 1e-6 && (dy1 - 100.0).abs() < 1e-6);
        let (dx2, dy2, sup2) = apply_dpi_deadzone_core(103.5, 100.0, 100.0, 100.0, 2.5, 1.5, true);
        assert!(sup2 && (dx2 - 100.0).abs() < 1e-6 && (dy2 - 100.0).abs() < 1e-6);
        let (dx3, dy3, sup3) = apply_dpi_deadzone_core(104.2, 100.0, 100.0, 100.0, 2.5, 1.5, true);
        assert!(!sup3 && (dx3 - 104.2).abs() < 1e-6 && (dy3 - 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_dual_profile_one_euro_zero_overshoot() {
        let mut flt = RustDualProfileOneEuro2D::new_inner(1.2, 0.04, 1.5, 0.015, 1.0);
        // Fast rightward sweep in Pointer mode -> switch seamlessly to Drawing mode -> sudden stop -> 180 deg reversal
        let mut prev_x = 0.1;
        for i in 0..20 {
            let t = (i as f64) * 0.016;
            let x = 0.1 + (i as f64) * 0.03;
            let is_draw = i >= 10;
            let (fx, _fy) = flt.filter_inner(x, 0.5, t, is_draw);
            assert!(
                fx <= x + 1e-9,
                "Forward overshoot in dual-profile One-Euro at step {i}: fx={fx} > x={x}"
            );
            assert!(fx >= prev_x - 1e-9, "Unexpected backward snap during forward sweep");
            prev_x = fx;
        }
        let target_stop = 0.1 + 19.0 * 0.03;
        for i in 20..35 {
            let t = (i as f64) * 0.016;
            let (fx, _fy) = flt.filter_inner(target_stop, 0.5, t, true);
            assert!(
                fx <= target_stop + 1e-9,
                "Sudden-stop overshoot detected: fx={fx} > {target_stop}"
            );
        }
        // 180-degree reversal leftward -> must never overshoot below target_left
        let target_left = 0.25;
        for i in 35..60 {
            let t = (i as f64) * 0.016;
            let (fx, _fy) = flt.filter_inner(target_left, 0.5, t, true);
            assert!(
                fx >= target_left - 1e-9,
                "Reversal overshoot detected: fx={fx} < {target_left}"
            );
        }
    }

    #[test]
    fn test_atomic_frame_slot_drop_and_pair_lock() {
        let slot = RustAtomicFrameSlot::new_inner();
        let mut last_fid = 0;
        for k in 1..=10u64 {
            last_fid = slot.push_capture_frame_inner(vec![k as u8; 12], 2, 2, 3, k * 16_000_000);
        }
        assert_eq!(last_fid, 10);
        let (latest_id, dropped_cap, _dropped_ren) = slot.stats_inner();
        assert_eq!(latest_id, 10);
        assert_eq!(dropped_cap, 9, "Single-slot buffer must drop 9 stale capture frames");

        let pulled = slot.pull_latest_capture_frame_inner(0).expect("must pull frame 10");
        assert_eq!(pulled.frame_id, 10);
        assert_eq!(pulled.monotonic_timestamp_ns, 160_000_000);
        assert!(slot.pull_latest_capture_frame_inner(10).is_none());

        // Mismatched frame_id vs landmarks_frame_id MUST be rejected
        assert!(!slot.publish_synced_pair_inner(
            10,
            9,
            160_000_000,
            640,
            480,
            vec![0u8; 12],
            2,
            2,
            "{}".to_string(),
        ));
        // Matched atomic pair succeeds and is consumed once by UI
        assert!(slot.publish_synced_pair_inner(
            10,
            10,
            160_000_000,
            640,
            480,
            vec![42u8; 12],
            2,
            2,
            "{\"ok\":true}".to_string(),
        ));
        // Older frame_id cannot overwrite newer synced pair
        assert!(!slot.publish_synced_pair_inner(
            9,
            9,
            144_000_000,
            640,
            480,
            vec![0u8; 12],
            2,
            2,
            "{}".to_string(),
        ));
        let pair = slot.consume_synced_pair_inner(0).expect("UI must consume synced pair 10");
        assert_eq!(pair.frame_id, 10);
        assert_eq!(pair.landmarks_frame_id, 10);
        assert!(slot.consume_synced_pair_inner(10).is_none());
    }

    #[test]
    fn test_drawing_fsm_hysteresis_90ms_tail_trim_150ms_grace_zero_drift() {
        // 4-Stage Drawing FSM: Hysteresis 135ms, Tail-Trim 90ms, Occlusion Grace 150ms
        let mut fsm = RustDrawingStrokeFsm::new_inner_with_hysteresis(
            0.28, 0.40, 3, 135.0, 150.0, 90.0, 260.0, 10.0, 200.0,
        );
        // Hold pinch < 0.28 for < 135ms -> stays in HOVER/CANDIDATE
        assert_eq!(fsm.step_inner(0.0, true, Some((100.0, 100.0)), Some(0.22), "PINCH").action, "NONE");
        assert_eq!(fsm.step_inner(50.0, true, Some((102.0, 100.0)), Some(0.22), "PINCH").action, "NONE");
        assert_eq!(fsm.step_inner(100.0, true, Some((104.0, 100.0)), Some(0.22), "PINCH").action, "NONE");
        // Cross 135ms hysteresis -> BEGIN_STROKE
        let b = fsm.step_inner(140.0, true, Some((106.0, 100.0)), Some(0.22), "PINCH");
        assert_eq!(b.action, "BEGIN_STROKE");
        assert_eq!(b.hud_mode, "DRAWING");

        // Draw straight line along y = 100.0
        for step in 1..=8 {
            let t = 140.0 + (step as f64) * 30.0;
            let u = fsm.step_inner(t, true, Some((106.0 + (step as f64) * 15.0, 100.0)), Some(0.35), "PINCH");
            assert_eq!(u.action, "APPEND_POINT");
        }
        // Temporary occlusion for 120ms (< 150ms grace) -> HOLD_GRACE at EXACT last point (zero drift)
        let last_real_x = 106.0 + 8.0 * 15.0;
        let g = fsm.step_inner(500.0, false, None, None, "IDLE");
        assert_eq!(g.action, "HOLD_GRACE");
        assert!(g.in_grace_period);
        assert_eq!(g.cursor_xy, Some((last_real_x, 100.0)));

        // Inject flick hook in the final 90ms before release -> 90ms tail trim must remove it
        let _ = fsm.step_inner(520.0, true, Some((last_real_x + 12.0, 100.0)), Some(0.32), "PINCH");
        let _ = fsm.step_inner(550.0, true, Some((last_real_x + 40.0, 210.0)), Some(0.38), "PINCH");
        let _ = fsm.step_inner(580.0, true, Some((last_real_x + 80.0, 320.0)), Some(0.39), "PINCH");
        let end = fsm.step_inner(600.0, true, Some((last_real_x + 90.0, 360.0)), Some(0.55), "HOVER");
        assert_eq!(end.action, "COMMIT_STROKE");
        let max_y = end
            .committed_points
            .iter()
            .map(|p| p.1)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_y < 150.0, "90ms tail-trimming must remove release flick hook, got max_y={max_y}");
    }

    // =========================================================================
    // Phase 2 — Camera CLAHE, 3D Hand Interaction, Geometry 3D, Voice Router,
    //           Security Store
    // =========================================================================

    fn p2_hand(cx: f64, pose: &str) -> Vec<Vec<f64>> {
        let mut lm = vec![vec![cx, 0.80, 0.0]; 21];
        let mcps: [(usize, f64, f64); 4] = [
            (5, cx - 0.06, 0.60),
            (9, cx, 0.60),
            (13, cx + 0.05, 0.61),
            (17, cx + 0.10, 0.63),
        ];
        let extended: [bool; 4] = match pose {
            "OPEN" | "PINCH" => [true, true, true, true],
            "INDEX" => [true, false, false, false],
            _ => [false, false, false, false],
        };
        for (k, &(mcp, mx, my)) in mcps.iter().enumerate() {
            lm[mcp] = vec![mx, my, 0.0];
            if extended[k] {
                lm[mcp + 1] = vec![mx, my - 0.05, 0.0];
                lm[mcp + 2] = vec![mx, my - 0.09, 0.0];
                lm[mcp + 3] = vec![mx, my - 0.13, 0.0];
            } else {
                lm[mcp + 1] = vec![mx, my - 0.04, -0.02];
                lm[mcp + 2] = vec![mx, my, -0.05];
                lm[mcp + 3] = vec![mx, my + 0.03, -0.03];
            }
        }
        lm[1] = vec![cx - 0.06, 0.76, 0.0];
        lm[2] = vec![cx - 0.11, 0.71, 0.0];
        match pose {
            "OPEN" => {
                lm[3] = vec![cx - 0.15, 0.66, 0.0];
                lm[4] = vec![cx - 0.19, 0.62, 0.0];
            }
            "PINCH" => {
                lm[3] = vec![cx - 0.10, 0.55, 0.0];
                lm[4] = vec![lm[8][0] + 0.01, lm[8][1], 0.0];
            }
            _ => {
                lm[3] = vec![cx - 0.13, 0.69, 0.0];
                lm[4] = vec![cx - 0.15, 0.66, 0.0];
            }
        }
        lm
    }

    fn p2_json(s: &str) -> serde_json::Value {
        serde_json::from_str(s).expect("valid JSON output")
    }

    #[test]
    fn test_p2_preprocess_camera_frame_mirror_clahe_gamma() {
        use vision_sync::preprocess_camera_frame_core;
        // 1. Pure mirror flip (no CLAHE, gamma = 1.0) must reproduce exact horizontally flipped bytes
        let (w, h, ch) = (4usize, 2usize, 3usize);
        let mut src = Vec::with_capacity(w * h * ch);
        for i in 0..(w * h * ch) {
            src.push(60 + ((i * 5) % 120) as u8);
        }
        let (out, _mode, g) = preprocess_camera_frame_core(&src, w, h, ch, true, false, 1.0);
        assert!((g - 1.0).abs() < 1e-9);
        for y in 0..h {
            for x in 0..w {
                let so = (y * w + (w - 1 - x)) * ch;
                let d = (y * w + x) * ch;
                assert_eq!(&out[d..d + ch], &src[so..so + ch], "mirror mismatch at ({x},{y})");
            }
        }
        // 2. No mirror + no CLAHE + gamma 1.0 -> identity in normal light
        let (same, _, _) = preprocess_camera_frame_core(&src, w, h, ch, false, false, 1.0);
        assert_eq!(same, src);

        // 3. Dark classroom gradient frame -> LOW_LIGHT diagnosis + CLAHE + adaptive gamma brightens
        let (dw, dh) = (160usize, 120usize);
        let mut dark = Vec::with_capacity(dw * dh * 3);
        for y in 0..dh {
            for x in 0..dw {
                let v = (18 + (x * 30) / dw + (y * 10) / dh) as u8;
                dark.extend_from_slice(&[v, v, v]);
            }
        }
        let (mean0, _, _) = analyze_frame_luma_core(&dark, dw, dh, 3, true, 1);
        let (bright, mode, gamma) = preprocess_camera_frame_core(&dark, dw, dh, 3, true, true, 0.0);
        assert_eq!(mode, "LOW_LIGHT");
        assert!(gamma < 0.9, "adaptive gamma must brighten dark frames, got {gamma}");
        assert_eq!(bright.len(), dark.len());
        let (mean1, p5, p95) = analyze_frame_luma_core(&bright, dw, dh, 3, true, 1);
        assert!(mean1 > mean0 + 25.0, "mean {mean0} -> {mean1}");
        assert!(p95 - p5 > 20.0, "CLAHE must expand local contrast (p5={p5}, p95={p95})");

        // 4. Invalid / truncated buffers are returned untouched (never panic)
        let (short, m2, _) = preprocess_camera_frame_core(&[1, 2, 3], 10, 10, 3, true, true, 0.0);
        assert_eq!(short, vec![1, 2, 3]);
        assert_eq!(m2, "NORMAL");
    }

    #[test]
    fn test_p2_compute_3d_hand_interaction_modes() {
        use gesture_fsm::compute_3d_hand_interaction_core;

        // IDLE without hands
        let idle = p2_json(&compute_3d_hand_interaction_core(None, None, "{}", 0.016));
        assert_eq!(idle["mode"], "IDLE");

        // Single open palm -> SINGLE_ERASE, single pinch -> SINGLE_DRAW, index -> SINGLE_POINTER
        let open_l = p2_hand(0.3, "OPEN");
        let s_open = p2_json(&compute_3d_hand_interaction_core(Some(&open_l), None, "{}", 0.016));
        assert_eq!(s_open["mode"], "SINGLE_ERASE");
        let pinch_r = p2_hand(0.7, "PINCH");
        let s_pinch = p2_json(&compute_3d_hand_interaction_core(None, Some(&pinch_r), "{}", 0.016));
        assert_eq!(s_pinch["mode"], "SINGLE_DRAW");
        let index_r = p2_hand(0.7, "INDEX");
        let s_idx = p2_json(&compute_3d_hand_interaction_core(None, Some(&index_r), "{}", 0.016));
        assert_eq!(s_idx["mode"], "SINGLE_POINTER");

        // Two open palms -> NEON_STRINGS with exactly 5 fingertip pairs (4, 8, 12, 16, 20)
        let open_r = p2_hand(0.7, "OPEN");
        let neon = p2_json(&compute_3d_hand_interaction_core(Some(&open_l), Some(&open_r), "{}", 0.016));
        assert_eq!(neon["mode"], "NEON_STRINGS");
        let pairs = neon["neon_finger_pairs"].as_array().unwrap();
        assert_eq!(pairs.len(), 5);
        let idx_pair = &pairs[1];
        assert!((idx_pair[0][0].as_f64().unwrap() - open_l[8][0]).abs() < 1e-9);
        assert!((idx_pair[1][0].as_f64().unwrap() - open_r[8][0]).abs() < 1e-9);

        // Two pinches spreading apart -> TWO_HAND_ZOOM_3D with scale_factor > 1
        let pinch_l = p2_hand(0.3, "PINCH");
        let z1 = compute_3d_hand_interaction_core(Some(&pinch_l), Some(&pinch_r), "{}", 0.016);
        assert_eq!(p2_json(&z1)["mode"], "TWO_HAND_ZOOM_3D");
        let pinch_r2 = p2_hand(0.8, "PINCH");
        let z2 = p2_json(&compute_3d_hand_interaction_core(Some(&pinch_l), Some(&pinch_r2), &z1, 0.016));
        assert_eq!(z2["mode"], "TWO_HAND_ZOOM_3D");
        assert!(z2["scale_factor"].as_f64().unwrap() > 1.05);

        // Two fists moving right together -> TWO_HAND_ORBIT_3D with positive yaw
        let fist_l = p2_hand(0.3, "FIST");
        let fist_r = p2_hand(0.7, "FIST");
        let o1 = compute_3d_hand_interaction_core(Some(&fist_l), Some(&fist_r), "{}", 0.016);
        assert_eq!(p2_json(&o1)["mode"], "TWO_HAND_ORBIT_3D");
        let fist_l2 = p2_hand(0.35, "FIST");
        let fist_r2 = p2_hand(0.75, "FIST");
        let o2 = p2_json(&compute_3d_hand_interaction_core(Some(&fist_l2), Some(&fist_r2), &o1, 0.016));
        assert_eq!(o2["mode"], "TWO_HAND_ORBIT_3D");
        assert!(o2["orbit_yaw_deg"].as_f64().unwrap() > 5.0);

        // Pinch + pointing index spreading -> TWO_HAND_EXTEND_EDGE with positive ray delta
        let e1 = compute_3d_hand_interaction_core(Some(&pinch_l), Some(&index_r), "{}", 0.016);
        assert_eq!(p2_json(&e1)["mode"], "TWO_HAND_EXTEND_EDGE");
        let index_r2 = p2_hand(0.8, "INDEX");
        let e2 = p2_json(&compute_3d_hand_interaction_core(Some(&pinch_l), Some(&index_r2), &e1, 0.016));
        assert!(e2["ray_extend_delta"].as_f64().unwrap() > 0.01);
        assert!(e2["next_state"]["prev_mode"] == "TWO_HAND_EXTEND_EDGE");
    }

    #[test]
    fn test_p2_geometry_scene_solids_hidden_lines_cross_sections() {
        let mut scene = RustGeometry3DScene::new_inner();
        let snap = p2_json(&scene.build_render_snapshot_inner(1280.0, 720.0, 1.0));
        assert_eq!(snap["solid_kind"], "PYRAMID_SABCD");
        assert_eq!(snap["vertices"].as_array().unwrap().len(), 5);
        let edges = snap["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 8);
        // Textbook view: A is the hidden vertex -> SA, AB, AD dashed; all other edges solid
        let mut hidden: Vec<String> = edges
            .iter()
            .filter(|e| !e["visible"].as_bool().unwrap())
            .map(|e| {
                let mut pair = [e["a"].as_str().unwrap().to_string(), e["b"].as_str().unwrap().to_string()];
                pair.sort();
                format!("{}{}", pair[0], pair[1])
            })
            .collect();
        hidden.sort();
        assert_eq!(hidden, vec!["AB", "AD", "AS"]);

        // M midpoint SB, plane (MCD) -> trapezoid cross-section MNCD (N = midpoint SA)
        let m = scene.add_midpoint_inner("M", "S", "B").unwrap();
        assert!((m.0 - (-0.55)).abs() < 1e-5 && (m.1 - 0.225).abs() < 1e-5 && (m.2 - 0.45).abs() < 1e-5);
        assert!(scene.set_plane_from_points_inner("MCD", "M", "C", "D").unwrap());
        scene.set_cross_section_color_inner("xanh dương");
        let s2 = p2_json(&scene.build_render_snapshot_inner(1280.0, 720.0, 1.0));
        let cs = s2["cross_sections"].as_array().unwrap();
        assert_eq!(cs.len(), 1);
        assert_eq!(cs[0]["plane_name"], "MCD");
        assert_eq!(cs[0]["color_name"], "blue");
        let pts3 = cs[0]["points3d"].as_array().unwrap();
        assert_eq!(pts3.len(), 4, "MCD cross-section must be quadrilateral MNCD");
        let has_pt = |x: f64, y: f64, z: f64| {
            pts3.iter().any(|p| {
                (p[0].as_f64().unwrap() - x).abs() < 1e-3
                    && (p[1].as_f64().unwrap() - y).abs() < 1e-3
                    && (p[2].as_f64().unwrap() - z).abs() < 1e-3
            })
        };
        assert!(has_pt(-0.55, 0.225, 0.45)); // M
        assert!(has_pt(-0.55, 0.225, -0.45)); // N = midpoint SA
        assert!(has_pt(1.1, -0.9, 0.9)); // C
        assert!(has_pt(1.1, -0.9, -0.9)); // D
        assert!(cs[0]["area"].as_f64().unwrap() > 0.5);

        // Cube + horizontal plane through center -> exact 2x2 square cross-section (area 4)
        assert_eq!(scene.set_solid_inner("CUBE").unwrap(), "CUBE");
        scene.add_default_plane_inner("P");
        let s3 = p2_json(&scene.build_render_snapshot_inner(1920.0, 1080.0, 1.25));
        let cube_edges = s3["edges"].as_array().unwrap();
        assert_eq!(cube_edges.len(), 12);
        let hidden_cube = cube_edges.iter().filter(|e| !e["visible"].as_bool().unwrap()).count();
        assert_eq!(hidden_cube, 3, "generic cube view hides exactly 3 back edges");
        let sq = s3["cross_sections"].as_array().unwrap();
        assert_eq!(sq.len(), 1);
        assert_eq!(sq[0]["points2d"].as_array().unwrap().len(), 4);
        assert!((sq[0]["area"].as_f64().unwrap() - 4.0).abs() < 1e-3);

        // Move plane down 0.25 and tilt -> still valid section; remove works
        assert!(scene.translate_plane_inner("P", "DOWN", 0.25));
        assert!(scene.tilt_plane_inner("P", 20.0, 10.0));
        let s4 = p2_json(&scene.build_render_snapshot_inner(1280.0, 720.0, 1.0));
        assert!(s4["cross_sections"].as_array().unwrap()[0]["points2d"].as_array().unwrap().len() >= 3);

        // Sphere (S) + plane -> exact 64-point intersection circle
        scene.add_sphere_inner(1.0);
        assert!(scene.remove_plane_inner("P"));
        scene.add_default_plane_inner("P");
        let s5 = p2_json(&scene.build_render_snapshot_inner(1280.0, 720.0, 1.0));
        let sp = &s5["sphere"];
        assert!(sp["radius_px"].as_f64().unwrap() > 10.0);
        assert_eq!(sp["circle_intersections2d"].as_array().unwrap().len(), 1);
        assert_eq!(sp["circle_intersections2d"][0].as_array().unwrap().len(), 64);
        scene.move_sphere_inner("UP", 8);
        let s6 = p2_json(&scene.build_render_snapshot_inner(1280.0, 720.0, 1.0));
        assert_eq!(s6["sphere"]["circle_intersections2d"].as_array().unwrap().len(), 0);

        // Cycling visits every solid and returns to start
        let mut seen = Vec::new();
        for _ in 0..8 {
            seen.push(scene.cycle_solid_inner());
        }
        assert!(seen.contains(&"CYLINDER".to_string()) && seen.contains(&"CONE".to_string()));
        assert!(scene.set_solid_inner("NOT_A_SOLID").is_err());

        // Camera animation (step_animation clamps dt_sec <= 0.25s per tick -> 2 ticks = 0.5s = 15 deg)
        scene.set_auto_rotate_inner(30.0, 0.0);
        let before = scene.camera_state_inner().0;
        scene.step_animation_inner(0.25);
        scene.step_animation_inner(0.25);
        assert!((scene.camera_state_inner().0 - before - 15.0).abs() < 1e-3);
        scene.stop_motion_inner();
        scene.step_animation_inner(0.25);
        assert!((scene.camera_state_inner().0 - before - 15.0).abs() < 1e-3);
    }

    #[test]
    fn test_p2_voice_router_gate_instant_and_multistep_pipeline() {
        use voice_router::{route_vietnamese_voice_core, strip_wake_word_core};

        let (had, cleaned) = strip_wake_word_core("AirTeach ơi, vẽ hình hộp");
        assert!(had);
        assert_eq!(cleaned, "vẽ hình hộp");
        let (had2, cleaned2) = strip_wake_word_core("tro ly oi phóng to");
        assert!(had2 && cleaned2 == "phóng to");

        // Lecture gate: no wake / low confidence / explanatory lecture -> SILENT_DROP, no feedback
        let drops = [
            route_vietnamese_voice_core("vẽ hình chóp S.ABCD", false, 0.99),
            route_vietnamese_voice_core("AirTeach ơi, vẽ hình chóp S.ABCD", true, 0.30),
            route_vietnamese_voice_core(
                "ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé",
                true,
                0.95,
            ),
            route_vietnamese_voice_core("AirTeach ơi, như vậy ta thấy thiết diện là hình thang", true, 0.95),
            route_vietnamese_voice_core("AirTeach ơi, theo định lý Ta-lét ta có MN song song AB", true, 0.95),
            route_vietnamese_voice_core("AirTeach ơi, hôm nay trời đẹp quá", true, 0.95),
        ];
        for d in drops.iter() {
            let v = p2_json(d);
            assert_eq!(v["decision"], "SILENT_DROP", "must drop: {d}");
            assert!(v["commands"].as_array().unwrap().is_empty());
            assert_eq!(v["feedback_vi"], "");
        }

        // Instant single commands
        let cases: [(&str, &str, &str, &str); 14] = [
            ("AirTeach ơi, vẽ hình chóp S.ABCD", "SET_SOLID", "kind", "PYRAMID_SABCD"),
            ("AirTeach ơi, vẽ hình chóp S.ABC", "SET_SOLID", "kind", "PYRAMID_SABC"),
            ("AirTeach ơi, vẽ hình lập phương", "SET_SOLID", "kind", "CUBE"),
            ("Trợ lý ơi, chuyển sang hình không gian", "SWITCH_MODE", "mode", "GEOMETRY_3D"),
            ("AirTeach ơi, chế độ bảng trắng", "SWITCH_MODE", "mode", "WHITEBOARD"),
            ("AirTeach ơi, dây neon", "SWITCH_MODE", "mode", "NEON_STRINGS"),
            ("AirTeach ơi, mặt cầu sang trái 3 lần", "MOVE_SPHERE", "dir", "LEFT"),
            ("AirTeach ơi, hạ thấp mặt phẳng P", "MOVE_PLANE", "dir", "DOWN"),
            ("AirTeach ơi, xuống nữa", "MOVE_PLANE", "dir", "DOWN"),
            ("AirTeach ơi, xóa mặt phẳng MCD", "REMOVE_PLANE", "name", "MCD"),
            ("AirTeach ơi, thiết diện màu đỏ", "FILL_CROSS_SECTION", "color", "red"),
            ("AirTeach ơi, nối MD", "CONNECT_SEGMENT", "p1", "M"),
            ("AirTeach ơi, kéo dài CN", "EXTEND_EDGE", "p2", "N"),
            ("AirTeach ơi, xoay sang trái", "ROTATE_VIEW", "dir", "LEFT"),
        ];
        for (text, action, key, val) in cases.iter() {
            let v = p2_json(&route_vietnamese_voice_core(text, true, 0.95));
            assert_eq!(v["decision"], "INSTANT_EXEC", "{text} -> {v}");
            assert_eq!(v["commands"][0]["action"], *action, "{text} -> {v}");
            assert_eq!(v["commands"][0]["params"][*key], *val, "{text} -> {v}");
            assert!(!v["feedback_vi"].as_str().unwrap().is_empty());
            assert!(v["latency_us"].as_u64().unwrap() < 10_000);
        }
        let sphere_steps = p2_json(&route_vietnamese_voice_core("AirTeach ơi, mặt cầu sang trái 3 lần", true, 0.95));
        assert_eq!(sphere_steps["commands"][0]["params"]["steps"], 3);
        let simple = [
            ("AirTeach ơi, dừng", "STOP_VIEW"),
            ("AirTeach ơi, phóng to", "ZOOM_VIEW"),
            ("AirTeach ơi, trang tiếp theo", "NEXT_SLIDE"),
            ("AirTeach ơi, quay lại trang trước", "PREV_SLIDE"),
            ("AirTeach ơi, hoàn tác", "UNDO"),
            ("AirTeach ơi, xóa bảng", "CLEAR_BOARD"),
            ("AirTeach ơi, đổi hình", "CYCLE_SOLID"),
            ("AirTeach ơi, thêm mặt cầu", "ADD_SPHERE"),
            ("AirTeach ơi, thêm mặt phẳng", "ADD_PLANE"),
            ("AirTeach ơi, nối đường thẳng DM", "ADD_INFINITE_LINE"),
            ("AirTeach ơi, xóa đường thẳng DM", "REMOVE_ELEMENT"),
            ("AirTeach ơi, mặt cầu nhỏ lại", "SCALE_SPHERE"),
            ("AirTeach ơi, nghiêng mặt phẳng P", "TILT_PLANE"),
        ];
        for (text, action) in simple.iter() {
            let v = p2_json(&route_vietnamese_voice_core(text, true, 0.95));
            assert_eq!(v["decision"], "INSTANT_EXEC", "{text} -> {v}");
            assert_eq!(v["commands"][0]["action"], *action, "{text} -> {v}");
        }

        // Multi-step sentence -> LLM_DECOMPOSE with complete ordered offline fallback
        let multi = p2_json(&route_vietnamese_voice_core(
            "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, vẽ mặt phẳng MCD và tô màu thiết diện xanh",
            true,
            0.93,
        ));
        assert_eq!(multi["decision"], "LLM_DECOMPOSE");
        let fb = multi["fallback_commands"].as_array().unwrap();
        assert_eq!(fb.len(), 4, "{multi}");
        assert_eq!(fb[0]["action"], "SET_SOLID");
        assert_eq!(fb[0]["params"]["kind"], "PYRAMID_SABCD");
        assert_eq!(fb[1]["action"], "ADD_MIDPOINT");
        assert_eq!(fb[1]["params"]["name"], "M");
        assert_eq!(fb[1]["params"]["p1"], "S");
        assert_eq!(fb[1]["params"]["p2"], "B");
        assert_eq!(fb[2]["action"], "DEFINE_PLANE_3PTS");
        assert_eq!(fb[2]["params"]["name"], "MCD");
        assert_eq!(fb[3]["action"], "FILL_CROSS_SECTION");
        assert_eq!(fb[3]["params"]["color"], "blue");

        // Offline deterministic fallback executes every step on the real 3D scene
        let mut scene = RustGeometry3DScene::new_inner();
        for cmd in fb {
            let res = p2_json(&scene.apply_command_json_inner(&cmd.to_string()).unwrap());
            assert_eq!(res["ok"], true, "{cmd} -> {res}");
        }
        let snap = p2_json(&scene.build_render_snapshot_inner(1280.0, 720.0, 1.0));
        assert_eq!(snap["cross_sections"].as_array().unwrap().len(), 1);
        assert_eq!(snap["cross_sections"][0]["color_name"], "blue");
        assert_eq!(snap["cross_sections"][0]["points3d"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn test_p2_security_store_dpapi_argon2_sha256_and_migration() {
        use security_store::{
            dpapi_decrypt_string_core, dpapi_encrypt_string_core, hash_pin_argon2id_core,
            pbkdf2_sha256_32, verify_file_sha256_streaming_core, verify_pin_argon2id_core,
        };

        // PBKDF2-HMAC-SHA256 RFC 7914 / well-known vectors
        assert_eq!(
            hex::encode(pbkdf2_sha256_32(b"password", b"salt", 1)),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );
        assert_eq!(
            hex::encode(pbkdf2_sha256_32(b"password", b"salt", 2)),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );

        // Real Windows DPAPI round-trip
        let token = dpapi_encrypt_string_core("khóa-bí-mật-123").unwrap();
        assert!(token.starts_with("dpapi:v1:"));
        assert!(!token.contains("khóa"));
        assert_eq!(dpapi_decrypt_string_core(&token).unwrap(), "khóa-bí-mật-123");
        assert!(dpapi_decrypt_string_core("dpapi:v1:AAAA").is_err());

        // Argon2id PIN hashing
        let phc = hash_pin_argon2id_core("2468").unwrap();
        assert!(phc.starts_with("$argon2id$"));
        assert!(verify_pin_argon2id_core("2468", &phc));
        assert!(!verify_pin_argon2id_core("1357", &phc));
        assert!(!verify_pin_argon2id_core("2468", "garbage"));

        let tmp = std::env::temp_dir().join(format!("airteach_p2_sec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("face_embeddings")).unwrap();

        // Streaming SHA-256: correct hash keeps file, 1-byte corruption deletes it, empty expected deletes
        let payload: Vec<u8> = (0..600_000u32).map(|i| (i % 253) as u8).collect();
        let good_sha = hex::encode(Sha256::digest(&payload));
        let f_ok = tmp.join("model_ok.bin");
        std::fs::write(&f_ok, &payload).unwrap();
        let (ok, actual) = verify_file_sha256_streaming_core(&f_ok, &good_sha.to_uppercase(), true).unwrap();
        assert!(ok && actual == good_sha && f_ok.exists());
        let mut corrupt = payload.clone();
        corrupt[123_456] ^= 0x01;
        let f_bad = tmp.join("model_bad.bin");
        std::fs::write(&f_bad, &corrupt).unwrap();
        let (ok_bad, _) = verify_file_sha256_streaming_core(&f_bad, &good_sha, true).unwrap();
        assert!(!ok_bad && !f_bad.exists(), "corrupted file must be deleted");
        let f_empty = tmp.join("model_empty.bin");
        std::fs::write(&f_empty, &payload).unwrap();
        let (ok_empty, _) = verify_file_sha256_streaming_core(&f_empty, "", true).unwrap();
        assert!(!ok_empty && !f_empty.exists());
        let f_keep = tmp.join("model_keep.bin");
        std::fs::write(&f_keep, &corrupt).unwrap();
        let (ok_keep, _) = verify_file_sha256_streaming_core(&f_keep, &good_sha, false).unwrap();
        assert!(!ok_keep && f_keep.exists());

        // SQLite WAL store: API keys (DPAPI) + teacher accounts (Argon2id + AES-256-GCM embedding)
        let db = tmp.join("vault").join("security.db");
        let store = RustSecurityStore::new_inner(db.to_str().unwrap()).unwrap();
        store.store_api_key_inner("Gemini", "AIza-test-key-abc").unwrap();
        assert_eq!(store.load_api_key_inner("gemini").unwrap().as_deref(), Some("AIza-test-key-abc"));
        let raw_db = std::fs::read(&db).unwrap_or_default();
        let wal = std::fs::read(tmp.join("vault").join("security.db-wal")).unwrap_or_default();
        let needle = b"AIza-test-key-abc";
        assert!(!raw_db.windows(needle.len()).any(|w| w == needle));
        assert!(!wal.windows(needle.len()).any(|w| w == needle));
        assert!(store.delete_api_key_inner("gemini").unwrap());
        assert_eq!(store.load_api_key_inner("gemini").unwrap(), None);

        let emb: Vec<f32> = (0..128).map(|i| (i as f32) * 0.01 - 0.5).collect();
        store.upsert_teacher_account_inner("Co_Lan", "Cô Lan", "1234", Some(&emb)).unwrap();
        store.upsert_teacher_account_inner("thay_minh", "Thầy Minh", "9876", None).unwrap();
        assert!(store.verify_teacher_pin_inner("co_lan", "1234").unwrap());
        assert!(!store.verify_teacher_pin_inner("co_lan", "0000").unwrap());
        assert!(!store.verify_teacher_pin_inner("nobody", "1234").unwrap());
        assert_eq!(store.load_teacher_face_embedding_inner("co_lan").unwrap(), Some(emb.clone()));
        assert_eq!(store.load_teacher_face_embedding_inner("thay_minh").unwrap(), None);
        let accounts = store.list_teacher_accounts_inner().unwrap();
        assert_eq!(accounts.len(), 2);
        assert!(accounts.contains(&("co_lan".to_string(), "Cô Lan".to_string(), true)));
        assert!(accounts.contains(&("thay_minh".to_string(), "Thầy Minh".to_string(), false)));

        // Legacy plaintext migration: config.json key + users_db.json (PBKDF2) + raw .npy embedding
        let legacy = tmp.join("legacy_appdata");
        std::fs::create_dir_all(legacy.join("face_embeddings")).unwrap();
        std::fs::write(
            legacy.join("config.json"),
            r#"{"ui_gemini_api_key": "AIza-legacy-plain", "gemini_model_id": "gemini-2.0-flash"}"#,
        )
        .unwrap();
        let salt = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let legacy_hash = format!(
            "pbkdf2_sha256${}${}",
            salt,
            hex::encode(pbkdf2_sha256_32(b"5555", salt.as_bytes(), 120_000))
        );
        let npy_path = legacy.join("face_embeddings").join("co_hoa.npy");
        let legacy_emb: [f32; 4] = [0.25, -0.5, 0.75, 1.0];
        let mut header = String::from("{'descr': '<f4', 'fortran_order': False, 'shape': (1, 4), }");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut npy = b"\x93NUMPY\x01\x00".to_vec();
        npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
        npy.extend_from_slice(header.as_bytes());
        for v in legacy_emb {
            npy.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&npy_path, &npy).unwrap();
        let users = serde_json::json!([{
            "username": "co_hoa",
            "full_name": "Cô Hoa",
            "pin_hash": legacy_hash,
            "face_embedding_path": npy_path.to_string_lossy().replace('\\', "/"),
        }]);
        std::fs::write(legacy.join("users_db.json"), users.to_string()).unwrap();

        let migrated = store
            .migrate_legacy_plaintext_files_inner(legacy.to_str().unwrap())
            .unwrap();
        assert_eq!(migrated, 2);
        let cfg_after = std::fs::read_to_string(legacy.join("config.json")).unwrap();
        assert!(!cfg_after.contains("AIza-legacy-plain") && !cfg_after.contains("ui_gemini_api_key"));
        assert!(cfg_after.contains("gemini-2.0-flash"));
        assert!(!npy_path.exists() && !legacy.join("users_db.json").exists());
        assert_eq!(store.load_api_key_inner("gemini").unwrap().as_deref(), Some("AIza-legacy-plain"));
        assert!(store.verify_teacher_pin_inner("co_hoa", "5555").unwrap());
        assert!(!store.verify_teacher_pin_inner("co_hoa", "5556").unwrap());
        // Legacy hash upgraded in place to Argon2id and still verifies
        assert!(store.verify_teacher_pin_inner("co_hoa", "5555").unwrap());
        assert_eq!(
            store.load_teacher_face_embedding_inner("co_hoa").unwrap(),
            Some(legacy_emb.to_vec())
        );
        // Re-running migration is idempotent
        assert_eq!(store.migrate_legacy_plaintext_files_inner(legacy.to_str().unwrap()).unwrap(), 0);

        drop(store);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
