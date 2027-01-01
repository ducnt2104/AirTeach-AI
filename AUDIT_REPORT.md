# BÁO CÁO KIỂM TOÁN TOÀN DIỆN MÃ NGUỒN — AIRTEACH AI (`AUDIT_REPORT.md`)

> **Phạm vi kiểm toán:** Toàn bộ repository `AirTech AI` (`main.py`, `cv_engine/`, `rust_core/`, `src/`, `launcher/`, `config/`, `scripts/`, `tests/`, `AirTeachAI.spec`, `installer.iss`, các kịch bản `.bat`).  
> **Nhánh thực hiện:** `feat/airteach-vnext-full-upgrade`  
> **Nguyên tắc phân loại:** `P0-Crash/Blocker` | `P1-Trải nghiệm/Lag` | `P2-Bảo mật` | `P3-Nợ kỹ thuật`

---

## 1. Tóm tắt Điều hành

| Mức độ | Số lượng phát hiện | Tác động chính | Trạng thái xử lý |
| :--- | :---: | :--- | :--- |
| **P0 — Crash / Race / Blocker** | 4 | Lệch luồng Capture-Vision-UI, nguy cơ crash khi thoát (`terminate()`), rò rỉ handle camera (`cap.release()`), hỏng `.venv` thiếu `pluggy`/`maturin` | **Vá triệt để trong Giai đoạn 1** |
| **P1 — Trải nghiệm / Lag / Overshoot** | 5 | Nguyên nhân gốc lỗi *"tay nhận diện / bút vẽ đi trước tay thật"* (khuếch đại không gian +31.6%→+97%, One-Euro `beta=6.5`, Kalman ngoại suy, lệch tỷ lệ 4:3→16:9 & DPI Windows 125%–150%, lệch pha `frame_id`) + nút cổ chai FPS Python | **Vá triệt để P1-01..P1-04 trong Giai đoạn 1**; P1-05 hoàn thiện triệt để ở Giai đoạn 2 |
| **P2 — Bảo mật & Quyền riêng tư** | 4 | API key lưu plaintext JSON, vector khuôn mặt `.npy` không mã hóa, tải model không xác thực SHA-256 (`sha256=""`), còn tên cá nhân/nhóm trong mã nguồn | **Dọn định danh cá nhân ở Giai đoạn 1**; DPAPI + SQLite AES-256-GCM + Argon2id + SHA-256 bắt buộc ở Giai đoạn 2 (Worker 1 & Worker 3) |
| **P3 — Nợ kỹ thuật & UX Copy** | 2 | Thuật ngữ kỹ thuật nội bộ hiển thị lên giao diện chính giáo viên; `main.py` nguyên khối (~10.000 dòng) & trùng lặp 2 kiến trúc UI | **Tách dần module & làm sạch UX Copy toàn diện ở Giai đoạn 2** |

---

## 2. Phân tích Chi tiết Lỗi theo Mức độ

### P0 — Crash / Race Condition / Resource Leak / Blocker

#### `P0-01` — Lệch luồng & Truy cập Biến Chia sẻ Không Đồng bộ giữa 3 Luồng (Capture / Vision / UI)
- **Vị trí:** `main.py:463-507`, `main.py:553-623`, `main.py:782-824`, `main.py:7043-7049`, `main.py:8606-8611`
- **Mô tả lỗi:**
  - `CameraCaptureThread` (`_capture_loop`), `VisionInferenceWorker` (`QThread.run`) và Main UI Thread cùng đọc/ghi các thuộc tính Python thuần (`cam_idx`, `_camera_paused`, `_switch_requested`, `_reopen_requested`, `auto_hdr_backlight`, `pointer_sensitivity`, `workspace_margin`) không qua khóa nguyên tử hay snapshot bất biến.
  - Khung hình lưu trong `self._latest_frame` chỉ có số thứ tự `self._frame_seq`, không gắn `monotonic_timestamp_ns` lúc `cap.read()` và không khóa cặp nguyên tử `(frame_t, landmarks_t)` xuống UI.
  - `AirTeachMainWindow.cursor_60hz_timer` (`16ms`) chạy độc lập trên Main UI Thread và liên tục dịch chuyển `canvas.cursor_pos` giữa các nhịp camera mà không kiểm tra `frame_id`, làm con trỏ/overlay tách rời hoàn toàn khỏi khung hình video đang hiển thị.
- **Hướng khắc phục (Giai đoạn 1):** Triển khai `RustAtomicFrameSlot` (Single-Slot Atomic Ring Buffer) trong `rust_core/src/vision_sync.rs` gắn `frame_id` + `monotonic_timestamp_ns`, tự động drop frame cũ khi quá tải và chỉ xuất/render đúng cặp nguyên tử có `frame_id == landmarks_frame_id`.

#### `P0-02` — Gọi `QThread.terminate()` Cưỡng bức Khi Đóng Ứng dụng
- **Vị trí:** `main.py:9914-9930`
- **Mô tả lỗi:** Trong `AirTeachMainWindow.shutdown_resources()`, nếu các worker (`gemini_worker`, `hybrid_worker`, `discovery_worker`, `health_worker`, `doc_import_worker`, `voice_worker`) chưa kịp thoát sau `1500ms`, code gọi thẳng `worker.terminate()`. Trên Windows, `TerminateThread` giết luồng ngay giữa lúc đang giữ Python GIL, kết nối TLS hoặc khóa SQLite WAL → gây crash `Access Violation (0xC0000005)`, deadlock thoát app hoặc hỏng file WAL.
- **Hướng khắc phục (Giai đoạn 1):** Loại bỏ hoàn toàn `worker.terminate()`, chuyển sang ngắt kết nối signal an toàn, `requestInterruption()`, đóng stream/socket hợp tác và chờ thoát sạch có giới hạn.

#### `P0-03` — Rò rỉ Tài nguyên Camera (`cap.release()`) Khi Thoát Ứng dụng hoặc Đổi Thiết bị
- **Vị trí:** `main.py:511-624`, `main.py:1374-1378`
- **Mô tả lỗi:** `CameraCaptureThread` là luồng `daemon=True` sở hữu trực tiếp `cv2.VideoCapture`, nhưng `VisionInferenceWorker.run()` chỉ gọi `self._capture_thread.join(timeout=1.0)`. Khi driver DirectShow/MSMF bị treo nhẹ hoặc mất > 1 giây để kết thúc lệnh `cap.read()`, `VisionInferenceWorker` thoát trước khi `cap.release()` kịp thực thi, làm đèn LED camera không tắt ngay hoặc giữ tiến trình/driver bị khóa.
- **Hướng khắc phục (Giai đoạn 1):** Bọc toàn bộ vòng `_capture_loop` trong `try ... finally` đảm bảo `cap.release()` luôn chạy, tăng thời gian chờ `join` có điều kiện lên `5.0s` và đồng bộ cờ dừng giữa Capture và Vision worker.

#### `P0-04` — Môi trường `.venv` Hỏng Phụ thuộc Kiểm thử & Build Rust
- **Vị trí:** `.venv/Lib/site-packages`, `requirements.txt`
- **Mô tả lỗi:** Chạy `.venv\Scripts\python.exe -m pytest` thất bại ngay với `ModuleNotFoundError: No module named 'pluggy'`, và gói `maturin` chưa được cài trong `.venv` dù có trong `requirements.txt`.
- **Hướng khắc phục (Giai đoạn 1):** Cài bổ sung `pluggy`, `pytest`, `maturin` vào `.venv` và biên dịch đồng bộ wheel `airteach_core_rs` bản `--release`.

---

### P1 — Phân tích Nguyên nhân Gốc (RCA) Lỗi "Tay Nhận diện / Đầu Bút Đi Trước Tay Thật" & Nút Cổ Chai FPS

#### `P1-01` (Nguyên nhân Gốc #1) — Khuếch đại Biên độ Không gian $+31.6\%$ đến $+97\%$ và Cắt cụt Tọa độ Biên
- **Vị trí:** `rust_core/src/gesture_fsm.rs:212-215, 367-515, 829-845`; `cv_engine/hand_gesture.py:410-423, 486-573`
- **Phân tích toán học:**
  - Trong `classify_hand_3d_rs` và `classify_hand_3d_vectors`, tọa độ đầu ngón tay chuẩn hóa `(x, y)` bị ép qua `map_workspace_default(x, y)` với vùng cắt cứng `[0.12, 0.88]`:
    $$x_{\text{mapped}} = \frac{x - 0.12}{0.88 - 0.12} = 0.5 + 1.3158 \cdot (x - 0.5)$$
  - Hệ số khuếch đại cố định $1.3158\times$ khiến khi tay thật mới dịch chuyển $20\%$ bề rộng khung hình từ tâm, đầu bút đã đi trước tới $26.3\%$ (vọt trước đầu ngón tay thực **~121 px** trên màn hình 1080p!).
  - Khi người dùng tăng `pointer_sensitivity` lên `1.5x`, hệ số phóng đại tổng đạt $1.5 / 0.76 \approx 1.97\times$ (đầu bút chạy gần gấp đôi tay thật).
  - Thêm vào đó, `RustGestureStateMachine::update` (`gesture_fsm.rs:834-836`) cố đảo ngược bằng `0.12 + base_cursor.0 * 0.76`, nhưng `base_cursor` đã bị `clamp(0.0, 1.0)` từ trước nên mọi chuyển động gần 4 góc đều bị bẹp/lệch không thể phục hồi.
- **Hướng khắc phục (Giai đoạn 1):** Trả về tọa độ chuẩn hóa thực 1:1 `[0.0, 1.0]` mặc định (`apply_margin = false`) và chiếu qua hàm duy nhất `map_landmark_to_canvas`.

#### `P1-02` (Nguyên nhân Gốc #2) — Ngoại suy Vận tốc Kalman & Tham số One-Euro `beta = 6.5` Quá Lớn
- **Vị trí:** `config/vision_config.json:47-49`; `rust_core/src/gesture_fsm.rs:892-893, 956-961`; `rust_core/src/filters.rs:584-691`; `cv_engine/hand_gesture.py:2038-2056`
- **Phân tích:**
  - `config/vision_config.json` đặt `one_euro_min_cutoff = 2.4`, `one_euro_beta = 6.5` (cao gấp **160x–430x** giá trị chuẩn cho vẽ tay `0.015–0.04`). Nhiễu 1 frame nhỏ tạo đạo hàm lớn đẩy tần số cắt `cutoff` vọt cao, làm lọt rung tay và gây vọt vận tốc.
  - Đầu ra One-Euro lại tiếp tục đi qua `RustKalmanVelocityPredictor2D` (`px = x + vx * dt`, tin cậy dự đoán tới 4% lúc tăng tốc và **chủ động trôi về phía trước `vx * dt * 0.35`** trong `predict_dropout_inner` khi bàn tay dừng đột ngột hoặc nhòe chuyển động).
  - Bộ lọc dùng chung 1 cấu hình cho cả Con trỏ di chuyển và Đầu bút đang vẽ.
- **Hướng khắc phục (Giai đoạn 1):**
  - Tắt hoàn toàn mọi phép ngoại suy vận tốc / `lead prediction` (`enable_velocity_prediction = false`). Trong Grace Period `150ms`, giữ đứng yên tại điểm thực cuối cùng thay vì trôi theo vận tốc.
  - Triển khai `RustDualProfileOneEuro2D` nhân quả tuyệt đối (tổ hợp lồi $a \in (0,1)$, vọt lố toán học = `0.0`): Con trỏ (`min_cutoff = 1.2, beta = 0.04, d_cutoff = 1.0`) và Đầu bút vẽ (`min_cutoff = 1.5, beta = 0.015, d_cutoff = 1.0`) kèm Micro-Jitter Deadzone $2.5\text{px}$ chuẩn hóa theo DPI.

#### `P1-03` (Nguyên nhân Gốc #3) — Sai lệch Phép chiếu Tỷ lệ 4:3 → 16:9, Mirror & Windows High-DPI (125%–150%)
- **Vị trí:** `main.py:828`, `main.py:937-965`, `main.py:4724-4726`
- **Phân tích:**
  - Camera mặc định `640x480` (tỷ lệ `4:3`) nhưng `SmartboardCanvas` chiếu bằng `sx = cursor_norm[0] * self.width()`, `sy = cursor_norm[1] * self.height()` (kéo giãn sai tỷ lệ lên màn `16:9`), trong khi khung hình video preview hiển thị theo `Qt.KeepAspectRatio` và không đồng bộ `devicePixelRatioF()` của Windows High-DPI (`125%`/`150%`).
  - Hệ quả: ngay cả khi tâm màn hình gần khớp, càng ra 4 góc thì đầu ngón trỏ trên hình video và đầu bút trên canvas càng tách xa nhau.
- **Hướng khắc phục (Giai đoạn 1):** Hợp nhất 1 hàm duy nhất trong Rust `map_landmark_to_canvas(norm_x, norm_y, cam_w, cam_h, view_w, view_h, mirror, dpi_scale)` + `compute_camera_viewport_rect(...)` dùng chung cho khung xương tay, con trỏ, nét vẽ và hit-testing 3D.

#### `P1-04` (Nguyên nhân Gốc #4) — Lệch Pha Thời gian Frame-Overlay & Tách Đôi Skeleton vs. Cursor
- **Vị trí:** `main.py:944-965`, `main.py:1318-1321`, `main.py:8509-8514`, `main.py:8606-8611`
- **Phân tích:** Khung xương trên ảnh preview vẽ từ `hand_engine.last_raw_hands` (thô chưa lọc) trong khi con trỏ/bút dùng `cursor_norm` đã lọc qua 3 tầng + cập nhật tiếp bởi `cursor_60hz_timer` giữa các frame camera.
- **Hướng khắc phục (Giai đoạn 1):** Khóa render cặp nguyên tử `(frame_t, landmarks_t)` cùng `frame_id`, vẽ khung xương từ chính bộ khớp đã đồng bộ của `frame_id`, và vô hiệu hóa việc `cursor_60hz_timer` tự dịch chuyển con trỏ vượt trước khung hình camera.

#### `P1-05` — Các Nút Cổ Chai Python Cần Đẩy Xuống `airteach_core_rs`
- **Danh sách nút cổ chai đã rà soát:**
  1. **Đồng bộ khung hình, lật gương & chiếu tọa độ batch 21 khớp** (`main.py:828-970`) → chuyển vào `rust_core/src/vision_sync.rs` (Giai đoạn 1).
  2. **FSM vẽ nét 4 giai đoạn** (`cv_engine/drawing_fsm.py` đang chạy song song bản Python thay vì gọi trọn gói Rust) → chuẩn hóa thống nhất với `RustDrawingStrokeFsm` trong `rust_core/src/gesture_fsm.rs` (Giai đoạn 1).
  3. **Tiền xử lý ánh sáng CLAHE/Gamma toàn khung hình** (`cv_engine/preprocessing.py` dùng nhiều bản sao NumPy/OpenCV) → tiếp tục mở rộng xuống `vision_sync.rs` (Giai đoạn 2 - Worker 1).
  4. **Động cơ Hình học Không gian 3D & Tính thiết diện / Hidden-Line** (chưa có) → triển khai bằng `glam` trong `rust_core/src/geometry_3d.rs` (Giai đoạn 2 - Worker 1).
  5. **Phân tích cú pháp giọng nói & Lọc giọng giảng bài** (`VoiceQuestionWorker` tại `main.py:1945-1982` dùng `sd.wait()` 4s + `SpeechRecognition.recognize_google` phụ thuộc Internet) → chuyển sang kiến trúc 3 tầng cục bộ + `rust_core/src/voice_router.rs` `<10ms` (Giai đoạn 2 - Worker 1 & Worker 3).
  6. **Mã hóa DPAPI, AES-256-GCM, Argon2id & SQLite** → chuyển vào `rust_core/src/security_store.rs` với `rusqlite` `bundled` (Giai đoạn 2 - Worker 1).

---

### P2 — Lỗ hổng Bảo mật & Quyền riêng tư

#### `P2-01` — Lưu Khóa API Gemini Dạng Plaintext Trên Đĩa
- **Vị trí:** `cv_engine/gemini_client.py:195-247`, `cv_engine/app_paths.py:85-97`
- **Mô tả:** `save_ui_api_settings()` ghi `ui_gemini_api_key` trực tiếp dưới dạng văn bản rõ vào `%APPDATA%\AirTeachAI\config.json` (và tự copy file cũ `data/api_settings.json`). Bất kỳ tiến trình người dùng nào đọc file JSON đều lấy được toàn bộ pool khóa API.
- **Kế hoạch xử lý:** Chuyển sang mã hóa **Windows DPAPI** (`CryptProtectData` / `CryptUnprotectData`) trong `rust_core/src/security_store.rs` ở Giai đoạn 2, tự động migrate và xóa khóa plaintext cũ.

#### `P2-02` — Lưu Vector Sinh trắc học Khuôn mặt `.npy` Không Mã hóa & Băm PIN PBKDF2 Thay vì Argon2id
- **Vị trí:** `main.py:368-406`, `main.py:1894-1915`
- **Mô tả:** `AuthGateWidget` lưu thẳng ma trận embedding khuôn mặt ra file `.npy` không mã hóa tại `%APPDATA%\AirTeachAI\face_embeddings\<username>.npy`, thông tin tài khoản lưu plaintext JSON (`users_db.json`) và dùng PBKDF2-SHA256.
- **Kế hoạch xử lý:** Lưu tập trung vào SQLite (`rusqlite` bật `bundled`) trong `rust_core/src/security_store.rs`, mã hóa embedding khuôn mặt bằng **AES-256-GCM** (khóa bảo vệ qua Windows DPAPI) và băm mã PIN bằng **Argon2id** ở Giai đoạn 2.

#### `P2-03` — Tải Model AI Không Kiểm tra SHA-256
- **Vị trí:** `main.py:345-354`, `cv_engine/face_id.py:83-92`, `cv_engine/gguf_model_manager.py:92-215`
- **Mô tả:**
  - `ensure_model_file()` và `ensure_face_detector_model()` gọi `urllib.request.urlretrieve()` ghi trực tiếp vào đích mà không kiểm tra SHA-256 và không tải atomic `.part`.
  - Toàn bộ 8 model trong `CURATED_GGUF_CATALOG` đang để trống trường `sha256=""`, khiến nhánh xác thực trong `rust_core/src/downloader.rs:582` bị bỏ qua hoàn toàn.
- **Kế hoạch xử lý:** Bắt buộc xác thực SHA-256 streaming bằng Rust cho mọi model tải về và tự động xóa ngay file sai hash ở Giai đoạn 2 (Worker 1 & Worker 3).

#### `P2-04` — Định danh Cá nhân / Tổ chức Cứng trong Mã nguồn (Vi phạm Guardrail 4)
- **Vị trí:** `cv_engine/app_paths.py:5,25`, `assets/branding/airteach_logo.svg:2`, `installer.iss:1,6`, `src/main.rs:36,47`, `cv_engine/gguf_model_manager.py:67`, `build_exe.bat`, `setup_all.bat`, `README.md`, và docstring nhiều file trong `cv_engine/`.
- **Mô tả:** Còn chuỗi `"DNT - Victer"`, `"DNT.AirTeachAI.Studio.2.0"`, `"ducnt2104"`.
- **Hướng khắc phục:** Chuẩn hóa sang thương hiệu trung lập `"AirTeach AI"` / `"AirTeachAI.Studio.3.0"` ngay từ Giai đoạn 1 ở các file cấu hình cốt lõi và hoàn tất 100% repo ở Giai đoạn 2.

---

### P3 — Nợ Kỹ thuật & UX Copy Giáo viên

#### `P3-01` — Rò rỉ Thuật ngữ Kỹ thuật Nội bộ Lên Giao diện Giáo viên (Vi phạm Guardrail 6)
- **Vị trí:** `main.py:1535, 7671, 7776, 7780, 8456, 9095`, `cv_engine/gguf_model_manager.py`
- **Mô tả:** Các nhãn nút bấm, combo box và thông báo trên màn hình chính còn hiển thị từ kỹ thuật như `GGUF Hub`, `API Key`, `GEMINI_API_KEY`, `Auto-HDR`, `Teacher Lock`, `HUD`, `Pan`, `Lasso`, `LaTeX`, `Ollama/LM Studio`, `Backend: PyMuPDF`.
- **Hướng khắc phục:** Ẩn toàn bộ chỉ số kỹ thuật vào màn hình *Chẩn đoán nâng cao* (tắt mặc định) và chuẩn hóa 100% UX Copy tiếng Việt ấm áp, tự nhiên ở Giai đoạn 2 (Worker 2 & Worker 3).

#### `P3-02` — Kiến trúc Đơn khối `main.py` (9.997 dòng) & Song song 2 Shell UI
- **Vị trí:** `main.py`, `src/*.rs` (`eframe`)
- **Mô tả:** Toàn bộ Auth, Camera/Vision Worker, Smartboard Canvas, Audio Recorder và MainWindow nằm dồn trong 1 file `main.py`, gây khó khăn cho bảo trì song song.
- **Hướng khắc phục:** Giai đoạn 1 giữ ổn định `main.py` với bản vá có phạm vi kiểm soát (Zero-Lag/Zero-Overshoot); Giai đoạn 2 tách gọn các module mới vào `src/ui/`, `src/render/`, `src/voice/`, `src/ai/`, `packaging/` theo đúng ranh giới 4 Worker.
