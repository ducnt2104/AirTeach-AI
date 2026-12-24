use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use reqwest::blocking::Client;
use reqwest::header::{CONTENT_LENGTH, CONTENT_RANGE, RANGE, USER_AGENT};
use reqwest::redirect::Policy;
use reqwest::StatusCode;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use url::Url;

const DEFAULT_USER_AGENT: &str = "AirTeachAI-RustDownloader/3.0";
const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DISK_SAFETY_MARGIN_BYTES: u64 = 64 * 1024 * 1024; // 64 MB free-space reserve

/// Normalize web blob URLs (HuggingFace / GitHub) to direct binary URLs and produce an ordered
/// candidate mirror list (official HuggingFace -> `hf-mirror.com` automatic fallback for VN networks).
pub fn build_mirror_urls_core(raw_url: &str) -> Result<Vec<String>, String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err("URL tải model không được để trống.".to_string());
    }
    let mut parsed = Url::parse(trimmed).map_err(|e| format!("URL không hợp lệ: {}", e))?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err("Chỉ hỗ trợ giao thức http/https.".to_string());
    }
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    let path_str = parsed.path().to_string();
    if (host == "huggingface.co" || host.ends_with(".huggingface.co") || host == "hf-mirror.com")
        && path_str.contains("/blob/")
    {
        parsed.set_path(&path_str.replacen("/blob/", "/resolve/", 1));
    } else if host == "github.com" && path_str.contains("/blob/") {
        parsed.set_path(&path_str.replacen("/blob/", "/raw/", 1));
    }

    let primary = parsed.to_string();
    let mut urls = vec![primary.clone()];
    if host == "huggingface.co" || host == "www.huggingface.co" {
        let mut mirror = parsed.clone();
        if mirror.set_host(Some("hf-mirror.com")).is_ok() {
            let m_str = mirror.to_string();
            if m_str != primary {
                urls.push(m_str);
            }
        }
    } else if host == "hf-mirror.com" {
        let mut official = parsed.clone();
        if official.set_host(Some("huggingface.co")).is_ok() {
            let o_str = official.to_string();
            if o_str != primary {
                urls.push(o_str);
            }
        }
    }
    Ok(urls)
}

#[pyfunction]
pub fn build_mirror_urls_rs(raw_url: &str) -> PyResult<Vec<String>> {
    build_mirror_urls_core(raw_url).map_err(PyValueError::new_err)
}

pub fn verify_gguf_header_core(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    &magic == GGUF_MAGIC
}

#[pyfunction]
pub fn verify_gguf_header_rs(path: &str) -> bool {
    verify_gguf_header_core(Path::new(path))
}

pub fn compute_sha256_file_core(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("Không thể mở file để kiểm tra SHA-256: {}", e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Lỗi đọc file khi tính SHA-256: {}", e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[pyfunction]
pub fn compute_sha256_file_rs(py: Python<'_>, path: &str) -> PyResult<String> {
    let p = PathBuf::from(path);
    py.allow_threads(|| compute_sha256_file_core(&p))
        .map_err(PyIOError::new_err)
}

#[cfg(windows)]
pub fn check_free_disk_space_core(dir: &Path) -> Result<u64, String> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    let check_path = if dir.exists() {
        dir.to_path_buf()
    } else if let Some(parent) = dir.parent() {
        parent.to_path_buf()
    } else {
        PathBuf::from(".")
    };
    let wide: Vec<u16> = check_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail: u64 = 0;
    let mut total: u64 = 0;
    let mut free: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut avail as *mut u64,
            &mut total as *mut u64,
            &mut free as *mut u64,
        )
    };
    if ok == 0 {
        return Err("Không thể kiểm tra dung lượng đĩa trống.".to_string());
    }
    Ok(avail)
}

#[cfg(unix)]
pub fn check_free_disk_space_core(dir: &Path) -> Result<u64, String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    struct StatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: u64,
        f_flag: u64,
        f_namemax: u64,
        _pad: [u64; 8],
    }

    extern "C" {
        fn statvfs(path: *const i8, buf: *mut StatVfs) -> i32;
    }

    let check_path = if dir.exists() {
        dir.to_path_buf()
    } else {
        dir.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
    };
    let cstr = CString::new(check_path.as_os_str().as_bytes())
        .map_err(|_| "Đường dẫn không hợp lệ".to_string())?;
    let mut st: StatVfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { statvfs(cstr.as_ptr(), &mut st as *mut StatVfs) };
    if rc != 0 {
        return Err("Không thể kiểm tra dung lượng đĩa trống (statvfs).".to_string());
    }
    let unit = if st.f_frsize > 0 { st.f_frsize } else { st.f_bsize };
    Ok(st.f_bavail.saturating_mul(unit))
}

#[pyfunction]
pub fn check_free_disk_space_rs(dir_path: &str) -> PyResult<u64> {
    check_free_disk_space_core(Path::new(dir_path)).map_err(PyIOError::new_err)
}

#[derive(Clone, Debug)]
pub struct DownloadProgressSnapshot {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: f64,
    pub speed_mb_s: f64,
    pub eta_sec: f64,
    pub resumed: bool,
    pub mirror_used: String,
    pub status: String,
}

#[derive(Clone, Debug)]
pub struct DownloadOutcome {
    pub final_path: PathBuf,
    pub sha256: String,
    pub total_bytes: u64,
    pub resumed: bool,
    pub mirror_used: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadStopReason {
    Paused,
    Cancelled,
    Failed(String),
}

fn parse_total_from_content_range(header_val: &str) -> Option<u64> {
    let slash_pos = header_val.rfind('/')?;
    let total_str = header_val[(slash_pos + 1)..].trim();
    if total_str == "*" {
        return None;
    }
    total_str.parse::<u64>().ok()
}

pub fn download_model_core<F>(
    raw_url: &str,
    dest_dir: &Path,
    filename: &str,
    expected_sha256: &str,
    expected_min_bytes: u64,
    verify_gguf: bool,
    max_retries: usize,
    retry_base_delay_ms: u64,
    timeout_sec: u64,
    pause_flag: &AtomicBool,
    cancel_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<DownloadOutcome, DownloadStopReason>
where
    F: FnMut(DownloadProgressSnapshot),
{
    let candidates = build_mirror_urls_core(raw_url).map_err(DownloadStopReason::Failed)?;
    fs::create_dir_all(dest_dir)
        .map_err(|e| DownloadStopReason::Failed(format!("Không thể tạo thư mục đích: {}", e)))?;

    let final_path = dest_dir.join(filename);
    let part_path = dest_dir.join(format!("{}.part", filename));
    let expected_sha = expected_sha256.trim().to_ascii_lowercase();

    // Fast path: already downloaded & verified on disk
    if final_path.exists() && !part_path.exists() {
        let fsize = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
        let magic_ok = !verify_gguf || verify_gguf_header_core(&final_path);
        if magic_ok && fsize > 0 {
            if let Ok(actual_sha) = compute_sha256_file_core(&final_path) {
                if expected_sha.is_empty() || actual_sha == expected_sha {
                    on_progress(DownloadProgressSnapshot {
                        downloaded_bytes: fsize,
                        total_bytes: fsize,
                        percent: 100.0,
                        speed_mb_s: 0.0,
                        eta_sec: 0.0,
                        resumed: false,
                        mirror_used: "local-cache".to_string(),
                        status: "Đã có sẵn và xác thực SHA-256 thành công.".to_string(),
                    });
                    return Ok(DownloadOutcome {
                        final_path,
                        sha256: actual_sha,
                        total_bytes: fsize,
                        resumed: false,
                        mirror_used: "local-cache".to_string(),
                    });
                }
            }
        }
    }

    // Pre-download disk space check if caller provided expected model size
    let existing_part_bytes = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    if expected_min_bytes > existing_part_bytes {
        let needed = (expected_min_bytes - existing_part_bytes).saturating_add(DISK_SAFETY_MARGIN_BYTES);
        if let Ok(avail) = check_free_disk_space_core(dest_dir) {
            if avail < needed {
                let avail_gb = (avail as f64) / (1024.0 * 1024.0 * 1024.0);
                let need_gb = (needed as f64) / (1024.0 * 1024.0 * 1024.0);
                return Err(DownloadStopReason::Failed(format!(
                    "Không đủ dung lượng ổ đĩa trống (cần ~{:.2} GB, còn {:.2} GB).",
                    need_gb, avail_gb
                )));
            }
        }
    }

    let client = Client::builder()
        .redirect(Policy::limited(10))
        .connect_timeout(Duration::from_secs(timeout_sec.clamp(5, 60)))
        .timeout(Duration::from_secs(timeout_sec.clamp(15, 600)))
        .build()
        .map_err(|e| DownloadStopReason::Failed(format!("Lỗi khởi tạo HTTP client: {}", e)))?;

    let retries = max_retries.clamp(1, 5);
    let mut last_err = String::new();
    let mut completed_resumed = false;
    let mut completed_mirror = String::new();
    let mut completed_total = 0u64;
    let mut download_ok = false;

    'mirror_loop: for (mirror_idx, cand_url) in candidates.iter().enumerate() {
        let mirror_label = Url::parse(cand_url)
            .ok()
            .and_then(|u| u.host_str().map(String::from))
            .unwrap_or_else(|| format!("mirror-{}", mirror_idx + 1));

        for attempt in 0..retries {
            if cancel_flag.load(Ordering::Relaxed) {
                let _ = fs::remove_file(&part_path);
                return Err(DownloadStopReason::Cancelled);
            }
            if pause_flag.load(Ordering::Relaxed) {
                return Err(DownloadStopReason::Paused);
            }

            if attempt > 0 {
                let backoff_ms = retry_base_delay_ms
                    .saturating_mul(1u64 << (attempt.min(4)))
                    .min(12_000);
                on_progress(DownloadProgressSnapshot {
                    downloaded_bytes: fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0),
                    total_bytes: expected_min_bytes,
                    percent: 0.0,
                    speed_mb_s: 0.0,
                    eta_sec: 0.0,
                    resumed: part_path.exists(),
                    mirror_used: mirror_label.clone(),
                    status: format!(
                        "Mạng chập chờn — thử lại lần {}/{} ({})...",
                        attempt + 1,
                        retries,
                        mirror_label
                    ),
                });
                let sleep_step = Duration::from_millis(50);
                let mut slept = 0u64;
                while slept < backoff_ms {
                    if cancel_flag.load(Ordering::Relaxed) {
                        let _ = fs::remove_file(&part_path);
                        return Err(DownloadStopReason::Cancelled);
                    }
                    if pause_flag.load(Ordering::Relaxed) {
                        return Err(DownloadStopReason::Paused);
                    }
                    std::thread::sleep(sleep_step);
                    slept += 50;
                }
            }

            let mut existing = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            let mut req = client.get(cand_url).header(USER_AGENT, DEFAULT_USER_AGENT);
            if existing > 0 {
                req = req.header(RANGE, format!("bytes={}-", existing));
            }

            let mut resp = match req.send() {
                Ok(r) => r,
                Err(e) => {
                    last_err = format!("Lỗi kết nối {}: {}", mirror_label, e);
                    continue;
                }
            };

            if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE && existing > 0 {
                existing = 0;
                let _ = fs::remove_file(&part_path);
                match client
                    .get(cand_url)
                    .header(USER_AGENT, DEFAULT_USER_AGENT)
                    .send()
                {
                    Ok(r) => resp = r,
                    Err(e) => {
                        last_err = format!("Lỗi kết nối lại {}: {}", mirror_label, e);
                        continue;
                    }
                }
            }

            let status = resp.status();
            if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
                last_err = format!("Máy chủ {} trả về HTTP {}", mirror_label, status.as_u16());
                continue;
            }

            let content_len = resp
                .headers()
                .get(CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let range_total = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_total_from_content_range);

            let (resumed, total_bytes, mut downloaded, mut out_file) =
                if status == StatusCode::PARTIAL_CONTENT && existing > 0 {
                    let tot = range_total.unwrap_or_else(|| existing.saturating_add(content_len));
                    let f = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&part_path)
                        .map_err(|e| {
                            DownloadStopReason::Failed(format!("Không mở được file tạm .part: {}", e))
                        })?;
                    (true, tot, existing, f)
                } else {
                    let f = File::create(&part_path).map_err(|e| {
                        DownloadStopReason::Failed(format!("Không tạo được file tạm .part: {}", e))
                    })?;
                    (false, content_len, 0u64, f)
                };

            // Verify disk space against authoritative Content-Length before streaming gigabytes
            if total_bytes > downloaded {
                let remaining = (total_bytes - downloaded).saturating_add(DISK_SAFETY_MARGIN_BYTES);
                if let Ok(avail) = check_free_disk_space_core(dest_dir) {
                    if avail < remaining {
                        let avail_gb = (avail as f64) / (1024.0 * 1024.0 * 1024.0);
                        let need_gb = (remaining as f64) / (1024.0 * 1024.0 * 1024.0);
                        return Err(DownloadStopReason::Failed(format!(
                            "Ổ đĩa không đủ dung lượng trống (cần thêm {:.2} GB, hiện còn {:.2} GB).",
                            need_gb, avail_gb
                        )));
                    }
                }
            }

            let start_t = Instant::now();
            let mut last_emit = Instant::now() - Duration::from_millis(200);
            let mut session_bytes = 0u64;
            let mut buf = vec![0u8; 256 * 1024];
            let mut stream_err: Option<String> = None;

            loop {
                if cancel_flag.load(Ordering::Relaxed) {
                    drop(out_file);
                    let _ = fs::remove_file(&part_path);
                    return Err(DownloadStopReason::Cancelled);
                }
                if pause_flag.load(Ordering::Relaxed) {
                    let _ = out_file.flush();
                    return Err(DownloadStopReason::Paused);
                }

                match resp.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Err(e) = out_file.write_all(&buf[..n]) {
                            return Err(DownloadStopReason::Failed(format!(
                                "Lỗi ghi ổ đĩa khi tải model: {}",
                                e
                            )));
                        }
                        downloaded = downloaded.saturating_add(n as u64);
                        session_bytes = session_bytes.saturating_add(n as u64);

                        let now = Instant::now();
                        if now.duration_since(last_emit) >= Duration::from_millis(80)
                            || (total_bytes > 0 && downloaded >= total_bytes)
                        {
                            let elapsed = start_t.elapsed().as_secs_f64().max(0.001);
                            let bytes_per_sec = (session_bytes as f64) / elapsed;
                            let speed_mb_s = bytes_per_sec / (1024.0 * 1024.0);
                            let pct = if total_bytes > 0 {
                                ((downloaded as f64) * 100.0 / (total_bytes as f64)).clamp(0.0, 100.0)
                            } else {
                                0.0
                            };
                            let eta_sec = if total_bytes > downloaded && bytes_per_sec > 1.0 {
                                ((total_bytes - downloaded) as f64) / bytes_per_sec
                            } else {
                                0.0
                            };
                            let st_text = if resumed {
                                format!("Đang tải tiếp từ {}...", mirror_label)
                            } else {
                                format!("Đang tải từ {}...", mirror_label)
                            };
                            on_progress(DownloadProgressSnapshot {
                                downloaded_bytes: downloaded,
                                total_bytes,
                                percent: pct,
                                speed_mb_s,
                                eta_sec,
                                resumed,
                                mirror_used: mirror_label.clone(),
                                status: st_text,
                            });
                            last_emit = now;
                        }
                    }
                    Err(e) => {
                        stream_err = Some(format!("Đứt kết nối từ {}: {}", mirror_label, e));
                        break;
                    }
                }
            }

            let _ = out_file.flush();
            drop(out_file);

            if let Some(err_msg) = stream_err {
                last_err = err_msg;
                continue;
            }
            if total_bytes > 0 && downloaded != total_bytes {
                last_err = format!(
                    "Tải chưa đủ dung lượng ({} / {} bytes) từ {}.",
                    downloaded, total_bytes, mirror_label
                );
                continue;
            }

            completed_resumed = resumed;
            completed_mirror = mirror_label.clone();
            completed_total = if total_bytes > 0 { total_bytes } else { downloaded };
            download_ok = true;
            break 'mirror_loop;
        }
    }

    if !download_ok {
        return Err(DownloadStopReason::Failed(if last_err.is_empty() {
            "Không thể tải model từ nguồn chính hoặc mirror dự phòng.".to_string()
        } else {
            last_err
        }));
    }

    if verify_gguf && !verify_gguf_header_core(&part_path) {
        let _ = fs::remove_file(&part_path);
        return Err(DownloadStopReason::Failed(format!(
            "File '{}' không có header GGUF hợp lệ (có thể link trả về HTML lỗi).",
            filename
        )));
    }

    on_progress(DownloadProgressSnapshot {
        downloaded_bytes: completed_total,
        total_bytes: completed_total,
        percent: 99.9,
        speed_mb_s: 0.0,
        eta_sec: 0.0,
        resumed: completed_resumed,
        mirror_used: completed_mirror.clone(),
        status: "Đang kiểm tra toàn vẹn SHA-256...".to_string(),
    });

    let actual_sha = compute_sha256_file_core(&part_path).map_err(DownloadStopReason::Failed)?;
    if !expected_sha.is_empty() && actual_sha != expected_sha {
        let _ = fs::remove_file(&part_path);
        return Err(DownloadStopReason::Failed(format!(
            "Mã SHA-256 không khớp (mong đợi {}..., nhận được {}...). File lỗi đã bị xóa.",
            &expected_sha[..expected_sha.len().min(16)],
            &actual_sha[..actual_sha.len().min(16)]
        )));
    }

    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&part_path, &final_path).map_err(|e| {
        DownloadStopReason::Failed(format!("Không thể hoàn tất đổi tên file .gguf: {}", e))
    })?;

    let sidecar_path = PathBuf::from(format!("{}.sha256", final_path.display()));
    let _ = fs::write(&sidecar_path, format!("{}  {}\n", actual_sha, filename));

    on_progress(DownloadProgressSnapshot {
        downloaded_bytes: completed_total,
        total_bytes: completed_total,
        percent: 100.0,
        speed_mb_s: 0.0,
        eta_sec: 0.0,
        resumed: completed_resumed,
        mirror_used: completed_mirror.clone(),
        status: format!("Hoàn tất • SHA-256: {}...", &actual_sha[..12.min(actual_sha.len())]),
    });

    Ok(DownloadOutcome {
        final_path,
        sha256: actual_sha,
        total_bytes: completed_total,
        resumed: completed_resumed,
        mirror_used: completed_mirror,
    })
}

#[pyclass]
pub struct RustModelDownloader {
    pause_flag: Arc<AtomicBool>,
    cancel_flag: Arc<AtomicBool>,
}

#[pymethods]
impl RustModelDownloader {
    #[new]
    fn new() -> Self {
        Self {
            pause_flag: Arc::new(AtomicBool::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    fn request_pause(&self) {
        self.pause_flag.store(true, Ordering::Relaxed);
    }

    fn request_cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }

    fn reset_flags(&self) {
        self.pause_flag.store(false, Ordering::Relaxed);
        self.cancel_flag.store(false, Ordering::Relaxed);
    }

    #[pyo3(signature = (
        url,
        dest_dir,
        filename,
        expected_sha256 = "",
        expected_min_bytes = 0,
        verify_gguf = true,
        max_retries = 3,
        retry_base_delay_ms = 1000,
        timeout_sec = 45,
        progress_cb = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn download_file(
        &self,
        py: Python<'_>,
        url: String,
        dest_dir: String,
        filename: String,
        expected_sha256: &str,
        expected_min_bytes: u64,
        verify_gguf: bool,
        max_retries: usize,
        retry_base_delay_ms: u64,
        timeout_sec: u64,
        progress_cb: Option<PyObject>,
    ) -> PyResult<(String, String, u64, bool, String)> {
        self.reset_flags();
        let pause = Arc::clone(&self.pause_flag);
        let cancel = Arc::clone(&self.cancel_flag);
        let sha_owned = expected_sha256.to_string();
        let dest_path = PathBuf::from(&dest_dir);

        let result = py.allow_threads(|| {
            download_model_core(
                &url,
                &dest_path,
                &filename,
                &sha_owned,
                expected_min_bytes,
                verify_gguf,
                max_retries,
                retry_base_delay_ms,
                timeout_sec,
                &pause,
                &cancel,
                |snap| {
                    if let Some(ref cb) = progress_cb {
                        Python::with_gil(|py_cb| {
                            let _ = cb.call1(
                                py_cb,
                                (
                                    snap.downloaded_bytes,
                                    snap.total_bytes,
                                    snap.percent,
                                    snap.speed_mb_s,
                                    snap.eta_sec,
                                    snap.resumed,
                                    snap.mirror_used,
                                    snap.status,
                                ),
                            );
                        });
                    }
                },
            )
        });

        match result {
            Ok(out) => Ok((
                out.final_path.to_string_lossy().into_owned(),
                out.sha256,
                out.total_bytes,
                out.resumed,
                out.mirror_used,
            )),
            Err(DownloadStopReason::Paused) => {
                Err(PyRuntimeError::new_err("PAUSED: Tải model đã tạm dừng (có thể tải tiếp)."))
            }
            Err(DownloadStopReason::Cancelled) => {
                Err(PyRuntimeError::new_err("CANCELLED: Đã hủy tải và xóa tệp tạm."))
            }
            Err(DownloadStopReason::Failed(msg)) => Err(PyIOError::new_err(msg)),
        }
    }
}
