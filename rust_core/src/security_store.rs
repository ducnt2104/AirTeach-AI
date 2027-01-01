use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce};
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::{Algorithm, Argon2, Params, Version};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rand_core::{OsRng, RngCore};
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const DPAPI_PREFIX: &str = "dpapi:v1:";
const SHA256_STREAM_CHUNK: usize = 256 * 1024; // 256 KB streaming chunks

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(windows)]
pub fn dpapi_encrypt_bytes_core(plaintext: &[u8]) -> Result<Vec<u8>, String> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    let mut in_buf = plaintext.to_vec();
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: in_buf.len() as u32,
        pbData: if in_buf.is_empty() {
            std::ptr::null_mut()
        } else {
            in_buf.as_mut_ptr()
        },
    };
    let mut out_blob = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };

    let ok = unsafe {
        CryptProtectData(
            &in_blob,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    };

    if ok == 0 || out_blob.pbData.is_null() {
        return Err("Windows DPAPI CryptProtectData failed.".to_string());
    }
    let encrypted =
        unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec() };
    unsafe {
        LocalFree(out_blob.pbData as _);
    }
    Ok(encrypted)
}

#[cfg(windows)]
pub fn dpapi_decrypt_bytes_core(ciphertext: &[u8]) -> Result<Vec<u8>, String> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    if ciphertext.is_empty() {
        return Err("DPAPI ciphertext is empty.".to_string());
    }
    let mut in_buf = ciphertext.to_vec();
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: in_buf.len() as u32,
        pbData: in_buf.as_mut_ptr(),
    };
    let mut out_blob = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };

    let ok = unsafe {
        CryptUnprotectData(
            &in_blob,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    };
    if ok == 0 {
        return Err("Windows DPAPI CryptUnprotectData failed.".to_string());
    }
    let decrypted = if out_blob.cbData == 0 || out_blob.pbData.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec() }
    };
    if !out_blob.pbData.is_null() {
        unsafe {
            LocalFree(out_blob.pbData as _);
        }
    }
    Ok(decrypted)
}

#[cfg(not(windows))]
pub fn dpapi_encrypt_bytes_core(_plaintext: &[u8]) -> Result<Vec<u8>, String> {
    Err("Windows DPAPI is only available on Windows.".to_string())
}

#[cfg(not(windows))]
pub fn dpapi_decrypt_bytes_core(_ciphertext: &[u8]) -> Result<Vec<u8>, String> {
    Err("Windows DPAPI is only available on Windows.".to_string())
}

pub fn dpapi_encrypt_string_core(secret: &str) -> Result<String, String> {
    let enc = dpapi_encrypt_bytes_core(secret.as_bytes())?;
    Ok(format!("{}{}", DPAPI_PREFIX, BASE64_STD.encode(enc)))
}

pub fn dpapi_decrypt_string_core(token: &str) -> Result<String, String> {
    let payload = token
        .trim()
        .strip_prefix(DPAPI_PREFIX)
        .ok_or_else(|| "Invalid DPAPI token prefix (expected 'dpapi:v1:').".to_string())?;
    let raw = BASE64_STD
        .decode(payload)
        .map_err(|e| format!("Invalid DPAPI base64 payload: {}", e))?;
    let plain = dpapi_decrypt_bytes_core(&raw)?;
    String::from_utf8(plain).map_err(|e| format!("Decrypted DPAPI secret is not valid UTF-8: {}", e))
}

#[pyfunction]
pub fn dpapi_encrypt_string_rs(secret: &str) -> PyResult<String> {
    dpapi_encrypt_string_core(secret).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
pub fn dpapi_decrypt_string_rs(token: &str) -> PyResult<String> {
    dpapi_decrypt_string_core(token).map_err(PyValueError::new_err)
}

fn build_argon2id() -> Result<Argon2<'static>, String> {
    // OWASP-aligned memory-hard Argon2id parameters (19 MiB, 2 iterations, 1 lane)
    let params = Params::new(19_456, 2, 1, Some(32))
        .map_err(|e| format!("Argon2id params error: {}", e))?;
    Ok(Argon2::new(Algorithm::Argon2id, Version::V0x13, params))
}

pub fn hash_pin_argon2id_core(pin: &str) -> Result<String, String> {
    let clean = pin.trim();
    if clean.is_empty() {
        return Err("PIN cannot be empty.".to_string());
    }
    let argon2 = build_argon2id()?;
    let salt = SaltString::generate(&mut OsRng);
    let hash = argon2
        .hash_password(clean.as_bytes(), &salt)
        .map_err(|e| format!("Argon2id hashing failed: {}", e))?;
    Ok(hash.to_string())
}

pub fn verify_pin_argon2id_core(pin: &str, phc_hash: &str) -> bool {
    let clean = pin.trim();
    if clean.is_empty() || phc_hash.trim().is_empty() {
        return false;
    }
    let Ok(parsed) = PasswordHash::new(phc_hash.trim()) else {
        return false;
    };
    Argon2::default()
        .verify_password(clean.as_bytes(), &parsed)
        .is_ok()
}

#[pyfunction]
pub fn hash_pin_argon2id_rs(py: Python<'_>, pin: &str) -> PyResult<String> {
    let owned = pin.to_string();
    py.allow_threads(|| hash_pin_argon2id_core(&owned))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn verify_pin_argon2id_rs(py: Python<'_>, pin: &str, phc_hash: &str) -> bool {
    let p = pin.to_string();
    let h = phc_hash.to_string();
    py.allow_threads(|| verify_pin_argon2id_core(&p, &h))
}

fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut k0 = [0u8; BLOCK];
    if key.len() > BLOCK {
        let hk = Sha256::digest(key);
        k0[..32].copy_from_slice(&hk);
    } else {
        k0[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k0[i];
        opad[i] ^= k0[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let mut out = [0u8; 32];
    out.copy_from_slice(&outer.finalize());
    out
}

/// PBKDF2-HMAC-SHA256 single-block derivation (32-byte output) used by legacy AirTeach accounts.
pub fn pbkdf2_sha256_32(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1u32.to_be_bytes());
    let mut u = hmac_sha256(password, &salt_block);
    let mut t = u;
    for _ in 1..iterations.max(1) {
        u = hmac_sha256(password, &u);
        for (tb, ub) in t.iter_mut().zip(u.iter()) {
            *tb ^= *ub;
        }
    }
    t
}

/// Verifies legacy `pbkdf2_sha256$<salt>$<hex>` (120k iterations) and bare SHA-256 hex PIN hashes.
pub fn verify_legacy_pin_hash_core(pin: &str, stored: &str) -> bool {
    let clean = pin.trim();
    let stored = stored.trim();
    if clean.is_empty() || stored.is_empty() {
        return false;
    }
    if let Some(rest) = stored.strip_prefix("pbkdf2_sha256$") {
        let mut parts = rest.splitn(2, '$');
        let (Some(salt), Some(expected_hex)) = (parts.next(), parts.next()) else {
            return false;
        };
        let dk = pbkdf2_sha256_32(clean.as_bytes(), salt.as_bytes(), 120_000);
        return constant_time_eq_bytes(
            hex::encode(dk).as_bytes(),
            expected_hex.trim().to_ascii_lowercase().as_bytes(),
        );
    }
    if stored.len() == 64 && stored.bytes().all(|b| b.is_ascii_hexdigit()) {
        let legacy = hex::encode(Sha256::digest(clean.as_bytes()));
        return constant_time_eq_bytes(legacy.as_bytes(), stored.to_ascii_lowercase().as_bytes());
    }
    false
}

/// Unguessable Argon2id lock hash for migrated accounts that had no recoverable PIN
/// (teacher must set a new PIN before PIN sign-in works).
fn random_locked_pin_hash() -> Result<String, String> {
    let mut secret = [0u8; 32];
    OsRng.fill_bytes(&mut secret);
    hash_pin_argon2id_core(&hex::encode(secret))
}

/// Streaming 256 KB chunk SHA-256 verification.
/// Empty, malformed, or mismatched `expected_sha256` returns `(false, actual_hex)` and deletes the
/// file immediately when `delete_on_mismatch == true`.
pub fn verify_file_sha256_streaming_core(
    file_path: &Path,
    expected_sha256: &str,
    delete_on_mismatch: bool,
) -> Result<(bool, String), String> {
    let actual_hex = {
        let mut f = File::open(file_path)
            .map_err(|e| format!("Cannot open file for SHA-256 verification: {}", e))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; SHA256_STREAM_CHUNK];
        loop {
            let n = f
                .read(&mut buf)
                .map_err(|e| format!("Error reading file for SHA-256 verification: {}", e))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hex::encode(hasher.finalize())
    }; // File handle explicitly closed here before potential delete on Windows!

    let expected = expected_sha256.trim().to_ascii_lowercase();
    let valid_format = expected.len() == 64 && expected.bytes().all(|b| b.is_ascii_hexdigit());
    let matched = valid_format && constant_time_eq_bytes(actual_hex.as_bytes(), expected.as_bytes());

    if !matched && delete_on_mismatch {
        let _ = fs::remove_file(file_path);
    }
    Ok((matched, actual_hex))
}

#[pyfunction]
#[pyo3(signature = (file_path, expected_sha256, delete_on_mismatch = true))]
pub fn verify_file_sha256_streaming_rs(
    py: Python<'_>,
    file_path: &str,
    expected_sha256: &str,
    delete_on_mismatch: bool,
) -> PyResult<(bool, String)> {
    let p = PathBuf::from(file_path);
    let exp = expected_sha256.to_string();
    py.allow_threads(|| verify_file_sha256_streaming_core(&p, &exp, delete_on_mismatch))
        .map_err(PyIOError::new_err)
}

/// Minimal native parser for NumPy `.npy` v1.0 / v2.0 little-endian float32/float64 arrays.
fn read_npy_as_f32_vec(path: &Path) -> Result<Vec<f32>, String> {
    let raw = fs::read(path).map_err(|e| format!("Cannot read .npy file: {}", e))?;
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        return Err("Not a valid .npy file (missing magic header).".to_string());
    }
    let major = raw[6];
    let (hdr_len, hdr_start) = match major {
        1 => {
            let l = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            (l, 10usize)
        }
        2 | 3 => {
            if raw.len() < 12 {
                return Err("Truncated .npy v2 header.".to_string());
            }
            let l = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            (l, 12usize)
        }
        _ => return Err(format!("Unsupported .npy version {}", major)),
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| "Invalid .npy header length.".to_string())?;
    if data_start > raw.len() {
        return Err("Truncated .npy data payload.".to_string());
    }
    let header_str = String::from_utf8_lossy(&raw[hdr_start..data_start]);
    let payload = &raw[data_start..];

    if header_str.contains("'<f4'") || header_str.contains("\"<f4\"") || header_str.contains("'|f4'")
    {
        let mut out = Vec::with_capacity(payload.len() / 4);
        for chunk in payload.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    } else if header_str.contains("'<f8'") || header_str.contains("\"<f8\"") {
        let mut out = Vec::with_capacity(payload.len() / 8);
        for chunk in payload.chunks_exact(8) {
            let v = f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            out.push(v as f32);
        }
        Ok(out)
    } else {
        Err(format!("Unsupported .npy dtype in header: {}", header_str.trim()))
    }
}

fn encrypt_embedding(master_key: &[u8; 32], embedding: &[f32]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut plain = Vec::with_capacity(embedding.len() * 4);
    for &f in embedding {
        plain.extend_from_slice(&f.to_le_bytes());
    }
    let cipher = Aes256Gcm::new_from_slice(master_key)
        .map_err(|e| format!("AES-256-GCM init failed: {}", e))?;
    let mut nonce_bytes = [0u8; 12];
    OsRng.fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ct = cipher
        .encrypt(nonce, plain.as_slice())
        .map_err(|e| format!("AES-256-GCM encryption failed: {}", e))?;
    Ok((nonce_bytes.to_vec(), ct))
}

fn decrypt_embedding(
    master_key: &[u8; 32],
    nonce_bytes: &[u8],
    ciphertext: &[u8],
) -> Result<Vec<f32>, String> {
    if nonce_bytes.len() != 12 {
        return Err("Invalid AES-GCM nonce length.".to_string());
    }
    let cipher = Aes256Gcm::new_from_slice(master_key)
        .map_err(|e| format!("AES-256-GCM init failed: {}", e))?;
    let nonce = Nonce::from_slice(nonce_bytes);
    let plain = cipher
        .decrypt(nonce, ciphertext)
        .map_err(|e| format!("AES-256-GCM decryption failed: {}", e))?;
    let mut out = Vec::with_capacity(plain.len() / 4);
    for chunk in plain.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn sanitize_username_key(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "teacher".to_string()
    } else {
        cleaned
    }
}

#[pyclass]
pub struct RustSecurityStore {
    conn: Mutex<Connection>,
}

impl RustSecurityStore {
    pub fn new_inner(db_path: &str) -> Result<Self, String> {
        let p = Path::new(db_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Cannot create security store directory: {}", e))?;
            }
        }
        let conn = Connection::open(p)
            .map_err(|e| format!("Cannot open bundled SQLite security store: {}", e))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS vault_meta (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS api_keys (
                 provider TEXT PRIMARY KEY,
                 secret_dpapi TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS teacher_accounts (
                 username TEXT PRIMARY KEY,
                 display_name TEXT NOT NULL,
                 pin_hash TEXT NOT NULL,
                 embedding_nonce BLOB,
                 embedding_ciphertext BLOB,
                 embedding_dim INTEGER NOT NULL DEFAULT 0,
                 updated_at INTEGER NOT NULL
             );",
        )
        .map_err(|e| format!("Cannot initialize SQLite security schema: {}", e))?;

        let store = Self {
            conn: Mutex::new(conn),
        };
        // Ensure DPAPI-wrapped AES-256 master key exists immediately
        let _ = store.get_or_create_master_key()?;
        Ok(store)
    }

    fn get_or_create_master_key(&self) -> Result<[u8; 32], String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        let existing: Option<String> = conn
            .query_row(
                "SELECT value FROM vault_meta WHERE key = 'master_key_dpapi'",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("SQLite query failed: {}", e))?;

        if let Some(token) = existing {
            let b64 = dpapi_decrypt_string_core(&token)?;
            let raw = BASE64_STD
                .decode(b64.trim())
                .map_err(|e| format!("Master key base64 decode failed: {}", e))?;
            if raw.len() != 32 {
                return Err("Master key has invalid byte length.".to_string());
            }
            let mut key = [0u8; 32];
            key.copy_from_slice(&raw);
            return Ok(key);
        }

        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        let b64 = BASE64_STD.encode(key);
        let wrapped = dpapi_encrypt_string_core(&b64)?;
        conn.execute(
            "INSERT OR REPLACE INTO vault_meta (key, value) VALUES ('master_key_dpapi', ?1)",
            params![wrapped],
        )
        .map_err(|e| format!("Cannot store wrapped master key: {}", e))?;
        Ok(key)
    }

    pub fn store_api_key_inner(&self, provider: &str, plaintext_key: &str) -> Result<(), String> {
        let prov = provider.trim().to_ascii_lowercase();
        if prov.is_empty() {
            return Err("Provider name cannot be empty.".to_string());
        }
        let wrapped = dpapi_encrypt_string_core(plaintext_key.trim())?;
        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        conn.execute(
            "INSERT OR REPLACE INTO api_keys (provider, secret_dpapi, updated_at) VALUES (?1, ?2, ?3)",
            params![prov, wrapped, now_unix_secs()],
        )
        .map_err(|e| format!("Cannot save API key: {}", e))?;
        Ok(())
    }

    pub fn load_api_key_inner(&self, provider: &str) -> Result<Option<String>, String> {
        let prov = provider.trim().to_ascii_lowercase();
        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        let token: Option<String> = conn
            .query_row(
                "SELECT secret_dpapi FROM api_keys WHERE provider = ?1",
                params![prov],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("Cannot load API key: {}", e))?;
        match token {
            Some(t) => Ok(Some(dpapi_decrypt_string_core(&t)?)),
            None => Ok(None),
        }
    }

    pub fn delete_api_key_inner(&self, provider: &str) -> Result<bool, String> {
        let prov = provider.trim().to_ascii_lowercase();
        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        let rows = conn
            .execute("DELETE FROM api_keys WHERE provider = ?1", params![prov])
            .map_err(|e| format!("Cannot delete API key: {}", e))?;
        Ok(rows > 0)
    }

    fn upsert_teacher_with_pin_hash(
        &self,
        username: &str,
        display_name: &str,
        pin_hash: &str,
        face_embedding: Option<&[f32]>,
    ) -> Result<(), String> {
        let uname = sanitize_username_key(username);
        let dname = if display_name.trim().is_empty() {
            uname.clone()
        } else {
            display_name.trim().to_string()
        };

        let (nonce_opt, ct_opt, dim): (Option<Vec<u8>>, Option<Vec<u8>>, i64) =
            if let Some(emb) = face_embedding {
                if emb.is_empty() {
                    (None, None, 0)
                } else {
                    let mk = self.get_or_create_master_key()?;
                    let (n, ct) = encrypt_embedding(&mk, emb)?;
                    (Some(n), Some(ct), emb.len() as i64)
                }
            } else {
                (None, None, 0)
            };

        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        conn.execute(
            "INSERT INTO teacher_accounts
                (username, display_name, pin_hash, embedding_nonce, embedding_ciphertext, embedding_dim, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(username) DO UPDATE SET
                display_name = excluded.display_name,
                pin_hash = excluded.pin_hash,
                embedding_nonce = COALESCE(excluded.embedding_nonce, teacher_accounts.embedding_nonce),
                embedding_ciphertext = COALESCE(excluded.embedding_ciphertext, teacher_accounts.embedding_ciphertext),
                embedding_dim = CASE WHEN excluded.embedding_dim > 0 THEN excluded.embedding_dim ELSE teacher_accounts.embedding_dim END,
                updated_at = excluded.updated_at",
            params![uname, dname, pin_hash, nonce_opt, ct_opt, dim, now_unix_secs()],
        )
        .map_err(|e| format!("Cannot upsert teacher account: {}", e))?;
        Ok(())
    }

    pub fn upsert_teacher_account_inner(
        &self,
        username: &str,
        display_name: &str,
        pin: &str,
        face_embedding: Option<&[f32]>,
    ) -> Result<(), String> {
        let pin_hash = hash_pin_argon2id_core(pin)?;
        self.upsert_teacher_with_pin_hash(username, display_name, &pin_hash, face_embedding)
    }

    fn existing_pin_hash(&self, username: &str) -> Result<Option<String>, String> {
        let uname = sanitize_username_key(username);
        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        conn.query_row(
            "SELECT pin_hash FROM teacher_accounts WHERE username = ?1",
            params![uname],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| format!("Cannot read teacher PIN hash: {}", e))
    }

    pub fn verify_teacher_pin_inner(&self, username: &str, pin: &str) -> Result<bool, String> {
        let uname = sanitize_username_key(username);
        let stored: Option<(String, String)> = {
            let conn = self
                .conn
                .lock()
                .map_err(|_| "Security store mutex poisoned.".to_string())?;
            conn.query_row(
                "SELECT pin_hash, display_name FROM teacher_accounts WHERE username = ?1",
                params![uname],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|e| format!("Cannot verify teacher PIN: {}", e))?
        };
        let Some((hash, _display)) = stored else {
            return Ok(false);
        };
        if hash.starts_with("$argon2") {
            return Ok(verify_pin_argon2id_core(pin, &hash));
        }
        // Legacy PBKDF2 / SHA-256 hash migrated from users_db.json: verify then upgrade to Argon2id
        if verify_legacy_pin_hash_core(pin, &hash) {
            let upgraded = hash_pin_argon2id_core(pin)?;
            let conn = self
                .conn
                .lock()
                .map_err(|_| "Security store mutex poisoned.".to_string())?;
            conn.execute(
                "UPDATE teacher_accounts SET pin_hash = ?1, updated_at = ?2 WHERE username = ?3",
                params![upgraded, now_unix_secs(), uname],
            )
            .map_err(|e| format!("Cannot upgrade legacy PIN hash: {}", e))?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn load_teacher_face_embedding_inner(
        &self,
        username: &str,
    ) -> Result<Option<Vec<f32>>, String> {
        let uname = sanitize_username_key(username);
        let row_data: Option<(Option<Vec<u8>>, Option<Vec<u8>>)> = {
            let conn = self
                .conn
                .lock()
                .map_err(|_| "Security store mutex poisoned.".to_string())?;
            conn.query_row(
                "SELECT embedding_nonce, embedding_ciphertext FROM teacher_accounts WHERE username = ?1",
                params![uname],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|e| format!("Cannot load teacher embedding: {}", e))?
        };

        match row_data {
            Some((Some(nonce), Some(ct))) => {
                let mk = self.get_or_create_master_key()?;
                let emb = decrypt_embedding(&mk, &nonce, &ct)?;
                Ok(Some(emb))
            }
            _ => Ok(None),
        }
    }

    pub fn list_teacher_accounts_inner(&self) -> Result<Vec<(String, String, bool)>, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "Security store mutex poisoned.".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT username, display_name, (embedding_ciphertext IS NOT NULL AND embedding_dim > 0)
                 FROM teacher_accounts ORDER BY username ASC",
            )
            .map_err(|e| format!("Cannot prepare account list query: {}", e))?;
        let rows = stmt
            .query_map([], |row| {
                let u: String = row.get(0)?;
                let d: String = row.get(1)?;
                let has_emb: i64 = row.get(2)?;
                Ok((u, d, has_emb != 0))
            })
            .map_err(|e| format!("Cannot query teacher accounts: {}", e))?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(|e| format!("Row read error: {}", e))?);
        }
        Ok(out)
    }

    /// Migrates legacy plaintext `ui_gemini_api_key` in `config.json` (plus `settings.json`/`ui_settings.json`)
    /// and raw `.npy` face embeddings + `users_db.json` into SQLite DPAPI/AES-256-GCM, then scrubs/deletes
    /// the plaintext secrets and raw `.npy` files.
    pub fn migrate_legacy_plaintext_files_inner(&self, appdata_dir: &str) -> Result<usize, String> {
        let base = Path::new(appdata_dir);
        if !base.exists() {
            return Ok(0);
        }
        let mut migrated = 0usize;

        // 1. Migrate plaintext API keys from config.json / settings.json / ui_settings.json
        for cfg_name in ["config.json", "settings.json", "ui_settings.json"] {
            let cfg_path = base.join(cfg_name);
            if !cfg_path.is_file() {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&cfg_path) {
                if let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(obj) = val.as_object_mut() {
                        let mut changed = false;
                        for (field, provider) in [
                            ("ui_gemini_api_key", "gemini"),
                            ("gemini_api_key", "gemini"),
                        ] {
                            if let Some(k) = obj
                                .get(field)
                                .and_then(|v| v.as_str())
                                .map(|s| s.trim().to_string())
                            {
                                if !k.is_empty() && !k.starts_with(DPAPI_PREFIX) {
                                    self.store_api_key_inner(provider, &k)?;
                                    migrated += 1;
                                }
                                obj.remove(field);
                                changed = true;
                            }
                        }
                        if changed {
                            let scrubbed = serde_json::to_string_pretty(&val)
                                .map_err(|e| format!("Failed serializing scrubbed config: {}", e))?;
                            fs::write(&cfg_path, scrubbed)
                                .map_err(|e| format!("Failed writing scrubbed config: {}", e))?;
                        }
                    }
                }
            }
        }

        // 2. Migrate legacy users_db.json + linked .npy face embeddings
        let users_db = base.join("users_db.json");
        if users_db.is_file() {
            if let Ok(raw) = fs::read_to_string(&users_db) {
                if let Ok(serde_json::Value::Array(arr)) = serde_json::from_str(&raw) {
                    for rec in arr {
                        let username = rec
                            .get("username")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        if username.is_empty() {
                            continue;
                        }
                        let display_name = rec
                            .get("full_name")
                            .or_else(|| rec.get("display_name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or(&username)
                            .to_string();

                        let pin_hash = if let Some(plain_pin) =
                            rec.get("pin").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty())
                        {
                            hash_pin_argon2id_core(plain_pin)?
                        } else if let Some(existing_h) = rec
                            .get("pin_hash")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                        {
                            existing_h.to_string()
                        } else {
                            random_locked_pin_hash()?
                        };

                        let mut emb_candidates: Vec<PathBuf> = Vec::new();
                        if let Some(p_str) = rec.get("face_embedding_path").and_then(|v| v.as_str())
                        {
                            let p = PathBuf::from(p_str);
                            emb_candidates.push(p.clone());
                            if let Some(fname) = p.file_name() {
                                emb_candidates.push(base.join("face_embeddings").join(fname));
                                emb_candidates.push(base.join(fname));
                            }
                        }
                        emb_candidates
                            .push(base.join("face_embeddings").join(format!("{}.npy", username)));
                        emb_candidates.push(base.join(format!("{}.npy", username)));

                        let mut loaded_emb: Option<Vec<f32>> = None;
                        let mut matched_npy: Option<PathBuf> = None;
                        for cand in emb_candidates {
                            if cand.is_file() {
                                if let Ok(v) = read_npy_as_f32_vec(&cand) {
                                    loaded_emb = Some(v);
                                    matched_npy = Some(cand);
                                    break;
                                }
                            }
                        }

                        self.upsert_teacher_with_pin_hash(
                            &username,
                            &display_name,
                            &pin_hash,
                            loaded_emb.as_deref(),
                        )?;
                        if let Some(npy_path) = matched_npy {
                            let _ = fs::remove_file(npy_path);
                        }
                        migrated += 1;
                    }
                    let _ = fs::remove_file(&users_db);
                }
            }
        }

        // 3. Migrate any remaining orphan raw .npy face embeddings under appdata_dir/face_embeddings
        for scan_dir in [base.join("face_embeddings")] {
            if !scan_dir.is_dir() {
                continue;
            }
            if let Ok(entries) = fs::read_dir(&scan_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file()
                        && path
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("npy"))
                            .unwrap_or(false)
                    {
                        if let Ok(vec_f32) = read_npy_as_f32_vec(&path) {
                            let stem = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("teacher")
                                .to_string();
                            let locked_hash = match self.existing_pin_hash(&stem)? {
                                Some(h) => h,
                                None => random_locked_pin_hash()?,
                            };
                            self.upsert_teacher_with_pin_hash(
                                &stem,
                                &stem,
                                &locked_hash,
                                Some(&vec_f32),
                            )?;
                            let _ = fs::remove_file(&path);
                            migrated += 1;
                        }
                    }
                }
            }
        }

        Ok(migrated)
    }
}

#[pymethods]
impl RustSecurityStore {
    #[new]
    fn new(db_path: &str) -> PyResult<Self> {
        Self::new_inner(db_path).map_err(PyRuntimeError::new_err)
    }

    fn store_api_key(&self, provider: &str, plaintext_key: &str) -> PyResult<()> {
        self.store_api_key_inner(provider, plaintext_key)
            .map_err(PyRuntimeError::new_err)
    }

    fn load_api_key(&self, provider: &str) -> PyResult<Option<String>> {
        self.load_api_key_inner(provider)
            .map_err(PyRuntimeError::new_err)
    }

    fn delete_api_key(&self, provider: &str) -> PyResult<bool> {
        self.delete_api_key_inner(provider)
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (username, display_name, pin, face_embedding = None))]
    fn upsert_teacher_account(
        &self,
        username: &str,
        display_name: &str,
        pin: &str,
        face_embedding: Option<Vec<f32>>,
    ) -> PyResult<()> {
        self.upsert_teacher_account_inner(username, display_name, pin, face_embedding.as_deref())
            .map_err(PyRuntimeError::new_err)
    }

    fn verify_teacher_pin(&self, username: &str, pin: &str) -> PyResult<bool> {
        self.verify_teacher_pin_inner(username, pin)
            .map_err(PyRuntimeError::new_err)
    }

    fn load_teacher_face_embedding(&self, username: &str) -> PyResult<Option<Vec<f32>>> {
        self.load_teacher_face_embedding_inner(username)
            .map_err(PyRuntimeError::new_err)
    }

    fn list_teacher_accounts(&self) -> PyResult<Vec<(String, String, bool)>> {
        self.list_teacher_accounts_inner()
            .map_err(PyRuntimeError::new_err)
    }

    fn migrate_legacy_plaintext_files(&self, appdata_dir: &str) -> PyResult<usize> {
        self.migrate_legacy_plaintext_files_inner(appdata_dir)
            .map_err(PyRuntimeError::new_err)
    }
}
