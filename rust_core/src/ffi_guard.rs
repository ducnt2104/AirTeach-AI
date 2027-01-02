use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Wrap any PyO3 FFI boundary in `std::panic::catch_unwind` so an unexpected panic
/// inside native geometry, voice routing, or gesture math converts cleanly into a
/// Python `RuntimeError` instead of aborting the host `.exe` across the C ABI.
#[inline]
pub fn catch_ffi_panic<T, F>(context: &'static str, f: F) -> PyResult<T>
where
    F: FnOnce() -> PyResult<T>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unexpected native Rust panic".to_string()
            };
            Err(PyRuntimeError::new_err(format!(
                "airteach_core_rs FFI panic isolated in {}: {}",
                context, msg
            )))
        }
    }
}
