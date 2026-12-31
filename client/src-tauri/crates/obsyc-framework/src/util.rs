//! Miscellaneous utility functions.

use crate::{ObsycResult, common, sys};
use std::ffi::{CStr, CString};

pub fn version() -> String {
    unsafe {
        let ptr = sys::ObsycVersion();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub fn load_plugin(path: &str) -> ObsycResult<()> {
    let c_path = CString::new(path)?;
    let ret = unsafe { sys::ObsycGlobalLoadPlugin(c_path.as_ptr()) };
    common::check_bool(ret)
}

pub mod logging {
    use super::*;

    pub fn set_log_dir(path: &str) -> ObsycResult<()> {
        let c_path = CString::new(path)?;
        let len = c_path.as_bytes().len();
        unsafe {
            let ret = sys::ObsycGlobalSetOption(
                sys::ObsycGlobalOptionEnum_ObsycGlobalOption_LogDir as i32,
                c_path.as_ptr() as *mut _,
                len as u64,
            );
            common::check_bool(ret)
        }
    }
}
