//! Loads a Windows system DLL while the program runs, so a PC without it can still start the program.

use std::ffi::{c_void, CStr};
use std::ptr::NonNull;

pub struct Dll(NonNull<c_void>);

impl Dll {
    /// The address of an exported function.
    pub fn export(&self, name: &CStr) -> Option<NonNull<c_void>> {
        os::export(self.0, name)
    }

    pub fn load(name: &str) -> Result<Self, String> {
        os::load(name).map(Self)
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr::{null_mut, NonNull};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    /// Only the system folder: a DLL of the same name beside the program must not be picked up.
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

    pub fn load(name: &str) -> Result<NonNull<c_void>, String> {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: `wide` is a NUL-terminated string that outlives the call.
        let lib =
            unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        NonNull::new(lib).ok_or_else(|| {
            let why = std::io::Error::last_os_error();
            format!("cannot load {name}: is the AMD driver installed? ({why})")
        })
    }

    pub fn export(lib: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `lib` came from LoadLibraryExW and is never freed.
        NonNull::new(unsafe { GetProcAddress(lib.as_ptr(), name.as_ptr()) })
    }
}

#[cfg(not(windows))]
mod os {
    use std::ffi::{c_void, CStr};
    use std::ptr::NonNull;

    pub fn load(name: &str) -> Result<NonNull<c_void>, String> {
        Err(format!(
            "cannot load {name}: this helper works on Windows only"
        ))
    }

    pub fn export(_lib: NonNull<c_void>, _name: &CStr) -> Option<NonNull<c_void>> {
        None
    }
}
