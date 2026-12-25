//! AMD's ADL library, read-only: adapters, tuning values and the driver's own sensor log.
//!
//! The types follow AMD's published `adl_structures.h`, written here by hand. No function that
//! changes a setting is declared, so none can be called.

use crate::dll::Dll;
use std::ffi::{c_void, CStr};
use std::mem::{offset_of, size_of, transmute_copy, zeroed};
use std::ptr::{addr_of, null_mut, read_volatile};

const MAX_SENSORS: usize = 256;
/// The number of tuning settings this header knows; the driver may answer with fewer.
const OD8_COUNT: i32 = 77;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AdapterInfo {
    pub size: i32,
    pub index: i32,
    pub udid: [u8; 256],
    pub bus: i32,
    pub device: i32,
    pub function: i32,
    pub vendor: i32,
    pub name: [u8; 256],
    pub display: [u8; 256],
    pub present: i32,
    pub exist: i32,
    pub driver_path: [u8; 256],
    pub driver_path_ext: [u8; 256],
    pub pnp: [u8; 256],
    pub os_display_index: i32,
}

#[repr(C)]
pub struct ThreeTexts {
    pub first: [u8; 256],
    pub second: [u8; 256],
    pub third: [u8; 256],
}

#[repr(C)]
pub struct SupportInfo {
    pub sensors: [u16; MAX_SENSORS],
    reserved: [i32; 16],
}

/// `rate_ms` is an `unsigned long`, which has 32 bits on Windows.
#[repr(C)]
pub struct StartInput {
    pub sensors: [u16; MAX_SENSORS],
    pub rate_ms: u32,
    reserved: [i32; 15],
}

#[repr(C)]
pub struct StartOutput {
    pub page: *const LogPage,
    reserved: [i32; 14],
}

/// The page the driver rewrites at every refresh.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LogPage {
    pub version: u32,
    pub active_rate_ms: u32,
    pub last_updated: u64,
    pub values: [[u32; 2]; MAX_SENSORS],
    reserved: [u32; 256],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningInit {
    pub feature: i32,
    pub min: i32,
    pub max: i32,
    pub default: i32,
}

// Sizes and offsets on 64-bit Windows, taken from AMD's header through a C compiler.
const _: () = {
    assert!(size_of::<AdapterInfo>() == 1572);
    assert!(offset_of!(AdapterInfo, bus) == 264);
    assert!(offset_of!(AdapterInfo, pnp) == 1312);
    assert!(size_of::<ThreeTexts>() == 768);
    assert!(size_of::<SupportInfo>() == 576);
    assert!(size_of::<StartInput>() == 576);
    assert!(offset_of!(StartInput, rate_ms) == 512);
    assert!(size_of::<StartOutput>() == 64);
    assert!(size_of::<LogPage>() == 3088);
    assert!(offset_of!(LogPage, last_updated) == 8);
    assert!(offset_of!(LogPage, values) == 16);
    assert!(size_of::<TuningInit>() == 16);
};

pub type Context = *mut c_void;
pub type Alloc = extern "C" fn(i32) -> *mut c_void;

/// The ADL functions this program uses.
#[derive(Clone, Copy)]
pub struct Functions {
    pub create: unsafe extern "C" fn(Alloc, i32, *mut Context) -> i32,
    pub destroy: unsafe extern "C" fn(Context) -> i32,
    pub adapter_count: unsafe extern "C" fn(Context, *mut i32) -> i32,
    pub adapter_info: unsafe extern "C" fn(Context, *mut AdapterInfo, i32) -> i32,
    pub bios_info: unsafe extern "C" fn(Context, i32, *mut ThreeTexts) -> i32,
    pub versions: unsafe extern "C" fn(Context, *mut ThreeTexts) -> i32,
    pub tuning_init:
        unsafe extern "C" fn(Context, i32, *mut i32, *mut i32, *mut *mut TuningInit) -> i32,
    pub tuning_current: unsafe extern "C" fn(Context, i32, *mut i32, *mut *mut i32) -> i32,
    pub log_support: unsafe extern "C" fn(Context, i32, *mut SupportInfo) -> i32,
    pub device_create: unsafe extern "C" fn(Context, i32, *mut u32) -> i32,
    pub device_destroy: unsafe extern "C" fn(Context, u32) -> i32,
    pub log_start:
        unsafe extern "C" fn(Context, i32, *mut StartInput, *mut StartOutput, u32) -> i32,
    pub log_stop: unsafe extern "C" fn(Context, i32, u32) -> i32,
}

/// SAFETY: `F` must be the function-pointer type of the named export.
unsafe fn function<F: Copy>(dll: &Dll, name: &CStr) -> Result<F, String> {
    assert!(size_of::<F>() == size_of::<*mut c_void>());
    let address = dll
        .export(name)
        .ok_or_else(|| format!("atiadlxx.dll has no {}", name.to_string_lossy()))?;
    Ok(transmute_copy::<*mut c_void, F>(&address.as_ptr()))
}

impl Functions {
    pub fn load() -> Result<Self, String> {
        let dll = Dll::load("atiadlxx.dll")?;
        // SAFETY: every field has the signature AMD documents for that export.
        unsafe {
            Ok(Self {
                create: function(&dll, c"ADL2_Main_Control_Create")?,
                destroy: function(&dll, c"ADL2_Main_Control_Destroy")?,
                adapter_count: function(&dll, c"ADL2_Adapter_NumberOfAdapters_Get")?,
                adapter_info: function(&dll, c"ADL2_Adapter_AdapterInfo_Get")?,
                bios_info: function(&dll, c"ADL2_Adapter_VideoBiosInfo_Get")?,
                versions: function(&dll, c"ADL2_Graphics_Versions_Get")?,
                tuning_init: function(&dll, c"ADL2_Overdrive8_Init_SettingX2_Get")?,
                tuning_current: function(&dll, c"ADL2_Overdrive8_Current_SettingX2_Get")?,
                log_support: function(&dll, c"ADL2_Adapter_PMLog_Support_Get")?,
                device_create: function(&dll, c"ADL2_Device_PMLog_Device_Create")?,
                device_destroy: function(&dll, c"ADL2_Device_PMLog_Device_Destroy")?,
                log_start: function(&dll, c"ADL2_Adapter_PMLog_Start")?,
                log_stop: function(&dll, c"ADL2_Adapter_PMLog_Stop")?,
            })
        }
    }
}

extern "C" {
    fn malloc(bytes: usize) -> *mut c_void;
    fn free(memory: *mut c_void);
}

/// ADL allocates its answer lists with this; `DriverList` frees them.
extern "C" fn adl_alloc(bytes: i32) -> *mut c_void {
    // SAFETY: malloc accepts any size.
    unsafe { malloc(bytes.max(0) as usize) }
}

struct DriverList<T>(*mut T);

impl<T: Copy> DriverList<T> {
    /// SAFETY: the driver must have filled at least `count` entries, or left the pointer null.
    unsafe fn copy(&self, count: i32) -> Vec<T> {
        if self.0.is_null() || count <= 0 {
            return Vec::new();
        }
        std::slice::from_raw_parts(self.0, count as usize).to_vec()
    }
}

impl<T> Drop for DriverList<T> {
    fn drop(&mut self) {
        // SAFETY: the pointer is null or came from `adl_alloc`.
        unsafe { free(self.0.cast()) }
    }
}

/// ADL returns 0 or a small positive number for success, and a negative number for an error.
fn checked(code: i32, call: &str) -> Result<(), String> {
    if code >= 0 {
        Ok(())
    } else {
        Err(format!("{call} failed with code {code}"))
    }
}

pub fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tuning {
    /// Position in AMD's list, which says what the value means.
    pub index: usize,
    pub current: i32,
    pub default: i32,
}

/// An open ADL context.
pub struct Adl {
    f: Functions,
    context: Context,
}

impl Drop for Adl {
    fn drop(&mut self) {
        // SAFETY: the context came from `create` and is not used again.
        unsafe { (self.f.destroy)(self.context) };
    }
}

impl Adl {
    pub fn open(f: Functions) -> Result<Self, String> {
        let mut context: Context = null_mut();
        // SAFETY: `context` is valid for the write. 1 asks for the adapters present now.
        checked(
            unsafe { (f.create)(adl_alloc, 1, &mut context) },
            "ADL2_Main_Control_Create",
        )?;
        Ok(Self { f, context })
    }

    pub fn adapters(&self) -> Result<Vec<AdapterInfo>, String> {
        let mut count = 0;
        // SAFETY: `count` is valid for the write.
        checked(
            unsafe { (self.f.adapter_count)(self.context, &mut count) },
            "ADL2_Adapter_NumberOfAdapters_Get",
        )?;
        if count <= 0 {
            return Ok(Vec::new());
        }
        // SAFETY: all-zero bytes are a valid AdapterInfo.
        let mut list: Vec<AdapterInfo> = vec![unsafe { zeroed() }; count as usize];
        let bytes = (list.len() * size_of::<AdapterInfo>()) as i32;
        // SAFETY: the buffer holds `bytes` bytes.
        checked(
            unsafe { (self.f.adapter_info)(self.context, list.as_mut_ptr(), bytes) },
            "ADL2_Adapter_AdapterInfo_Get",
        )?;
        Ok(list)
    }

    pub fn vbios_part_number(&self, adapter: i32) -> Option<String> {
        // SAFETY: all-zero bytes are valid, and the struct has AMD's size.
        let mut info: ThreeTexts = unsafe { zeroed() };
        let code = unsafe { (self.f.bios_info)(self.context, adapter, &mut info) };
        checked(code, "ADL2_Adapter_VideoBiosInfo_Get").ok()?;
        Some(text(&info.first)).filter(|t| !t.is_empty())
    }

    pub fn driver_version(&self) -> Option<String> {
        // SAFETY: as in `vbios_part_number`.
        let mut info: ThreeTexts = unsafe { zeroed() };
        let code = unsafe { (self.f.versions)(self.context, &mut info) };
        checked(code, "ADL2_Graphics_Versions_Get").ok()?;
        Some(text(&info.first)).filter(|t| !t.is_empty())
    }

    /// Every tuning value this card offers, with the driver's default.
    pub fn tuning(&self, adapter: i32) -> Result<Vec<Tuning>, String> {
        let (mut offered, mut init_count, mut current_count) = (0, OD8_COUNT, OD8_COUNT);
        let mut init: DriverList<TuningInit> = DriverList(null_mut());
        let mut current: DriverList<i32> = DriverList(null_mut());
        // SAFETY: all pointers are valid for the writes; the driver allocates with `adl_alloc`.
        unsafe {
            checked(
                (self.f.tuning_init)(
                    self.context,
                    adapter,
                    &mut offered,
                    &mut init_count,
                    &mut init.0,
                ),
                "ADL2_Overdrive8_Init_SettingX2_Get",
            )?;
            checked(
                (self.f.tuning_current)(self.context, adapter, &mut current_count, &mut current.0),
                "ADL2_Overdrive8_Current_SettingX2_Get",
            )?;
            let (init, current) = (init.copy(init_count), current.copy(current_count));
            // The RX 7900 XT's driver gives no value for its last setting, whose range is a single value.
            let mut missing = init.iter().skip(current.len());
            if current.len() > init.len()
                || missing.any(|m| m.feature & offered != 0 && m.min != m.max)
            {
                return Err(format!(
                    "the driver lists {} tuning settings but {} current values",
                    init.len(),
                    current.len()
                ));
            }
            Ok(init
                .into_iter()
                .zip(current)
                .enumerate()
                .filter(|(_, (init, _))| init.feature & offered != 0)
                .map(|(index, (init, current))| Tuning {
                    index,
                    current,
                    default: init.default,
                })
                .collect())
        }
    }

    /// The sensor numbers the driver can log for this card.
    pub fn sensors(&self, adapter: i32) -> Result<Vec<u16>, String> {
        // SAFETY: all-zero bytes are valid, and the struct has AMD's size.
        let mut info: SupportInfo = unsafe { zeroed() };
        checked(
            unsafe { (self.f.log_support)(self.context, adapter, &mut info) },
            "ADL2_Adapter_PMLog_Support_Get",
        )?;
        Ok(info.sensors.into_iter().take_while(|s| *s != 0).collect())
    }

    /// Ask the driver to write `sensors` to a shared page every `rate_ms`.
    pub fn start_log(
        &self,
        adapter: i32,
        sensors: &[u16],
        rate_ms: u32,
    ) -> Result<Log<'_>, String> {
        let mut device = 0;
        // SAFETY: `device` is valid for the write.
        checked(
            unsafe { (self.f.device_create)(self.context, adapter, &mut device) },
            "ADL2_Device_PMLog_Device_Create",
        )?;
        let mut log = Log {
            adl: self,
            adapter,
            device,
            page: null_mut(),
        };
        // SAFETY: all-zero bytes are valid for both structs, and both have AMD's size.
        let (mut input, mut output): (StartInput, StartOutput) = unsafe { (zeroed(), zeroed()) };
        // The list ends at a 0, so the last slot stays free.
        for (slot, sensor) in input.sensors[..MAX_SENSORS - 1].iter_mut().zip(sensors) {
            *slot = *sensor;
        }
        input.rate_ms = rate_ms;
        checked(
            unsafe { (self.f.log_start)(self.context, adapter, &mut input, &mut output, device) },
            "ADL2_Adapter_PMLog_Start",
        )?;
        if output.page.is_null() {
            return Err("ADL2_Adapter_PMLog_Start returned no page".to_string());
        }
        log.page = output.page;
        Ok(log)
    }
}

/// The running sensor log; it stops when dropped.
pub struct Log<'a> {
    adl: &'a Adl,
    adapter: i32,
    device: u32,
    page: *const LogPage,
}

impl Drop for Log<'_> {
    fn drop(&mut self) {
        let (f, context) = (&self.adl.f, self.adl.context);
        // SAFETY: the device came from `device_create`; the page is not read again.
        unsafe {
            if !self.page.is_null() {
                (f.log_stop)(context, self.adapter, self.device);
            }
            (f.device_destroy)(context, self.device);
        }
    }
}

impl Log<'_> {
    /// Copy the page. None before the first refresh, or when the driver keeps rewriting it.
    pub fn read(&self) -> Option<LogPage> {
        for _ in 0..3 {
            // SAFETY: the driver keeps the page mapped until `log_stop`. It writes from outside this
            // program, so the reads are volatile and the time stamp is compared around the copy.
            let (before, copy, after) = unsafe {
                (
                    read_volatile(addr_of!((*self.page).last_updated)),
                    read_volatile(self.page),
                    read_volatile(addr_of!((*self.page).last_updated)),
                )
            };
            if before == after && before == copy.last_updated && before != 0 {
                return Some(copy);
            }
        }
        None
    }
}

impl LogPage {
    /// Rows are found by sensor number, never by position; the list ends at number 0.
    pub fn value(&self, sensor: u16) -> Option<u32> {
        self.values
            .iter()
            .take_while(|row| row[0] != 0)
            .find(|row| row[0] == u32::from(sensor))
            .map(|row| row[1])
    }
}
