//! `rig-sensors`: reads an AMD card through the Windows driver and prints the lines `rig` expects.
//! The line format and the rules are in rig/README.md. It only reads.

mod adl;
mod dll;
mod sensor_lines;

use adl::{AdapterInfo, Adl, Functions, LogPage, Tuning};
use sensor_lines::{CardLine, Reading, SensorLine};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const DEFAULT_SAMPLE_MS: u32 = 10;
const STUCK_AFTER: Duration = Duration::from_secs(2);
const AMD: &str = "0x1002";

const SCLK: u16 = 1;
const MCLK: u16 = 2;
const EDGE: u16 = 8;
const MEM: u16 = 9;
const BUSY: u16 = 19;
const HOTSPOT: u16 = 27;
const ASIC_POWER: u16 = 23;
const BOARD_POWER: u16 = 73;

#[derive(Debug, PartialEq)]
struct Options {
    vendor: String,
    device: String,
    sample_ms: u32,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut vendor, mut device, mut sample_ms) = (None, None, DEFAULT_SAMPLE_MS);
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--vendor" => vendor = Some(value.to_ascii_lowercase()),
            "--device" => device = Some(value.to_ascii_lowercase()),
            "--sample-ms" => {
                sample_ms = value
                    .parse()
                    .ok()
                    .filter(|ms| *ms > 0)
                    .ok_or_else(|| format!("bad --sample-ms value {value}"))?;
            }
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    Ok(Options {
        vendor: vendor.ok_or("--vendor is required, such as 0x1002")?,
        device: device.ok_or("--device is required, such as 0x744c")?,
        sample_ms,
    })
}

/// One card, although ADL lists it once per display output.
#[derive(Debug, Clone, PartialEq)]
struct Found {
    adapter: i32,
    address: String,
    vendor: String,
    device: String,
    subsystem_vendor: Option<String>,
    subsystem_device: Option<String>,
}

fn cards(adapters: &[AdapterInfo]) -> Vec<Found> {
    let mut cards: Vec<Found> = Vec::new();
    for a in adapters {
        // ADL's vendor field holds the hex digits read as decimal, so the ID comes from the PNP text.
        let pnp = adl::text(&a.pnp).to_ascii_uppercase();
        let id = |key: &str, skip: usize| {
            let at = pnp.find(key)? + key.len() + skip;
            let digits = pnp.get(at..at + 4)?;
            digits
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
                .then(|| format!("0x{}", digits.to_ascii_lowercase()))
        };
        let (Some(vendor), Some(device)) = (id("VEN_", 0), id("DEV_", 0)) else {
            continue;
        };
        let address = format!("0000:{:02x}:{:02x}.{:x}", a.bus, a.device, a.function);
        if vendor != AMD || cards.iter().any(|c| c.address == address) {
            continue;
        }
        cards.push(Found {
            adapter: a.index,
            address,
            vendor,
            device,
            subsystem_vendor: id("SUBSYS_", 4),
            subsystem_device: id("SUBSYS_", 0),
        });
    }
    cards
}

/// Board power where the driver has it, else chip power: `(sensor, name)`.
fn power_sensor(listed: &[u16]) -> Option<(u16, &'static str)> {
    [(BOARD_POWER, "adl:73 board"), (ASIC_POWER, "adl:23 asic")]
        .into_iter()
        .find(|(sensor, _)| listed.contains(sensor))
}

fn supports(listed: &[u16]) -> Vec<String> {
    let mut names: Vec<String> = [
        (SCLK, "sclk"),
        (MCLK, "mclk"),
        (HOTSPOT, "hotspot"),
        (EDGE, "edge"),
        (MEM, "mem"),
        (BUSY, "busy"),
    ]
    .into_iter()
    .filter(|(sensor, _)| listed.contains(sensor))
    .map(|(_, name)| name.to_string())
    .collect();
    if power_sensor(listed).is_some() {
        names.push("power".to_string());
    }
    names
}

fn reading(page: &LogPage, power: Option<u16>) -> Reading {
    let value = |sensor| page.value(sensor).map(f64::from);
    Reading {
        sclk_mhz: value(SCLK),
        mclk_mhz: value(MCLK),
        power_w: power.and_then(value),
        hotspot_c: value(HOTSPOT),
        edge_c: value(EDGE),
        mem_c: value(MEM),
        busy_pct: value(BUSY),
        driver_rate_ms: Some(page.active_rate_ms.into()),
    }
    .plausible()
}

fn tuning_name(index: usize) -> String {
    match index {
        0 => "core_max_mhz".to_string(),
        1 => "core_min_mhz".to_string(),
        8 => "memory_max_mhz".to_string(),
        9 => "power_limit_pct".to_string(),
        14 => "memory_timing".to_string(),
        34 => "memory_min_mhz".to_string(),
        37 => "voltage_mv".to_string(),
        47 => "current_limit_pct".to_string(),
        n => format!("od8_{n}"),
    }
}

/// The verdict first, then every value, then every default.
fn setting_lines(tuning: &[Tuning]) -> Vec<String> {
    let verdict = if tuning.is_empty() {
        "unknown"
    } else if tuning.iter().all(|t| t.current == t.default) {
        "stock"
    } else {
        "changed"
    };
    let mut lines = vec![format!("tuning: {verdict}")];
    lines.extend(
        tuning
            .iter()
            .map(|t| format!("{}: {}", tuning_name(t.index), t.current)),
    );
    lines.extend(
        tuning
            .iter()
            .map(|t| format!("default {}: {}", tuning_name(t.index), t.default)),
    );
    lines
}

/// Print one line. False when nobody reads it any more.
fn print_line(out: &mut impl Write, line: &SensorLine) -> bool {
    let Ok(text) = serde_json::to_string(line) else {
        return false;
    };
    writeln!(out, "{text}").and_then(|()| out.flush()).is_ok()
}

/// Sleep in short steps, so that a closed stdin ends the program soon.
fn pause(period: Duration, closed: &AtomicBool) {
    let started = Instant::now();
    while !closed.load(Ordering::SeqCst) {
        let left = period.saturating_sub(started.elapsed());
        if left.is_zero() {
            return;
        }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

/// Returns when the rig is gone; an error means the helper cannot go on.
fn serve(
    functions: Functions,
    options: &Options,
    closed: &AtomicBool,
    out: &mut impl Write,
) -> Result<(), String> {
    let adl = Adl::open(functions)?;
    let cards = cards(&adl.adapters()?);
    let driver_version = adl.driver_version();
    for card in &cards {
        let listed = adl.sensors(card.adapter).unwrap_or_else(|e| {
            eprintln!("rig-sensors: {}: {e}", card.address);
            Vec::new()
        });
        let line = SensorLine::Card(CardLine {
            address: card.address.clone(),
            vendor: card.vendor.clone(),
            device: card.device.clone(),
            subsystem_vendor: card.subsystem_vendor.clone(),
            subsystem_device: card.subsystem_device.clone(),
            vbios_version: adl.vbios_part_number(card.adapter),
            driver_version: driver_version.clone(),
            power_source: power_sensor(&listed).map(|(_, name)| name.to_string()),
            supports: supports(&listed),
        });
        if !print_line(out, &line) {
            return Ok(());
        }
    }
    let mut matching = cards
        .iter()
        .filter(|c| c.vendor == options.vendor && c.device == options.device);
    let (Some(card), None) = (matching.next(), matching.next()) else {
        return Err(format!(
            "exactly one card {}:{} is needed; the driver lists {} AMD card(s)",
            options.vendor,
            options.device,
            cards.len()
        ));
    };

    let tuning = adl.tuning(card.adapter).unwrap_or_else(|e| {
        eprintln!("rig-sensors: {e}");
        Vec::new()
    });
    for line in setting_lines(&tuning) {
        if !print_line(out, &SensorLine::Setting { line }) {
            return Ok(());
        }
    }

    let listed = adl.sensors(card.adapter)?;
    let power = power_sensor(&listed).map(|(sensor, _)| sensor);
    let wanted: Vec<u16> = [SCLK, MCLK, EDGE, MEM, BUSY, HOTSPOT]
        .into_iter()
        .chain(power)
        .filter(|sensor| listed.contains(sensor))
        .collect();
    let log = adl.start_log(card.adapter, &wanted, options.sample_ms)?;
    // What the page holds now may be left over from an earlier log.
    let mut last_updated = log.read().map(|page| page.last_updated);
    if !print_line(out, &SensorLine::Ready) {
        return Ok(());
    }

    let period = Duration::from_millis(options.sample_ms.into());
    let frozen_after = Duration::from_secs(5).max(period * 10);
    let mut last_change = Instant::now();
    let mut warned = false;
    loop {
        pause(period, closed);
        if closed.load(Ordering::SeqCst) {
            return Ok(());
        }
        let Some(page) = log.read().filter(|p| Some(p.last_updated) != last_updated) else {
            if last_change.elapsed() > frozen_after {
                return Err(format!(
                    "the driver has not refreshed its sensor page for {} s",
                    frozen_after.as_secs()
                ));
            }
            continue;
        };
        last_updated = Some(page.last_updated);
        last_change = Instant::now();
        if page.active_rate_ms < options.sample_ms && !warned {
            warned = true;
            eprintln!(
                "rig-sensors: the driver samples every {} ms, faster than the {} ms asked for: close other sensor tools",
                page.active_rate_ms, options.sample_ms
            );
        }
        if !print_line(out, &SensorLine::Sample(reading(&page, power))) {
            return Ok(());
        }
    }
}

fn main() {
    let closed = Arc::new(AtomicBool::new(false));
    let seen = closed.clone();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0; 256];
        while matches!(stdin.read(&mut buf), Ok(n) if n > 0) {}
        seen.store(true, Ordering::SeqCst);
        // Still here after that: a call is stuck, and nobody may be left to kill this program.
        std::thread::sleep(STUCK_AFTER);
        std::process::exit(2);
    });
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = std::io::stdout().lock();
    let result = parse_args(&args)
        .and_then(|options| serve(Functions::load()?, &options, &closed, &mut out));
    if let Err(message) = result {
        print_line(&mut out, &SensorLine::Error { message });
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adl::{Alloc, Context, StartInput, StartOutput, SupportInfo, ThreeTexts, TuningInit};
    use std::cell::Cell;
    use std::mem::{size_of, zeroed};
    use std::ptr::{addr_of_mut, null_mut, write_volatile};

    /// Stands in for AMD's library: the context pointer is the address of one of these.
    struct Fake {
        alloc: Option<Alloc>,
        adapters: Vec<AdapterInfo>,
        sensors: Vec<u16>,
        offered: i32,
        init: Vec<TuningInit>,
        current: Vec<i32>,
        start_code: i32,
        page: LogPage,
        asked: Option<(Vec<u16>, u32)>,
        calls: Vec<&'static str>,
    }

    thread_local! {
        static NEXT: Cell<*mut Fake> = const { Cell::new(null_mut()) };
    }

    unsafe fn fake<'a>(context: Context) -> &'a mut Fake {
        &mut *context.cast::<Fake>()
    }

    unsafe fn allocated<T: Copy>(f: &Fake, items: &[T]) -> *mut T {
        let memory = f.alloc.unwrap()(size_of_val(items) as i32).cast::<T>();
        memory.copy_from_nonoverlapping(items.as_ptr(), items.len());
        memory
    }

    unsafe extern "C" fn create(alloc: Alloc, _connected: i32, context: *mut Context) -> i32 {
        let f = NEXT.get();
        (*f).alloc = Some(alloc);
        *context = f.cast();
        0
    }
    unsafe extern "C" fn destroy(context: Context) -> i32 {
        fake(context).calls.push("destroy");
        0
    }
    unsafe extern "C" fn adapter_count(context: Context, count: *mut i32) -> i32 {
        *count = fake(context).adapters.len() as i32;
        0
    }
    unsafe extern "C" fn adapter_info(context: Context, out: *mut AdapterInfo, bytes: i32) -> i32 {
        let list = &fake(context).adapters;
        assert_eq!(bytes as usize, list.len() * size_of::<AdapterInfo>());
        out.copy_from_nonoverlapping(list.as_ptr(), list.len());
        0
    }
    unsafe extern "C" fn bios_info(_: Context, _: i32, out: *mut ThreeTexts) -> i32 {
        (&mut (*out).first)[..14].copy_from_slice(b"113-EXAMPLE-00");
        0
    }
    unsafe extern "C" fn versions(_: Context, _: *mut ThreeTexts) -> i32 {
        -8
    }
    unsafe extern "C" fn tuning_init(
        context: Context,
        _: i32,
        offered: *mut i32,
        count: *mut i32,
        list: *mut *mut TuningInit,
    ) -> i32 {
        let f = fake(context);
        (*offered, *count) = (f.offered, f.init.len() as i32);
        *list = allocated(f, &f.init);
        0
    }
    unsafe extern "C" fn tuning_current(
        context: Context,
        _: i32,
        count: *mut i32,
        list: *mut *mut i32,
    ) -> i32 {
        let f = fake(context);
        *count = f.current.len() as i32;
        *list = allocated(f, &f.current);
        0
    }
    unsafe extern "C" fn log_support(context: Context, _: i32, out: *mut SupportInfo) -> i32 {
        let sensors = &fake(context).sensors;
        (&mut (*out).sensors)[..sensors.len()].copy_from_slice(sensors);
        0
    }
    unsafe extern "C" fn device_create(context: Context, _: i32, device: *mut u32) -> i32 {
        fake(context).calls.push("device_create");
        *device = 77;
        0
    }
    unsafe extern "C" fn device_destroy(context: Context, device: u32) -> i32 {
        assert_eq!(device, 77);
        fake(context).calls.push("device_destroy");
        0
    }
    unsafe extern "C" fn log_start(
        context: Context,
        _: i32,
        input: *mut StartInput,
        output: *mut StartOutput,
        _: u32,
    ) -> i32 {
        let f = fake(context);
        let sensors = (*input).sensors;
        let sensors = sensors.into_iter().take_while(|s| *s != 0).collect();
        f.asked = Some((sensors, (*input).rate_ms));
        f.calls.push("log_start");
        (*output).page = addr_of_mut!(f.page);
        f.start_code
    }
    unsafe extern "C" fn log_stop(context: Context, _: i32, _: u32) -> i32 {
        fake(context).calls.push("log_stop");
        0
    }

    const FUNCTIONS: Functions = Functions {
        create,
        destroy,
        adapter_count,
        adapter_info,
        bios_info,
        versions,
        tuning_init,
        tuning_current,
        log_support,
        device_create,
        device_destroy,
        log_start,
        log_stop,
    };

    fn adapter(index: i32, bus: i32, device_id: &str) -> AdapterInfo {
        let mut a: AdapterInfo = unsafe { zeroed() };
        (a.index, a.bus, a.vendor) = (index, bus, 1002);
        let pnp = format!("PCI\\VEN_1002&DEV_{device_id}&SUBSYS_BEEF1234&REV_CC\\6&ABC&0&0008");
        a.pnp[..pnp.len()].copy_from_slice(pnp.as_bytes());
        a
    }

    fn setting(feature: i32, default: i32) -> TuningInit {
        TuningInit {
            feature,
            min: 0,
            max: 5000,
            default,
        }
    }

    /// One RX 7900 XT, listed once for each of its two display outputs, and the CPU's graphics.
    fn one_card() -> Box<Fake> {
        let mut page: LogPage = unsafe { zeroed() };
        let rows = [
            (27, 44),
            (1, 2500),
            (2, 1249),
            (73, 182),
            (8, 38),
            (9, 50),
            (19, 99),
        ];
        for (slot, (sensor, value)) in page.values.iter_mut().zip(rows) {
            *slot = [sensor, value];
        }
        page.active_rate_ms = 200;
        Box::new(Fake {
            alloc: None,
            adapters: vec![
                adapter(0, 3, "744C"),
                adapter(1, 3, "744C"),
                adapter(2, 0x12, "13C0"),
            ],
            sensors: vec![1, 2, 8, 9, 19, 23, 27, 73],
            offered: 0b1001,
            init: vec![
                setting(1, 2900),
                setting(1, 500),
                setting(2, 7),
                setting(8, 0),
            ],
            current: vec![2900, 500, 9999, 0],
            start_code: 0,
            page,
            asked: None,
            calls: Vec::new(),
        })
    }

    /// Plays the driver: refreshes the page `refreshes` times, one `refresh` after each line read.
    struct Rig<'a> {
        lines: Vec<serde_json::Value>,
        page: *mut LogPage,
        refreshes: u64,
        closed: &'a AtomicBool,
    }

    impl Write for Rig<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            for line in std::str::from_utf8(bytes).unwrap().lines() {
                if !line.is_empty() {
                    self.lines.push(serde_json::from_str(line).unwrap());
                }
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            let kind = &self.lines.last().unwrap()["kind"];
            if kind == "ready" || kind == "sample" {
                if self.refreshes == 0 {
                    self.closed.store(true, Ordering::SeqCst);
                } else {
                    self.refreshes -= 1;
                    let stamp = 1000 + self.refreshes;
                    // SAFETY: the page belongs to the Fake that `play` keeps alive.
                    unsafe { write_volatile(addr_of_mut!((*self.page).last_updated), stamp) };
                }
            }
            Ok(())
        }
    }

    fn options(sample_ms: u32) -> Options {
        Options {
            vendor: "0x1002".to_string(),
            device: "0x744c".to_string(),
            sample_ms,
        }
    }

    fn play(f: &mut Fake, refreshes: u64) -> (Result<(), String>, Vec<serde_json::Value>) {
        NEXT.set(f);
        let closed = AtomicBool::new(false);
        let mut rig = Rig {
            lines: Vec::new(),
            page: addr_of_mut!(f.page),
            refreshes,
            closed: &closed,
        };
        let result = serve(FUNCTIONS, &options(2), &closed, &mut rig);
        (result, rig.lines)
    }

    fn kinds(lines: &[serde_json::Value]) -> Vec<&str> {
        lines.iter().map(|l| l["kind"].as_str().unwrap()).collect()
    }

    fn settings(lines: &[serde_json::Value]) -> Vec<&str> {
        lines.iter().filter_map(|l| l["line"].as_str()).collect()
    }

    #[test]
    fn a_whole_session() {
        let mut f = one_card();
        let (result, lines) = play(&mut f, 3);
        assert_eq!(result, Ok(()));
        assert_eq!(kinds(&lines)[..3], ["card", "card", "setting"]);
        assert_eq!(lines[0]["address"], "0000:03:00.0");
        assert_eq!(lines[0]["device"], "0x744c");
        assert_eq!(lines[0]["subsystem_vendor"], "0x1234");
        assert_eq!(lines[0]["subsystem_device"], "0xbeef");
        assert_eq!(lines[0]["vbios_version"], "113-EXAMPLE-00");
        assert!(lines[0]["driver_version"].is_null());
        assert_eq!(lines[0]["power_source"], "adl:73 board");
        assert_eq!(lines[1]["address"], "0000:12:00.0");
        assert_eq!(
            settings(&lines),
            [
                "tuning: stock",
                "core_max_mhz: 2900",
                "core_min_mhz: 500",
                "od8_3: 0",
                "default core_max_mhz: 2900",
                "default core_min_mhz: 500",
                "default od8_3: 0",
            ]
        );
        assert_eq!(kinds(&lines)[9..], ["ready", "sample", "sample", "sample"]);
        let sample = lines.last().unwrap();
        for (field, want) in [
            ("sclk_mhz", 2500.0),
            ("mclk_mhz", 1249.0),
            ("power_w", 182.0),
            ("hotspot_c", 44.0),
            ("edge_c", 38.0),
            ("mem_c", 50.0),
            ("busy_pct", 99.0),
            ("driver_rate_ms", 200.0),
        ] {
            assert_eq!(sample[field], want, "{field}");
        }
        assert_eq!(f.asked, Some((vec![1, 2, 8, 9, 19, 27, 73], 2)));
        assert_eq!(
            f.calls,
            [
                "device_create",
                "log_start",
                "log_stop",
                "device_destroy",
                "destroy"
            ]
        );
    }

    #[test]
    fn a_changed_value_is_not_stock() {
        let mut f = one_card();
        f.current[3] = 15;
        let (_, lines) = play(&mut f, 0);
        assert_eq!(settings(&lines)[0], "tuning: changed");
        assert!(settings(&lines).contains(&"od8_3: 15"));
        f.offered = 0;
        let (_, lines) = play(&mut f, 0);
        assert_eq!(settings(&lines), ["tuning: unknown"]);
    }

    #[test]
    fn tuning_lists_of_different_length_are_unknown() {
        for current in [vec![2900], vec![2900, 500, 9999, 0, 1], vec![]] {
            let mut f = one_card();
            f.current = current.clone();
            let (result, lines) = play(&mut f, 1);
            assert_eq!(result, Ok(()));
            assert_eq!(settings(&lines), ["tuning: unknown"], "{current:?}");
        }
    }

    #[test]
    fn a_missing_value_counts_only_when_the_setting_can_change() {
        const FEATURE: i32 = 1 << 28;
        let first_line = |offered: i32, max: i32| {
            let mut f = one_card();
            f.offered |= offered;
            f.init.push(TuningInit {
                feature: FEATURE,
                min: 0,
                max,
                default: 0,
            });
            let (_, lines) = play(&mut f, 0);
            settings(&lines)[0].to_string()
        };
        assert_eq!(first_line(0, 1), "tuning: stock", "not offered");
        assert_eq!(first_line(FEATURE, 0), "tuning: stock", "one value");
        assert_eq!(first_line(FEATURE, 1), "tuning: unknown", "can change");
    }

    #[test]
    fn impossible_values_are_written_as_missing() {
        let mut f = one_card();
        f.page.values[0] = [27, 0];
        f.page.values[1] = [1, 0xFFFF];
        f.page.values[6] = [0, 0];
        let (_, lines) = play(&mut f, 1);
        let sample = lines.last().unwrap();
        for field in ["hotspot_c", "sclk_mhz", "busy_pct"] {
            assert!(sample[field].is_null(), "{field}: {sample}");
        }
        assert_eq!(sample["edge_c"], 38.0);
    }

    #[test]
    fn chip_power_is_named_when_board_power_is_absent() {
        let mut f = one_card();
        f.sensors.retain(|s| *s != 73);
        f.page.values[3] = [23, 150];
        let (_, lines) = play(&mut f, 1);
        assert_eq!(lines[0]["power_source"], "adl:23 asic");
        assert_eq!(lines.last().unwrap()["power_w"], 150.0);
    }

    #[test]
    fn a_page_that_stands_still_is_not_repeated() {
        let mut f = one_card();
        f.page.last_updated = 5;
        NEXT.set(&mut *f);
        let closed = Arc::new(AtomicBool::new(false));
        let mut rig = Rig {
            lines: Vec::new(),
            page: addr_of_mut!(f.page),
            refreshes: 1,
            closed: &AtomicBool::new(false),
        };
        let later = closed.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            later.store(true, Ordering::SeqCst);
        });
        assert_eq!(serve(FUNCTIONS, &options(2), &closed, &mut rig), Ok(()));
        let samples = kinds(&rig.lines).iter().filter(|k| **k == "sample").count();
        assert_eq!(samples, 1, "one refresh in 300 ms is one sample");
    }

    #[test]
    fn a_page_that_never_changes_is_an_error() {
        let mut f = one_card();
        NEXT.set(&mut *f);
        let closed = AtomicBool::new(false);
        let mut out = Vec::new();
        let error = serve(FUNCTIONS, &options(2), &closed, &mut out).unwrap_err();
        assert!(
            error.contains("has not refreshed its sensor page"),
            "{error}"
        );
        assert_eq!(f.calls.last(), Some(&"destroy"));
    }

    /// The driver may refresh faster because another tool asked it to.
    #[test]
    fn never_more_samples_than_asked_for() {
        struct Busy {
            samples: usize,
            page: *mut LogPage,
        }
        impl Write for Busy {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.samples += usize::from(bytes.starts_with(b"{\"kind\":\"sample\""));
                // SAFETY: the page belongs to the Fake below.
                unsafe { (*self.page).last_updated += 1 };
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut f = one_card();
        NEXT.set(&mut *f);
        let closed = Arc::new(AtomicBool::new(false));
        let later = closed.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            later.store(true, Ordering::SeqCst);
        });
        let mut out = Busy {
            samples: 0,
            page: addr_of_mut!(f.page),
        };
        assert_eq!(serve(FUNCTIONS, &options(50), &closed, &mut out), Ok(()));
        assert!(
            (1..=10).contains(&out.samples),
            "{} samples in 0.5 s at one per 50 ms",
            out.samples
        );
    }

    #[test]
    fn no_match_and_two_matches_are_errors() {
        for (adapters, cards) in [
            (vec![adapter(0, 3, "7550")], 1),
            (vec![adapter(0, 3, "744C"), adapter(1, 4, "744C")], 2),
            (vec![], 0),
        ] {
            let mut f = one_card();
            f.adapters = adapters;
            let (result, lines) = play(&mut f, 1);
            let error = result.unwrap_err();
            assert!(
                error.contains(&format!("the driver lists {cards} AMD card(s)")),
                "{error}"
            );
            assert_eq!(kinds(&lines), vec!["card"; cards]);
        }
    }

    #[test]
    fn a_refused_log_is_an_error_and_cleans_up() {
        let mut f = one_card();
        f.start_code = -8;
        let (result, lines) = play(&mut f, 1);
        assert_eq!(
            result,
            Err("ADL2_Adapter_PMLog_Start failed with code -8".to_string())
        );
        assert!(!kinds(&lines).contains(&"ready"));
        assert_eq!(f.calls.last(), Some(&"destroy"));
        assert!(f.calls.contains(&"device_destroy"));
        assert!(!f.calls.contains(&"log_stop"));
    }

    #[test]
    fn arguments() {
        let parse = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(str::to_string).collect();
            parse_args(&args)
        };
        assert_eq!(
            parse("--vendor 0x1002 --device 0x744C --sample-ms 10"),
            Ok(options(10))
        );
        assert_eq!(parse("--vendor 0x1002 --device 0x744c"), Ok(options(10)));
        for (line, message) in [
            ("--device 0x744c", "--vendor is required"),
            ("--vendor 0x1002", "--device is required"),
            ("--sample-ms 0", "bad --sample-ms value 0"),
            ("--sample-ms", "--sample-ms needs a value"),
            ("--reset 1", "unknown argument --reset"),
        ] {
            let error = parse(line).unwrap_err();
            assert!(error.contains(message), "{line}: {error}");
        }
    }
}
