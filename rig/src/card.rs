use crate::limits;
use crate::proc;
use crate::sampler::Sample;
use crate::sensor_cmd::{HelperCard, SensorCmd};
use crate::spec::Profile;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The card under test, by where its sensors and settings are read from.
#[derive(Debug, Clone)]
pub enum Card {
    Sysfs(Box<CardInfo>),
    Helper(Arc<HelperCard>),
}

/// Where this run looks for the card.
#[derive(Debug)]
pub enum CardSource {
    Sysfs(PathBuf),
    Helper(SensorCmd),
}

impl CardSource {
    pub fn from_env() -> Self {
        if let Some(script) = limits::env_text("RIG_SENSOR_CMD") {
            Self::Helper(SensorCmd::Shell(script))
        } else if proc::IS_WINDOWS {
            Self::Helper(SensorCmd::Program(proc::beside_this_program(
                "rig-sensors.exe",
            )))
        } else {
            Self::Sysfs(sysfs_root())
        }
    }

    /// A power cap in watts must be checked, never ignored: sysfs needs one and a helper has none.
    pub fn check_power_cap(&self, profile: &Profile) -> Result<(), String> {
        match (self, profile.power_cap_w) {
            (Self::Sysfs(_), None) => Err("profile power_cap_w is missing".to_string()),
            (Self::Helper(_), Some(_)) => Err(
                "profile power_cap_w cannot be checked through the sensor helper; use a power_limit_pct settings line"
                    .to_string(),
            ),
            _ => Ok(()),
        }
    }

    pub fn open(&self, profile: &Profile, origin: Instant, sample_ms: u64) -> Result<Card, String> {
        match self {
            Self::Sysfs(root) => find_card(root, profile).map(|c| Card::Sysfs(Box::new(c))),
            Self::Helper(cmd) => {
                HelperCard::open(cmd, profile, origin, sample_ms).map(|c| Card::Helper(Arc::new(c)))
            }
        }
    }
}

impl Card {
    pub fn address(&self) -> &str {
        match self {
            Self::Sysfs(c) => &c.pci_address,
            Self::Helper(c) => c.address(),
        }
    }

    pub fn sample(&self, t_ms: u64) -> Sample {
        match self {
            Self::Sysfs(c) => c.sample(t_ms),
            Self::Helper(c) => c.sample(t_ms),
        }
    }

    /// How often to call `sample` during a run with this sample period.
    pub fn poll_interval(&self, sample_ms: u64) -> Duration {
        let ms = match self {
            Self::Sysfs(_) => sample_ms,
            // This reads the rig's own memory; the helper alone sets how often the card is read.
            Self::Helper(_) => 5,
        };
        Duration::from_millis(ms)
    }

    /// True when the thermal stop cannot work because the hotspot is no longer reported.
    pub fn is_blind(&self, t_ms: u64) -> bool {
        match self {
            Self::Sysfs(_) => false,
            Self::Helper(c) => c.is_blind(t_ms),
        }
    }

    /// True when the hotspot was still reported after `t_ms`. It may wait for the next sample.
    pub fn still_reports(&self, t_ms: u64) -> bool {
        match self {
            Self::Sysfs(_) => true,
            Self::Helper(c) => c.still_reports(t_ms),
        }
    }

    /// Some(message) when no sample can come any more.
    pub fn source_stopped(&self) -> Option<String> {
        match self {
            Self::Sysfs(_) => None,
            Self::Helper(c) => c.stopped(),
        }
    }

    pub fn check_profile(&self, profile: &Profile) -> Result<(), String> {
        match self {
            Self::Sysfs(c) => c.check_profile(profile),
            Self::Helper(c) => c.check_profile(profile),
        }
    }

    pub fn manifest_json(&self) -> serde_json::Value {
        match self {
            Self::Sysfs(c) => c.manifest_json(),
            Self::Helper(c) => c.manifest_json(),
        }
    }

    pub fn power_source(&self) -> Option<&str> {
        match self {
            Self::Sysfs(c) => c.power_source.as_deref(),
            Self::Helper(c) => c.power_source(),
        }
    }

    pub fn print_settings(&self, profile_name: &str) {
        match self {
            Self::Sysfs(c) => c.print_settings(profile_name),
            Self::Helper(c) => c.print_settings(profile_name),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CardInfo {
    device_dir: PathBuf,
    pci_address: String,
    vendor: String,
    device: String,
    subsystem_vendor: Option<String>,
    subsystem_device: Option<String>,
    vbios_version: Option<String>,
    od_text: String,
    power_cap_raw: Option<String>,
    power_source: Option<String>,
    sclk_file: Option<PathBuf>,
    mclk_file: Option<PathBuf>,
    edge_file: Option<PathBuf>,
    hotspot_file: Option<PathBuf>,
    mem_file: Option<PathBuf>,
    power_file: Option<PathBuf>,
    busy_file: PathBuf,
    cap_file: PathBuf,
}

fn sysfs_root() -> PathBuf {
    limits::env_text("RIG_SYSFS_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

fn read_trim(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
}

/// Parse a sysfs number: trimmed, digits only. Anything else is None, never 0.
fn parse_u64_strict(text: &str) -> Option<u64> {
    let t = text.trim();
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<u64>().ok()
}

fn read_u64(path: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(path).ok()?;
    parse_u64_strict(&text)
}

fn read_freq(path: &Option<PathBuf>) -> Option<u32> {
    let hz = read_u64(path.as_ref()?)?;
    u32::try_from(hz / 1_000_000).ok()
}

fn read_temp_mc(path: &Option<PathBuf>) -> Option<f32> {
    let mc = read_u64(path.as_ref()?)?;
    Some(mc as f32 / 1000.0)
}

fn read_power_w(path: &Option<PathBuf>) -> Option<f32> {
    let uw = read_u64(path.as_ref()?)?;
    Some(uw as f32 / 1_000_000.0)
}

fn read_busy(path: &Path) -> Option<u8> {
    let v = read_u64(path)?;
    u8::try_from(v).ok()
}

impl CardInfo {
    fn sample(&self, t_ms: u64) -> Sample {
        Sample {
            t_ms,
            sclk_mhz: read_freq(&self.sclk_file),
            mclk_mhz: read_freq(&self.mclk_file),
            power_w: read_power_w(&self.power_file),
            hotspot_c: read_temp_mc(&self.hotspot_file),
            edge_c: read_temp_mc(&self.edge_file),
            mem_c: read_temp_mc(&self.mem_file),
            busy_pct: read_busy(&self.busy_file),
            driver_rate_ms: None,
        }
    }

    fn power_cap(&self) -> Option<u64> {
        read_u64(&self.cap_file)
    }

    /// Check whole OD lines in order (subsequence) and the power cap.
    fn check_profile(&self, profile: &Profile) -> Result<(), String> {
        let od_path = self.device_dir.join("pp_od_clk_voltage");
        check_lines(
            &self.od_text,
            &profile.od_lines,
            &od_path.display().to_string(),
        )?;
        let expected_cap = profile
            .power_cap_w
            .ok_or("profile power_cap_w is missing")?
            .saturating_mul(1_000_000);
        match self.power_cap() {
            Some(v) if v == expected_cap => Ok(()),
            Some(v) => Err(format!(
                "profile mismatch: power1_cap in {} is {v} microwatts, expected {expected_cap}",
                self.cap_file.display()
            )),
            None => Err(format!(
                "profile mismatch: power1_cap in {} is garbled or missing, expected {expected_cap} microwatts",
                self.cap_file.display()
            )),
        }
    }

    fn manifest_json(&self) -> serde_json::Value {
        serde_json::json!({
            "pci_address": self.pci_address,
            "vendor": self.vendor,
            "device": self.device,
            "subsystem_vendor": self.subsystem_vendor,
            "subsystem_device": self.subsystem_device,
            "vbios_version": self.vbios_version,
            "pp_od_clk_voltage": self.od_text,
            "power1_cap": self.power_cap(),
            "power1_cap_raw": self.power_cap_raw,
            "power_source": self.power_source,
        })
    }

    fn print_settings(&self, profile_name: &str) {
        println!("card: {}", self.pci_address);
        println!("vendor/device: {} {}", self.vendor, self.device);
        println!("profile: {profile_name} matches");
        println!("power1_cap: {:?}", self.power_cap());
    }
}

/// Decides from the samples of the last `steady_ms` whether the card is idle and cool.
#[derive(Default)]
pub struct IdleGate {
    since_ms: Option<u64>,
    /// The first entry may be older than the window: its reading still held when the window began.
    busy: VecDeque<(u64, u8)>,
    window_ms: u64,
}

impl IdleGate {
    /// The mean counts, not every sample: redrawing a desktop makes an idle card read 19 % for a moment.
    pub fn passes(&mut self, sample: &Sample, steady_ms: u64) -> bool {
        let (Some(busy), Some(..=limits::COOL_MAX_C)) = (sample.busy_pct, sample.hotspot_c) else {
            *self = Self::default();
            return false;
        };
        let now = sample.t_ms;
        let follows = |last: u64| now.checked_sub(last).is_some_and(|gap| gap <= steady_ms);
        if matches!(self.busy.back(), Some((last, _)) if !follows(*last)) {
            *self = Self::default();
        }
        let since = *self.since_ms.get_or_insert(now);
        self.window_ms = steady_ms;
        self.busy.push_back((now, busy));
        let start = now.saturating_sub(steady_ms);
        while matches!(self.busy.get(1), Some((t, _)) if *t <= start) {
            self.busy.pop_front();
        }
        now - since >= steady_ms
            && self
                .mean_busy_pct()
                .is_some_and(|mean| mean <= limits::IDLE_MEAN_MAX_PCT)
    }

    /// Each reading counts for the time until the next one, so a pause does not make it weigh less.
    pub fn mean_busy_pct(&self) -> Option<f32> {
        let (now, latest) = *self.busy.back()?;
        let start = now.saturating_sub(self.window_ms);
        let (mut sum, mut time) = (0, 0);
        for ((from, busy), (to, _)) in self.busy.iter().zip(self.busy.iter().skip(1)) {
            let held = to - from.max(&start);
            sum += held * u64::from(*busy);
            time += held;
        }
        if time == 0 {
            return Some(f32::from(latest));
        }
        Some(sum as f32 / time as f32)
    }
}

fn sorted_entries(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            out.push(e.path());
        }
    }
    out.sort();
    out
}

fn find_card(root: &Path, profile: &Profile) -> Result<CardInfo, String> {
    let drm = root.join("sys/class/drm");
    let mut found: Vec<PathBuf> = Vec::new();
    for entry in sorted_entries(&drm) {
        let name = entry
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let device_dir = entry.join("device");
        let vendor = read_trim(&device_dir.join("vendor"));
        let device = read_trim(&device_dir.join("device"));
        if vendor.as_deref() == Some(profile.vendor.trim())
            && device.as_deref() == Some(profile.device.trim())
        {
            found.push(device_dir);
        }
    }
    require_one_match(found.len(), profile, &format!("under {}", drm.display()))?;
    let device_dir = found.into_iter().next().unwrap_or_default();
    build_card_info(device_dir)
}

/// `place` ends the sentence "no card matching ...".
pub fn require_one_match(found: usize, profile: &Profile, place: &str) -> Result<(), String> {
    match found {
        1 => Ok(()),
        0 => Err(format!(
            "no card matching vendor {} device {} {place}",
            profile.vendor, profile.device
        )),
        n => Err(format!(
            "exactly one matching card required, found two cards ({n} matches)"
        )),
    }
}

fn build_card_info(device_dir: PathBuf) -> Result<CardInfo, String> {
    let canonical = std::fs::canonicalize(&device_dir)
        .map_err(|e| format!("cannot resolve {}: {e}", device_dir.display()))?;
    let pci_address = canonical
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if pci_address.is_empty() {
        return Err(format!(
            "cannot get PCI address from {}",
            canonical.display()
        ));
    }
    let hwmon_root = device_dir.join("hwmon");
    let hwmons: Vec<PathBuf> = sorted_entries(&hwmon_root)
        .into_iter()
        .filter(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().starts_with("hwmon"))
                .unwrap_or(false)
        })
        .collect();
    if hwmons.is_empty() {
        return Err(format!("no hwmon dir under {}", hwmon_root.display()));
    }
    if hwmons.len() > 1 {
        return Err(format!(
            "exactly one hwmon dir required under {}, found {}",
            hwmon_root.display(),
            hwmons.len()
        ));
    }
    let hwmon_dir = hwmons.into_iter().next().unwrap_or_default();

    // Sensors by label, never by index.
    let mut freq_by_label: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut temp_by_label: BTreeMap<String, PathBuf> = BTreeMap::new();
    for entry in sorted_entries(&hwmon_dir) {
        let fname = entry
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if let Some(prefix) = fname.strip_suffix("_label") {
            let label = read_trim(&entry).unwrap_or_default();
            if let Some(rest) = prefix.strip_prefix("freq") {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    freq_by_label.insert(label, hwmon_dir.join(format!("freq{rest}_input")));
                }
            } else if let Some(rest) = prefix.strip_prefix("temp") {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    temp_by_label.insert(label, hwmon_dir.join(format!("temp{rest}_input")));
                }
            }
        }
    }
    let sclk_file = freq_by_label.get("sclk").cloned();
    let hotspot_file = temp_by_label.get("junction").cloned();
    if sclk_file.is_none() {
        return Err("no sclk label in hwmon dir; refusing".to_string());
    }
    if hotspot_file.is_none() {
        return Err("no junction (hotspot) label in hwmon dir; refusing".to_string());
    }
    let busy_file = device_dir.join("gpu_busy_percent");
    if !busy_file.exists() {
        return Err(format!(
            "missing {}: idle gate cannot pass silently; refusing",
            busy_file.display()
        ));
    }
    let (power_file, power_source) = if hwmon_dir.join("power1_average").exists() {
        (
            Some(hwmon_dir.join("power1_average")),
            Some("power1_average".to_string()),
        )
    } else if hwmon_dir.join("power1_input").exists() {
        (
            Some(hwmon_dir.join("power1_input")),
            Some("power1_input".to_string()),
        )
    } else {
        (None, None)
    };
    let od_path = device_dir.join("pp_od_clk_voltage");
    let od_text = std::fs::read_to_string(&od_path)
        .map_err(|e| format!("cannot read {}: {e}", od_path.display()))?;
    let cap_file = hwmon_dir.join("power1_cap");
    Ok(CardInfo {
        vendor: read_trim(&device_dir.join("vendor")).unwrap_or_default(),
        device: read_trim(&device_dir.join("device")).unwrap_or_default(),
        subsystem_vendor: read_trim(&device_dir.join("subsystem_vendor")),
        subsystem_device: read_trim(&device_dir.join("subsystem_device")),
        vbios_version: read_trim(&device_dir.join("vbios_version")),
        power_cap_raw: read_trim(&cap_file),
        device_dir: device_dir.clone(),
        pci_address,
        od_text,
        power_source,
        sclk_file,
        mclk_file: freq_by_label.get("mclk").cloned(),
        edge_file: temp_by_label.get("edge").cloned(),
        hotspot_file,
        mem_file: temp_by_label.get("mem").cloned(),
        power_file,
        busy_file,
        cap_file,
    })
}

/// Whole lines, in order; other lines may stand between them. `source` names the text in the error.
pub fn check_lines(text: &str, expected_lines: &[String], source: &str) -> Result<(), String> {
    let mut lines = text.lines().map(str::trim);
    for expected in expected_lines.iter().map(|l| l.trim()) {
        if !lines.any(|line| line == expected) {
            return Err(format!(
                "profile mismatch: expected line `{expected}` not found in order in {source}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysfs_garbage_is_none() {
        for s in [
            "",
            "nan",
            "NaN",
            "-",
            "1e9",
            "-5",
            "99999999999999999999999999",
            "abc",
            "12.5",
        ] {
            assert_eq!(parse_u64_strict(s), None, "input {s:?}");
        }
    }

    #[test]
    fn sysfs_value_variants() {
        assert_eq!(parse_u64_strict("2500000000\n"), Some(2_500_000_000));
        assert_eq!(parse_u64_strict("  40000\r\n"), Some(40_000));
        assert_eq!(parse_u64_strict("0"), Some(0));
    }

    #[test]
    fn sysfs_value_empty() {
        assert_eq!(parse_u64_strict(""), None);
        assert_eq!(parse_u64_strict("  \n"), None);
    }

    fn reading(t_ms: u64, busy_pct: Option<u8>, hotspot_c: Option<f32>) -> Sample {
        Sample {
            t_ms,
            sclk_mhz: Some(500),
            mclk_mhz: None,
            power_w: None,
            hotspot_c,
            edge_c: None,
            mem_c: None,
            busy_pct,
            driver_rate_ms: None,
        }
    }

    /// Feeds one reading every 10 ms and tells after how many the gate opened.
    fn opens_after(readings: impl IntoIterator<Item = (Option<u8>, Option<f32>)>) -> Option<usize> {
        let mut gate = IdleGate::default();
        readings
            .into_iter()
            .enumerate()
            .position(|(i, (busy, hotspot))| {
                gate.passes(&reading(10 * i as u64, busy, hotspot), 2000)
            })
    }

    #[test]
    fn a_desktop_that_redraws_is_idle_and_a_playing_video_is_not() {
        let cool = Some(40.0);
        assert_eq!(opens_after(vec![(Some(0), cool); 300]), Some(200));
        let redraws = (0..300).map(|i| (Some(if i % 100 < 3 { 19 } else { 0 }), cool));
        assert_eq!(opens_after(redraws), Some(200));
        let video = (0..900).map(|i| (Some(if i % 100 < 25 { 20 } else { 4 }), cool));
        assert_eq!(opens_after(video), None);
        let load_that_ends = (0..900).map(|i| (Some(if i < 300 { 99 } else { 0 }), cool));
        assert!(opens_after(load_that_ends).unwrap() > 480);
    }

    /// Feeds `(t_ms, busy)` readings of a cool card and tells at which time the gate opened.
    fn opens_at(readings: &[(u64, u8)]) -> Option<u64> {
        let mut gate = IdleGate::default();
        readings
            .iter()
            .find(|(t_ms, busy)| gate.passes(&reading(*t_ms, Some(*busy), Some(40.0)), 2000))
            .map(|(t_ms, _)| *t_ms)
    }

    #[test]
    fn a_pause_in_the_readings_does_not_hide_a_busy_card() {
        assert_eq!(opens_at(&[(0, 99), (2001, 0)]), None);
        assert_eq!(opens_at(&[(0, 99), (1900, 0), (2001, 0)]), None);
        assert_eq!(opens_at(&[(0, 0), (9000, 0)]), None);

        // One reading repeated while the helper pauses, then steady idle ones: busy until 950 ms.
        let paused = (0..48).map(|_| (0, 99));
        let idle = (0..300).map(|i| (950 + i * 10, 0));
        let opened = opens_at(&paused.chain(idle).collect::<Vec<_>>()).unwrap();
        assert!((2850..=2950).contains(&opened), "{opened}");
    }

    #[test]
    fn a_clock_that_steps_back_restarts_the_wait() {
        assert_eq!(opens_at(&[(100, 99), (99, 0)]), None);
        let mut readings = vec![(5000, 0)];
        readings.extend((0..=300).map(|i| (i * 10, 0)));
        assert_eq!(opens_at(&readings), Some(2000));
    }

    #[test]
    fn without_a_usable_reading_there_is_no_mean() {
        let mut gate = IdleGate::default();
        assert_eq!(gate.mean_busy_pct(), None);
        assert!(!gate.passes(&reading(0, Some(80), Some(70.0)), 0));
        assert_eq!(gate.mean_busy_pct(), None);
        assert!(!gate.passes(&reading(10, Some(80), Some(40.0)), 0));
        assert_eq!(gate.mean_busy_pct(), Some(80.0));
    }

    #[test]
    fn a_hot_or_missing_reading_starts_the_wait_again() {
        for bad in [(Some(0), Some(66.0)), (Some(0), None), (None, Some(40.0))] {
            let readings = (0..500).map(|i| if i == 150 { bad } else { (Some(0), Some(40.0)) });
            assert_eq!(opens_after(readings), Some(351), "{bad:?}");
        }
    }
}
