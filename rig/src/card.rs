use crate::limits;
use crate::sampler::Sample;
use crate::spec::Profile;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct CardInfo {
    pub device_dir: PathBuf,
    pub pci_address: String,
    pub vendor: String,
    pub device: String,
    pub subsystem_vendor: Option<String>,
    pub subsystem_device: Option<String>,
    pub vbios_version: Option<String>,
    pub od_text: String,
    pub power_cap_raw: Option<String>,
    pub power_source: Option<String>,
    sclk_file: Option<PathBuf>,
    mclk_file: Option<PathBuf>,
    edge_file: Option<PathBuf>,
    hotspot_file: Option<PathBuf>,
    mem_file: Option<PathBuf>,
    power_file: Option<PathBuf>,
    busy_file: PathBuf,
    cap_file: PathBuf,
}

pub fn sysfs_root() -> PathBuf {
    std::env::var("RIG_SYSFS_ROOT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

fn read_trim(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
}

/// Parse a sysfs number: trimmed, digits only. Anything else is None, never 0.
pub fn parse_u64_strict(text: &str) -> Option<u64> {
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
    pub fn sample(&self, t_ms: u64) -> Sample {
        Sample {
            t_ms,
            sclk_mhz: read_freq(&self.sclk_file),
            mclk_mhz: read_freq(&self.mclk_file),
            power_w: read_power_w(&self.power_file),
            hotspot_c: read_temp_mc(&self.hotspot_file),
            edge_c: read_temp_mc(&self.edge_file),
            mem_c: read_temp_mc(&self.mem_file),
            busy_pct: read_busy(&self.busy_file),
        }
    }

    pub fn power_cap(&self) -> Option<u64> {
        read_u64(&self.cap_file)
    }
}

pub fn is_idle_cool(sample: &Sample) -> bool {
    matches!(sample.busy_pct, Some(b) if b <= limits::IDLE_MAX_PCT)
        && matches!(sample.hotspot_c, Some(h) if h <= limits::COOL_MAX_C)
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

pub fn find_card(root: &Path, profile: &Profile) -> Result<CardInfo, String> {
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
    if found.is_empty() {
        return Err(format!(
            "no card matching vendor {} device {} under {}",
            profile.vendor,
            profile.device,
            drm.display()
        ));
    }
    if found.len() > 1 {
        return Err(format!(
            "exactly one matching card required, found two cards ({} matches)",
            found.len()
        ));
    }
    let device_dir = found.into_iter().next().unwrap_or_default();
    build_card_info(device_dir)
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

/// Check whole OD lines in order (subsequence) and the power cap.
pub fn check_profile(card: &CardInfo, profile: &Profile) -> Result<(), String> {
    let od_path = card.device_dir.join("pp_od_clk_voltage");
    let card_lines: Vec<String> = card.od_text.lines().map(|l| l.trim().to_string()).collect();
    let mut pos = 0usize;
    for expected_raw in &profile.od_lines {
        let expected = expected_raw.trim();
        let mut matched = false;
        while pos < card_lines.len() {
            let line = &card_lines[pos];
            pos += 1;
            if line == expected {
                matched = true;
                break;
            }
        }
        if !matched {
            return Err(format!(
                "profile mismatch: expected line `{expected}` not found in order in {}",
                od_path.display()
            ));
        }
    }
    let expected_cap = profile.power_cap_w.saturating_mul(1_000_000);
    match card.power_cap() {
        Some(v) if v == expected_cap => Ok(()),
        Some(v) => Err(format!(
            "profile mismatch: power1_cap in {} is {v} microwatts, expected {expected_cap}",
            card.cap_file.display()
        )),
        None => Err(format!(
            "profile mismatch: power1_cap in {} is garbled or missing, expected {expected_cap} microwatts",
            card.cap_file.display()
        )),
    }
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

    #[test]
    fn garbled_hotspot_never_cool() {
        let s = Sample {
            t_ms: 0,
            sclk_mhz: Some(500),
            mclk_mhz: None,
            power_w: None,
            hotspot_c: None,
            edge_c: None,
            mem_c: None,
            busy_pct: Some(0),
        };
        assert!(!is_idle_cool(&s));
        let ok = Sample {
            hotspot_c: Some(40.0),
            ..s.clone()
        };
        assert!(is_idle_cool(&ok));
    }
}
