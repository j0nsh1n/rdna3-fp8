use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricSpec {
    pub name: String,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestSpec {
    pub name: String,
    pub argv: Vec<String>,
    pub repeats: u32,
    pub max_spread_pct: f64,
    pub timeout_s: u64,
    pub profile: String,
    pub metrics: Vec<MetricSpec>,
    /// Sensor period for tests that sensor reads would disturb.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    pub vendor: String,
    pub device: String,
    pub od_lines: Vec<String>,
    /// Watts, which only sysfs reports. The sensor helper names its limit in a settings line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_cap_w: Option<u64>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("cannot parse {}: {e}", path.display()))
}

pub fn validate_spec(spec: &TestSpec) -> Result<(), String> {
    if spec.name.trim().is_empty() {
        return Err("spec name is empty".to_string());
    }
    if spec.argv.is_empty() || spec.argv[0].trim().is_empty() {
        return Err("spec argv is empty".to_string());
    }
    if spec.repeats < 3 {
        return Err(format!(
            "spec repeats {} is below the minimum of 3",
            spec.repeats
        ));
    }
    if !spec.max_spread_pct.is_finite() || spec.max_spread_pct < 0.0 {
        return Err("spec max_spread_pct must be finite and >= 0".to_string());
    }
    if spec.timeout_s == 0 {
        return Err("spec timeout_s must be positive".to_string());
    }
    if spec.sample_ms == Some(0) {
        return Err("spec sample_ms must be positive".to_string());
    }
    if spec.metrics.is_empty() {
        return Err("spec metrics is empty".to_string());
    }
    let mut seen = HashSet::new();
    for m in &spec.metrics {
        if m.name.trim().is_empty() {
            return Err("spec metric name is empty".to_string());
        }
        if !seen.insert(m.name.clone()) {
            return Err(format!("spec metric {} is listed twice", m.name));
        }
    }
    Ok(())
}

pub fn validate_profile(profile: &Profile) -> Result<(), String> {
    if profile.name.trim().is_empty() {
        return Err("profile name is empty".to_string());
    }
    if profile.vendor.trim().is_empty() || profile.device.trim().is_empty() {
        return Err("profile vendor/device is empty".to_string());
    }
    if profile.od_lines.is_empty() {
        return Err("profile od_lines is empty".to_string());
    }
    if profile.power_cap_w == Some(0) {
        return Err("profile power_cap_w must be positive".to_string());
    }
    Ok(())
}

pub fn load_spec(path: &Path) -> Result<TestSpec, String> {
    let spec: TestSpec = read_json(path)?;
    validate_spec(&spec).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(spec)
}

pub fn load_profile(path: &Path) -> Result<Profile, String> {
    let profile: Profile = read_json(path)?;
    validate_profile(&profile).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(profile)
}

pub fn effective_repeats(spec: &TestSpec, cli: Option<u32>) -> Result<u32, String> {
    let n = cli.unwrap_or(spec.repeats);
    if n < 3 {
        return Err(format!("repeats {n} is below the minimum of 3"));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rig's own 10 ms sensor reads keep the link awake, so a spec that looks for link sleep must read slowly.
    #[test]
    fn link_sleep_specs_sample_every_200_ms() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let mut link_specs = 0;
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let spec = load_spec(&path).unwrap();
            if spec.name.starts_with("linkprobe-") || spec.name.starts_with("launchgap-") {
                assert_eq!(spec.sample_ms, Some(200), "{}", path.display());
                link_specs += 1;
            }
        }
        assert!(
            link_specs > 0,
            "no link sleep spec found in {}",
            dir.display()
        );
    }
}
