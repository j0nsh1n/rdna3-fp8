//! The sensor helper's line format: one JSON object per line. The contract is in rig/README.md.

use serde::{Deserialize, Deserializer, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum SensorLine {
    Card(CardLine),
    Setting {
        line: String,
    },
    Ready,
    Sample(Reading),
    Error {
        message: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardLine {
    pub address: String,
    pub vendor: String,
    pub device: String,
    pub subsystem_vendor: Option<String>,
    pub subsystem_device: Option<String>,
    pub vbios_version: Option<String>,
    pub driver_version: Option<String>,
    pub power_source: Option<String>,
    pub supports: Vec<String>,
}

/// One refresh of the card's sensors. A value that is absent or not a number is missing, never 0.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Reading {
    #[serde(deserialize_with = "number_or_missing")]
    pub sclk_mhz: Option<f64>,
    #[serde(deserialize_with = "number_or_missing")]
    pub mclk_mhz: Option<f64>,
    #[serde(deserialize_with = "number_or_missing")]
    pub power_w: Option<f64>,
    #[serde(deserialize_with = "number_or_missing")]
    pub hotspot_c: Option<f64>,
    #[serde(deserialize_with = "number_or_missing")]
    pub edge_c: Option<f64>,
    #[serde(deserialize_with = "number_or_missing")]
    pub mem_c: Option<f64>,
    #[serde(deserialize_with = "number_or_missing")]
    pub busy_pct: Option<f64>,
    /// The driver's own sample period, which another program can make shorter than the one asked for.
    #[serde(deserialize_with = "number_or_missing")]
    pub driver_rate_ms: Option<f64>,
}

fn number_or_missing<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    Ok(serde_json::Value::deserialize(d)?.as_f64())
}

impl Reading {
    /// Drop values no card can have. A temperature of 0 is a broken sensor, and must not read as cool;
    /// a clock, power or busy value of 0 is real on an idle card.
    pub fn plausible(self) -> Self {
        let within = |v: Option<f64>, low: f64, high: f64| v.filter(|v| (low..=high).contains(v));
        Self {
            sclk_mhz: within(self.sclk_mhz, 0.0, 10_000.0),
            mclk_mhz: within(self.mclk_mhz, 0.0, 10_000.0),
            power_w: within(self.power_w, 0.0, 1000.0),
            hotspot_c: within(self.hotspot_c, 1.0, 150.0),
            edge_c: within(self.edge_c, 1.0, 150.0),
            mem_c: within(self.mem_c, 1.0, 150.0),
            busy_pct: within(self.busy_pct, 0.0, 100.0),
            driver_rate_ms: within(self.driver_rate_ms, 1.0, f64::from(u32::MAX)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(json: &str) -> Reading {
        match serde_json::from_str(json).unwrap() {
            SensorLine::Sample(r) => r.plausible(),
            other => panic!("not a sample: {other:?}"),
        }
    }

    #[test]
    fn good_sample_keeps_every_value() {
        let r = reading(
            r#"{"kind":"sample","sclk_mhz":2500,"mclk_mhz":1249,"power_w":182.0,"hotspot_c":44.0,"edge_c":38.0,"mem_c":50.0,"busy_pct":99,"driver_rate_ms":10}"#,
        );
        assert_eq!(
            r,
            Reading {
                sclk_mhz: Some(2500.0),
                mclk_mhz: Some(1249.0),
                power_w: Some(182.0),
                hotspot_c: Some(44.0),
                edge_c: Some(38.0),
                mem_c: Some(50.0),
                busy_pct: Some(99.0),
                driver_rate_ms: Some(10.0),
            }
        );
    }

    #[test]
    fn impossible_values_are_missing() {
        for (field, bad) in [
            ("sclk_mhz", "10001"),
            ("mclk_mhz", "-1"),
            ("power_w", "1001"),
            ("hotspot_c", "0"),
            ("hotspot_c", "151"),
            ("hotspot_c", "65535"),
            ("edge_c", "0"),
            ("mem_c", "0"),
            ("busy_pct", "101"),
            ("driver_rate_ms", "0"),
            ("sclk_mhz", "\"2500\""),
            ("hotspot_c", "null"),
            ("busy_pct", "true"),
        ] {
            let r = reading(&format!(r#"{{"kind":"sample","{field}":{bad}}}"#));
            assert_eq!(r, Reading::default(), "{field} = {bad}");
        }
    }

    #[test]
    fn zero_clock_power_and_busy_are_real() {
        let r = reading(r#"{"kind":"sample","sclk_mhz":0,"power_w":0,"busy_pct":0}"#);
        assert_eq!(
            (r.sclk_mhz, r.power_w, r.busy_pct),
            (Some(0.0), Some(0.0), Some(0.0))
        );
    }

    #[test]
    fn unknown_kinds_are_tolerated() {
        let line: SensorLine = serde_json::from_str(r#"{"kind":"later","x":1}"#).unwrap();
        assert_eq!(line, SensorLine::Unknown);
    }

    #[test]
    fn readme_example_is_valid() {
        let readme = include_str!("../README.md");
        let kinds: Vec<&str> = readme
            .lines()
            .filter(|l| l.starts_with(r#"{"kind":"#))
            .map(|l| match serde_json::from_str(l).expect(l) {
                SensorLine::Card(_) => "card",
                SensorLine::Setting { .. } => "setting",
                SensorLine::Ready => "ready",
                SensorLine::Sample(r) => {
                    assert_eq!(r.clone().plausible(), r);
                    "sample"
                }
                SensorLine::Error { .. } => "error",
                SensorLine::Unknown => panic!("unknown kind in the README: {l}"),
            })
            .collect();
        assert_eq!(
            kinds,
            ["card", "setting", "setting", "ready", "sample", "error"]
        );
    }
}
