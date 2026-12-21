use crate::sampler::Sample;
use crate::spec::TestSpec;
use crate::stats::{MetricSummary, WindowStats};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub enum RepeatStatus {
    Ok,
    Void { reason: String },
    Failed { reason: String },
}

#[derive(Debug, Clone, Serialize)]
pub struct RepeatRecord {
    pub index: usize,
    pub status: RepeatStatus,
    pub reason: Option<String>,
    pub metrics: BTreeMap<String, f64>,
    pub window_ms: Option<(u64, u64)>,
    pub clocks: Option<WindowStats>,
    pub samples: Vec<Sample>,
}

impl RepeatRecord {
    pub fn new(
        index: usize,
        status: RepeatStatus,
        metrics: BTreeMap<String, f64>,
        window_ms: Option<(u64, u64)>,
        clocks: Option<WindowStats>,
        samples: Vec<Sample>,
    ) -> Self {
        let reason = match &status {
            RepeatStatus::Ok => None,
            RepeatStatus::Void { reason } | RepeatStatus::Failed { reason } => Some(reason.clone()),
        };
        Self {
            index,
            status,
            reason,
            metrics,
            window_ms,
            clocks,
            samples,
        }
    }
    pub fn is_ok(&self) -> bool {
        matches!(self.status, RepeatStatus::Ok)
    }
    pub fn is_void(&self) -> bool {
        matches!(self.status, RepeatStatus::Void { .. })
    }
}

pub fn utc_parts(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (h, mi, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // Civil-from-days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d, h as u32, mi as u32, s as u32)
}

pub fn format_stamp(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, mo, d, h, mi, s) = utc_parts(secs);
    format!("{y:04}{mo:02}{d:02}T{h:02}{mi:02}{s:02}Z")
}

pub fn format_iso(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, mo, d, h, mi, s) = utc_parts(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

pub fn default_out_dir(spec_name: &str, now: SystemTime) -> PathBuf {
    PathBuf::from("build/rig-runs").join(format!("{}-{}", format_stamp(now), spec_name))
}

pub fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "-".to_string();
    }
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if s.is_empty() || s == "-" {
        "0".to_string()
    } else {
        s
    }
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map(fmt_num).unwrap_or_else(|| "-".to_string())
}

fn sclk_cell(w: &WindowStats) -> String {
    match (w.sclk_median, w.sclk_p10, w.sclk_p90) {
        (Some(m), Some(p10), Some(p90)) => {
            format!("{} ({}-{})", fmt_num(m), fmt_num(p10), fmt_num(p90))
        }
        (Some(m), _, _) => fmt_num(m),
        _ => "-".to_string(),
    }
}

pub fn pooled_window_stats(repeats: &[RepeatRecord]) -> WindowStats {
    let mut pooled: Vec<Sample> = Vec::new();
    for r in repeats.iter().filter(|r| r.is_ok()) {
        if let Some(w) = r.window_ms {
            pooled.extend(
                crate::stats::window_samples(&r.samples, w)
                    .into_iter()
                    .cloned(),
            );
        }
    }
    // Reuse the window computation with a window covering every pooled sample.
    let (lo, hi) = pooled
        .iter()
        .map(|s| s.t_ms)
        .fold((u64::MAX, 0u64), |(lo, hi), t| (lo.min(t), hi.max(t)));
    if pooled.is_empty() {
        WindowStats::empty()
    } else {
        crate::stats::compute_window_stats(&pooled, Some((lo, hi)))
    }
}

pub fn summary_markdown(
    spec: &TestSpec,
    profile_name: &str,
    summaries: &[MetricSummary],
    window: &WindowStats,
    void_count: usize,
    outcome: &str,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# {} results\n\n", spec.name));
    out.push_str(&format!("Outcome: {outcome}\n\n"));
    out.push_str("| metric | unit | median | min-max | spread % | n | sclk median (p10-p90) | mclk median | power median/max | hotspot max | verdict |\n");
    out.push_str("|---|---|---|---|---|---|---|---|---|---|---|\n");
    for s in summaries {
        let minmax = match (s.min, s.max) {
            (Some(lo), Some(hi)) => format!("{}-{}", fmt_num(lo), fmt_num(hi)),
            _ => "-".to_string(),
        };
        let power = match (window.power_median, window.power_max) {
            (Some(m), Some(mx)) => format!("{}/{}", fmt_num(m), fmt_num(mx as f64)),
            (Some(m), None) => fmt_num(m),
            _ => "-".to_string(),
        };
        let verdict = match s.verdict {
            crate::stats::Verdict::Ok => "Ok",
            crate::stats::Verdict::Spread => "Spread",
            crate::stats::Verdict::TooFew => "TooFew",
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            s.name,
            s.unit,
            fmt_opt(s.median),
            minmax,
            fmt_opt(s.spread_pct),
            s.n,
            sclk_cell(window),
            fmt_opt(window.mclk_median),
            power,
            fmt_opt(window.hotspot_max.map(f64::from)),
            verdict
        ));
    }
    out.push_str(&format!("\nProfile: {profile_name}\n"));
    out.push_str(&format!("Voids: {void_count}\n"));
    out
}

pub fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| format!("cannot serialise {}: {e}", path.display()))?;
    std::fs::write(path, format!("{text}\n"))
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

pub fn write_repeat(dir: &Path, record: &RepeatRecord) -> Result<(), String> {
    let value =
        serde_json::to_value(record).map_err(|e| format!("cannot serialise repeat: {e}"))?;
    write_json(&dir.join(format!("repeat-{}.json", record.index)), &value)
}

#[allow(clippy::too_many_arguments)]
pub fn write_summary(
    dir: &Path,
    spec: &TestSpec,
    profile_name: &str,
    summaries: &[MetricSummary],
    window: &WindowStats,
    void_count: usize,
    outcome: &str,
    repeats_target: usize,
    repeats_ok: usize,
) -> Result<(), String> {
    let value = serde_json::json!({
        "spec_name": spec.name,
        "profile": profile_name,
        "outcome": outcome,
        "repeats_target": repeats_target,
        "repeats_ok": repeats_ok,
        "void_count": void_count,
        "ok_repeats": summaries.first().map(|s| s.n).unwrap_or(0),
        "metrics": summaries,
        "window": window,
    });
    write_json(&dir.join("summary.json"), &value)?;
    let md = summary_markdown(spec, profile_name, summaries, window, void_count, outcome);
    let md_path = dir.join("summary.md");
    std::fs::write(&md_path, md).map_err(|e| format!("cannot write {}: {e}", md_path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_stamp_known_date() {
        // 2026-12-21T13:24:00Z == 1797859440
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_797_859_440);
        assert_eq!(format_stamp(t), "20261221T132400Z");
        assert_eq!(format_iso(t), "2026-12-21T13:24:00Z");
    }
}
