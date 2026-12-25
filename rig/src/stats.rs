use crate::sampler::Sample;
use crate::spec::TestSpec;
use serde::Serialize;
use std::collections::BTreeMap;

pub fn median_f64(mut values: Vec<f64>) -> Option<f64> {
    values.retain(|v| v.is_finite());
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        Some(values[n / 2])
    } else {
        Some((values[n / 2 - 1] + values[n / 2]) / 2.0)
    }
}

/// Linear interpolation between ranks (type 7).
pub fn percentile_f64(values: &[f64], p: f64) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if v.len() == 1 {
        return Some(v[0]);
    }
    let rank = p.clamp(0.0, 1.0) * (v.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        Some(v[lo])
    } else {
        let frac = rank - lo as f64;
        Some(v[lo] + (v[hi] - v[lo]) * frac)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowStats {
    pub count: usize,
    pub sclk_median: Option<f64>,
    pub sclk_p10: Option<f64>,
    pub sclk_p90: Option<f64>,
    pub sclk_min: Option<u32>,
    pub sclk_max: Option<u32>,
    pub mclk_median: Option<f64>,
    pub mclk_min: Option<u32>,
    pub power_median: Option<f64>,
    pub power_max: Option<f32>,
    pub hotspot_max: Option<f32>,
    pub edge_max: Option<f32>,
    pub busy_median: Option<f64>,
}

impl WindowStats {
    pub fn empty() -> Self {
        Self {
            count: 0,
            sclk_median: None,
            sclk_p10: None,
            sclk_p90: None,
            sclk_min: None,
            sclk_max: None,
            mclk_median: None,
            mclk_min: None,
            power_median: None,
            power_max: None,
            hotspot_max: None,
            edge_max: None,
            busy_median: None,
        }
    }
}

pub fn window_samples(samples: &[Sample], window: (u64, u64)) -> Vec<&Sample> {
    samples
        .iter()
        .filter(|s| s.t_ms >= window.0 && s.t_ms <= window.1)
        .collect()
}

fn f64s_u32(vals: &[Option<u32>]) -> Vec<f64> {
    vals.iter().filter_map(|v| *v).map(f64::from).collect()
}

pub fn compute_window_stats(samples: &[Sample], window: Option<(u64, u64)>) -> WindowStats {
    let Some(w) = window else {
        return WindowStats::empty();
    };
    let ws = window_samples(samples, w);
    if ws.is_empty() {
        return WindowStats::empty();
    }
    let sclk: Vec<Option<u32>> = ws.iter().map(|s| s.sclk_mhz).collect();
    let mclk: Vec<Option<u32>> = ws.iter().map(|s| s.mclk_mhz).collect();
    let power: Vec<f64> = ws.iter().filter_map(|s| s.power_w).map(f64::from).collect();
    let busy: Vec<f64> = ws
        .iter()
        .filter_map(|s| s.busy_pct)
        .map(f64::from)
        .collect();
    let sclk_f = f64s_u32(&sclk);
    let mclk_f = f64s_u32(&mclk);
    WindowStats {
        count: ws.len(),
        sclk_median: median_f64(sclk_f.clone()),
        sclk_p10: percentile_f64(&sclk_f, 0.10),
        sclk_p90: percentile_f64(&sclk_f, 0.90),
        sclk_min: sclk.iter().filter_map(|v| *v).min(),
        sclk_max: sclk.iter().filter_map(|v| *v).max(),
        mclk_median: median_f64(mclk_f),
        mclk_min: mclk.iter().filter_map(|v| *v).min(),
        power_median: median_f64(power.clone()),
        power_max: ws.iter().filter_map(|s| s.power_w).reduce(f32::max),
        hotspot_max: ws.iter().filter_map(|s| s.hotspot_c).reduce(f32::max),
        edge_max: ws.iter().filter_map(|s| s.edge_c).reduce(f32::max),
        busy_median: median_f64(busy),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Verdict {
    Ok,
    Spread,
    TooFew,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricSummary {
    pub name: String,
    pub unit: String,
    pub n: usize,
    pub median: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub spread_pct: Option<f64>,
    pub verdict: Verdict,
}

pub fn summarize_metric(
    name: &str,
    unit: &str,
    values: &[f64],
    max_spread_pct: f64,
) -> MetricSummary {
    let n = values.len();
    let median = median_f64(values.to_vec());
    let min = values.iter().copied().reduce(f64::min);
    let max = values.iter().copied().reduce(f64::max);
    let spread_pct = match (median, min, max) {
        (Some(m), Some(lo), Some(hi)) if m.is_finite() && m != 0.0 => Some((hi - lo) / m * 100.0),
        _ => None,
    };
    let verdict = if n < 3 {
        Verdict::TooFew
    } else {
        match spread_pct {
            Some(s) if s.is_finite() && s <= max_spread_pct => Verdict::Ok,
            _ => Verdict::Spread,
        }
    };
    MetricSummary {
        name: name.to_string(),
        unit: unit.to_string(),
        n,
        median,
        min,
        max,
        spread_pct,
        verdict,
    }
}

pub fn summarize_metrics(
    spec: &TestSpec,
    ok_metrics: &[&BTreeMap<String, f64>],
) -> Vec<MetricSummary> {
    spec.metrics
        .iter()
        .map(|m| {
            let values: Vec<f64> = ok_metrics
                .iter()
                .filter_map(|map| map.get(&m.name).copied())
                .collect();
            summarize_metric(&m.name, &m.unit, &values, spec.max_spread_pct)
        })
        .collect()
}

#[cfg(test)]
fn sample(t_ms: u64, sclk: u32) -> Sample {
    Sample {
        t_ms,
        sclk_mhz: Some(sclk),
        mclk_mhz: Some(1250),
        power_w: Some(100.0),
        hotspot_c: Some(50.0),
        edge_c: Some(40.0),
        mem_c: Some(45.0),
        busy_pct: Some(90),
        driver_rate_ms: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_even_count() {
        assert_eq!(median_f64(vec![100.0, 200.0]), Some(150.0));
        assert_eq!(median_f64(vec![100.0, 110.0, 120.0, 130.0]), Some(115.0));
    }

    #[test]
    fn percentile_type7() {
        let v = vec![0.0, 10.0, 20.0, 30.0];
        assert_eq!(percentile_f64(&v, 0.0), Some(0.0));
        assert_eq!(percentile_f64(&v, 0.5), Some(15.0));
        assert_eq!(percentile_f64(&v, 1.0), Some(30.0));
    }

    #[test]
    fn window_clip() {
        let samples = vec![
            sample(0, 100),
            sample(10, 2500),
            sample(20, 2500),
            sample(30, 100),
        ];
        let stats = compute_window_stats(&samples, Some((10, 20)));
        assert_eq!(stats.count, 2);
        assert_eq!(stats.sclk_median, Some(2500.0));
    }

    #[test]
    fn window_edges() {
        // Inclusive both ends: samples exactly at start and end belong.
        let samples = vec![sample(10, 1000), sample(15, 2000), sample(20, 3000)];
        let stats = compute_window_stats(&samples, Some((10, 20)));
        assert_eq!(stats.count, 3);
        assert_eq!(stats.sclk_median, Some(2000.0));
        assert_eq!(stats.sclk_min, Some(1000));
        assert_eq!(stats.sclk_max, Some(3000));
    }

    #[test]
    fn one_sample_in_window() {
        let samples = vec![sample(0, 100), sample(10, 2500), sample(20, 100)];
        let stats = compute_window_stats(&samples, Some((10, 10)));
        assert_eq!(stats.count, 1);
        assert_eq!(stats.sclk_median, Some(2500.0));
    }

    #[test]
    fn too_few_verdict() {
        let s = summarize_metric("m", "GB/s", &[100.0, 100.0], 10.0);
        assert_eq!(s.verdict, Verdict::TooFew);
        assert_eq!(s.n, 2);
    }

    #[test]
    fn spread_boundary() {
        // median 100, min 100, max 110 -> spread exactly 10 -> Ok (rule is >)
        let ok = summarize_metric("m", "GB/s", &[100.0, 100.0, 110.0], 10.0);
        assert_eq!(ok.verdict, Verdict::Ok);
        assert!((ok.spread_pct.unwrap() - 10.0).abs() < 1e-9);
        let over = summarize_metric("m", "GB/s", &[100.0, 100.0, 111.0], 10.0);
        assert_eq!(over.verdict, Verdict::Spread);
    }

    #[test]
    fn median_zero() {
        let s = summarize_metric("m", "GB/s", &[0.0, 0.0, 0.0], 10.0);
        assert_eq!(s.spread_pct, None);
        assert_eq!(s.verdict, Verdict::Spread);
    }

    #[test]
    fn garbled_sclk_ignored_by_median() {
        let mut a = sample(10, 2500);
        a.sclk_mhz = None;
        let samples = vec![a, sample(11, 2500), sample(12, 2500)];
        let stats = compute_window_stats(&samples, Some((10, 12)));
        assert_eq!(stats.sclk_median, Some(2500.0));
    }
}
