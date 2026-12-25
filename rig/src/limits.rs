use std::time::Duration;

pub const COOL_MAX_C: f32 = 65.0;
/// An idle desktop averages about 1 %; a launcher playing a video averaged 8 % and slowed long runs.
pub const IDLE_MEAN_MAX_PCT: f32 = 5.0;
pub const THERMAL_STOP_C: f32 = 95.0;
pub const DEFAULT_STEADY_MS: u64 = 2000;
pub const DEFAULT_WAIT_LIMIT_S: f64 = 600.0;
pub const DEFAULT_SAMPLE_MS: u64 = 10;
pub const DEFAULT_SENSOR_STALE_MS: u64 = 1000;
/// The thermal stop is blind for this long at worst, so the variable cannot raise it further.
pub const MAX_SENSOR_STALE_MS: u64 = 2000;
pub const DEFAULT_EVENT_SETTLE_MS: u64 = 3000;
pub const SENSOR_START_LIMIT: Duration = Duration::from_secs(10);
pub const MAX_VOIDS: usize = 3;

/// The variable's text, or None when it is unset or blank.
pub fn env_text(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn env_u64(name: &str, default: u64) -> u64 {
    env_text(name)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

pub fn steady_ms() -> u64 {
    env_u64("RIG_STEADY_MS", DEFAULT_STEADY_MS)
}

/// The sample period for this run: the variable, then the spec's `sample_ms`, then the default.
pub fn sample_ms(spec: Option<u64>) -> u64 {
    env_u64("RIG_SAMPLE_MS", spec.unwrap_or(DEFAULT_SAMPLE_MS))
}

pub fn sensor_stale_ms() -> u64 {
    env_u64("RIG_SENSOR_STALE_MS", DEFAULT_SENSOR_STALE_MS)
}

pub fn event_settle_ms() -> u64 {
    env_u64("RIG_EVENT_SETTLE_MS", DEFAULT_EVENT_SETTLE_MS)
}

pub fn sensor_start_limit() -> Duration {
    SENSOR_START_LIMIT.min(wait_limit())
}

pub fn wait_limit() -> Duration {
    let secs = env_text("RIG_WAIT_LIMIT_S")
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_WAIT_LIMIT_S);
    Duration::from_secs_f64(secs)
}
