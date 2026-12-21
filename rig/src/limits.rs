use std::time::Duration;

pub const COOL_MAX_C: f32 = 65.0;
pub const IDLE_MAX_PCT: u8 = 10;
pub const THERMAL_STOP_C: f32 = 95.0;
pub const DEFAULT_STEADY_MS: u64 = 2000;
pub const DEFAULT_WAIT_LIMIT_S: f64 = 600.0;
pub const DEFAULT_SAMPLE_MS: u64 = 10;
pub const MAX_VOIDS: usize = 3;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

pub fn steady_ms() -> u64 {
    env_u64("RIG_STEADY_MS", DEFAULT_STEADY_MS)
}

pub fn sample_ms() -> u64 {
    env_u64("RIG_SAMPLE_MS", DEFAULT_SAMPLE_MS)
}

pub fn wait_limit() -> Duration {
    let secs = std::env::var("RIG_WAIT_LIMIT_S")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_WAIT_LIMIT_S);
    Duration::from_secs_f64(secs)
}

pub fn steady() -> Duration {
    Duration::from_millis(steady_ms())
}
