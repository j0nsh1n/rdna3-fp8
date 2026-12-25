use crate::card::Card;
use crate::limits;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct Sample {
    pub t_ms: u64,
    pub sclk_mhz: Option<u32>,
    pub mclk_mhz: Option<u32>,
    pub power_w: Option<f32>,
    pub hotspot_c: Option<f32>,
    pub edge_c: Option<f32>,
    pub mem_c: Option<f32>,
    pub busy_pct: Option<u8>,
    /// Only a sensor helper can tell this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_rate_ms: Option<u32>,
}

pub struct SamplerHandle {
    stop: Arc<AtomicBool>,
    pub thermal_hit: Arc<AtomicBool>,
    pub sensors_lost: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<Vec<Sample>>>,
}

impl SamplerHandle {
    pub fn start(card: Card, origin: Instant, interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let thermal_hit = Arc::new(AtomicBool::new(false));
        let stop_c = stop.clone();
        let thermal_c = thermal_hit.clone();
        let sensors_lost = Arc::new(AtomicBool::new(false));
        let lost_c = sensors_lost.clone();
        let thread = std::thread::spawn(move || {
            let mut samples: Vec<Sample> = Vec::new();
            loop {
                let t_ms = origin.elapsed().as_millis() as u64;
                let s = card.sample(t_ms);
                if let Some(h) = s.hotspot_c {
                    if h >= limits::THERMAL_STOP_C {
                        thermal_c.store(true, Ordering::SeqCst);
                    }
                }
                if card.is_blind(t_ms) {
                    lost_c.store(true, Ordering::SeqCst);
                }
                // The helper's latest arrival keeps its own time until the next one replaces it.
                if samples.last().map(|last| last.t_ms) != Some(s.t_ms) {
                    samples.push(s);
                }
                if stop_c.load(Ordering::SeqCst) {
                    break;
                }
                // Sleep in small steps so stopping is prompt.
                let step = Duration::from_millis(2);
                let mut remaining = interval;
                while remaining > Duration::ZERO {
                    if stop_c.load(Ordering::SeqCst) {
                        break;
                    }
                    let d = remaining.min(step);
                    std::thread::sleep(d);
                    remaining -= d;
                }
                if stop_c.load(Ordering::SeqCst) {
                    break;
                }
            }
            samples
        });
        Self {
            stop,
            thermal_hit,
            sensors_lost,
            thread: Some(thread),
        }
    }

    pub fn stop(mut self) -> Vec<Sample> {
        self.stop.store(true, Ordering::SeqCst);
        match self.thread.take() {
            Some(h) => h.join().unwrap_or_default(),
            None => Vec::new(),
        }
    }
}
