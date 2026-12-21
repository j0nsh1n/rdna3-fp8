use crate::card::CardInfo;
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
}

pub struct SamplerHandle {
    stop: Arc<AtomicBool>,
    pub thermal_hit: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<Vec<Sample>>>,
}

impl SamplerHandle {
    pub fn start(card: CardInfo, origin: Instant, interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let thermal_hit = Arc::new(AtomicBool::new(false));
        let stop_c = stop.clone();
        let thermal_c = thermal_hit.clone();
        let thread = std::thread::spawn(move || {
            let mut samples = Vec::new();
            loop {
                let t_ms = origin.elapsed().as_millis() as u64;
                let s = card.sample(t_ms);
                if let Some(h) = s.hotspot_c {
                    if h >= limits::THERMAL_STOP_C {
                        thermal_c.store(true, Ordering::SeqCst);
                    }
                }
                samples.push(s);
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
