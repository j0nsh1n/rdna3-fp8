use crate::card;
use crate::limits;
use crate::proc;
use crate::sampler::Sample;
use crate::sensor_lines::{CardLine, Reading, SensorLine};
use crate::spec::Profile;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const NEEDED_SENSORS: [&str; 3] = ["sclk", "hotspot", "busy"];
const KEPT_ARRIVALS: usize = 50;
/// Far above what a card needs; a helper that prints more is broken and would fill the memory.
const MAX_LINE_BYTES: u64 = 64 * 1024;
const MAX_HEADER_LINES: usize = 1000;
const EXIT_GRACE: Duration = Duration::from_secs(2);

/// How to start the sensor helper.
#[derive(Debug, Clone)]
pub enum SensorCmd {
    Shell(String),
    Program(PathBuf),
}

impl SensorCmd {
    fn command(&self, profile: &Profile, sample_ms: u64) -> Command {
        let period = sample_ms.to_string();
        let args = [
            "--vendor",
            profile.vendor.trim(),
            "--device",
            profile.device.trim(),
            "--sample-ms",
            &period,
        ];
        match self {
            Self::Shell(script) => proc::shell(&format!("{script} {}", args.join(" "))),
            Self::Program(path) => {
                let mut cmd = Command::new(path);
                cmd.args(args);
                cmd
            }
        }
    }
}

/// The card as the sensor helper reports it.
#[derive(Debug)]
pub struct HelperCard {
    card: CardLine,
    settings: String,
    sample_ms: u64,
    stale_ms: u64,
    feed: Arc<Feed>,
    _helper: Helper,
}

#[derive(Debug, Default)]
struct Feed {
    state: Mutex<FeedState>,
    changed: Condvar,
}

/// Everything the helper has said so far, stamped with the rig's own clock.
#[derive(Debug, Default)]
struct FeedState {
    cards: Vec<CardLine>,
    settings: Vec<String>,
    ready: bool,
    latest: Option<Sample>,
    hotspot_at_ms: Option<u64>,
    arrivals_ms: VecDeque<u64>,
    fastest_driver_ms: Option<u32>,
    error: Option<String>,
    stopped: bool,
}

impl FeedState {
    /// Nothing the helper prints after this counts.
    fn stop(&mut self, error: Option<String>) {
        self.error = self.error.take().or(error);
        self.stopped = true;
    }

    fn apply(&mut self, line: &str, t_ms: u64) {
        if self.stopped {
            return;
        }
        let reading = match serde_json::from_str(line) {
            Ok(SensorLine::Card(_) | SensorLine::Setting { .. }) if self.ready => {
                return self.stop(Some(format!("card or setting line after ready: {line}")));
            }
            Ok(SensorLine::Card(_) | SensorLine::Setting { .. })
                if self.cards.len() + self.settings.len() == MAX_HEADER_LINES =>
            {
                return self.stop(Some(format!("more than {MAX_HEADER_LINES} header lines")));
            }
            Ok(SensorLine::Card(c)) => return self.cards.push(c),
            Ok(SensorLine::Setting { line }) => return self.settings.push(line),
            Ok(SensorLine::Ready) => {
                self.ready = true;
                return;
            }
            Ok(SensorLine::Error { message }) => return self.stop(Some(message)),
            Ok(SensorLine::Unknown) => return,
            Ok(SensorLine::Sample(r)) => r.plausible(),
            // A garbled line replaces the last sample: keeping the old one would hide the damage.
            Err(_) => Reading::default(),
        };
        if !self.ready {
            return;
        }
        let sample = to_sample(t_ms, &reading);
        if sample.hotspot_c.is_some() {
            self.hotspot_at_ms = Some(t_ms);
        }
        self.fastest_driver_ms = [self.fastest_driver_ms, sample.driver_rate_ms]
            .into_iter()
            .flatten()
            .min();
        self.latest = Some(sample);
        self.arrivals_ms.push_back(t_ms);
        if self.arrivals_ms.len() > KEPT_ARRIVALS {
            self.arrivals_ms.pop_front();
        }
    }

    /// The one card the profile names, provided the rig can guard it.
    fn pick_card(&self, profile: &Profile) -> Result<CardLine, String> {
        let matching: Vec<&CardLine> = self
            .cards
            .iter()
            .filter(|c| {
                c.vendor.eq_ignore_ascii_case(profile.vendor.trim())
                    && c.device.eq_ignore_ascii_case(profile.device.trim())
            })
            .collect();
        let place = if self.ready {
            "from the sensor helper".to_string()
        } else {
            format!("from the sensor helper ({})", self.stop_message())
        };
        card::require_one_match(matching.len(), profile, &place)?;
        if !self.ready {
            return Err(self.stop_message());
        }
        let card = matching[0];
        for needed in NEEDED_SENSORS {
            if !card.supports.iter().any(|s| s == needed) {
                return Err(format!(
                    "the sensor helper cannot read {needed} on this card; refusing"
                ));
            }
        }
        Ok(card.clone())
    }

    fn sample(&self, now_ms: u64, stale_ms: u64) -> Sample {
        match &self.latest {
            Some(s) if now_ms.saturating_sub(s.t_ms) <= stale_ms => s.clone(),
            _ => to_sample(now_ms, &Reading::default()),
        }
    }

    /// Without a fresh hotspot the thermal stop cannot work.
    fn is_blind(&self, now_ms: u64, stale_ms: u64) -> bool {
        self.stopped
            || self
                .hotspot_at_ms
                .is_none_or(|t| now_ms.saturating_sub(t) > stale_ms)
    }

    fn refresh_ms(&self) -> Option<f64> {
        let gaps = self
            .arrivals_ms
            .iter()
            .zip(self.arrivals_ms.iter().skip(1))
            .map(|(a, b)| (b - a) as f64)
            .collect();
        crate::stats::median_f64(gaps)
    }

    fn stop_message(&self) -> String {
        match &self.error {
            Some(e) => format!("sensor helper stopped: {e}"),
            None => "sensor helper stopped without an error line".to_string(),
        }
    }
}

fn to_sample(t_ms: u64, r: &Reading) -> Sample {
    Sample {
        t_ms,
        sclk_mhz: r.sclk_mhz.map(|v| v.round() as u32),
        mclk_mhz: r.mclk_mhz.map(|v| v.round() as u32),
        power_w: r.power_w.map(|v| v as f32),
        hotspot_c: r.hotspot_c.map(|v| v as f32),
        edge_c: r.edge_c.map(|v| v as f32),
        mem_c: r.mem_c.map(|v| v as f32),
        busy_pct: r.busy_pct.map(|v| v.ceil() as u8),
        driver_rate_ms: r.driver_rate_ms.map(|v| v as u32),
    }
}

impl Feed {
    fn lock(&self) -> MutexGuard<'_, FeedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn update(&self, change: impl FnOnce(&mut FeedState)) {
        change(&mut self.lock());
        self.changed.notify_all();
    }

    /// Wait until `done` holds or the helper stops. False when neither happened by the deadline.
    fn wait_until(&self, deadline: Instant, done: impl Fn(&FeedState) -> bool) -> bool {
        let mut state = self.lock();
        loop {
            if done(&state) || state.stopped {
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            state = self
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

/// Owns the helper process and ends it on drop, so it never outlives the rig.
#[derive(Debug)]
struct Helper {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl Drop for Helper {
    fn drop(&mut self) {
        // A closed stdin asks the helper to stop its driver log and exit.
        drop(self.stdin.take());
        let started = Instant::now();
        while started.elapsed() < EXIT_GRACE {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        proc::kill_tree(&mut self.child);
        let _ = self.child.wait();
    }
}

fn start_helper(mut cmd: Command, feed: &Arc<Feed>, origin: Instant) -> Result<Helper, String> {
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
    proc::isolate(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "cannot start the sensor helper {}: {e}",
            cmd.get_program().to_string_lossy()
        )
    })?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let helper = Helper { child, stdin };
    let mut stdout = BufReader::new(stdout.ok_or("sensor helper has no stdout")?);
    let feed = feed.clone();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut error = None;
        while matches!((&mut stdout).take(MAX_LINE_BYTES).read_until(b'\n', &mut buf), Ok(n) if n > 0)
        {
            let t_ms = origin.elapsed().as_millis() as u64;
            if buf.len() as u64 == MAX_LINE_BYTES {
                error = Some(format!("a line of {MAX_LINE_BYTES} bytes or more"));
                break;
            }
            let line = String::from_utf8_lossy(&buf);
            feed.update(|s| s.apply(line.trim(), t_ms));
            buf.clear();
        }
        feed.update(|s| s.stop(error));
    });
    Ok(helper)
}

fn is_pci_id(id: &str) -> bool {
    id.trim()
        .strip_prefix("0x")
        .is_some_and(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

impl HelperCard {
    pub fn open(
        cmd: &SensorCmd,
        profile: &Profile,
        origin: Instant,
        sample_ms: u64,
    ) -> Result<Self, String> {
        let stale_ms = limits::sensor_stale_ms();
        if stale_ms < 2 * sample_ms {
            return Err(format!(
                "RIG_SENSOR_STALE_MS {stale_ms} is under two sample periods of {sample_ms} ms: every sample would read as stale"
            ));
        }
        if stale_ms > limits::MAX_SENSOR_STALE_MS {
            return Err(format!(
                "RIG_SENSOR_STALE_MS {stale_ms} is above {}: the thermal stop would be blind for too long",
                limits::MAX_SENSOR_STALE_MS
            ));
        }
        if stale_ms >= limits::steady_ms() {
            return Err(format!(
                "RIG_SENSOR_STALE_MS {stale_ms} must be below RIG_STEADY_MS {}: a dead helper could pass the idle gate",
                limits::steady_ms()
            ));
        }
        if !is_pci_id(&profile.vendor) || !is_pci_id(&profile.device) {
            return Err(format!(
                "profile vendor {} and device {} must look like 0x1002",
                profile.vendor, profile.device
            ));
        }

        let feed = Arc::new(Feed::default());
        let helper = start_helper(cmd.command(profile, sample_ms), &feed, origin)?;
        let limit = limits::sensor_start_limit();
        let deadline = Instant::now() + limit;
        let in_time = feed.wait_until(deadline, |s| s.ready);
        if !in_time {
            return Err(format!(
                "sensor helper printed no ready line within {}s",
                limit.as_secs_f64()
            ));
        }
        let (card, settings) = {
            let state = feed.lock();
            (state.pick_card(profile)?, state.settings.join("\n"))
        };
        if !feed.wait_until(deadline, |s| s.latest.is_some()) {
            return Err(format!(
                "sensor helper printed no sample within {}s",
                limit.as_secs_f64()
            ));
        }
        Ok(Self {
            card,
            settings,
            sample_ms,
            stale_ms,
            feed,
            _helper: helper,
        })
    }

    pub fn address(&self) -> &str {
        &self.card.address
    }

    pub fn power_source(&self) -> Option<&str> {
        self.card.power_source.as_deref()
    }

    /// The latest arrival with its own arrival time, or an empty sample once that is stale.
    pub fn sample(&self, now_ms: u64) -> Sample {
        self.feed.lock().sample(now_ms, self.stale_ms)
    }

    pub fn is_blind(&self, now_ms: u64) -> bool {
        self.feed.lock().is_blind(now_ms, self.stale_ms)
    }

    /// Wait for one more hotspot reading. False when none comes before a sample would be stale.
    pub fn still_reports(&self, now_ms: u64) -> bool {
        let deadline = Instant::now() + Duration::from_millis(self.stale_ms);
        let is_newer = |s: &FeedState| s.hotspot_at_ms.is_some_and(|t| t > now_ms);
        self.feed.wait_until(deadline, is_newer) && is_newer(&self.feed.lock())
    }

    pub fn stopped(&self) -> Option<String> {
        let state = self.feed.lock();
        state.stopped.then(|| state.stop_message())
    }

    pub fn check_profile(&self, profile: &Profile) -> Result<(), String> {
        card::check_lines(
            &self.settings,
            &profile.od_lines,
            "the sensor helper's settings",
        )
    }

    pub fn manifest_json(&self) -> serde_json::Value {
        let state = self.feed.lock();
        serde_json::json!({
            "source": "command",
            "pci_address": self.card.address,
            "vendor": self.card.vendor,
            "device": self.card.device,
            "subsystem_vendor": self.card.subsystem_vendor,
            "subsystem_device": self.card.subsystem_device,
            "vbios_version": self.card.vbios_version,
            "driver_version": self.card.driver_version,
            "power_source": self.card.power_source,
            "supports": self.card.supports,
            "settings": self.settings.lines().collect::<Vec<_>>(),
            "sample_ms_asked": self.sample_ms,
            "sample_ms_measured": state.refresh_ms(),
            "driver_rate_ms": state.fastest_driver_ms,
        })
    }

    pub fn print_settings(&self, profile_name: &str) {
        let state = self.feed.lock();
        println!("card: {}", self.card.address);
        println!("vendor/device: {} {}", self.card.vendor, self.card.device);
        println!("profile: {profile_name} matches");
        println!("vbios: {:?}", self.card.vbios_version);
        println!("driver: {:?}", self.card.driver_version);
        println!(
            "sample period: asked {} ms, measured {:?} ms",
            self.sample_ms,
            state.refresh_ms()
        );
        println!(
            "driver's own sample period: {:?} ms",
            state.fastest_driver_ms
        );
        println!("sensors: {}", self.card.supports.join(" "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOT_IDLE: &str = r#"{"kind":"sample","sclk_mhz":500,"hotspot_c":40,"busy_pct":0}"#;

    fn ready_feed() -> FeedState {
        let mut s = FeedState::default();
        s.apply(r#"{"kind":"ready"}"#, 0);
        s
    }

    #[test]
    fn a_sample_turns_stale() {
        let mut s = ready_feed();
        s.apply(HOT_IDLE, 100);
        assert_eq!(s.sample(1100, 1000).hotspot_c, Some(40.0));
        assert_eq!(s.sample(1100, 1000).t_ms, 100);
        assert_eq!(s.sample(1101, 1000).hotspot_c, None);
        assert_eq!(s.sample(1101, 1000).busy_pct, None);
        assert!(!s.is_blind(1100, 1000));
        assert!(s.is_blind(1101, 1000));
    }

    #[test]
    fn garbage_replaces_the_last_sample_and_blinds() {
        let mut s = ready_feed();
        s.apply(HOT_IDLE, 100);
        s.apply("{broken", 110);
        assert_eq!(
            s.sample(110, 1000).hotspot_c,
            None,
            "at once, not when stale"
        );
        for t in 2..=200 {
            s.apply("{broken", 100 + t * 10);
        }
        assert_eq!(s.sample(2100, 1000).hotspot_c, None);
        assert!(s.is_blind(2100, 1000), "lines arrive, but no hotspot does");
    }

    #[test]
    fn a_broken_contract_stops_the_source() {
        for (line, message) in [
            (
                r#"{"kind":"error","message":"page is broken"}"#,
                "sensor helper stopped: page is broken",
            ),
            (
                r#"{"kind":"setting","line":"tuning: changed"}"#,
                "card or setting line after ready: {\"kind\":\"setting\",\"line\":\"tuning: changed\"}",
            ),
        ] {
            let mut s = ready_feed();
            s.apply(HOT_IDLE, 100);
            assert!(!s.is_blind(100, 1000));
            s.apply(line, 110);
            s.apply(HOT_IDLE, 120);
            assert!(s.stopped && s.is_blind(120, 1000), "{line}");
            assert_eq!(s.latest.as_ref().map(|l| l.t_ms), Some(100), "{line}");
            assert!(s.stop_message().contains(message), "{}", s.stop_message());
        }
    }

    #[test]
    fn header_lines_are_limited() {
        let mut s = FeedState::default();
        for _ in 0..MAX_HEADER_LINES {
            s.apply(r#"{"kind":"setting","line":"x"}"#, 0);
        }
        assert!(!s.stopped);
        s.apply(r#"{"kind":"setting","line":"x"}"#, 0);
        assert!(s.stopped);
        assert_eq!(s.settings.len(), MAX_HEADER_LINES);
    }

    #[test]
    fn samples_before_ready_do_not_count() {
        let mut s = FeedState::default();
        s.apply(HOT_IDLE, 5);
        assert!(s.latest.is_none());
    }

    #[test]
    fn refresh_is_the_median_gap() {
        let mut s = ready_feed();
        assert_eq!(s.refresh_ms(), None);
        for t in [0, 10, 20, 31, 41] {
            s.apply(HOT_IDLE, t);
        }
        assert_eq!(s.refresh_ms(), Some(10.0));
    }

    #[test]
    fn half_a_percent_over_the_limit_is_not_idle() {
        let mut s = ready_feed();
        s.apply(
            r#"{"kind":"sample","sclk_mhz":500,"hotspot_c":40,"busy_pct":5.5}"#,
            0,
        );
        assert!(!card::IdleGate::default().passes(&s.sample(0, 1000), 0));
    }

    #[test]
    fn pci_ids() {
        assert!(is_pci_id("0x744c"));
        for bad in ["744c", "0x", "0x1002; rm", ""] {
            assert!(!is_pci_id(bad), "{bad:?}");
        }
    }
}
