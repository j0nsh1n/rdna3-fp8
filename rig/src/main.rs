mod card;
mod child;
mod events;
mod faults;
mod limits;
mod proc;
mod report;
mod sampler;
mod sensor_cmd;
mod sensor_lines;
mod spec;
mod stats;

use card::{Card, CardSource};
use faults::FaultWatch;
use report::RepeatRecord;
use spec::Profile;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const HELP: &str = "\
rig - measure a GPU test program on the RX 7900 XT

Usage:
  rig run <spec.json> [--out DIR] [--repeats N] [--profile FILE]
  rig check <profile.json>
  rig --help

run wraps the spec's program for at least 3 fresh runs, records clock,
power and temperature during each timed window, voids runs that overheat,
stops on driver faults, and writes a run folder with manifest.json,
repeat-<i>.json, stdout-<i>.txt, stderr-<i>.txt, summary.json and
summary.md.
  --out DIR       run folder (default build/rig-runs/<UTC time>-<spec name>)
  --repeats N     good runs wanted, at least 3 (default: from the spec)
  --profile FILE  use this profile instead of the one the spec names

check only verifies the card and profile (wrong card or settings are
refused) and prints the card's state. It starts no test program and writes
no run folder.

On Linux the card is read from sysfs and driver faults from the kernel
journal. On Windows, and on Linux when RIG_SENSOR_CMD is set, the card is
read through a sensor helper and faults from the Windows event log.

Environment:
  RIG_SAMPLE_MS    sample period in ms (default: the spec's sample_ms,
                   else 10)
  RIG_STEADY_MS    idle/cool hold time in ms (default 2000)
  RIG_WAIT_LIMIT_S give up waiting for idle/cool after this many seconds
                   (default 600)
 without a sensor helper:
  RIG_SYSFS_ROOT   sysfs root (default /); tests point it at a fake tree
  RIG_JOURNAL_CMD  fault journal command via sh -c
                   (default: journalctl -k -b -o short-monotonic --no-pager)
 with a sensor helper (commands run via powershell.exe, on Linux via sh -c):
  RIG_SENSOR_CMD   sensor helper command (default: rig-sensors.exe next to
                   rig.exe on Windows, none on Linux)
  RIG_EVENTLOG_CMD command that prints the event records as XML
                   (default: wevtutil on the System log)
  RIG_SENSOR_STALE_MS
                   a sample older than this counts as missing (default 1000)
  RIG_EVENT_SETTLE_MS
                   wait for late event records after a failed, void or last
                   repeat (default 3000)

Exit codes:
  0  ok
  1  usage or internal error
  2  refused before start (wrong card/settings, no idle/cool, or the
     journal, event log or sensor helper cannot be read)
  3  results written but a metric has too much spread or too few repeats
  4  child failed (non-zero exit, timeout, or a bad/missing metric)
  6  too many void repeats (3)
  11 driver fault or reset seen, or the fault journal or event log shrank
     or was cleared
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Ok,
    UsageOrInternal,
    Refused,
    ResultsBad,
    ChildFailed,
    TooManyVoids,
    DriverFault,
}

fn exit_code(outcome: Outcome) -> i32 {
    match outcome {
        Outcome::Ok => 0,
        Outcome::UsageOrInternal => 1,
        Outcome::Refused => 2,
        Outcome::ResultsBad => 3,
        Outcome::ChildFailed => 4,
        Outcome::TooManyVoids => 6,
        Outcome::DriverFault => 11,
    }
}

enum Cli {
    Help,
    Run {
        spec_path: PathBuf,
        out: Option<PathBuf>,
        repeats: Option<u32>,
        profile: Option<PathBuf>,
    },
    Check {
        profile_path: PathBuf,
    },
}

fn parse_cli(args: &[String]) -> Result<Cli, String> {
    if args.is_empty() {
        return Err("no arguments".to_string());
    }
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return Ok(Cli::Help);
    }
    match args[0].as_str() {
        "run" => {
            let mut spec_path: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut repeats: Option<u32> = None;
            let mut profile: Option<PathBuf> = None;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if a == "--out" {
                    i += 1;
                    let v = args.get(i).ok_or("--out needs a directory")?;
                    out = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--out=") {
                    out = Some(PathBuf::from(v));
                } else if a == "--repeats" {
                    i += 1;
                    let v = args.get(i).ok_or("--repeats needs a number")?;
                    repeats = Some(
                        v.parse::<u32>()
                            .map_err(|_| format!("bad --repeats value {v}"))?,
                    );
                } else if let Some(v) = a.strip_prefix("--repeats=") {
                    repeats = Some(
                        v.parse::<u32>()
                            .map_err(|_| format!("bad --repeats value {v}"))?,
                    );
                } else if a == "--profile" {
                    i += 1;
                    let v = args.get(i).ok_or("--profile needs a file")?;
                    profile = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--profile=") {
                    profile = Some(PathBuf::from(v));
                } else if a.starts_with('-') {
                    return Err(format!("unknown flag {a}"));
                } else if spec_path.is_none() {
                    spec_path = Some(PathBuf::from(a));
                } else {
                    return Err(format!("unexpected argument {a}"));
                }
                i += 1;
            }
            let spec_path = spec_path.ok_or("run needs a spec file")?;
            Ok(Cli::Run {
                spec_path,
                out,
                repeats,
                profile,
            })
        }
        "check" => {
            if args.len() != 2 || args[1].starts_with('-') {
                return Err("check needs exactly one profile file".to_string());
            }
            Ok(Cli::Check {
                profile_path: PathBuf::from(&args[1]),
            })
        }
        other => Err(format!("unknown command {other}")),
    }
}

fn git_head_and_dirty() -> (Option<String>, Option<bool>) {
    let head = proc::run_external("git", &["rev-parse", "HEAD"]);
    let dirty = proc::run_external("git", &["status", "--porcelain"]).map(|s| !s.is_empty());
    (head, dirty)
}

fn wait_idle_cool(card: &Card, origin: Instant) -> Result<(), String> {
    let limit = limits::wait_limit();
    let steady_ms = limits::steady_ms();
    let started = Instant::now();
    let mut gate = card::IdleGate::default();
    loop {
        let t_ms = origin.elapsed().as_millis() as u64;
        let sample = card.sample(t_ms);
        if gate.passes(&sample, steady_ms) {
            return Ok(());
        }
        if let Some(e) = card.source_stopped() {
            return Err(e);
        }
        if started.elapsed() >= limit {
            return Err(format!(
                "card not idle and cool after {}s (busy {:?}, mean {:.1?} %, hotspot {:?}); refusing",
                started.elapsed().as_secs(),
                sample.busy_pct,
                gate.mean_busy_pct(),
                sample.hotspot_c
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn build_manifest(
    spec: &spec::TestSpec,
    profile: &Profile,
    card: &Card,
    faults: &FaultWatch,
    start: SystemTime,
    end: SystemTime,
) -> serde_json::Value {
    let (git_head, git_dirty) = git_head_and_dirty();
    let mut manifest = serde_json::json!({
        "spec": spec,
        "profile": profile,
        "argv0": spec.argv.first().cloned().unwrap_or_default(),
        "argv0_sha256": spec.argv.first().and_then(|a| proc::program_sha256(a)),
        "uname_r": proc::kernel_release(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "card": card.manifest_json(),
        "fault_baseline": faults.baseline(),
        "start_utc": report::format_iso(start),
        "end_utc": report::format_iso(end),
    });
    if let Some((before, after)) = faults.link_errors() {
        manifest["link_errors"] = serde_json::json!({"before": before, "after": after});
    }
    if spec.sample_ms.is_some() {
        manifest["sample_ms"] = limits::sample_ms(spec.sample_ms).into();
    }
    if let Some(version) = proc::os_version() {
        manifest["os_version"] = version.into();
    }
    manifest
}

#[allow(clippy::too_many_arguments)]
fn write_summary_and_manifest(
    dir: &Path,
    spec: &spec::TestSpec,
    profile: &Profile,
    card: &Card,
    records: &[RepeatRecord],
    faults: &FaultWatch,
    start: SystemTime,
    with_summary: bool,
    outcome: Option<&str>,
    repeats_target: usize,
) -> Result<Vec<stats::MetricSummary>, String> {
    let ok_maps: Vec<&BTreeMap<String, f64>> = records
        .iter()
        .filter(|r| r.is_ok())
        .map(|r| &r.metrics)
        .collect();
    let summaries = stats::summarize_metrics(spec, &ok_maps);
    let void_count = records.iter().filter(|r| r.is_void()).count();
    if with_summary {
        let window = report::pooled_window_stats(records);
        // None = run completed: ok only when every metric verdict is Ok.
        // Stopped-early callers pass their outcome explicitly.
        let outcome_str = outcome.unwrap_or_else(|| {
            if summaries.iter().all(|s| s.verdict == stats::Verdict::Ok) {
                "ok"
            } else {
                "results_bad"
            }
        });
        let repeats_ok = records.iter().filter(|r| r.is_ok()).count();
        report::write_summary(
            dir,
            spec,
            &profile.name,
            &summaries,
            &window,
            void_count,
            outcome_str,
            repeats_target,
            repeats_ok,
        )?;
    }
    let manifest = build_manifest(spec, profile, card, faults, start, SystemTime::now());
    report::write_json(&dir.join("manifest.json"), &manifest)?;
    Ok(summaries)
}

fn cmd_check(profile_path: &Path) -> Outcome {
    let profile = match spec::load_profile(profile_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rig check: {e}");
            return Outcome::UsageOrInternal;
        }
    };
    let source = CardSource::from_env();
    if let Err(e) = source.check_power_cap(&profile) {
        eprintln!("rig check: {}: {e}", profile_path.display());
        return Outcome::UsageOrInternal;
    }
    let origin = Instant::now();
    let found = match source.open(&profile, origin, limits::sample_ms(None)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rig check: refused: {e}");
            return Outcome::Refused;
        }
    };
    if let Err(e) = found.check_profile(&profile) {
        eprintln!("rig check: refused: {e}");
        return Outcome::Refused;
    }
    let faults = match FaultWatch::start(&found) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rig check: refused: {e}");
            return Outcome::Refused;
        }
    };
    if let Err(e) = wait_idle_cool(&found, origin) {
        eprintln!("rig check: refused: {e}");
        return Outcome::Refused;
    }
    let sample = found.sample(origin.elapsed().as_millis() as u64);
    found.print_settings(&profile.name);
    println!("faults so far: {}", faults.baseline());
    if let Some((_, link_errors)) = faults.link_errors() {
        println!("corrected PCIe errors so far: {link_errors}");
    }
    println!("busy_pct: {:?}", sample.busy_pct);
    println!("sclk_mhz: {:?}", sample.sclk_mhz);
    println!("mclk_mhz: {:?}", sample.mclk_mhz);
    println!("power_w ({:?}): {:?}", found.power_source(), sample.power_w);
    println!("hotspot_c: {:?}", sample.hotspot_c);
    println!("edge_c: {:?}", sample.edge_c);
    println!("mem_c: {:?}", sample.mem_c);
    Outcome::Ok
}

fn cmd_run(
    spec_path: &Path,
    out_arg: Option<PathBuf>,
    repeats_cli: Option<u32>,
    profile_arg: Option<PathBuf>,
) -> Outcome {
    let loaded = match spec::load_spec(spec_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rig run: {e}");
            return Outcome::UsageOrInternal;
        }
    };
    let target = match spec::effective_repeats(&loaded, repeats_cli) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("rig run: {e}");
            return Outcome::UsageOrInternal;
        }
    };
    let profile_path = profile_arg.unwrap_or_else(|| PathBuf::from(&loaded.profile));
    let profile = match spec::load_profile(&profile_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rig run: {e}");
            return Outcome::UsageOrInternal;
        }
    };
    let source = CardSource::from_env();
    if let Err(e) = source.check_power_cap(&profile) {
        eprintln!("rig run: {}: {e}", profile_path.display());
        return Outcome::UsageOrInternal;
    }
    let origin = Instant::now();
    let sample_ms = limits::sample_ms(loaded.sample_ms);
    let found = match source.open(&profile, origin, sample_ms) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rig run: refused: {e}");
            return Outcome::Refused;
        }
    };
    if let Err(e) = found.check_profile(&profile) {
        eprintln!("rig run: refused: {e}");
        return Outcome::Refused;
    }
    let mut faults = match FaultWatch::start(&found) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rig run: refused: {e}");
            return Outcome::Refused;
        }
    };
    if let Err(e) = wait_idle_cool(&found, origin) {
        eprintln!("rig run: refused: {e}");
        return Outcome::Refused;
    }
    let start_time = SystemTime::now();
    let dir = out_arg.unwrap_or_else(|| report::default_out_dir(&loaded.name, start_time));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("rig run: cannot create {}: {e}", dir.display());
        return Outcome::UsageOrInternal;
    }

    let mut records: Vec<RepeatRecord> = Vec::new();
    let mut ok_count: u32 = 0;
    let mut void_count: usize = 0;
    let sample_interval = found.poll_interval(sample_ms);

    while ok_count < target {
        if !records.is_empty() {
            if let Err(e) = wait_idle_cool(&found, origin) {
                eprintln!("rig run: refused between repeats: {e}");
                if let Err(e) = write_summary_and_manifest(
                    &dir,
                    &loaded,
                    &profile,
                    &found,
                    &records,
                    &faults,
                    start_time,
                    true,
                    Some("refused"),
                    target as usize,
                ) {
                    eprintln!("rig run: {e}");
                    return Outcome::UsageOrInternal;
                }
                return Outcome::Refused;
            }
        }
        let index = records.len() + 1;
        let stderr_path = dir.join(format!("stderr-{index}.txt"));
        let sampler_handle = sampler::SamplerHandle::start(found.clone(), origin, sample_interval);
        let timeout = Duration::from_secs(loaded.timeout_s);
        let raw = child::run_child(&loaded.argv, &stderr_path, origin, timeout, &sampler_handle);
        let child_ended_ms = origin.elapsed().as_millis() as u64;
        let samples = sampler_handle.stop();
        let raw = match raw {
            Ok(r) => r,
            Err(e) => {
                let record = RepeatRecord::new(
                    index,
                    report::RepeatStatus::Failed { reason: e.clone() },
                    BTreeMap::new(),
                    None,
                    None,
                    samples,
                );
                if let Err(e) = report::write_repeat(&dir, &record) {
                    eprintln!("rig run: {e}");
                    return Outcome::UsageOrInternal;
                }
                let stdout_path = dir.join(format!("stdout-{index}.txt"));
                if let Err(e) = std::fs::write(&stdout_path, "") {
                    eprintln!("rig run: cannot write {}: {e}", stdout_path.display());
                    return Outcome::UsageOrInternal;
                }
                records.push(record);
                eprintln!("rig run: repeat {index} failed: {e}");
                if let Err(e) = write_summary_and_manifest(
                    &dir,
                    &loaded,
                    &profile,
                    &found,
                    &records,
                    &faults,
                    start_time,
                    true,
                    Some("child_failed"),
                    target as usize,
                ) {
                    eprintln!("rig run: {e}");
                    return Outcome::UsageOrInternal;
                }
                return Outcome::ChildFailed;
            }
        };
        let stdout_text = raw
            .lines
            .iter()
            .map(|(_, l)| format!("{l}\n"))
            .collect::<String>();
        let stdout_path = dir.join(format!("stdout-{index}.txt"));
        if let Err(e) = std::fs::write(&stdout_path, stdout_text) {
            eprintln!("rig run: cannot write {}: {e}", stdout_path.display());
            return Outcome::UsageOrInternal;
        }
        if !stderr_path.exists() {
            if let Err(e) = std::fs::write(&stderr_path, "") {
                eprintln!("rig run: cannot write {}: {e}", stderr_path.display());
                return Outcome::UsageOrInternal;
            }
        }
        let parsed = child::parse_lines(&raw.lines, &loaded.metrics);
        let any_thermal = samples
            .iter()
            .filter_map(|s| s.hotspot_c)
            .any(|h| h >= limits::THERMAL_STOP_C);
        // A spec names a period only when faster sensor reads would change its result.
        let fastest_driver_ms = loaded
            .sample_ms
            .and_then(|_| samples.iter().filter_map(|s| s.driver_rate_ms).min());
        let clocks = parsed
            .window
            .map(|w| stats::compute_window_stats(&samples, Some(w)));
        let status = if raw.stopped == Some(child::Stop::TimedOut) {
            report::RepeatStatus::Failed {
                reason: format!("child timed out after {}s", loaded.timeout_s),
            }
        } else if raw.stopped == Some(child::Stop::Thermal) || any_thermal {
            report::RepeatStatus::Void {
                reason: format!(
                    "hotspot reached {} C (thermal stop {})",
                    samples
                        .iter()
                        .filter_map(|s| s.hotspot_c)
                        .reduce(f32::max)
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "?".to_string()),
                    limits::THERMAL_STOP_C as i32
                ),
            }
        } else if raw.stopped == Some(child::Stop::SensorsLost) {
            report::RepeatStatus::Void {
                reason: "sensor source stopped".to_string(),
            }
        } else if raw.status_code != Some(0) {
            report::RepeatStatus::Failed {
                reason: format!(
                    "child exited with status {}",
                    proc::describe_exit(raw.status_code)
                ),
            }
        } else if let Some(reason) = &parsed.marks_error {
            report::RepeatStatus::Void {
                reason: reason.clone(),
            }
        } else if let Some(reason) = &parsed.metric_error {
            report::RepeatStatus::Failed {
                reason: reason.clone(),
            }
        } else if !found.still_reports(child_ended_ms) {
            report::RepeatStatus::Void {
                reason: "sensor source stopped before the repeat ended".to_string(),
            }
        } else if clocks.as_ref().map(|c| c.count).unwrap_or(0) == 0 {
            report::RepeatStatus::Void {
                reason: "no samples inside the timed window".to_string(),
            }
        } else if clocks.as_ref().and_then(|c| c.sclk_median).is_none() {
            report::RepeatStatus::Void {
                reason: "no usable sclk samples inside the timed window".to_string(),
            }
        } else if let Some(rate) = fastest_driver_ms.filter(|r| u64::from(*r) < sample_ms) {
            report::RepeatStatus::Void {
                reason: format!(
                    "the driver sampled every {rate} ms, faster than the {sample_ms} ms the test needs: close other sensor tools"
                ),
            }
        } else {
            report::RepeatStatus::Ok
        };
        let is_ok = matches!(status, report::RepeatStatus::Ok);
        let is_void = matches!(status, report::RepeatStatus::Void { .. });
        let is_failed = matches!(status, report::RepeatStatus::Failed { .. });
        let record = RepeatRecord::new(
            index,
            status,
            parsed.metrics,
            parsed.window,
            clocks,
            samples,
        );
        if let Err(e) = report::write_repeat(&dir, &record) {
            eprintln!("rig run: {e}");
            return Outcome::UsageOrInternal;
        }
        records.push(record);

        // Recount faults after every repeat; a source that cannot be read
        // means we cannot prove there was no fault.
        if !is_ok || ok_count + 1 == target {
            faults.settle();
        }
        let fault_stop = faults.recount(index);
        if let Some(msg) = fault_stop {
            eprintln!("rig run: {msg}");
            if let Err(e) = write_summary_and_manifest(
                &dir,
                &loaded,
                &profile,
                &found,
                &records,
                &faults,
                start_time,
                false,
                None,
                target as usize,
            ) {
                eprintln!("rig run: {e}");
                return Outcome::UsageOrInternal;
            }
            return Outcome::DriverFault;
        }

        if is_failed {
            eprintln!("rig run: repeat {index} failed");
            if let Err(e) = write_summary_and_manifest(
                &dir,
                &loaded,
                &profile,
                &found,
                &records,
                &faults,
                start_time,
                true,
                Some("child_failed"),
                target as usize,
            ) {
                eprintln!("rig run: {e}");
                return Outcome::UsageOrInternal;
            }
            return Outcome::ChildFailed;
        }
        if is_void {
            void_count += 1;
            if void_count >= limits::MAX_VOIDS {
                eprintln!("rig run: too many void repeats ({void_count})");
                if let Err(e) = write_summary_and_manifest(
                    &dir,
                    &loaded,
                    &profile,
                    &found,
                    &records,
                    &faults,
                    start_time,
                    true,
                    Some("too_many_voids"),
                    target as usize,
                ) {
                    eprintln!("rig run: {e}");
                    return Outcome::UsageOrInternal;
                }
                return Outcome::TooManyVoids;
            }
        }
        if is_ok {
            ok_count += 1;
        }
    }

    let summaries = match write_summary_and_manifest(
        &dir,
        &loaded,
        &profile,
        &found,
        &records,
        &faults,
        start_time,
        true,
        None,
        target as usize,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rig run: {e}");
            return Outcome::UsageOrInternal;
        }
    };
    print_summary(&loaded, &summaries, &records);
    if let Some((before, after)) = faults.link_errors().filter(|(b, a)| a > b) {
        println!("corrected PCIe errors during the run: {}", after - before);
    }
    if summaries.iter().all(|s| s.verdict == stats::Verdict::Ok) {
        Outcome::Ok
    } else {
        Outcome::ResultsBad
    }
}

fn print_summary(
    spec: &spec::TestSpec,
    summaries: &[stats::MetricSummary],
    records: &[RepeatRecord],
) {
    println!("# {}", spec.name);
    for s in summaries {
        let verdict = match s.verdict {
            stats::Verdict::Ok => "Ok",
            stats::Verdict::Spread => "Spread",
            stats::Verdict::TooFew => "TooFew",
        };
        println!(
            "{}: median {:?} spread {:?} n={} verdict {}",
            s.name, s.median, s.spread_pct, s.n, verdict
        );
    }
    let voids = records.iter().filter(|r| r.is_void()).count();
    println!("voids: {voids}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let outcome = match parse_cli(&args) {
        Ok(Cli::Help) => {
            print!("{HELP}");
            Outcome::Ok
        }
        Ok(Cli::Run {
            spec_path,
            out,
            repeats,
            profile,
        }) => cmd_run(&spec_path, out, repeats, profile),
        Ok(Cli::Check { profile_path }) => cmd_check(&profile_path),
        Err(e) => {
            eprintln!("rig: {e}\n\n{HELP}");
            Outcome::UsageOrInternal
        }
    };
    std::process::exit(exit_code(outcome));
}
