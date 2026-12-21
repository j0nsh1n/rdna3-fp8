mod card;
mod child;
mod faults;
mod limits;
mod report;
mod sampler;
mod spec;
mod stats;

use card::CardInfo;
use report::RepeatRecord;
use spec::Profile;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const HELP: &str = "\
rig - measure a GPU test program on the RX 7900 XT

Usage:
  rig run <spec.json> [--out DIR] [--repeats N]
  rig check <profile.json>
  rig --help

run wraps the spec's program for at least 3 fresh runs, records clock,
power and temperature from sysfs during each timed window, voids runs
that overheat, stops on driver faults, and writes a run folder with
manifest.json, repeat-<i>.json, stdout-<i>.txt, stderr-<i>.txt,
summary.json and summary.md.

check only verifies the card and profile (wrong card or settings are
refused) and prints the card's state. It spawns no child and writes
no run folder.

Environment:
  RIG_SYSFS_ROOT   sysfs root (default /); tests point it at a fake tree
  RIG_JOURNAL_CMD  fault journal command via sh -c
                   (default: journalctl -k -b -o short-monotonic --no-pager)
  RIG_SAMPLE_MS    sampler period in ms (default 10)
  RIG_STEADY_MS    idle/cool hold time in ms (default 2000)
  RIG_WAIT_LIMIT_S give up waiting for idle/cool after this many seconds
                   (default 600)

Exit codes:
  0  ok
  1  usage or internal error
  2  refused before start (wrong card/settings, no idle/cool, journal down)
  3  results written but a metric has too much spread or too few repeats
  4  child failed (non-zero exit, timeout, or a bad/missing metric)
  6  too many void repeats (3)
  11 driver fault or reset seen, or the fault journal shrank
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

fn run_external(prog: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn argv0_sha256(argv0: &str) -> Option<String> {
    let text = run_external("sha256sum", &[argv0])?;
    text.split_whitespace().next().map(|s| s.to_string())
}

fn git_head_and_dirty() -> (Option<String>, Option<bool>) {
    let head = run_external("git", &["rev-parse", "HEAD"]);
    let dirty = run_external("git", &["status", "--porcelain"]).map(|s| !s.is_empty());
    (head, dirty)
}

fn wait_idle_cool(card: &CardInfo, origin: Instant) -> Result<(), String> {
    let limit = limits::wait_limit();
    let steady = limits::steady();
    let started = Instant::now();
    let mut since: Option<Instant> = None;
    loop {
        let t_ms = origin.elapsed().as_millis() as u64;
        let sample = card.sample(t_ms);
        if card::is_idle_cool(&sample) {
            let start = *since.get_or_insert_with(Instant::now);
            if start.elapsed() >= steady {
                return Ok(());
            }
        } else {
            since = None;
        }
        if started.elapsed() >= limit {
            return Err(format!(
                "card not idle and cool after {}s (busy {:?}, hotspot {:?}); refusing",
                started.elapsed().as_secs(),
                sample.busy_pct,
                sample.hotspot_c
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn build_manifest(
    spec: &spec::TestSpec,
    profile: &Profile,
    card: &CardInfo,
    fault_baseline: usize,
    start: SystemTime,
    end: SystemTime,
) -> serde_json::Value {
    let (git_head, git_dirty) = git_head_and_dirty();
    serde_json::json!({
        "spec": spec,
        "profile": profile,
        "argv0": spec.argv.first().cloned().unwrap_or_default(),
        "argv0_sha256": spec.argv.first().and_then(|a| argv0_sha256(a)),
        "uname_r": run_external("uname", &["-r"]),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "card": {
            "pci_address": card.pci_address,
            "vendor": card.vendor,
            "device": card.device,
            "subsystem_vendor": card.subsystem_vendor,
            "subsystem_device": card.subsystem_device,
            "vbios_version": card.vbios_version,
            "pp_od_clk_voltage": card.od_text,
            "power1_cap": card.power_cap(),
            "power1_cap_raw": card.power_cap_raw,
            "power_source": card.power_source,
        },
        "fault_baseline": fault_baseline,
        "start_utc": report::format_iso(start),
        "end_utc": report::format_iso(end),
    })
}

#[allow(clippy::too_many_arguments)]
fn write_summary_and_manifest(
    dir: &Path,
    spec: &spec::TestSpec,
    profile: &Profile,
    card: &CardInfo,
    records: &[RepeatRecord],
    fault_baseline: usize,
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
    let manifest = build_manifest(
        spec,
        profile,
        card,
        fault_baseline,
        start,
        SystemTime::now(),
    );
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
    let root = card::sysfs_root();
    let found = match card::find_card(&root, &profile) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rig check: refused: {e}");
            return Outcome::Refused;
        }
    };
    if let Err(e) = card::check_profile(&found, &profile) {
        eprintln!("rig check: refused: {e}");
        return Outcome::Refused;
    }
    let journal = faults::journal_cmd();
    let baseline = match faults::count_faults(&found.pci_address, &journal) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("rig check: refused: {e}");
            return Outcome::Refused;
        }
    };
    let origin = Instant::now();
    if let Err(e) = wait_idle_cool(&found, origin) {
        eprintln!("rig check: refused: {e}");
        return Outcome::Refused;
    }
    let sample = found.sample(origin.elapsed().as_millis() as u64);
    println!("card: {}", found.pci_address);
    println!("vendor/device: {} {}", found.vendor, found.device);
    println!("profile: {} matches", profile.name);
    println!("power1_cap: {:?}", found.power_cap());
    println!("faults so far: {baseline}");
    println!("busy_pct: {:?}", sample.busy_pct);
    println!("sclk_mhz: {:?}", sample.sclk_mhz);
    println!("mclk_mhz: {:?}", sample.mclk_mhz);
    println!("power_w ({:?}): {:?}", found.power_source, sample.power_w);
    println!("hotspot_c: {:?}", sample.hotspot_c);
    println!("edge_c: {:?}", sample.edge_c);
    println!("mem_c: {:?}", sample.mem_c);
    Outcome::Ok
}

fn cmd_run(spec_path: &Path, out_arg: Option<PathBuf>, repeats_cli: Option<u32>) -> Outcome {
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
    let profile_path = PathBuf::from(&loaded.profile);
    let profile = match spec::load_profile(&profile_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rig run: {e}");
            return Outcome::UsageOrInternal;
        }
    };
    let root = card::sysfs_root();
    let found = match card::find_card(&root, &profile) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rig run: refused: {e}");
            return Outcome::Refused;
        }
    };
    if let Err(e) = card::check_profile(&found, &profile) {
        eprintln!("rig run: refused: {e}");
        return Outcome::Refused;
    }
    let journal = faults::journal_cmd();
    let baseline = match faults::count_faults(&found.pci_address, &journal) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("rig run: refused: {e}");
            return Outcome::Refused;
        }
    };
    let origin = Instant::now();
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
    let sample_interval = Duration::from_millis(limits::sample_ms());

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
                    baseline,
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
                    baseline,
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
        let clocks = parsed
            .window
            .map(|w| stats::compute_window_stats(&samples, Some(w)));
        let status = if raw.timed_out {
            report::RepeatStatus::Failed {
                reason: format!("child timed out after {}s", loaded.timeout_s),
            }
        } else if raw.thermal_killed || any_thermal {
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
        } else if raw.status_code != Some(0) {
            report::RepeatStatus::Failed {
                reason: format!("child exited with status {:?}", raw.status_code),
            }
        } else if let Some(reason) = &parsed.marks_error {
            report::RepeatStatus::Void {
                reason: reason.clone(),
            }
        } else if let Some(reason) = &parsed.metric_error {
            report::RepeatStatus::Failed {
                reason: reason.clone(),
            }
        } else if clocks.as_ref().map(|c| c.count).unwrap_or(0) == 0 {
            report::RepeatStatus::Void {
                reason: "no samples inside the timed window".to_string(),
            }
        } else if clocks.as_ref().and_then(|c| c.sclk_median).is_none() {
            report::RepeatStatus::Void {
                reason: "no usable sclk samples inside the timed window".to_string(),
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

        // Recount faults after every repeat; a failed journal here means
        // we cannot prove there was no fault.
        let recount = faults::count_faults(&found.pci_address, &journal);
        let fault_stop: Option<String> = match recount {
            Err(e) => Some(format!(
                "driver fault check failed after repeat {index}: {e}"
            )),
            Ok(n) if n > baseline => Some(format!(
                "driver fault seen after repeat {index} ({n} vs baseline {baseline})"
            )),
            Ok(n) if n < baseline => Some("journal shrank; cannot prove no fault".to_string()),
            Ok(_) => None,
        };
        if let Some(msg) = fault_stop {
            eprintln!("rig run: {msg}");
            if let Err(e) = write_summary_and_manifest(
                &dir,
                &loaded,
                &profile,
                &found,
                &records,
                baseline,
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
                baseline,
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
                    baseline,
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
        baseline,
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
        }) => cmd_run(&spec_path, out, repeats),
        Ok(Cli::Check { profile_path }) => cmd_check(&profile_path),
        Err(e) => {
            eprintln!("rig: {e}\n\n{HELP}");
            Outcome::UsageOrInternal
        }
    };
    std::process::exit(exit_code(outcome));
}
