use crate::proc;
use crate::sampler::SamplerHandle;
use crate::spec::MetricSpec;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// How long to wait for the end of the child's output after killing it.
const PIPE_GRACE: Duration = Duration::from_secs(2);

#[derive(Debug, Default)]
pub struct RawChild {
    pub lines: Vec<(u64, String)>,
    pub status_code: Option<i32>,
    pub stopped: Option<Stop>,
}

/// Why the rig ended the child itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    TimedOut,
    Thermal,
    SensorsLost,
}

fn stop_wanted(sampler: &SamplerHandle, started: Instant, timeout: Duration) -> Option<Stop> {
    if sampler.thermal_hit.load(Ordering::SeqCst) {
        Some(Stop::Thermal)
    } else if sampler.sensors_lost.load(Ordering::SeqCst) {
        Some(Stop::SensorsLost)
    } else if started.elapsed() >= timeout {
        Some(Stop::TimedOut)
    } else {
        None
    }
}

pub fn run_child(
    argv: &[String],
    stderr_path: &std::path::Path,
    origin: Instant,
    timeout: Duration,
    sampler: &SamplerHandle,
) -> Result<RawChild, String> {
    let stderr_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(stderr_path)
        .map_err(|e| format!("cannot open {}: {e}", stderr_path.display()))?;
    let mut cmd = Command::new(&argv[0]);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr_file));
    proc::isolate(&mut cmd);
    if argv.len() > 1 {
        cmd.args(&argv[1..]);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("cannot spawn {}: {e}", argv[0]))?;
    let started = Instant::now();
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "child stdout missing".to_string())?;
    let (tx, rx) = mpsc::channel::<(u64, String)>();
    let reader = std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut buf = Vec::new();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    let t = origin.elapsed().as_millis() as u64;
                    let line = String::from_utf8_lossy(&buf)
                        .trim_end_matches(['\n', '\r'])
                        .to_string();
                    if tx.send((t, line)).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let mut lines: Vec<(u64, String)> = Vec::new();
    let mut stopped;
    loop {
        stopped = stop_wanted(sampler, started, timeout);
        if stopped.is_some() {
            break;
        }
        match rx.recv_timeout(Duration::from_millis(5)) {
            Ok(item) => lines.push(item),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(Some(_status)) = child.try_wait() {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                break;
            }
        }
    }
    if stopped.is_some() {
        proc::kill_tree(&mut child);
    }
    // Reap. Also polls thermal/timeout here: stdout may already be
    // closed (Disconnected) while the child is still running.
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                stopped = stopped.or_else(|| stop_wanted(sampler, started, timeout));
                if stopped.is_some() {
                    proc::kill_tree(&mut child);
                    match child.wait() {
                        Ok(s) => break Some(s),
                        Err(_) => break None,
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => break None,
        }
    };
    // A process the kill did not reach can hold the pipe open, so after a kill the wait has a limit.
    if stopped.is_some() {
        let deadline = Instant::now() + PIPE_GRACE;
        while !reader.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
    } else {
        let _ = reader.join();
    }
    // Lines the reader sent at any point, including during that wait, are
    // queued in the channel; drain on every path.
    while let Ok(item) = rx.try_recv() {
        lines.push(item);
    }
    Ok(RawChild {
        lines,
        status_code: status.and_then(|s| s.code()),
        stopped,
    })
}

#[derive(Debug)]
pub struct ParsedLines {
    pub window: Option<(u64, u64)>,
    /// Some(reason) means the window marks were missing/invalid -> Void.
    pub marks_error: Option<String>,
    pub metrics: BTreeMap<String, f64>,
    /// Some(reason) means a metric problem -> Failed.
    pub metric_error: Option<String>,
}

pub fn parse_lines(lines: &[(u64, String)], spec_metrics: &[MetricSpec]) -> ParsedLines {
    let spec_map: BTreeMap<&str, &str> = spec_metrics
        .iter()
        .map(|m| (m.name.as_str(), m.unit.as_str()))
        .collect();
    let mut starts: Vec<(usize, u64)> = Vec::new();
    let mut ends: Vec<(usize, u64)> = Vec::new();
    let mut metrics: BTreeMap<String, f64> = BTreeMap::new();
    let mut metric_error: Option<String> = None;

    for (idx, (t, raw)) in lines.iter().enumerate() {
        let line = raw.trim();
        if line == "RIG mark=timed-start" {
            starts.push((idx, *t));
        } else if line == "RIG mark=timed-end" {
            ends.push((idx, *t));
        } else if line.starts_with("RIG metric=") {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            // Candidate name: token after `metric=` (the next token when
            // it is bare `metric=`, as in `metric= name`).
            let candidate: Option<String> = tokens.get(1).and_then(|tok| {
                tok.strip_prefix("metric=").and_then(|n| {
                    if n.is_empty() {
                        tokens.get(2).map(|s| s.to_string())
                    } else {
                        Some(n.to_string())
                    }
                })
            });
            let Some(name) = candidate else { continue };
            let Some(spec_unit) = spec_map.get(name.as_str()).copied() else {
                continue; // unknown metric: ignored, kept in the log
            };
            if metric_error.is_some() {
                continue;
            }
            // Exactly `RIG metric=<name> value=<v> unit=<u>`: three
            // tokens after RIG, in that order, nothing else.
            let shape_ok = tokens.len() == 4
                && tokens[1] == format!("metric={name}").as_str()
                && tokens[2].starts_with("value=")
                && tokens[3].starts_with("unit=");
            if !shape_ok {
                metric_error = Some(format!(
                    "metric {name} line malformed: expected `RIG metric={name} value=<v> unit=<u>`, got `{line}`"
                ));
                continue;
            }
            let value_str = &tokens[2]["value=".len()..];
            let unit_tok = &tokens[3]["unit=".len()..];
            let dup = metrics.contains_key(&name);
            let parsed: Option<f64> = value_str.parse::<f64>().ok().filter(|v| v.is_finite());
            match parsed {
                None => {
                    metric_error = Some(format!(
                        "metric {name} value `{value_str}` is not a finite number"
                    ));
                }
                Some(v) => {
                    if dup {
                        metric_error = Some(format!("metric {name} printed twice"));
                    } else if unit_tok == spec_unit {
                        metrics.insert(name.clone(), v);
                    } else {
                        metric_error = Some(format!(
                            "metric {name} unit {:?} differs from spec unit {spec_unit:?}",
                            Some(unit_tok)
                        ));
                        metrics.insert(name.clone(), v);
                    }
                }
            }
        }
    }

    let marks_error = if starts.len() != 1 || ends.len() != 1 {
        Some(format!(
            "window marks missing or duplicated ({} starts, {} ends)",
            starts.len(),
            ends.len()
        ))
    } else if ends[0].0 < starts[0].0 || ends[0].1 < starts[0].1 {
        Some("timed-end before timed-start".to_string())
    } else {
        None
    };
    let window = if marks_error.is_none() {
        Some((starts[0].1, ends[0].1))
    } else {
        None
    };
    if metric_error.is_none() {
        for m in spec_metrics {
            if !metrics.contains_key(&m.name) {
                metric_error = Some(format!("metric {} missing", m.name));
                break;
            }
        }
    }
    ParsedLines {
        window,
        marks_error,
        metrics,
        metric_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::MetricSpec;

    fn spec() -> Vec<MetricSpec> {
        vec![
            MetricSpec {
                name: "read_gbps".into(),
                unit: "GB/s".into(),
            },
            MetricSpec {
                name: "copy_gbps".into(),
                unit: "GB/s".into(),
            },
        ]
    }

    fn lines(items: &[&str]) -> Vec<(u64, String)> {
        items
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u64 * 10, s.to_string()))
            .collect()
    }

    #[test]
    fn parse_ok_and_unknown_ignored() {
        let ls = lines(&[
            "hello",
            "RIG mark=timed-start",
            "RIG metric=read_gbps value=100 unit=GB/s",
            "RIG metric=zzz value=5 unit=X",
            "RIG metric=copy_gbps value=200 unit=GB/s",
            "RIG mark=timed-end",
        ]);
        let p = parse_lines(&ls, &spec());
        assert!(p.marks_error.is_none(), "{:?}", p.marks_error);
        assert!(p.metric_error.is_none(), "{:?}", p.metric_error);
        assert_eq!(p.metrics.get("read_gbps"), Some(&100.0));
        assert_eq!(p.window, Some((10, 50)));
    }

    #[test]
    fn parse_bad_values_fail() {
        for bad in ["NaN", "inf", "", "1,5"] {
            let ls = lines(&[
                "RIG mark=timed-start",
                &format!("RIG metric=read_gbps value={bad} unit=GB/s"),
                "RIG metric=copy_gbps value=1 unit=GB/s",
                "RIG mark=timed-end",
            ]);
            let p = parse_lines(&ls, &spec());
            assert!(p.metric_error.is_some(), "value {bad:?} must fail");
        }
    }

    #[test]
    fn parse_unit_mismatch_fails() {
        let ls = lines(&[
            "RIG mark=timed-start",
            "RIG metric=read_gbps value=1 unit=MB/s",
            "RIG metric=copy_gbps value=1 unit=GB/s",
            "RIG mark=timed-end",
        ]);
        let p = parse_lines(&ls, &spec());
        assert!(p.metric_error.is_some());
    }

    #[test]
    fn parse_end_before_start_same_timestamp_void() {
        let ls: Vec<(u64, String)> = vec![
            (10, "RIG mark=timed-end".to_string()),
            (10, "RIG mark=timed-start".to_string()),
            (20, "RIG metric=read_gbps value=1 unit=GB/s".to_string()),
            (20, "RIG metric=copy_gbps value=1 unit=GB/s".to_string()),
        ];
        let p = parse_lines(&ls, &spec());
        assert!(
            p.marks_error.is_some(),
            "end before start in line order must void"
        );
        assert!(p.window.is_none());
    }

    #[test]
    fn parse_malformed_metric_lines_fail() {
        for bad in [
            "RIG metric=read_gbps value=1 unit=GB/s extra",
            "RIG metric=read_gbps value=1 value=2 unit=GB/s",
            "RIG metric=read_gbps value=1 unit=GB/s value=2",
            "RIG metric=read_gbps value=1",
            "RIG metric=read_gbps unit=GB/s",
            "RIG metric= read_gbps value=1 unit=GB/s",
            "RIG metric=read_gbps unit=GB/s value=1",
        ] {
            let ls = lines(&[
                "RIG mark=timed-start",
                bad,
                "RIG metric=copy_gbps value=1 unit=GB/s",
                "RIG mark=timed-end",
            ]);
            let p = parse_lines(&ls, &spec());
            assert!(p.metric_error.is_some(), "line {bad:?} must fail");
        }
    }

    #[test]
    fn parse_unknown_malformed_metric_ignored() {
        let ls = lines(&[
            "RIG mark=timed-start",
            "RIG metric=zzz value=1 value=2 unit=X",
            "RIG metric=read_gbps value=1 unit=GB/s",
            "RIG metric=copy_gbps value=1 unit=GB/s",
            "RIG mark=timed-end",
        ]);
        let p = parse_lines(&ls, &spec());
        assert!(p.metric_error.is_none(), "{:?}", p.metric_error);
        assert!(p.marks_error.is_none(), "{:?}", p.marks_error);
    }

    #[test]
    fn parse_duplicate_fails() {
        let ls = lines(&[
            "RIG mark=timed-start",
            "RIG metric=read_gbps value=1 unit=GB/s",
            "RIG metric=read_gbps value=1 unit=GB/s",
            "RIG metric=copy_gbps value=1 unit=GB/s",
            "RIG mark=timed-end",
        ]);
        let p = parse_lines(&ls, &spec());
        assert!(p.metric_error.is_some());
    }
}
