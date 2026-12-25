use crate::card::Card;
use crate::events::{self, EventKind};
use crate::limits;
use crate::proc;
use crate::report;
use std::process::Command;
use std::time::{Duration, SystemTime};

const EVENT_LOG_LOOKBACK: Duration = Duration::from_secs(24 * 3600);

/// Where driver faults are counted.
#[derive(Debug)]
enum FaultSource {
    Journal {
        cmd: String,
        pci: String,
    },
    /// The start time is fixed when the rig starts: a sliding one would drop old records and look
    /// like a shrunken log.
    EventLog {
        cmd: Option<String>,
        since_utc: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FaultCount {
    faults: usize,
    log: Option<LogMarks>,
}

/// What the event log tells besides faults.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LogMarks {
    newest_record: u64,
    newest_fault: Option<u64>,
    clears: usize,
    newest_clear: Option<u64>,
    link_errors: usize,
}

/// Driver faults since the baseline taken before the first repeat.
#[derive(Debug)]
pub struct FaultWatch {
    source: FaultSource,
    baseline: FaultCount,
    latest: FaultCount,
}

impl FaultWatch {
    pub fn start(card: &Card) -> Result<Self, String> {
        let source = match card {
            Card::Sysfs(_) => FaultSource::Journal {
                cmd: journal_cmd(),
                pci: card.address().to_string(),
            },
            Card::Helper(_) => FaultSource::EventLog {
                cmd: limits::env_text("RIG_EVENTLOG_CMD"),
                since_utc: report::format_iso(SystemTime::now() - EVENT_LOG_LOOKBACK),
            },
        };
        let baseline = source.count()?;
        Ok(Self {
            source,
            latest: baseline.clone(),
            baseline,
        })
    }

    /// Give a late record time to arrive: Windows takes 2 s to give up on a hung GPU, then writes it.
    pub fn settle(&self) {
        if let FaultSource::EventLog { .. } = self.source {
            std::thread::sleep(Duration::from_millis(limits::event_settle_ms()));
        }
    }

    /// Recount after a repeat. Some(message) means the run must stop.
    pub fn recount(&mut self, repeat: usize) -> Option<String> {
        match self.source.count() {
            Err(e) => Some(format!(
                "driver fault check failed after repeat {repeat}: {e}"
            )),
            Ok(now) => {
                self.latest = now;
                stop_reason(&self.baseline, &self.latest, repeat)
            }
        }
    }

    pub fn baseline(&self) -> usize {
        self.baseline.faults
    }

    /// Corrected PCIe errors before and now, where the source can count them.
    pub fn link_errors(&self) -> Option<(usize, usize)> {
        let before = self.baseline.log.as_ref()?.link_errors;
        let now = self.latest.log.as_ref()?.link_errors;
        Some((before, now))
    }
}

fn stop_reason(baseline: &FaultCount, now: &FaultCount, repeat: usize) -> Option<String> {
    let (n, before) = (now.faults, baseline.faults);
    if n > before {
        return Some(format!(
            "driver fault seen after repeat {repeat} ({n} vs baseline {before})"
        ));
    }
    match (&baseline.log, &now.log) {
        (Some(then), Some(log)) => {
            // Counts alone would miss a new record while an old one drops out of the log.
            let is_new = |record: &u64| *record > then.newest_record;
            if let Some(record) = log.newest_fault.filter(is_new) {
                return Some(format!(
                    "driver fault seen after repeat {repeat} (record {record}, baseline ended at {})",
                    then.newest_record
                ));
            }
            if log.clears > then.clears || log.newest_clear.as_ref().is_some_and(is_new) {
                return Some("event log was cleared; cannot prove no fault".to_string());
            }
            if n < before || log.newest_record < then.newest_record {
                return Some("event log shrank; cannot prove no fault".to_string());
            }
            None
        }
        _ => (n < before).then(|| "journal shrank; cannot prove no fault".to_string()),
    }
}

impl FaultSource {
    fn count(&self) -> Result<FaultCount, String> {
        match self {
            Self::Journal { cmd, pci } => Ok(FaultCount {
                faults: count_journal_faults(pci, cmd)?,
                log: None,
            }),
            Self::EventLog { cmd: Some(cmd), .. } => {
                let xml = event_log_output(proc::shell(cmd))?;
                count_events(&xml, &xml)
            }
            Self::EventLog {
                cmd: None,
                since_utc,
            } => {
                let newest = event_log_output(wevtutil(&["/c:1", "/rd:true"]))?;
                let query = format!("/q:{}", fault_query(since_utc));
                count_events(&newest, &event_log_output(wevtutil(&[&query]))?)
            }
        }
    }
}

fn wevtutil(args: &[&str]) -> Command {
    let mut cmd = Command::new("wevtutil");
    cmd.args(["qe", "System", "/f:xml"]).args(args);
    cmd
}

/// Only providers are named here. The event IDs are sorted in `events`, which tests can reach, and
/// a query with more than 20 terms is refused by Windows.
fn fault_query(since_utc: &str) -> String {
    format!(
        "*[System[Provider[@Name='Display' or @Name='Microsoft-Windows-WHEA-Logger' or \
         @Name='Microsoft-Windows-WER-SystemErrorReporting' or \
         @Name='Microsoft-Windows-Kernel-Power' or @Name='Microsoft-Windows-Eventlog'] and \
         TimeCreated[@SystemTime>='{since_utc}']]]"
    )
}

fn event_log_output(mut cmd: Command) -> Result<String, String> {
    let output = cmd
        .output()
        .map_err(|e| format!("event log command failed to run: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "event log command exited {}: cannot prove no faults",
            output.status
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

/// `newest` proves the log can be read: a System log always holds a record, so an empty answer
/// there means it could not be read, while no matching fault record is normal.
fn count_events(newest: &str, matching: &str) -> Result<FaultCount, String> {
    let newest_record = events::parse(newest)?
        .iter()
        .map(|e| e.record)
        .max()
        .ok_or("event log answered with no record at all: cannot prove no faults")?;
    let matching = events::parse(matching)?;
    let of_kind = |kind| matching.iter().filter(move |e| e.kind == kind);
    let newest_of = |kind| of_kind(kind).map(|e| e.record).max();
    Ok(FaultCount {
        faults: of_kind(EventKind::Fault).count(),
        log: Some(LogMarks {
            // A record that arrives between the two queries is only in the second answer.
            newest_record: matching
                .iter()
                .map(|e| e.record)
                .fold(newest_record, u64::max),
            newest_fault: newest_of(EventKind::Fault),
            clears: of_kind(EventKind::LogCleared).count(),
            newest_clear: newest_of(EventKind::LogCleared),
            link_errors: of_kind(EventKind::LinkError).count(),
        }),
    })
}

pub const KEYWORDS: [&str; 5] = [
    "reset",
    "timeout",
    "page fault",
    "gcvm_l2_protection_fault",
    "hang",
];

fn journal_cmd() -> String {
    limits::env_text("RIG_JOURNAL_CMD")
        .unwrap_or_else(|| "journalctl -k -b -o short-monotonic --no-pager".to_string())
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut from = 0;
    while let Some(rel) = haystack[from..].find(word) {
        let start = from + rel;
        let end = start + word.len();
        let before_ok = start == 0 || {
            let b = bytes[start - 1];
            !(b.is_ascii_alphanumeric() || b == b'_')
        };
        let after_ok = end == bytes.len() || {
            let b = bytes[end];
            !(b.is_ascii_alphanumeric() || b == b'_')
        };
        if before_ok && after_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

pub fn line_is_fault(line: &str, pci: &str) -> bool {
    let lower = line.to_lowercase();
    if !lower.contains("amdgpu") {
        return false;
    }
    if !lower.contains(&pci.to_lowercase()) {
        return false;
    }
    // `reset`/`timeout`/`hang` match as whole words only, so benign
    // words like "preset", "changed" or "timeouts_total" stay out.
    // The multi-word/underscore keywords match as substrings.
    KEYWORDS.iter().any(|k| {
        if k.contains(' ') || k.contains('_') {
            lower.contains(k)
        } else {
            contains_word(&lower, k)
        }
    })
}

fn count_journal_faults(pci: &str, cmd: &str) -> Result<usize, String> {
    let output = proc::shell(cmd)
        .output()
        .map_err(|e| format!("journal command failed to run: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "journal command exited {}: cannot prove no faults",
            output.status
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Ok(text.lines().filter(|l| line_is_fault(l, pci)).count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_matching_rules() {
        assert!(line_is_fault(
            "amdgpu 0000:03:00.0: amdgpu: GPU reset begin!",
            "0000:03:00.0"
        ));
        assert!(line_is_fault(
            "AMDGPU 0000:03:00.0: [gfxhub] PAGE FAULT",
            "0000:03:00.0"
        ));
        assert!(!line_is_fault(
            "amdgpu 0000:04:00.0: ring gfx timeout",
            "0000:03:00.0"
        ));
        assert!(!line_is_fault(
            "amdgpu 0000:03:00.0: something odd",
            "0000:03:00.0"
        ));
        assert!(!line_is_fault(
            "kernel timeout 0000:03:00.0",
            "0000:03:00.0"
        ));
        for kw in KEYWORDS {
            let line = format!("amdgpu 0000:03:00.0: x {kw} y");
            assert!(line_is_fault(&line, "0000:03:00.0"), "keyword {kw}");
        }
    }

    #[test]
    fn fault_word_lists() {
        for line in [
            "amdgpu 0000:03:00.0: GPU reset begin!. Source:  1",
            "amdgpu 0000:03:00.0: MODE1 reset",
            "amdgpu 0000:03:00.0: ring gfx_0.0.0 timeout, signaled seq=1",
            "amdgpu 0000:03:00.0: MES might be in unrecoverable state, issue a GPU reset",
        ] {
            assert!(line_is_fault(line, "0000:03:00.0"), "must match: {line}");
        }
        for line in [
            "amdgpu 0000:03:00.0: clock preset changed",
            "amdgpu 0000:03:00.0: power state change",
            "amdgpu 0000:03:00.0: timeouts_total=3",
        ] {
            assert!(
                !line_is_fault(line, "0000:03:00.0"),
                "must not match: {line}"
            );
        }
    }

    /// A log whose newest record is `newest_record`, with faults and clears at these records.
    fn counted(newest_record: u64, faults: &[u64], clears: &[u64]) -> FaultCount {
        FaultCount {
            faults: faults.len(),
            log: Some(LogMarks {
                newest_record,
                newest_fault: faults.iter().copied().max(),
                clears: clears.len(),
                newest_clear: clears.iter().copied().max(),
                link_errors: 0,
            }),
        }
    }

    #[test]
    fn event_log_stop_reasons() {
        let before = counted(100, &[90], &[80]);
        for same in [counted(100, &[90], &[80]), counted(140, &[90], &[80])] {
            assert_eq!(stop_reason(&before, &same, 1), None);
        }
        assert_eq!(
            stop_reason(&before, &counted(140, &[90], &[]), 1),
            None,
            "an old clear may drop out of the log"
        );
        for (now, want) in [
            (counted(140, &[90, 120], &[80]), "(2 vs baseline 1)"),
            (
                counted(140, &[120], &[80]),
                "driver fault seen after repeat 1 (record 120, baseline ended at 100)",
            ),
            (counted(99, &[90], &[80]), "event log shrank"),
            (counted(140, &[], &[80]), "event log shrank"),
            (counted(140, &[90], &[80, 120]), "event log was cleared"),
            (counted(140, &[90], &[120]), "event log was cleared"),
            (counted(140, &[90], &[1, 80]), "event log was cleared"),
        ] {
            let got = stop_reason(&before, &now, 1).unwrap_or_default();
            assert!(got.contains(want), "{now:?} gave {got:?}");
        }
    }

    #[test]
    fn a_fault_between_the_two_queries_belongs_to_the_baseline() {
        let record = |provider: &str, id: u64, number: u64| {
            format!("<Event><System><Provider Name='{provider}'/><EventID>{id}</EventID><EventRecordID>{number}</EventRecordID></System></Event>")
        };
        let fault = record("Display", 4101, 101);
        let before = count_events(&record("x", 1, 100), &fault).unwrap();
        let now = count_events(&record("x", 1, 120), &fault).unwrap();
        assert_eq!(stop_reason(&before, &now, 1), None);
    }

    #[test]
    fn fault_query_is_one_line() {
        let q = fault_query("2026-12-23T00:00:00Z");
        assert!(!q.contains('\n') && !q.contains("  "), "{q}");
        assert!(
            q.ends_with("TimeCreated[@SystemTime>='2026-12-23T00:00:00Z']]]"),
            "{q}"
        );
    }
}
