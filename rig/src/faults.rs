use std::process::Command;

pub const KEYWORDS: [&str; 5] = [
    "reset",
    "timeout",
    "page fault",
    "gcvm_l2_protection_fault",
    "hang",
];

pub fn journal_cmd() -> String {
    std::env::var("RIG_JOURNAL_CMD")
        .ok()
        .filter(|v| !v.trim().is_empty())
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

pub fn count_faults(pci: &str, cmd: &str) -> Result<usize, String> {
    let output = Command::new("sh")
        .arg("-c")
        .arg(cmd)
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
}
