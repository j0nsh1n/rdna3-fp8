//! Processes and programs that differ between Linux and Windows. All `cfg` code of `rig` itself is here.

#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

pub const IS_WINDOWS: bool = cfg!(windows);

/// Give the child its own process group, so `kill_tree` can reach what it starts.
#[cfg(unix)]
pub fn isolate(cmd: &mut Command) {
    cmd.process_group(0);
}

/// Windows finds the child's children by parent PID, so nothing is needed at spawn.
#[cfg(windows)]
pub fn isolate(_cmd: &mut Command) {}

/// Kill the child and everything it started. Call it before the child is reaped.
pub fn kill_tree(child: &mut Child) {
    let _ = kill_tree_command(child.id())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = child.kill();
}

#[cfg(unix)]
fn kill_tree_command(pid: u32) -> Command {
    // The child leads its own group (see `isolate`), so -pid is the group.
    let mut cmd = Command::new("kill");
    cmd.args(["-KILL", "--", &format!("-{pid}")]);
    cmd
}

#[cfg(windows)]
fn kill_tree_command(pid: u32) -> Command {
    let mut cmd = Command::new("taskkill");
    cmd.args(["/T", "/F", "/PID", &pid.to_string()]);
    cmd
}

#[cfg(unix)]
pub fn shell(script: &str) -> Command {
    let mut cmd = Command::new("sh");
    cmd.arg("-c").arg(script);
    cmd
}

#[cfg(windows)]
pub fn shell(script: &str) -> Command {
    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", script]);
    cmd
}

pub fn beside_this_program(name: &str) -> PathBuf {
    std::env::current_exe()
        .map(|exe| exe.with_file_name(name))
        .unwrap_or_else(|_| PathBuf::from(name))
}

/// Trimmed stdout, or None when the program is missing or fails.
pub fn run_external(prog: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The file Windows starts for `argv0`: it tries the name with `.exe` first.
fn windows_program_path(argv0: &str) -> PathBuf {
    if !argv0.to_ascii_lowercase().ends_with(".exe") {
        let with_suffix = PathBuf::from(format!("{argv0}.exe"));
        if with_suffix.is_file() {
            return with_suffix;
        }
    }
    PathBuf::from(argv0)
}

/// The line of 64 hex digits in `certutil -hashfile` output. Its other lines are translated text.
fn certutil_sha256(text: &str) -> Option<String> {
    text.lines()
        // Old versions print the digest in pairs with spaces between.
        .map(|l| l.split_whitespace().collect::<String>())
        .find(|l| l.len() == 64 && l.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|l| l.to_ascii_lowercase())
}

pub fn program_sha256(argv0: &str) -> Option<String> {
    if IS_WINDOWS {
        let path = windows_program_path(argv0).display().to_string();
        return certutil_sha256(&run_external("certutil", &["-hashfile", &path, "SHA256"])?);
    }
    let text = run_external("sha256sum", &[argv0])?;
    text.split_whitespace().next().map(|s| s.to_string())
}

pub fn kernel_release() -> Option<String> {
    // Git Bash on Windows has a `uname` that names its own release, not the system's.
    if IS_WINDOWS {
        return None;
    }
    run_external("uname", &["-r"])
}

/// The Windows version text; None elsewhere, where `kernel_release` answers.
pub fn os_version() -> Option<String> {
    if !IS_WINDOWS {
        return None;
    }
    run_external("cmd", &["/c", "ver"])
}

/// A crash on Windows shows as a large negative exit code; its hex form is the one people look up.
pub fn describe_exit(code: Option<i32>) -> String {
    match code {
        Some(c) if c < 0 => format!("{code:?} (0x{:08X})", c as u32),
        _ => format!("{code:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_program_path_prefers_the_exe() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/rig-test/program_path");
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["bandwidth.exe", "fp8.v2.exe", "tool.bat"] {
            std::fs::write(dir.join(name), "").unwrap();
        }
        let path = |name: &str| windows_program_path(&dir.join(name).display().to_string());
        assert_eq!(path("bandwidth"), dir.join("bandwidth.exe"));
        assert_eq!(path("bandwidth.exe"), dir.join("bandwidth.exe"));
        assert_eq!(path("fp8.v2"), dir.join("fp8.v2.exe"));
        assert_eq!(path("tool.bat"), dir.join("tool.bat"));
        assert_eq!(path("missing"), dir.join("missing"));
    }

    #[test]
    fn certutil_digest() {
        let want = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let text = include_str!("../tests/fixtures/win/certutil-sha256.txt");
        assert_eq!(certutil_sha256(text).as_deref(), Some(want));
        let spaced: String = want
            .as_bytes()
            .chunks(2)
            .map(|p| format!("{} ", std::str::from_utf8(p).unwrap()))
            .collect();
        assert_eq!(
            certutil_sha256(&format!("SHA256 hash:\r\n{spaced}\r\nok\r\n")).as_deref(),
            Some(want)
        );
        assert_eq!(
            certutil_sha256("CertUtil: The system cannot find the file"),
            None
        );
    }

    #[test]
    fn crash_codes_show_in_hex() {
        assert_eq!(describe_exit(Some(3)), "Some(3)");
        assert_eq!(describe_exit(None), "None");
        assert_eq!(
            describe_exit(Some(-1073741819)),
            "Some(-1073741819) (0xC0000005)"
        );
    }
}
