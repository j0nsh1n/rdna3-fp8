//! The real sensor helper on a system without AMD's Windows driver.
#![cfg(unix)]

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn helper(args: &[&str]) -> (Option<i32>, Vec<serde_json::Value>) {
    let out = Command::new(env!("CARGO_BIN_EXE_rig-sensors"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let lines = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    (out.status.code(), lines)
}

#[test]
fn one_error_line_without_the_driver() {
    let (code, lines) = helper(&["--vendor", "0x1002", "--device", "0x744c"]);
    assert_eq!(code, Some(2));
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["kind"], "error");
    let message = lines[0]["message"].as_str().unwrap();
    assert!(message.contains("cannot load atiadlxx.dll"), "{message}");
}

#[test]
fn bad_arguments_name_the_argument() {
    let (code, lines) = helper(&["--device", "0x744c"]);
    assert_eq!(code, Some(2));
    let message = lines[0]["message"].as_str().unwrap();
    assert!(message.contains("--vendor is required"), "{message}");
}

/// A full stdout pipe that nobody reads stands in for a driver call that never returns.
#[test]
fn a_stuck_helper_ends_after_its_stdin_closes() {
    let (reader, mut writer) = std::io::pipe().unwrap();
    let stdout = writer.try_clone().unwrap();
    let filler = std::thread::spawn(move || while writer.write_all(&[b' '; 4096]).is_ok() {});
    std::thread::sleep(Duration::from_millis(300));
    let mut child = Command::new(env!("CARGO_BIN_EXE_rig-sensors"))
        .stdin(Stdio::piped())
        .stdout(stdout)
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(500));
    assert!(child.try_wait().unwrap().is_none(), "it must be stuck");

    drop(child.stdin.take());
    let closed = Instant::now();
    while child.try_wait().unwrap().is_none() && closed.elapsed() < Duration::from_secs(6) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let waited = closed.elapsed();
    let _ = child.kill();
    child.wait().unwrap();
    drop(reader);
    filler.join().unwrap();
    assert!(
        waited < Duration::from_secs(5),
        "still there after {waited:?}"
    );
}

#[test]
fn the_rig_passes_the_message_on() {
    let profile = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/profiles/7900xt-win-stock.json"
    );
    let out = Command::new(env!("CARGO_BIN_EXE_rig"))
        .args(["check", profile])
        .env("RIG_SENSOR_CMD", env!("CARGO_BIN_EXE_rig-sensors"))
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{text}");
    assert!(text.contains("no card matching vendor 0x1002"), "{text}");
    assert!(text.contains("cannot load atiadlxx.dll"), "{text}");
}
