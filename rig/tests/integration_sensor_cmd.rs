//! The Windows side of the rig, run on Linux: a shell script stands in for the sensor helper and
//! `cat` for the event log. What the fixture files mean is in tests/fixtures/win/EXPECT.md.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const IDLE: &str = r#"{"kind":"sample","sclk_mhz":2500,"mclk_mhz":1249,"power_w":182.0,"hotspot_c":44.0,"edge_c":38.0,"mem_c":50.0,"busy_pct":3}"#;

const PROFILE: &str = r#"{"name": "win-test", "vendor": "0x1002", "device": "0x744c",
  "od_lines": ["tuning: stock", "core_max_mhz: 2900", "power_limit_pct: 0"]}"#;

/// Prints the header, then the `state` file at every tick; an empty file freezes it. It ends when
/// its stdin closes, as the contract asks. Its stderr goes to a file: a leaked helper would hold the
/// test's pipe open, and the test would hang instead of failing.
const FAKE_HELPER: &str = r#"exec 2> helper_stderr.txt
echo "$@" > helper_args.txt
echo $$ > helper_pid.txt
exec 3<&0
( cat <&3 > /dev/null; echo closed > stdin_closed.txt; kill -9 $$ ) > /dev/null &
cat header.jsonl
while :; do cat state; sleep "$(cat tick)"; done
"#;

const COUNT: &str =
    "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count; echo $$ > child_pid.txt";
const METRIC: &str = "printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'";
const START: &str = "printf 'RIG mark=timed-start\\n'";
const END: &str = "printf 'RIG mark=timed-end\\n'";

struct Fx {
    work: PathBuf,
}

fn fixture(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/win")
        .join(name);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

impl Fx {
    fn new(name: &str) -> Self {
        let work = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/rig-test-sensor")
            .join(name);
        let _ = fs::remove_dir_all(&work);
        fs::create_dir_all(&work).unwrap();
        let fx = Fx { work };
        fx.write("fake-sensors.sh", FAKE_HELPER);
        fx.write("header.jsonl", &fixture("sensors-good.jsonl"));
        fx.write("state", &format!("{IDLE}\n"));
        fx.write("tick", "0.01");
        fx.write("events.xml", &fixture("events-clean.xml"));
        fx.write("profile.json", PROFILE);
        fx.write(
            "spec.json",
            r#"{"name": "win", "argv": ["sh", "child.sh"], "repeats": 3, "max_spread_pct": 10.0,
                "timeout_s": 20, "profile": "profile.json", "metrics": [{"name": "read_gbps", "unit": "GB/s"}]}"#,
        );
        fx.child(":");
        fx
    }

    fn write(&self, name: &str, text: &str) {
        let path = self.work.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.work.join(name)).unwrap_or_default()
    }

    /// A test program whose timed window is 0.1 s and holds `inside`; `$c` is the attempt number.
    fn child(&self, inside: &str) {
        self.write(
            "child.sh",
            &format!("{COUNT}\n{START}\nsleep 0.1\n{METRIC}\n{inside}\n{END}\n"),
        );
    }

    fn rig(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rig"));
        cmd.current_dir(&self.work)
            .env("RIG_SENSOR_CMD", "sh fake-sensors.sh")
            .env("RIG_EVENTLOG_CMD", "cat events.xml")
            .env("RIG_STEADY_MS", "600")
            .env("RIG_SENSOR_STALE_MS", "500")
            .env("RIG_SAMPLE_MS", "10")
            .env("RIG_WAIT_LIMIT_S", "8")
            .env("RIG_EVENT_SETTLE_MS", "1")
            .args(args);
        for (k, v) in env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }

    fn run(&self) -> Output {
        self.rig(&["run", "spec.json", "--out", "out"], &[])
    }

    fn check(&self) -> Output {
        self.rig(&["check", "profile.json"], &[])
    }

    fn json(&self, name: &str) -> serde_json::Value {
        serde_json::from_str(&self.read(&format!("out/{name}"))).unwrap()
    }

    fn child_ran(&self) -> bool {
        self.work.join("count").exists()
    }
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[track_caller]
fn expect(out: &Output, code: i32, message: &str) {
    let text = text(out);
    assert_eq!(out.status.code(), Some(code), "{text}");
    assert!(text.contains(message), "wanted {message:?} in: {text}");
}

#[track_caller]
fn assert_gone(pid_text: &str) {
    let pid = pid_text.trim();
    assert!(!pid.is_empty(), "the process never wrote its PID");
    let deadline = Instant::now() + Duration::from_secs(2);
    while Path::new("/proc").join(pid).exists() {
        assert!(Instant::now() < deadline, "process {pid} still alive");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn sample(field: &str, value: &str) -> String {
    let mut s: serde_json::Value = serde_json::from_str(IDLE).unwrap();
    s[field] = serde_json::from_str(value).unwrap();
    format!("{s}\n")
}

// ---- A good helper ----

#[test]
fn good_helper_three_repeats() {
    let fx = Fx::new("good_helper_three_repeats");
    expect(&fx.run(), 0, "verdict Ok");
    assert_eq!(
        fx.read("helper_args.txt").trim(),
        "--vendor 0x1002 --device 0x744c --sample-ms 10"
    );
    let manifest = fx.json("manifest.json");
    let card = &manifest["card"];
    assert_eq!(card["source"], "command");
    assert_eq!(card["pci_address"], "0000:03:00.0");
    assert_eq!(card["power_source"], "adl:73 board");
    assert_eq!(card["settings"][1], "core_max_mhz: 2900");
    assert_eq!(manifest["fault_baseline"], 0);
    assert_eq!(manifest["link_errors"]["after"], 0);
    for i in 1..=3 {
        let repeat = fx.json(&format!("repeat-{i}.json"));
        assert_eq!(repeat["status"], "Ok");
        assert_eq!(repeat["clocks"]["sclk_median"], 2500.0);
        assert_eq!(repeat["clocks"]["hotspot_max"], 44.0);
    }
}

#[test]
fn check_reports_the_card() {
    let fx = Fx::new("check_reports_the_card");
    let out = fx.check();
    expect(&out, 0, "card: 0000:03:00.0");
    for line in [
        "driver: Some(\"32.0.1.2\")",
        "sample period: asked 10 ms, measured Some(",
        "faults so far: 0",
        "corrected PCIe errors so far: 0",
        "power_w (Some(\"adl:73 board\")): Some(182.0)",
        "hotspot_c: Some(44.0)",
    ] {
        expect(&out, 0, line);
    }
    assert!(!fx.child_ran());
    assert!(!fx.work.join("build").exists());
}

#[test]
fn sample_period_is_the_variable_then_the_spec_then_10() {
    for (name, in_spec, variable, want) in [
        ("default", None, "", 10),
        ("spec", Some(40), "", 40),
        ("variable", Some(40), "20", 20),
        ("variable_alone", None, "20", 20),
        ("bad_variable", Some(40), "fast", 40),
    ] {
        let fx = Fx::new(&format!("period_{name}"));
        fx.write("tick", "0.02");
        if let Some(ms) = in_spec {
            fx.write(
                "spec.json",
                &fx.read("spec.json")
                    .replace("\"repeats\"", &format!("\"sample_ms\": {ms}, \"repeats\"")),
            );
        }
        let args = ["run", "spec.json", "--out", "out"];
        expect(&fx.rig(&args, &[("RIG_SAMPLE_MS", variable)]), 0, "Ok");
        assert_eq!(
            fx.read("helper_args.txt").trim(),
            format!("--vendor 0x1002 --device 0x744c --sample-ms {want}"),
            "{name}"
        );
        let manifest = fx.json("manifest.json");
        assert_eq!(manifest["card"]["sample_ms_asked"], want, "{name}");
        assert_eq!(manifest["spec"]["sample_ms"].as_i64(), in_spec, "{name}");
        assert_eq!(
            manifest["sample_ms"].as_i64(),
            in_spec.map(|_| want),
            "{name}"
        );
    }
}

#[test]
fn check_has_no_spec_and_samples_every_10_ms() {
    let fx = Fx::new("check_has_no_spec_and_samples_every_10_ms");
    let args = ["check", "profile.json"];
    expect(&fx.rig(&args, &[("RIG_SAMPLE_MS", "")]), 0, "asked 10 ms");
}

#[test]
fn a_driver_faster_than_the_spec_asks_voids_the_repeat() {
    let fx = Fx::new("a_driver_faster_than_the_spec_asks_voids_the_repeat");
    let at = |ms: &str| sample("driver_rate_ms", ms);
    let plain = fx.read("spec.json");
    let slow = plain.replace("\"repeats\"", "\"sample_ms\": 40, \"repeats\"");
    let args = ["run", "spec.json", "--out", "out"];
    let run = |spec: &str, state: &str| {
        fx.write("spec.json", spec);
        fx.write("state", state);
        let _ = fs::remove_file(fx.work.join("count"));
        fx.rig(&args, &[("RIG_SAMPLE_MS", "")])
    };

    expect(&run(&slow, &at("10")), 6, "too many void repeats");
    let reason = fx.json("repeat-1.json")["reason"].to_string();
    assert!(reason.contains("the driver sampled every 10 ms, faster than the 40 ms"));
    assert_eq!(fx.json("manifest.json")["card"]["driver_rate_ms"], 10);

    expect(&run(&slow, &at("40")), 0, "verdict Ok");
    expect(&run(&slow, &format!("{IDLE}\n")), 0, "verdict Ok");
    expect(&run(&plain, &at("5")), 0, "verdict Ok");
    assert_eq!(fx.json("manifest.json")["card"]["driver_rate_ms"], 5);

    // A tool that is closed again costs one repeat, not the run.
    fx.write("slow_state", &at("40"));
    fx.child("cp slow_state state");
    expect(&run(&slow, &at("10")), 0, "voids: 1");
    expect(&fx.check(), 0, "driver's own sample period: Some(40) ms");
}

#[test]
fn one_arrival_counts_once() {
    let fx = Fx::new("one_arrival_counts_once");
    fx.write("tick", "0.2");
    fx.child("sleep 0.5");
    expect(&fx.run(), 0, "verdict Ok");
    let repeat = fx.json("repeat-1.json");
    let count = repeat["clocks"]["count"].as_u64().unwrap();
    assert!(
        (1..=4).contains(&count),
        "0.6 s at one arrival per 0.2 s gave {count} samples"
    );
}

#[test]
fn unreadable_header_lines_say_nothing() {
    let fx = Fx::new("unreadable_header_lines_say_nothing");
    fx.write("header.jsonl", &fixture("sensors-garbage.jsonl"));
    expect(&fx.check(), 0, "card: 0000:03:00.0");
}

#[test]
fn profile_flag_replaces_the_spec_profile() {
    let fx = Fx::new("profile_flag_replaces_the_spec_profile");
    fx.write("other.json", &PROFILE.replace("win-test", "other"));
    fx.write("profile.json", &PROFILE.replace("2900", "3000"));
    expect(&fx.run(), 2, "expected line `core_max_mhz: 3000`");
    let args = [
        "run",
        "spec.json",
        "--out",
        "out",
        "--profile",
        "other.json",
    ];
    expect(&fx.rig(&args, &[]), 0, "verdict Ok");
    assert_eq!(fx.json("manifest.json")["profile"]["name"], "other");
}

// ---- Refused before the program starts ----

#[test]
fn needs_exactly_one_matching_card() {
    let good = fixture("sensors-good.jsonl");
    let no_card: String = good.lines().skip(1).map(|l| format!("{l}\n")).collect();
    for (name, header, message) in [
        ("none", no_card, "no card matching vendor 0x1002"),
        (
            "wrong",
            good.replace("0x744c", "0x7550"),
            "no card matching vendor 0x1002",
        ),
        (
            "two",
            fixture("sensors-two-cards.jsonl"),
            "found two cards (2 matches)",
        ),
    ] {
        let fx = Fx::new(&format!("cards_{name}"));
        fx.write("header.jsonl", &header);
        expect(&fx.run(), 2, message);
        assert!(!fx.child_ran(), "{name}");
    }
}

#[test]
fn settings_must_match_in_order() {
    let good = fixture("sensors-good.jsonl");
    let core = r#"{"kind":"setting","line":"core_max_mhz: 2900"}"#;
    let power = r#"{"kind":"setting","line":"power_limit_pct: 0"}"#;
    for (name, header, line) in [
        (
            "differs",
            good.replace("core_max_mhz: 2900", "core_max_mhz: 29000"),
            "core_max_mhz: 2900",
        ),
        (
            "missing",
            good.replace(&format!("{power}\n"), ""),
            "power_limit_pct: 0",
        ),
        (
            "order",
            good.replace(core, "@")
                .replace(power, core)
                .replace('@', power),
            "power_limit_pct: 0",
        ),
    ] {
        let fx = Fx::new(&format!("settings_{name}"));
        fx.write("header.jsonl", &header);
        expect(&fx.run(), 2, &format!("expected line `{line}` not found"));
        assert!(!fx.child_ran(), "{name}");
    }
}

#[test]
fn shipped_stock_profile_refuses_until_filled_in() {
    let fx = Fx::new("shipped_stock_profile_refuses_until_filled_in");
    let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("profiles/7900xt-win-stock.json");
    let out = fx.rig(&["check", shipped.to_str().unwrap()], &[]);
    expect(&out, 2, "FILL from the first real helper output");
}

#[test]
fn a_helper_that_never_gets_ready_is_refused() {
    for (name, cmd, message) in [
        (
            "missing",
            "./no-such-helper",
            "sensor helper stopped without an error line",
        ),
        (
            "exits",
            "true",
            "sensor helper stopped without an error line",
        ),
        (
            "error",
            "sh error.sh",
            "sensor helper stopped: cannot load atiadlxx.dll",
        ),
        ("silent", "sh silent.sh", "printed no ready line within 1s"),
    ] {
        let fx = Fx::new(&format!("start_{name}"));
        fx.write(
            "error.sh",
            r#"echo '{"kind":"error","message":"cannot load atiadlxx.dll"}'; exit 2"#,
        );
        fx.write("silent.sh", "echo $$ > silent_pid.txt; exec sleep 100");
        let started = Instant::now();
        let out = fx.rig(
            &["run", "spec.json", "--out", "out"],
            &[("RIG_SENSOR_CMD", cmd), ("RIG_WAIT_LIMIT_S", "1")],
        );
        expect(&out, 2, message);
        assert!(started.elapsed() < Duration::from_secs(10), "{name}");
        assert!(!fx.child_ran(), "{name}");
        if name == "silent" {
            assert_gone(&fx.read("silent_pid.txt"));
        }
    }
}

#[test]
fn needed_sensors_must_be_supported() {
    for sensor in ["sclk", "hotspot", "busy"] {
        let fx = Fx::new(&format!("needs_{sensor}"));
        fx.write(
            "header.jsonl",
            &fixture("sensors-good.jsonl").replace(&format!("\"{sensor}\""), "\"other\""),
        );
        expect(&fx.run(), 2, &format!("cannot read {sensor} on this card"));
        assert!(!fx.child_ran(), "{sensor}");
    }
    let fx = Fx::new("needs_hotspot_fixture");
    fx.write("header.jsonl", &fixture("sensors-no-hotspot.jsonl"));
    expect(&fx.run(), 2, "cannot read hotspot on this card");
}

#[test]
fn a_frozen_helper_never_passes_the_idle_gate() {
    let fx = Fx::new("a_frozen_helper_never_passes_the_idle_gate");
    // One idle and cool sample, then silence.
    fx.write(
        "header.jsonl",
        &format!("{}{IDLE}\n", fixture("sensors-good.jsonl")),
    );
    fx.write("state", "");
    let out = fx.rig(
        &["run", "spec.json", "--out", "out"],
        &[("RIG_WAIT_LIMIT_S", "2")],
    );
    expect(&out, 2, "not idle and cool after 2s");
    assert!(!fx.child_ran());
}

#[test]
fn bad_values_never_pass_the_idle_gate() {
    for (name, state) in [
        ("garbage", "{broken\n".to_string()),
        ("zero_temperature", sample("hotspot_c", "0")),
        ("text_temperature", sample("hotspot_c", "\"44\"")),
        ("impossible_busy", sample("busy_pct", "255")),
        ("no_busy", sample("busy_pct", "null")),
        ("busy", sample("busy_pct", "50")),
        ("hot", sample("hotspot_c", "70")),
    ] {
        let fx = Fx::new(&format!("bad_{name}"));
        fx.write("state", &state);
        let out = fx.rig(
            &["run", "spec.json", "--out", "out"],
            &[("RIG_WAIT_LIMIT_S", "2")],
        );
        expect(&out, 2, "not idle and cool after 2s");
        assert!(!fx.child_ran(), "{name}");
    }
}

#[test]
fn limits_that_defeat_a_gate_are_refused() {
    let fx = Fx::new("limits_that_defeat_a_gate_are_refused");
    for (key, value, message) in [
        ("RIG_SENSOR_STALE_MS", "600", "must be below RIG_STEADY_MS"),
        ("RIG_SAMPLE_MS", "300", "under two sample periods"),
    ] {
        let out = fx.rig(&["check", "profile.json"], &[(key, value)]);
        expect(&out, 2, message);
    }
    let long = [("RIG_SENSOR_STALE_MS", "2001"), ("RIG_STEADY_MS", "5000")];
    expect(
        &fx.rig(&["check", "profile.json"], &long),
        2,
        "is above 2000",
    );
}

#[test]
fn a_power_cap_in_watts_is_never_ignored() {
    let fx = Fx::new("a_power_cap_in_watts_is_never_ignored");
    fx.write(
        "watts.json",
        &PROFILE.replace("\"od_lines\"", "\"power_cap_w\": 330, \"od_lines\""),
    );
    expect(
        &fx.rig(&["check", "watts.json"], &[]),
        1,
        "power_cap_w cannot be checked through the sensor helper",
    );
    // Without a helper the card comes from sysfs, which needs the cap.
    expect(
        &fx.rig(&["check", "profile.json"], &[("RIG_SENSOR_CMD", "")]),
        1,
        "power_cap_w is missing",
    );
}

// ---- During a repeat ----

#[test]
fn helper_death_kills_the_child_and_voids() {
    let fx = Fx::new("helper_death_kills_the_child_and_voids");
    fx.child("kill -9 $(cat helper_pid.txt); exec sleep 60");
    let started = Instant::now();
    let out = fx.run();
    assert!(started.elapsed() < Duration::from_secs(15), "{out:?}");
    expect(&out, 2, "refused between repeats: sensor helper stopped");
    let repeat = fx.json("repeat-1.json");
    assert_eq!(repeat["status"]["Void"]["reason"], "sensor source stopped");
    assert_gone(&fx.read("child_pid.txt"));
}

#[test]
fn a_blind_thermal_stop_kills_the_child() {
    for (name, state) in [("frozen", ""), ("garbage", "{broken\n")] {
        let fx = Fx::new(&format!("blind_{name}"));
        fx.write("bad", state);
        fx.child(
            "if [ $c = 1 ]; then cp state good; cp bad state; \
             setsid sh -c 'sleep 1.5; cp good state' > /dev/null 2>&1 & sleep 60; fi",
        );
        expect(&fx.run(), 0, "voids: 1");
        let repeat = fx.json("repeat-1.json");
        assert_eq!(
            repeat["status"]["Void"]["reason"], "sensor source stopped",
            "{name}"
        );
    }
}

#[test]
fn a_helper_lost_at_the_end_of_the_last_repeat_voids_it() {
    for (name, last_act) in [
        ("killed", "kill -9 $(cat helper_pid.txt)"),
        ("silent", ": > state"),
    ] {
        let fx = Fx::new(&format!("lost_at_the_end_{name}"));
        fx.child("");
        let child = fx.read("child.sh");
        fx.write(
            "child.sh",
            &format!("{child}if [ $c = 3 ]; then {last_act}; fi\n"),
        );
        let env = [("RIG_WAIT_LIMIT_S", "2")];
        let out = fx.rig(&["run", "spec.json", "--out", "out"], &env);
        expect(&out, 2, "refused between repeats");
        assert_eq!(fx.json("repeat-2.json")["status"], "Ok", "{name}");
        assert_eq!(
            fx.json("repeat-3.json")["status"]["Void"]["reason"],
            "sensor source stopped before the repeat ended",
            "{name}"
        );
    }
}

#[test]
fn a_helper_that_reports_an_error_or_a_change_is_not_trusted() {
    let changed = r#"{"kind":"setting","line":"tuning: changed"}"#;
    for (name, line, message) in [
        (
            "error",
            r#"{"kind":"error","message":"page is broken"}"#,
            "sensor helper stopped: page is broken",
        ),
        ("change", changed, "card or setting line after ready"),
    ] {
        // From the start, while samples go on.
        let fx = Fx::new(&format!("untrusted_{name}"));
        fx.write("state", &format!("{line}\n{IDLE}\n"));
        expect(&fx.run(), 2, message);
        assert!(!fx.child_ran(), "{name}");
        // In the middle of a repeat.
        let fx = Fx::new(&format!("untrusted_later_{name}"));
        fx.write("next", &format!("{line}\n{IDLE}\n"));
        fx.child("cp next state; exec sleep 60");
        expect(&fx.run(), 2, message);
        let repeat = fx.json("repeat-1.json");
        assert_eq!(repeat["status"]["Void"]["reason"], "sensor source stopped");
        assert_gone(&fx.read("child_pid.txt"));
    }
}

#[test]
fn a_flooding_helper_is_cut_off() {
    let fx = Fx::new("a_flooding_helper_is_cut_off");
    let header = r#"yes '{"kind":"setting","line":"x"}'"#;
    for (script, message) in [
        ("exec cat /dev/zero", "a line of 65536 bytes or more"),
        (header, "more than 1000 header lines"),
    ] {
        fx.write("fake-sensors.sh", script);
        let started = Instant::now();
        expect(&fx.check(), 2, message);
        assert!(started.elapsed() < Duration::from_secs(5), "{script}");
    }
}

#[test]
fn heat_kills_the_child_and_the_repeat_reruns() {
    let fx = Fx::new("heat_kills_the_child_and_the_repeat_reruns");
    let hot = sample("hotspot_c", "96");
    fx.write("hot", &hot);
    fx.child(
        "if [ $c = 1 ]; then cp state good; \
         setsid sh -c 'cp hot state; sleep 0.5; cp good state' > /dev/null 2>&1 & sleep 60; fi",
    );
    expect(&fx.run(), 0, "voids: 1");
    let reason = fx.json("repeat-1.json")["reason"].to_string();
    assert!(reason.contains("hotspot reached 96"), "{reason}");
}

#[test]
fn an_impossible_clock_is_not_a_reading() {
    let fx = Fx::new("an_impossible_clock_is_not_a_reading");
    fx.write("state", &sample("sclk_mhz", "99999"));
    expect(&fx.run(), 6, "too many void repeats");
    let reason = fx.json("repeat-1.json")["reason"].to_string();
    assert!(reason.contains("no usable sclk samples"), "{reason}");
}

#[test]
fn a_window_without_an_arrival_is_void() {
    let fx = Fx::new("a_window_without_an_arrival_is_void");
    fx.write(
        "child.sh",
        &format!(
            "{COUNT}\ncp state good; : > state; sleep 0.1\n{START}\nsleep 0.05\n{METRIC}\n{END}\ncp good state\nsleep 0.1\n"
        ),
    );
    expect(&fx.run(), 6, "too many void repeats");
    let reason = fx.json("repeat-1.json")["reason"].to_string();
    assert!(
        reason.contains("no samples inside the timed window"),
        "{reason}"
    );
}

// ---- Faults from the event log ----

fn run_with_events_in_repeat_2(file: &str) -> (Fx, Output) {
    let fx = Fx::new(&format!("log_{file}"));
    fx.write("next.xml", &fixture(file));
    fx.child("if [ $c = 2 ]; then cp next.xml events.xml; fi");
    let out = fx.run();
    (fx, out)
}

#[test]
fn event_records_stop_the_run_or_not() {
    for (file, code, message) in [
        ("events-clean.xml", 0, "verdict Ok"),
        (
            "events-4101-amd.xml",
            11,
            "driver fault seen after repeat 2 (1 vs baseline 0)",
        ),
        ("events-4101-intel.xml", 0, "verdict Ok"),
        (
            "events-4101-unknown.xml",
            11,
            "driver fault seen after repeat 2",
        ),
        ("events-whea-16.xml", 11, "driver fault seen after repeat 2"),
        (
            "events-whea-17.xml",
            0,
            "corrected PCIe errors during the run: 1",
        ),
        (
            "events-shrunk.xml",
            11,
            "event log shrank; cannot prove no fault",
        ),
        (
            "events-cleared.xml",
            11,
            "event log was cleared; cannot prove no fault",
        ),
    ] {
        let (fx, out) = run_with_events_in_repeat_2(file);
        expect(&out, code, message);
        assert_eq!(
            fx.work.join("out/summary.json").exists(),
            code == 0,
            "{file}: a fault writes no summary"
        );
        if file == "events-whea-17.xml" {
            let errors = &fx.json("manifest.json")["link_errors"];
            assert_eq!(
                (&errors["before"], &errors["after"]),
                (&0.into(), &1.into())
            );
        }
    }
}

#[test]
fn an_unreadable_event_log_is_never_zero_faults() {
    for (name, cmd, message) in [
        ("fails", "false", "cannot prove no faults"),
        ("empty", "true", "answered with no record at all"),
        (
            "cut",
            "head -c 300 events.xml",
            "event log output ends inside a record",
        ),
    ] {
        let fx = Fx::new(&format!("log_{name}"));
        let out = fx.rig(
            &["run", "spec.json", "--out", "out"],
            &[("RIG_EVENTLOG_CMD", cmd)],
        );
        expect(&out, 2, message);
        assert!(!fx.child_ran(), "{name}");
    }
    let fx = Fx::new("log_message");
    let message = "cat events.xml; echo 'The query could not be answered.'";
    let out = fx.rig(&["check", "profile.json"], &[("RIG_EVENTLOG_CMD", message)]);
    expect(&out, 2, "text that is not a record: `The query could not");
    let fx = Fx::new("log_empty_later");
    fx.child(": > events.xml");
    expect(&fx.run(), 11, "fault check failed after repeat 1");
}

fn display_reset(record: u64) -> String {
    fixture("events-4101-amd.xml")
        .replace("<EventRecordID>5001<", &format!("<EventRecordID>{record}<"))
}

#[test]
fn a_new_record_counts_when_an_old_one_drops_out() {
    let clear = fixture("events-cleared.xml");
    let clear = clear.lines().last().unwrap();
    for (name, old, new, message) in [
        (
            "fault",
            display_reset(5001),
            display_reset(5900),
            "driver fault seen after repeat 2",
        ),
        (
            "clear",
            clear.to_string(),
            clear.replace(">5001<", ">5900<"),
            "event log was cleared",
        ),
    ] {
        assert_ne!(old, new);
        let fx = Fx::new(&format!("drops_out_{name}"));
        fx.write("events.xml", &old);
        fx.write("next.xml", &new);
        fx.child("if [ $c = 2 ]; then cp next.xml events.xml; fi");
        expect(&fx.run(), 11, message);
        assert_eq!(
            fx.json("manifest.json")["fault_baseline"],
            i32::from(name == "fault")
        );
    }
}

#[test]
fn clearing_another_log_stops_nothing() {
    let fx = Fx::new("clearing_another_log_stops_nothing");
    let user_data = "<Channel>System</Channel></LogFileCleared>";
    let system = fixture("events-cleared.xml");
    let other = system.replace(user_data, &user_data.replace("System", "Application"));
    assert_ne!(system, other);
    fx.write("next.xml", &other);
    fx.child("if [ $c = 2 ]; then cp next.xml events.xml; fi");
    expect(&fx.run(), 0, "verdict Ok");
}

/// Without RIG_EVENTLOG_CMD the rig asks `wevtutil` twice; a script of that name answers here.
#[test]
fn the_default_event_log_command_is_two_queries() {
    let run = |name: &str, matching: &str| {
        let fx = Fx::new(&format!("wevtutil_{name}"));
        fx.write("matching.xml", matching);
        fx.write(
            "bin/wevtutil",
            "#!/bin/sh\necho \"$@\" >> wevtutil_args.txt\ncase \"$4\" in\n\
             /c:1) cat events.xml;;\n/q:*) if [ -f count ]; then cat matching.xml; fi;;\nesac\n",
        );
        let script = fx.work.join("bin/wevtutil");
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let path = format!(
            "{}:{}",
            fx.work.join("bin").display(),
            std::env::var("PATH").unwrap()
        );
        let out = fx.rig(
            &["run", "spec.json", "--out", "out"],
            &[("RIG_EVENTLOG_CMD", ""), ("PATH", &path)],
        );
        (fx, out)
    };

    let (fx, out) = run("clean", "");
    expect(&out, 0, "verdict Ok");
    let asked = fx.read("wevtutil_args.txt");
    let asked: Vec<&str> = asked.lines().collect();
    assert_eq!(asked.len(), 8, "two before the run and two per repeat");
    for pair in asked.chunks(2) {
        assert_eq!(pair[0], "qe System /f:xml /c:1 /rd:true");
        assert!(
            pair[1].starts_with("qe System /f:xml /q:*[System[Provider[@Name='Display' or "),
            "{}",
            pair[1]
        );
        assert_eq!(pair[1], asked[1], "the start time must not slide");
    }

    let (_, out) = run("fault", &display_reset(5001));
    expect(
        &out,
        11,
        "driver fault seen after repeat 1 (1 vs baseline 0)",
    );
    let (_, out) = run("message", "The query could not be answered.");
    expect(&out, 11, "text that is not a record");
}

#[test]
fn a_late_record_after_the_last_repeat_is_seen() {
    let fx = Fx::new("a_late_record_after_the_last_repeat_is_seen");
    fx.write("next.xml", &fixture("events-4101-amd.xml"));
    fx.child("if [ $c = 3 ]; then (sleep 0.5; cp next.xml events.xml) > /dev/null 2>&1 & fi");
    let out = fx.rig(
        &["run", "spec.json", "--out", "out"],
        &[("RIG_EVENT_SETTLE_MS", "1500")],
    );
    expect(&out, 11, "driver fault seen after repeat 3");
}

// ---- The helper process ----

#[test]
fn the_helper_ends_with_the_rig() {
    let fx = Fx::new("the_helper_ends_with_the_rig");
    expect(&fx.check(), 0, "card: 0000:03:00.0");
    assert_gone(&fx.read("helper_pid.txt"));
    assert_eq!(
        fx.read("stdin_closed.txt").trim(),
        "closed",
        "the helper must be asked before it is killed"
    );
}

#[test]
fn a_helper_that_ignores_its_stdin_is_killed() {
    let fx = Fx::new("a_helper_that_ignores_its_stdin_is_killed");
    let deaf = FAKE_HELPER.replace("kill -9 $$", ":");
    assert_ne!(deaf, FAKE_HELPER);
    fx.write("fake-sensors.sh", &deaf);
    expect(&fx.check(), 0, "card: 0000:03:00.0");
    assert_gone(&fx.read("helper_pid.txt"));
}
