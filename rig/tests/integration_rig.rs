#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const OD_GOOD: &str = "OD_SCLK:\n0: 500Mhz\n1: 3000Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\nOD_RANGE:\nSCLK:     500Mhz       5000Mhz\nMCLK:      97Mhz       1500Mhz\nVDDGFX_OFFSET:    -450mv          0mv\nOD_VDDGFX_OFFSET:\n-25mV\n";
const PROFILE_JSON: &str = r#"{
  "name": "7900xt-oc",
  "vendor": "0x1002",
  "device": "0x744c",
  "od_lines": ["OD_SCLK:", "0: 500Mhz", "1: 3000Mhz", "OD_MCLK:", "0: 97Mhz", "1: 1250MHz", "OD_VDDGFX_OFFSET:", "-25mV"],
  "power_cap_w": 330
}"#;

struct Fx {
    work: PathBuf,
    sysroot: PathBuf,
    device: PathBuf,
    journal: PathBuf,
}

impl Fx {
    fn new(name: &str) -> Self {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/rig-test")
            .join(name);
        let _ = fs::remove_dir_all(&base);
        let work = base.join("work");
        let sysroot = base.join("sysroot");
        let device = sysroot.join("pci/0000:03:00.0");
        let hwmon = device.join("hwmon/hwmon3");
        fs::create_dir_all(&hwmon).unwrap();
        fs::create_dir_all(&work).unwrap();
        let journal = base.join("journal.txt");
        fs::write(&journal, "").unwrap();
        let fx = Fx {
            work,
            sysroot: sysroot.clone(),
            device: device.clone(),
            journal,
        };
        fx.write_dev("vendor", "0x1002\n");
        fx.write_dev("device", "0x744c\n");
        fx.write_dev("subsystem_vendor", "0x1002\n");
        fx.write_dev("subsystem_device", "0x744d\n");
        fx.write_dev("vbios_version", "113-8E4710X-001\n");
        fx.write_dev("gpu_busy_percent", "0\n");
        fx.write_dev("pp_od_clk_voltage", OD_GOOD);
        fx.write_dev("hwmon/hwmon3/freq1_label", "sclk\n");
        fx.write_dev("hwmon/hwmon3/freq1_input", "500000000\n");
        fx.write_dev("hwmon/hwmon3/freq2_label", "mclk\n");
        fx.write_dev("hwmon/hwmon3/freq2_input", "97000000\n");
        fx.write_dev("hwmon/hwmon3/temp1_label", "edge\n");
        fx.write_dev("hwmon/hwmon3/temp1_input", "35000\n");
        fx.write_dev("hwmon/hwmon3/temp2_label", "junction\n");
        fx.write_dev("hwmon/hwmon3/temp2_input", "40000\n");
        fx.write_dev("hwmon/hwmon3/temp3_label", "mem\n");
        fx.write_dev("hwmon/hwmon3/temp3_input", "45000\n");
        fx.write_dev("hwmon/hwmon3/power1_label", "PPT\n");
        fx.write_dev("hwmon/hwmon3/power1_cap", "330000000\n");
        fx.write_dev("hwmon/hwmon3/power1_average", "20000000\n");
        let card0 = sysroot.join("sys/class/drm/card0");
        fs::create_dir_all(&card0).unwrap();
        std::os::unix::fs::symlink(&device, card0.join("device")).unwrap();
        fx.write_work("profile.json", PROFILE_JSON, false);
        fx
    }

    fn write_dev(&self, rel: &str, content: &str) {
        let p = self.device.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, content).unwrap();
    }
    fn dev_path(&self, rel: &str) -> PathBuf {
        self.device.join(rel)
    }
    fn write_work(&self, rel: &str, content: &str, exec: bool) {
        let p = self.work.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, content).unwrap();
        if exec {
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    fn stub(&self, body: &str) {
        self.write_work("stub.sh", &format!("#!/bin/sh\n{body}\n"), true);
    }
    fn good_stub(&self) {
        self.stub(
            "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
             printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
             printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
             printf 'RIG mark=timed-end\\n'",
        );
    }
    fn stub_values(&self, values: &[&str]) {
        let mut body = String::from(
            "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\nv=",
        );
        body.push_str(values.last().unwrap_or(&"100"));
        body.push_str("\ncase $c in\n");
        for (i, v) in values.iter().enumerate() {
            body.push_str(&format!("{}) v={};;\n", i + 1, v));
        }
        body.push_str(
            "esac\nprintf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
             printf 'RIG metric=read_gbps value=%s unit=GB/s\\n' \"$v\"\n\
             printf 'RIG metric=copy_gbps value=%s unit=GB/s\\n' \"$v\"\n\
             printf 'RIG mark=timed-end\\n'",
        );
        self.stub(&body);
    }
    // The cool-down writer runs under setsid so it survives the
    // process-group kill on a thermal stop (it is not in the child's group).
    fn thermal_stub(&self, values: &[&str], thermal_attempts: &[usize]) {
        let junction = self
            .dev_path("hwmon/hwmon3/temp2_input")
            .display()
            .to_string();
        let mut body = String::from(
            "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\nv=",
        );
        body.push_str(values.last().unwrap_or(&"100"));
        body.push_str("\ncase $c in\n");
        for (i, v) in values.iter().enumerate() {
            body.push_str(&format!("{}) v={};;\n", i + 1, v));
        }
        let pat = thermal_attempts
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join("|");
        body.push_str(&format!(
            "esac\nprintf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
             printf 'RIG metric=read_gbps value=%s unit=GB/s\\n' \"$v\"\n\
             printf 'RIG metric=copy_gbps value=%s unit=GB/s\\n' \"$v\"\n\
             case $c in {pat}) printf '96000\\n' > '{junction}'; setsid sh -c \"sleep 0.4; printf '40000\\n' > '{junction}'\" >/dev/null 2>&1 & sleep 5;; esac\n\
             printf 'RIG mark=timed-end\\n'",
        ));
        self.stub(&body);
    }
    fn spec(&self, repeats: u32, timeout_s: u64, spread: f64, metrics: &str) {
        let json = format!(
            "{{\n  \"name\": \"bandwidth-1g\",\n  \"argv\": [\"./stub.sh\"],\n  \"repeats\": {repeats},\n  \"max_spread_pct\": {spread},\n  \"timeout_s\": {timeout_s},\n  \"profile\": \"profile.json\",\n  \"metrics\": {metrics}\n}}"
        );
        self.write_work("spec.json", &json, false);
    }
    fn spec_default(&self) {
        self.spec(
            3,
            30,
            10.0,
            r#"[{"name": "read_gbps", "unit": "GB/s"}, {"name": "copy_gbps", "unit": "GB/s"}]"#,
        );
    }
    fn run(&self, args: &[&str]) -> Output {
        self.run_env(args, &[])
    }
    fn run_env(&self, args: &[&str], extra: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rig"));
        cmd.current_dir(&self.work)
            .env("RIG_SYSFS_ROOT", &self.sysroot)
            .env("RIG_JOURNAL_CMD", format!("cat {}", self.journal.display()))
            .env("RIG_STEADY_MS", "100")
            .env("RIG_WAIT_LIMIT_S", "5")
            .env("RIG_SAMPLE_MS", "5")
            .args(args);
        for (k, v) in extra {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }
    fn out(&self) -> PathBuf {
        self.work.join("out")
    }
    fn run_ok_spec(&self) -> Output {
        self.run(&["run", "spec.json", "--out", "out"])
    }
    fn only_run_dir(&self) -> PathBuf {
        let roots = self.work.join("build/rig-runs");
        let entries: Vec<_> = fs::read_dir(&roots).unwrap().flatten().collect();
        assert_eq!(entries.len(), 1, "expected one run dir in {roots:?}");
        entries[0].path()
    }
}

fn code(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}
fn assert_code(out: &Output, want: i32) {
    assert_eq!(
        code(out),
        want,
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}
fn summary_of(dir: &Path) -> serde_json::Value {
    read_json(&dir.join("summary.json"))
}
fn verdict_of(dir: &Path, metric: &str) -> String {
    let s = summary_of(dir);
    for m in s["metrics"].as_array().unwrap() {
        if m["name"] == metric {
            return m["verdict"].as_str().unwrap().to_string();
        }
    }
    panic!("metric {metric} not in summary");
}
fn status_kind(repeat: &serde_json::Value) -> String {
    let st = &repeat["status"];
    if let Some(s) = st.as_str() {
        return s.to_string();
    }
    if let Some(obj) = st.as_object() {
        if let Some(k) = obj.keys().next() {
            return k.clone();
        }
    }
    String::new()
}
fn repeat_json(dir: &Path, i: usize) -> serde_json::Value {
    read_json(&dir.join(format!("repeat-{i}.json")))
}
fn add_card1(fx: &Fx) {
    let card1 = fx.sysroot.join("sys/class/drm/card1");
    fs::create_dir_all(&card1).unwrap();
    std::os::unix::fs::symlink(&fx.device, card1.join("device")).unwrap();
}

// ---- Section 1: gates and exit codes ----

#[test]
fn ok_three_repeats() {
    let fx = Fx::new("ok_three_repeats");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let dir = fx.out();
    assert_eq!(verdict_of(&dir, "read_gbps"), "Ok");
    assert_eq!(verdict_of(&dir, "copy_gbps"), "Ok");
    for f in ["manifest.json", "summary.json", "summary.md"] {
        assert!(dir.join(f).exists(), "{f}");
    }
    for i in 1..=3 {
        assert!(dir.join(format!("repeat-{i}.json")).exists());
        assert!(dir.join(format!("stdout-{i}.txt")).exists());
        assert!(dir.join(format!("stderr-{i}.txt")).exists());
    }
}

#[test]
fn usage_no_args() {
    let fx = Fx::new("usage_no_args");
    let out = fx.run(&[]);
    assert_code(&out, 1);
    assert!(!fx.work.join("build").exists());
}

#[test]
fn usage_bad_flag() {
    let fx = Fx::new("usage_bad_flag");
    let out = fx.run(&["--bogus"]);
    assert_code(&out, 1);
    assert!(!fx.work.join("build").exists());
}

#[test]
fn usage_repeats_2() {
    let fx = Fx::new("usage_repeats_2");
    fx.stub("touch marker\n");
    fx.spec_default();
    let out = fx.run(&["run", "spec.json", "--out", "out", "--repeats", "2"]);
    assert_code(&out, 1);
    assert!(!fx.work.join("marker").exists());
    assert!(!fx.out().exists());
}

#[test]
fn spec_repeats_below_3() {
    let fx = Fx::new("spec_repeats_below_3");
    fx.stub("touch marker\n");
    fx.spec(
        2,
        30,
        10.0,
        r#"[{"name": "read_gbps", "unit": "GB/s"}, {"name": "copy_gbps", "unit": "GB/s"}]"#,
    );
    assert_code(&fx.run_ok_spec(), 1);
    fx.spec_default();
    assert_code(
        &fx.run(&["run", "spec.json", "--out", "out", "--repeats", "2"]),
        1,
    );
    assert!(!fx.work.join("marker").exists());
}

#[test]
fn spec_unparsable() {
    let fx = Fx::new("spec_unparsable");
    fx.write_work("spec.json", "{broken", false);
    let out = fx.run(&["run", "spec.json", "--out", "out"]);
    assert_code(&out, 1);
    assert!(String::from_utf8_lossy(&out.stderr).contains("spec.json"));
}

#[test]
fn profile_missing() {
    let fx = Fx::new("profile_missing");
    fx.spec_default();
    fs::remove_file(fx.work.join("profile.json")).unwrap();
    let out = fx.run(&["run", "spec.json", "--out", "out"]);
    assert_code(&out, 1);
    assert!(String::from_utf8_lossy(&out.stderr).contains("profile.json"));
}

#[test]
fn card_none() {
    let fx = Fx::new("card_none");
    fs::remove_file(fx.sysroot.join("sys/class/drm/card0/device")).unwrap();
    fx.stub("touch marker\n");
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 2);
    assert!(!fx.work.join("marker").exists());
}

#[test]
fn card_wrong_ids() {
    let fx = Fx::new("card_wrong_ids");
    fx.write_dev("device", "0x744d\n");
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn card_two_matching() {
    let fx = Fx::new("card_two_matching");
    add_card1(&fx);
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 2);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("2") || text.contains("two"), "{text}");
}

#[test]
fn od_mismatch_value() {
    let fx = Fx::new("od_mismatch_value");
    fx.write_dev(
        "pp_od_clk_voltage",
        &OD_GOOD.replace("1: 3000Mhz", "1: 2900Mhz"),
    );
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 2);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("1: 3000Mhz"), "{text}");
    assert!(text.contains("pp_od_clk_voltage"), "{text}");
}

#[test]
fn od_missing_line() {
    let fx = Fx::new("od_missing_line");
    fx.write_dev("pp_od_clk_voltage", &OD_GOOD.replace("0: 97Mhz\n", ""));
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn od_wrong_order() {
    let fx = Fx::new("od_wrong_order");
    fx.write_dev(
        "pp_od_clk_voltage",
        &OD_GOOD.replace("0: 500Mhz\n1: 3000Mhz", "1: 3000Mhz\n0: 500Mhz"),
    );
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn cap_mismatch() {
    let fx = Fx::new("cap_mismatch");
    fx.write_dev("hwmon/hwmon3/power1_cap", "300000000\n");
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn cap_garbled() {
    let fx = Fx::new("cap_garbled");
    fx.write_dev("hwmon/hwmon3/power1_cap", "abc\n");
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn fault_baseline_counted() {
    let fx = Fx::new("fault_baseline_counted");
    let mut lines = String::new();
    for _ in 0..3 {
        lines.push_str("amdgpu 0000:03:00.0: GPU reset begin\n");
    }
    fs::write(&fx.journal, lines).unwrap();
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let manifest = read_json(&fx.out().join("manifest.json"));
    assert_eq!(manifest["fault_baseline"], 3);
}

fn fault_stub(fx: &Fx, attempt: usize, line: &str) {
    let body = format!(
        "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         case $c in {attempt}) printf '%s\\n' '{line}' >> '{}';; esac\n\
         printf 'RIG mark=timed-end\\n'",
        fx.journal.display()
    );
    fx.stub(&body);
}

#[test]
fn fault_new_in_repeat() {
    let fx = Fx::new("fault_new_in_repeat");
    fault_stub(&fx, 2, "amdgpu 0000:03:00.0 ring gfx timeout");
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 11);
    assert!(fx.out().join("repeat-1.json").exists());
    assert!(fx.out().join("repeat-2.json").exists());
    assert!(
        !fx.out().join("summary.json").exists(),
        "no summary claiming Ok"
    );
}

#[test]
fn fault_other_card_or_word() {
    let lines = [
        "amdgpu 0000:04:00.0 ring gfx timeout",
        "amdgpu 0000:03:00.0 something ordinary happened",
        "kernel 0000:03:00.0 timeout happened",
    ];
    for (i, line) in lines.iter().enumerate() {
        let fx = Fx::new(&format!("fault_other_{i}"));
        fault_stub(&fx, 1, line);
        fx.spec_default();
        let out = fx.run_ok_spec();
        assert_code(&out, 0);
    }
}

#[test]
fn fault_case_insensitive() {
    let fx = Fx::new("fault_case_insensitive");
    fault_stub(&fx, 1, "AMDGPU 0000:03:00.0: PAGE FAULT");
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 11);
}

#[test]
fn fault_each_keyword() {
    for (i, kw) in [
        "reset",
        "timeout",
        "page fault",
        "GCVM_L2_PROTECTION_FAULT",
        "hang",
    ]
    .iter()
    .enumerate()
    {
        let fx = Fx::new(&format!("fault_kw_{i}"));
        fault_stub(&fx, 1, &format!("amdgpu 0000:03:00.0: x {kw} y"));
        fx.spec_default();
        let out = fx.run_ok_spec();
        assert_code(&out, 11);
    }
}

#[test]
fn journal_cmd_fails() {
    let fx = Fx::new("journal_cmd_fails");
    fx.stub("touch marker\n");
    fx.spec_default();
    let out = fx.run_env(
        &["run", "spec.json", "--out", "out"],
        &[("RIG_JOURNAL_CMD", "false")],
    );
    assert_code(&out, 2);
    assert!(!fx.work.join("marker").exists());
}

#[test]
fn idle_wait_ok() {
    let fx = Fx::new("idle_wait_ok");
    fx.write_dev("gpu_busy_percent", "50\n");
    fx.good_stub();
    fx.spec_default();
    let started = Instant::now();
    let child = Command::new(env!("CARGO_BIN_EXE_rig"))
        .current_dir(&fx.work)
        .env("RIG_SYSFS_ROOT", &fx.sysroot)
        .env("RIG_JOURNAL_CMD", format!("cat {}", fx.journal.display()))
        .env("RIG_STEADY_MS", "100")
        .env("RIG_WAIT_LIMIT_S", "5")
        .env("RIG_SAMPLE_MS", "5")
        .args(["run", "spec.json", "--out", "out"])
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    fx.write_dev("gpu_busy_percent", "0\n");
    let out = child.wait_with_output().unwrap();
    assert!(started.elapsed() >= Duration::from_millis(300));
    assert_code(&out, 0);
}

#[test]
fn idle_never() {
    let fx = Fx::new("idle_never");
    fx.write_dev("gpu_busy_percent", "80\n");
    fx.stub("touch marker\n");
    fx.spec_default();
    let out = fx.run_env(
        &["run", "spec.json", "--out", "out"],
        &[("RIG_WAIT_LIMIT_S", "1")],
    );
    assert_code(&out, 2);
    assert!(!fx.work.join("marker").exists());
}

#[test]
fn cool_never() {
    let fx = Fx::new("cool_never");
    fx.write_dev("hwmon/hwmon3/temp2_input", "70000\n");
    fx.stub("touch marker\n");
    fx.spec_default();
    let out = fx.run_env(
        &["run", "spec.json", "--out", "out"],
        &[("RIG_WAIT_LIMIT_S", "1")],
    );
    assert_code(&out, 2);
    assert!(!fx.work.join("marker").exists());
}

#[test]
fn cool_between_repeats() {
    let fx = Fx::new("cool_between_repeats");
    let junction = fx
        .dev_path("hwmon/hwmon3/temp2_input")
        .display()
        .to_string();
    let body = format!(
        "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\n\
         date +%s%3N >> starts.txt\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         if [ $c -eq 1 ]; then printf '70000\\n' > '{junction}'; (sleep 0.6; printf '40000\\n' > '{junction}') >/dev/null 2>&1 & fi\n\
         printf 'RIG mark=timed-end\\n'"
    );
    fx.stub(&body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let starts: Vec<i64> = fs::read_to_string(fx.work.join("starts.txt"))
        .unwrap()
        .lines()
        .map(|l| l.trim().parse().unwrap())
        .collect();
    assert!(starts.len() >= 2);
    assert!(
        starts[1] - starts[0] > 600,
        "repeat 2 must start only after cooling: {starts:?}"
    );
}

#[test]
fn child_nonzero() {
    let fx = Fx::new("child_nonzero");
    let body = "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\n\
                printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
                printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
                printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
                printf 'RIG mark=timed-end\\n'\n\
                if [ $c -eq 2 ]; then exit 3; fi";
    fx.stub(body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 4);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 2)), "Failed");
}

#[test]
fn child_timeout() {
    let fx = Fx::new("child_timeout");
    fx.stub("printf 'RIG mark=timed-start\\n'\nsleep 0.05\necho $$ > pid.txt\nexec sleep 30");
    fx.spec_default_timeout(1);
    let started = Instant::now();
    let out = fx.run_ok_spec();
    assert!(started.elapsed() < Duration::from_secs(6));
    assert_code(&out, 4);
    let repeat = repeat_json(&fx.out(), 1);
    assert_eq!(status_kind(&repeat), "Failed");
    let reason = repeat["reason"].as_str().unwrap_or("");
    assert!(reason.contains("timed out"), "reason: {reason}");
    let pid: i64 = fs::read_to_string(fx.work.join("pid.txt"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    for _ in 0..20 {
        if !Path::new(&format!("/proc/{pid}")).exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        !Path::new(&format!("/proc/{pid}")).exists(),
        "child pid {pid} still alive"
    );
}

impl Fx {
    fn spec_default_timeout(&self, timeout_s: u64) {
        self.spec(
            3,
            timeout_s,
            10.0,
            r#"[{"name": "read_gbps", "unit": "GB/s"}, {"name": "copy_gbps", "unit": "GB/s"}]"#,
        );
    }
}

#[test]
fn spread_too_high() {
    let fx = Fx::new("spread_too_high");
    fx.stub_values(&["100", "100", "130"]);
    // copy_gbps follows read in stub_values; override by using single-metric spec
    fx.spec(3, 30, 10.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    let out = fx.run_ok_spec();
    assert_code(&out, 3);
    assert_eq!(verdict_of(&fx.out(), "read_gbps"), "Spread");
    assert!(fx.out().join("summary.md").exists());
}

#[test]
fn too_few_ok() {
    // Void, Ok, Ok, Void, Void: third void stops the run (exit 6) with n=2 -> TooFew.
    let fx = Fx::new("too_few_ok");
    fx.thermal_stub(&["100", "100", "100", "100", "100"], &[1, 4, 5]);
    fx.spec(3, 30, 10.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    let out = fx.run_ok_spec();
    assert_code(&out, 6);
    assert_eq!(verdict_of(&fx.out(), "read_gbps"), "TooFew");
}

#[test]
fn thermal_void_then_ok() {
    let fx = Fx::new("thermal_void_then_ok");
    fx.thermal_stub(&["100", "100", "100", "100"], &[1]);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
    assert_eq!(summary_of(&fx.out())["void_count"], 1);
}

#[test]
fn void_limit() {
    let fx = Fx::new("void_limit");
    fx.thermal_stub(&["100", "100", "100", "100"], &[1, 2, 3, 4]);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 6);
    assert!(fx.out().join("repeat-3.json").exists());
    assert!(!fx.out().join("repeat-4.json").exists());
    assert_eq!(summary_of(&fx.out())["void_count"], 3);
}

#[test]
fn run_folder_default() {
    let fx = Fx::new("run_folder_default");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run(&["run", "spec.json"]);
    assert_code(&out, 0);
    let dir = fx.only_run_dir();
    let name = dir.file_name().unwrap().to_string_lossy().to_string();
    assert!(name.ends_with("-bandwidth-1g"), "{name}");
    assert!(name.contains('T'), "{name}");
    assert!(dir.join("summary.json").exists());
}

#[test]
fn run_folder_out() {
    let fx = Fx::new("run_folder_out");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run(&["run", "spec.json", "--out", "myout"]);
    assert_code(&out, 0);
    assert!(fx.work.join("myout/summary.json").exists());
    assert!(fx.work.join("myout/manifest.json").exists());
}

#[test]
fn check_ok() {
    let fx = Fx::new("check_ok");
    let out = fx.run(&["check", "profile.json"]);
    assert_code(&out, 0);
    assert!(String::from_utf8_lossy(&out.stdout).contains("0000:03:00.0"));
    assert!(!fx.work.join("build").exists());
}

#[test]
fn check_refused() {
    let fx = Fx::new("check_refused");
    fx.write_dev("hwmon/hwmon3/power1_cap", "300000000\n");
    let out = fx.run(&["check", "profile.json"]);
    assert_code(&out, 2);
    assert!(!fx.work.join("build").exists());
}

#[test]
fn manifest_contents() {
    let fx = Fx::new("manifest_contents");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let m = read_json(&fx.out().join("manifest.json"));
    assert_eq!(m["spec"]["name"], "bandwidth-1g");
    assert_eq!(m["profile"]["name"], "7900xt-oc");
    let sha_out = Command::new("sha256sum")
        .arg("./stub.sh")
        .current_dir(&fx.work)
        .output()
        .unwrap();
    let sha = String::from_utf8_lossy(&sha_out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .to_string();
    assert_eq!(m["argv0_sha256"], sha);
    assert_eq!(m["card"]["pci_address"], "0000:03:00.0");
    assert_eq!(m["card"]["vendor"], "0x1002");
    assert_eq!(m["card"]["device"], "0x744c");
    assert!(m["card"]["vbios_version"]
        .as_str()
        .unwrap_or("")
        .contains("113-"));
    assert!(m["card"]["pp_od_clk_voltage"]
        .as_str()
        .unwrap_or("")
        .contains("OD_SCLK:"));
    assert_eq!(m["card"]["power1_cap"], 330_000_000);
    assert_eq!(m["fault_baseline"], 0);
    assert!(m["start_utc"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(m["end_utc"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(m["git_head"].as_str().map(|s| s.len()), Some(40));
}

// ---- Section 2: deliberate-break rows not already covered above ----

#[test]
fn od_substring_trap() {
    let fx = Fx::new("od_substring_trap");
    fx.write_dev(
        "pp_od_clk_voltage",
        "OD_SCLK:x\nx0: 500Mhz\nx1: 3000Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\nOD_VDDGFX_OFFSET:\n-25mV\n",
    );
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn label_swap() {
    let fx = Fx::new("label_swap");
    fx.write_dev("hwmon/hwmon3/freq1_label", "mclk\n");
    fx.write_dev("hwmon/hwmon3/freq1_input", "97000000\n");
    fx.write_dev("hwmon/hwmon3/freq2_label", "sclk\n");
    fx.write_dev("hwmon/hwmon3/freq2_input", "2500000000\n");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let clocks = &repeat_json(&fx.out(), 1)["clocks"];
    assert_eq!(clocks["sclk_median"], 2500.0);
    assert_eq!(clocks["mclk_median"], 97.0);
}

#[test]
fn label_swap_temp() {
    let fx = Fx::new("label_swap_temp");
    // junction is temp1 here; mem is temp2. Stub heats temp1 (junction).
    fx.write_dev("hwmon/hwmon3/temp1_label", "junction\n");
    fx.write_dev("hwmon/hwmon3/temp1_input", "40000\n");
    fx.write_dev("hwmon/hwmon3/temp2_label", "mem\n");
    fx.write_dev("hwmon/hwmon3/temp2_input", "50000\n");
    let junction = fx
        .dev_path("hwmon/hwmon3/temp1_input")
        .display()
        .to_string();
    let body = format!(
        "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         if [ $c -eq 1 ]; then printf '96000\\n' > '{junction}'; setsid sh -c \"sleep 0.4; printf '40000\\n' > '{junction}'\" >/dev/null 2>&1 & sleep 5; fi\n\
         printf 'RIG mark=timed-end\\n'"
    );
    fx.stub(&body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
}

#[test]
fn metric_missing() {
    let fx = Fx::new("metric_missing");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 4);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Failed");
}

#[test]
fn metric_twice() {
    for (i, second) in ["100", "999"].iter().enumerate() {
        let fx = Fx::new(&format!("metric_twice_{i}"));
        fx.stub(&format!(
            "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
             printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
             printf 'RIG metric=read_gbps value={second} unit=GB/s\\n'\n\
             printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
             printf 'RIG mark=timed-end\\n'"
        ));
        fx.spec_default();
        let out = fx.run_ok_spec();
        assert_code(&out, 4);
        assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Failed");
    }
}

#[test]
fn void_excluded() {
    let fx = Fx::new("void_excluded");
    fx.thermal_stub(&["100", "100", "9999", "100"], &[3]);
    fx.spec(3, 30, 10.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let s = summary_of(&fx.out());
    assert_eq!(s["void_count"], 1);
    let m = &s["metrics"][0];
    assert_eq!(m["median"], 100.0);
    assert_eq!(m["spread_pct"], 0.0);
    assert_eq!(m["verdict"], "Ok");
}

#[test]
fn window_clip() {
    let fx = Fx::new("window_clip");
    let freq = fx
        .dev_path("hwmon/hwmon3/freq1_input")
        .display()
        .to_string();
    let body = format!(
        "printf '100000000\\n' > '{freq}'\n\
         sleep 0.2\n\
         printf 'RIG mark=timed-start\\n'\n\
         printf '2500000000\\n' > '{freq}'\n\
         sleep 0.05\n\
         printf 'RIG mark=timed-end\\n'\n\
         printf '100000000\\n' > '{freq}'\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         sleep 0.3"
    );
    fx.stub(&body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let clocks = &repeat_json(&fx.out(), 1)["clocks"];
    assert_eq!(clocks["sclk_median"], 2500.0);
}

#[test]
fn garbled_sclk() {
    let fx = Fx::new("garbled_sclk");
    let freq = fx
        .dev_path("hwmon/hwmon3/freq1_input")
        .display()
        .to_string();
    let body = format!(
        "printf 'x\\n' > '{freq}'\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         sleep 0.25\n\
         printf '2500000000\\n' > '{freq}'\n\
         sleep 0.25\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'"
    );
    fx.stub(&body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let clocks = &repeat_json(&fx.out(), 1)["clocks"];
    assert_eq!(clocks["sclk_median"], 2500.0);
}

#[test]
fn garbled_hotspot() {
    let fx = Fx::new("garbled_hotspot");
    fx.write_dev("hwmon/hwmon3/temp2_input", "x\n");
    fx.stub(
        "date +%s%3N >> child_start.txt\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let started_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let child = Command::new(env!("CARGO_BIN_EXE_rig"))
        .current_dir(&fx.work)
        .env("RIG_SYSFS_ROOT", &fx.sysroot)
        .env("RIG_JOURNAL_CMD", format!("cat {}", fx.journal.display()))
        .env("RIG_STEADY_MS", "100")
        .env("RIG_WAIT_LIMIT_S", "5")
        .env("RIG_SAMPLE_MS", "5")
        .args(["run", "spec.json", "--out", "out"])
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(350));
    fx.write_dev("hwmon/hwmon3/temp2_input", "40000\n");
    let out = child.wait_with_output().unwrap();
    let child_start_text = fs::read_to_string(fx.work.join("child_start.txt")).unwrap();
    let child_start_ms: i64 = child_start_text
        .lines()
        .next()
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        child_start_ms - started_ms >= 300,
        "child started {}ms after rig start; garbage hotspot must not pass the cool wait",
        child_start_ms - started_ms
    );
    assert_code(&out, 0);
}

#[test]
fn heat_kill() {
    let fx = Fx::new("heat_kill");
    let junction = fx
        .dev_path("hwmon/hwmon3/temp2_input")
        .display()
        .to_string();
    let body = format!(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf '95000\\n' > '{junction}'\n\
         setsid sh -c \"sleep 0.3; printf '40000\\n' > '{junction}'\" >/dev/null 2>&1 &\n\
         exec sleep 30"
    );
    fx.stub(&body);
    fx.spec_default_timeout(5);
    let started = Instant::now();
    let out = fx.run_ok_spec();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "thermal kill must finish quickly, took {:?}",
        started.elapsed()
    );
    assert_code(&out, 6);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
}

#[test]
fn fault_last_repeat() {
    let fx = Fx::new("fault_last_repeat");
    fault_stub(&fx, 3, "amdgpu 0000:03:00.0: GPU reset begin");
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 11);
    assert!(fx.out().join("repeat-3.json").exists());
    assert!(!fx.out().join("summary.json").exists());
}

#[test]
fn fresh_process_per_repeat() {
    let fx = Fx::new("fresh_process_per_repeat");
    fx.stub(
        "echo $$ >> pids.txt\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let pid_text = fs::read_to_string(fx.work.join("pids.txt")).unwrap();
    let pids: Vec<&str> = pid_text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(pids.len(), 3);
    let mut uniq = pids.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), 3, "3 distinct PIDs expected: {pids:?}");
}

fn rust_sources(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            found.extend(rust_sources(&p));
        } else if p.extension().is_some_and(|e| e == "rs") {
            found.push(p);
        }
    }
    found
}

/// Every name in `text` that starts with `prefix`, such as RIG_SAMPLE_MS.
fn names<'a>(text: &'a str, prefix: &str) -> Vec<&'a str> {
    text.match_indices(prefix)
        .map(|(at, _)| {
            let rest = &text[at..];
            let end = rest[prefix.len()..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .map_or(rest.len(), |n| prefix.len() + n);
            &rest[..end]
        })
        .collect()
}

#[test]
fn help_names_every_variable_and_option() {
    let fx = Fx::new("help_names_every_variable_and_option");
    let out = fx.run(&["--help"]);
    assert_code(&out, 0);
    let help = String::from_utf8(out.stdout).unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let read = |file: &Path| fs::read_to_string(file).unwrap();
    let sources: String = rust_sources(&src).iter().map(|f| read(f)).collect();
    let main = read(&src.join("main.rs"));
    let mut wanted = names(&sources, "RIG_");
    // The command line is compared with `a == "--name"`.
    wanted.extend(
        names(&main, "a == \"--")
            .iter()
            .map(|n| n.trim_start_matches("a == \"")),
    );
    for known in ["RIG_SENSOR_CMD", "RIG_SAMPLE_MS", "--profile", "--help"] {
        assert!(wanted.contains(&known), "the scan must find {known}");
    }
    for name in wanted {
        assert!(help.contains(name), "rig --help does not name {name}");
    }
}

#[test]
fn never_open_dev() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = rust_sources(&src);
    assert!(
        files.contains(&src.join("main.rs")),
        "the scan must reach the source files: {files:?}"
    );
    for file in files {
        let text = fs::read_to_string(&file).unwrap();
        for node in ["/dev/dri", "/dev/kfd"] {
            assert!(
                !text.contains(node),
                "{} must never mention {node}",
                file.display()
            );
        }
    }
}

#[test]
fn profile_before_start_marker() {
    let fx = Fx::new("profile_before_start_marker");
    fx.write_dev(
        "pp_od_clk_voltage",
        &OD_GOOD.replace("1: 3000Mhz", "1: 2900Mhz"),
    );
    fx.stub("touch marker\n");
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 2);
    assert!(!fx.work.join("marker").exists());
}

// ---- Section 3: edge inputs ----

#[test]
fn sysfs_value_empty() {
    let fx = Fx::new("sysfs_value_empty");
    let freq = fx
        .dev_path("hwmon/hwmon3/freq1_input")
        .display()
        .to_string();
    let body = format!(
        "printf '' > '{freq}'\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         sleep 0.2\n\
         printf '2500000000\\n' > '{freq}'\n\
         sleep 0.2\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'"
    );
    fx.stub(&body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    assert_eq!(repeat_json(&fx.out(), 1)["clocks"]["sclk_median"], 2500.0);
}

#[test]
fn all_sclk_garbled_void() {
    let fx = Fx::new("all_sclk_garbled_void");
    fx.write_dev("hwmon/hwmon3/freq1_input", "x\n");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 6);
    let repeat = repeat_json(&fx.out(), 1);
    assert_eq!(status_kind(&repeat), "Void");
    assert!(repeat["reason"].as_str().unwrap_or("").contains("sclk"));
}

#[test]
fn metric_unparsable_values() {
    for (i, bad) in ["NaN", "inf", "", "1,5"].iter().enumerate() {
        let fx = Fx::new(&format!("metric_unparsable_{i}"));
        fx.stub(&format!(
            "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
             printf 'RIG metric=read_gbps value={bad} unit=GB/s\\n'\n\
             printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
             printf 'RIG mark=timed-end\\n'"
        ));
        fx.spec_default();
        let out = fx.run_ok_spec();
        assert_code(&out, 4);
        assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Failed");
    }
}

#[test]
fn metric_unit_mismatch_failed() {
    let fx = Fx::new("metric_unit_mismatch_failed");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=MB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 4);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Failed");
}

#[test]
fn unknown_metric_ignored() {
    let fx = Fx::new("unknown_metric_ignored");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=zzz value=5 unit=X\\n'\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 0);
}

#[test]
fn no_timed_end_void() {
    let fx = Fx::new("no_timed_end_void");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 6);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
}

#[test]
fn marks_out_of_order_void() {
    let scripts = [
        "printf 'RIG mark=timed-end\\n'\nsleep 0.02\nprintf 'RIG mark=timed-start\\n'\nsleep 0.05\nprintf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\nprintf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'",
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\nprintf 'RIG mark=timed-start\\n'\nsleep 0.05\nprintf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\nprintf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\nprintf 'RIG mark=timed-end\\n'",
    ];
    for (i, script) in scripts.iter().enumerate() {
        let fx = Fx::new(&format!("marks_odd_{i}"));
        fx.stub(script);
        fx.spec_default();
        let out = fx.run_ok_spec();
        assert_code(&out, 6);
        assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
    }
}

#[test]
fn no_marks_void() {
    let fx = Fx::new("no_marks_void");
    fx.stub(
        "printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 6);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
}

#[test]
fn timeout_mid_window_failed() {
    let fx = Fx::new("timeout_mid_window_failed");
    fx.stub("printf 'RIG mark=timed-start\\n'\nsleep 0.05\nexec sleep 30");
    fx.spec_default_timeout(1);
    let out = fx.run_ok_spec();
    assert_code(&out, 4);
    let repeat = repeat_json(&fx.out(), 1);
    assert_eq!(status_kind(&repeat), "Failed");
    assert!(repeat["reason"]
        .as_str()
        .unwrap_or("")
        .contains("timed out"));
}

#[test]
fn zero_samples_in_window() {
    let fx = Fx::new("zero_samples_in_window");
    // Window sits between sampler ticks: first sample is at sampler start,
    // the stub waits 0.5s before its marks, and the window lasts 10ms.
    fx.stub(
        "sleep 0.5\n\
         printf 'RIG mark=timed-start\\n'\n\
         sleep 0.01\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let out = fx.run_env(
        &["run", "spec.json", "--out", "out"],
        &[("RIG_SAMPLE_MS", "2000")],
    );
    assert_code(&out, 6);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Void");
}

#[test]
fn spec_sample_ms_sets_the_sysfs_period() {
    let fx = Fx::new("spec_sample_ms_sets_the_sysfs_period");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.5\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\nprintf 'RIG mark=timed-end\\n'",
    );
    let spec = |ms: u32| {
        format!(
            r#"{{"name": "s", "argv": ["./stub.sh"], "repeats": 3, "max_spread_pct": 10.0, "timeout_s": 30,
                "profile": "profile.json", "metrics": [{{"name": "read_gbps", "unit": "GB/s"}}], "sample_ms": {ms}}}"#
        )
    };
    let samples = |dir: &str, variable: &str| {
        let args = ["run", "spec.json", "--out", dir];
        assert_code(&fx.run_env(&args, &[("RIG_SAMPLE_MS", variable)]), 0);
        let dir = fx.work.join(dir);
        let period = read_json(&dir.join("manifest.json"))["sample_ms"].clone();
        let count = repeat_json(&dir, 1)["samples"].as_array().unwrap().len();
        (period, count)
    };
    fx.write_work("spec.json", &spec(200), false);
    let (period, count) = samples("slow", "");
    assert_eq!(period, 200);
    assert!((1..=5).contains(&count), "{count} samples in 0.5 s");
    let (period, count) = samples("fast", "5");
    assert_eq!(period, 5);
    assert!(count > 20, "{count} samples in 0.5 s");

    fx.write_work("spec.json", &spec(0), false);
    let out = fx.run_ok_spec();
    assert_code(&out, 1);
    assert!(String::from_utf8_lossy(&out.stderr).contains("sample_ms must be positive"));
}

#[test]
fn unterminated_last_line() {
    let fx = Fx::new("unterminated_last_line");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    assert_eq!(verdict_of(&fx.out(), "copy_gbps"), "Ok");
}

#[test]
fn long_line_no_crash() {
    let fx = Fx::new("long_line_no_crash");
    fx.stub(
        "awk 'BEGIN{for(i=0;i<100000;i++)printf \"aaaaaaaaaa\"}'\n\
         printf '\\n'\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let size = fs::metadata(fx.out().join("stdout-1.txt")).unwrap().len();
    assert!(size > 1_000_000, "stdout log kept, size {size}");
}

#[test]
fn stderr_flood_no_deadlock() {
    let fx = Fx::new("stderr_flood_no_deadlock");
    fx.stub(
        "awk 'BEGIN{for(i=0;i<1000000;i++)printf \"xxxxxxxxxx\" > \"/dev/stderr\"}'\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let started = Instant::now();
    let out = fx.run_ok_spec();
    assert!(started.elapsed() < Duration::from_secs(30));
    assert_code(&out, 0);
    let size = fs::metadata(fx.out().join("stderr-1.txt")).unwrap().len();
    assert!(size >= 10_000_000, "stderr log kept, size {size}");
}

#[test]
fn power1_input_only() {
    let fx = Fx::new("power1_input_only");
    fs::remove_file(fx.dev_path("hwmon/hwmon3/power1_average")).unwrap();
    fx.write_dev("hwmon/hwmon3/power1_input", "20000000\n");
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let manifest = read_json(&fx.out().join("manifest.json"));
    assert_eq!(manifest["card"]["power_source"], "power1_input");
    assert_eq!(summary_of(&fx.out())["window"]["power_median"], 20.0);
}

#[test]
fn power_neither_present() {
    let fx = Fx::new("power_neither_present");
    fs::remove_file(fx.dev_path("hwmon/hwmon3/power1_average")).unwrap();
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let manifest = read_json(&fx.out().join("manifest.json"));
    assert!(manifest["card"]["power_source"].is_null());
    assert!(summary_of(&fx.out())["window"]["power_median"].is_null());
    assert!(repeat_json(&fx.out(), 1)["clocks"]["power_median"].is_null());
}

#[test]
fn hwmon_missing_refused() {
    let fx = Fx::new("hwmon_missing_refused");
    fs::remove_dir_all(fx.device.join("hwmon")).unwrap();
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn hwmon_two_refused() {
    let fx = Fx::new("hwmon_two_refused");
    fs::create_dir_all(fx.device.join("hwmon/hwmon4")).unwrap();
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn optional_sensor_labels_missing_ok() {
    let fx = Fx::new("optional_sensor_labels_missing_ok");
    fs::remove_file(fx.dev_path("hwmon/hwmon3/freq2_label")).unwrap();
    fs::remove_file(fx.dev_path("hwmon/hwmon3/temp3_label")).unwrap();
    fx.good_stub();
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let repeat = repeat_json(&fx.out(), 1);
    assert!(repeat["clocks"]["mclk_median"].is_null());
    let first = &repeat["samples"][0];
    assert!(first["mem_c"].is_null());
}

#[test]
fn required_sensor_labels_missing_refused() {
    for (i, rel) in ["hwmon/hwmon3/freq1_label", "hwmon/hwmon3/temp2_label"]
        .iter()
        .enumerate()
    {
        let fx = Fx::new(&format!("required_label_{i}"));
        fs::remove_file(fx.dev_path(rel)).unwrap();
        fx.good_stub();
        fx.spec_default();
        assert_code(&fx.run_ok_spec(), 2);
    }
}

#[test]
fn gpu_busy_percent_missing_refused() {
    let fx = Fx::new("gpu_busy_percent_missing_refused");
    fs::remove_file(fx.dev_path("gpu_busy_percent")).unwrap();
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 2);
}

#[test]
fn spec_metrics_empty() {
    let fx = Fx::new("spec_metrics_empty");
    fx.good_stub();
    fx.spec(3, 30, 10.0, "[]");
    assert_code(&fx.run_ok_spec(), 1);
}

#[test]
fn median_zero_spread_not_ok() {
    let fx = Fx::new("median_zero_spread_not_ok");
    fx.stub_values(&["0", "0", "0"]);
    fx.spec(3, 30, 10.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    let out = fx.run_ok_spec();
    assert_code(&out, 3);
    let s = summary_of(&fx.out());
    assert!(s["metrics"][0]["spread_pct"].is_null());
    assert_eq!(verdict_of(&fx.out(), "read_gbps"), "Spread");
}

#[test]
fn spread_at_limit_ok() {
    let fx = Fx::new("spread_at_limit_ok");
    fx.stub_values(&["100", "100", "110"]);
    fx.spec(3, 30, 10.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    assert_eq!(verdict_of(&fx.out(), "read_gbps"), "Ok");
}

#[test]
fn median_even_count_repeats() {
    let fx = Fx::new("median_even_count_repeats");
    fx.stub_values(&["100", "110", "120", "130"]);
    fx.spec(4, 30, 50.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    assert_eq!(summary_of(&fx.out())["metrics"][0]["median"], 115.0);
}

// ---- Section 4: review fixes (A2) ----

fn is_root() -> bool {
    Command::new("id")
        .arg("-u")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "0")
        .unwrap_or(false)
}

#[test]
fn stdout_flood_no_lost_lines() {
    let fx = Fx::new("stdout_flood_no_lost_lines");
    // The delayed writer holds stdout past the direct child's exit, so
    // the final lines are sent while the reader is being joined.
    fx.stub(
        "(sleep 0.4; printf 'RIG mark=timed-start\\n'; sleep 0.05; \
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'; \
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'; \
         printf 'RIG mark=timed-end\\n') &\n\
         awk 'BEGIN{for(i=0;i<20000;i++) printf \"line-%d\\n\", i}'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 0);
    let text = fs::read_to_string(fx.out().join("stdout-1.txt")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 20_004, "every stdout line kept");
    assert_eq!(lines[0], "line-0");
    assert_eq!(lines[19_999], "line-19999");
    assert_eq!(lines[20_000], "RIG mark=timed-start");
    assert_eq!(lines[20_003], "RIG mark=timed-end");
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Ok");
}

#[test]
fn thermal_after_stdout_close() {
    let fx = Fx::new("thermal_after_stdout_close");
    let junction = fx
        .dev_path("hwmon/hwmon3/temp2_input")
        .display()
        .to_string();
    let body = format!(
        "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\n\
         printf 'RIG mark=timed-start\\n'\n\
         if [ $c -eq 1 ]; then printf '96000\\n' > '{junction}'; exec >&-; sleep 30; fi\n\
         sleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'"
    );
    fx.stub(&body);
    fx.spec_default_timeout(8);
    let started = Instant::now();
    // Spawn so the hotspot can be cooled from here: any helper the
    // child starts sits in the child's process group and is killed
    // with it on the thermal stop.
    let child = Command::new(env!("CARGO_BIN_EXE_rig"))
        .current_dir(&fx.work)
        .env("RIG_SYSFS_ROOT", &fx.sysroot)
        .env("RIG_JOURNAL_CMD", format!("cat {}", fx.journal.display()))
        .env("RIG_STEADY_MS", "100")
        .env("RIG_WAIT_LIMIT_S", "5")
        .env("RIG_SAMPLE_MS", "5")
        .args(["run", "spec.json", "--out", "out"])
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(500));
    fx.write_dev("hwmon/hwmon3/temp2_input", "40000\n");
    let out = child.wait_with_output().unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(6),
        "thermal stop after stdout close must return well before timeout_s, took {elapsed:?}"
    );
    assert_code(&out, 0);
    let repeat = repeat_json(&fx.out(), 1);
    assert_eq!(status_kind(&repeat), "Void");
    let reason = repeat["reason"].as_str().unwrap_or("");
    assert!(
        reason.contains("thermal") || reason.contains("96000"),
        "{reason}"
    );
}

#[test]
fn unwritable_out_dir_exits_1() {
    if is_root() {
        eprintln!("skipping unwritable_out_dir_exits_1: running as root");
        return;
    }
    let fx = Fx::new("unwritable_out_dir_exits_1");
    fx.good_stub();
    fx.spec_default();
    let locked = fx.work.join("locked");
    fs::create_dir_all(&locked).unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o555)).unwrap();
    let out = fx.run(&["run", "spec.json", "--out", "locked"]);
    let _ = fs::set_permissions(&locked, fs::Permissions::from_mode(0o755));
    assert_code(&out, 1);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("locked") || text.contains("stderr-1") || text.contains("repeat-"),
        "message must name the file: {text}"
    );
}

#[test]
fn grandchild_killed_on_timeout_no_hang() {
    let fx = Fx::new("grandchild_killed_on_timeout_no_hang");
    fx.stub("echo $$ > shell_pid.txt\nsleep 600 & echo $! > gc_pid.txt\nprintf 'RIG mark=timed-start\\n'\nsleep 30");
    fx.spec_default_timeout(2);
    let started = Instant::now();
    let out = fx.run_ok_spec();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "rig must not hang on a grandchild holding stdout, took {elapsed:?}"
    );
    assert_code(&out, 4);
    let repeat = repeat_json(&fx.out(), 1);
    assert_eq!(status_kind(&repeat), "Failed");
    assert!(repeat["reason"]
        .as_str()
        .unwrap_or("")
        .contains("timed out"));
    let gc_pid: i64 = fs::read_to_string(fx.work.join("gc_pid.txt"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        !Path::new(&format!("/proc/{gc_pid}")).exists(),
        "grandchild pid {gc_pid} still alive"
    );
}

/// `setsid` takes a process out of the group the rig kills. On Windows a process whose parent has
/// ended escapes `taskkill` in the same way.
#[test]
fn a_process_the_kill_misses_does_not_hold_the_rig() {
    let fx = Fx::new("a_process_the_kill_misses_does_not_hold_the_rig");
    fx.stub("printf 'RIG mark=timed-start\\n'\nsetsid sleep 15 &\nsleep 30");
    fx.spec_default_timeout(1);
    let started = Instant::now();
    let out = fx.run_ok_spec();
    let elapsed = started.elapsed();
    assert_code(&out, 4);
    assert!(elapsed < Duration::from_secs(10), "took {elapsed:?}");
    let repeat = repeat_json(&fx.out(), 1);
    assert!(repeat["reason"].as_str().unwrap().contains("timed out"));
    let stdout = fs::read_to_string(fx.out().join("stdout-1.txt")).unwrap();
    assert_eq!(stdout, "RIG mark=timed-start\n", "earlier lines are kept");
}

#[test]
fn journal_shrinks_exit11() {
    let fx = Fx::new("journal_shrinks_exit11");
    fs::write(
        &fx.journal,
        "amdgpu 0000:03:00.0: GPU reset begin\namdgpu 0000:03:00.0: GPU reset begin\n",
    )
    .unwrap();
    let body = format!(
        "printf '' > '{}'\n\
         printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
        fx.journal.display()
    );
    fx.stub(&body);
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 11);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("journal shrank; cannot prove no fault"),
        "{text}"
    );
    assert!(!fx.out().join("summary.json").exists());
}

#[test]
fn summary_outcome_child_failed() {
    let fx = Fx::new("summary_outcome_child_failed");
    let body = "c=0; if [ -f count ]; then c=$(cat count); fi; c=$((c+1)); echo $c > count\n\
                printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
                printf 'RIG metric=read_gbps value=100 unit=GB/s\\n'\n\
                printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
                printf 'RIG mark=timed-end\\n'\n\
                if [ $c -eq 4 ]; then exit 3; fi";
    fx.stub(body);
    fx.spec(
        5,
        30,
        10.0,
        r#"[{"name": "read_gbps", "unit": "GB/s"}, {"name": "copy_gbps", "unit": "GB/s"}]"#,
    );
    let out = fx.run_ok_spec();
    assert_code(&out, 4);
    let s = summary_of(&fx.out());
    assert_eq!(s["outcome"], "child_failed");
    assert_eq!(s["repeats_target"], 5);
    assert_eq!(s["repeats_ok"], 3);
    let md = fs::read_to_string(fx.out().join("summary.md")).unwrap();
    assert!(md.contains("Outcome: child_failed"), "{md}");
}

#[test]
fn summary_outcome_ok_and_results_bad() {
    let fx = Fx::new("summary_outcome_ok");
    fx.good_stub();
    fx.spec_default();
    assert_code(&fx.run_ok_spec(), 0);
    let s = summary_of(&fx.out());
    assert_eq!(s["outcome"], "ok");
    assert_eq!(s["repeats_target"], 3);
    assert_eq!(s["repeats_ok"], 3);
    let md = fs::read_to_string(fx.out().join("summary.md")).unwrap();
    assert!(md.contains("Outcome: ok"), "{md}");

    let fx = Fx::new("summary_outcome_results_bad");
    fx.stub_values(&["100", "100", "130"]);
    fx.spec(3, 30, 10.0, r#"[{"name": "read_gbps", "unit": "GB/s"}]"#);
    assert_code(&fx.run_ok_spec(), 3);
    let s = summary_of(&fx.out());
    assert_eq!(s["outcome"], "results_bad");
    assert_eq!(s["repeats_target"], 3);
    assert_eq!(s["repeats_ok"], 3);
    let md = fs::read_to_string(fx.out().join("summary.md")).unwrap();
    assert!(md.contains("Outcome: results_bad"), "{md}");
}

#[test]
fn metric_malformed_shape_failed() {
    let fx = Fx::new("metric_malformed_shape_failed");
    fx.stub(
        "printf 'RIG mark=timed-start\\n'\nsleep 0.05\n\
         printf 'RIG metric=read_gbps value=100 value=100 unit=GB/s\\n'\n\
         printf 'RIG metric=copy_gbps value=100 unit=GB/s\\n'\n\
         printf 'RIG mark=timed-end\\n'",
    );
    fx.spec_default();
    let out = fx.run_ok_spec();
    assert_code(&out, 4);
    assert_eq!(status_kind(&repeat_json(&fx.out(), 1)), "Failed");
}
