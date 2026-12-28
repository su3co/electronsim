//! The command-line program, run as a user runs it.

use std::process::Command;

fn netlist(dir: &std::path::Path) -> std::path::PathBuf {
    let p = dir.join("rc.cir");
    std::fs::write(&p, "rc filter\nV1 in 0 dc 1 ac 1\nR1 in out 1k\nC1 out 0 159.154943n\n.op\n.ac lin 1 1k 1k\n.print ac v(out)\n.end\n").unwrap();
    p
}

#[test]
fn json_document_holds_every_table() {
    let dir = std::env::temp_dir().join(format!("electronsim-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.json");
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).arg(netlist(&dir)).arg("--json").arg(&out).output().unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(doc["format"], "electronsim/1");
    assert_eq!(doc["outputs"], serde_json::json!(["v(out)"]));
    let tables = doc["tables"].as_array().unwrap();
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0]["kind"], "op");
    let names: Vec<&str> = tables[1]["names"].as_array().unwrap().iter().map(|n| n.as_str().unwrap()).collect();
    let i = names.iter().position(|n| *n == "v(out)").unwrap();
    // at the corner frequency the output is (1 - j) / 2
    let (re, im) = (tables[1]["data"][i][0].as_f64().unwrap(), tables[1]["imag"][i][0].as_f64().unwrap());
    assert!((re - 0.5).abs() < 1e-6 && (im + 0.5).abs() < 1e-6, "{re} {im}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_wrong_netlist_fails_with_a_message() {
    let dir = std::env::temp_dir().join(format!("electronsim-cli-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.cir");
    std::fs::write(&p, "bad\nR1 a 0\n.end\n").unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).arg(&p).output().unwrap();
    assert!(!st.status.success());
    assert!(String::from_utf8_lossy(&st.stderr).contains("error"), "{}", String::from_utf8_lossy(&st.stderr));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn s_parameters_of_a_netlist_with_ports() {
    let dir = std::env::temp_dir().join(format!("electronsim-cli-sp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("pad.cir");
    // a 6 dB attenuator between two 50 ohm ports
    std::fs::write(&p, "attenuator\nV1 a 0 dc 0 portnum 1\nR1 a m 16.667\nR2 m 0 66.667\nR3 m b 16.667\nV2 b 0 dc 0 portnum 2\n.sp lin 2 1meg 2meg\n.end\n").unwrap();
    let out = dir.join("out.json");
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).arg(&p).arg("--json").arg(&out).arg("--out").arg(&dir).output().unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let t = &doc["tables"][0];
    assert_eq!(t["kind"], "sp");
    let at = |name: &str| {
        let i = t["names"].as_array().unwrap().iter().position(|n| n == name).unwrap();
        t["data"][i][0].as_f64().unwrap()
    };
    assert!(at("s11").abs() < 1e-4, "{}", at("s11"));
    assert!((at("s21") - 0.5).abs() < 1e-4, "{}", at("s21"));
    // the Touchstone file beside the CSV
    let ts = std::fs::read_to_string(dir.join("pad.s2p")).unwrap();
    assert!(ts.lines().any(|l| l.trim_start().starts_with('#') && l.to_ascii_lowercase().contains(" s ")), "{ts}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn measurements_are_printed_and_written_beside_the_signals() {
    let dir = std::env::temp_dir().join(format!("electronsim-cli-meas-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("sine.cir");
    std::fs::write(&p, "sine\nV1 a 0 sin(0 1 1k)\nR1 a 0 1k\n.tran 1u 2m 0 1u\n.meas tran period trig v(a) val=0.5 rise=1 targ v(a) val=0.5 rise=2\n.meas tran none when v(a)=2\n.four 1k v(a)\n.end\n").unwrap();
    let json = dir.join("out.json");
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).arg(&p).arg("--out").arg(&dir).arg("--json").arg(&json).output().unwrap();
    let (said, warned) = (String::from_utf8_lossy(&st.stdout).to_string(), String::from_utf8_lossy(&st.stderr).to_string());
    assert!(st.status.success(), "{warned}");
    let words = |text: &str, name: &str| -> Vec<String> { text.lines().find(|l| l.trim_start().starts_with(name)).unwrap_or_else(|| panic!("{name}: {text}")).split_whitespace().map(String::from).collect() };
    assert!((words(&said, "period")[1].parse::<f64>().unwrap() - 1e-3).abs() < 1e-8 && words(&said, "none")[1] == "failed", "{said}");
    assert!(said.contains("Fourier analysis of v(a)") && warned.contains("line 6: the measurement none failed"), "{said}{warned}");
    let table = std::fs::read_to_string(dir.join("tran.measure.csv")).unwrap();
    assert!(table.starts_with("name,value\nperiod,") && table.contains("\nnone,nan\n"), "{table}");
    let four = std::fs::read_to_string(dir.join("tran.four.csv")).unwrap();
    let first: Vec<&str> = four.lines().nth(2).unwrap().split(',').collect();
    assert!(four.lines().count() == 11 && first[..2] == ["v(a)", "1"] && (first[3].parse::<f64>().unwrap() - 1.0).abs() < 1e-4, "{four}");
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    assert!(doc["tables"][0]["meta"]["measures"][1]["name"] == "none" && doc["tables"][0]["meta"]["measures"][1]["value"].is_null());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn steps_are_printed_and_their_files_listed() {
    let dir = std::env::temp_dir().join(format!("electronsim-cli-step-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("rc.cir");
    std::fs::write(&p, "rc\nV1 a 0 pulse(0 1 0 1n 1n 1 2) ac 1\nR1 a b {r}\nC1 b 0 100n\n.tran 1u 1m 0 1u\n.op\n.meas tran t50 when v(b)=0.5\n.step param r 1k 2k 1k\n.end\n").unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).arg(&p).arg("--out").arg(&dir).output().unwrap();
    let said = String::from_utf8_lossy(&st.stdout).to_string();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let (one, two) = (said.find("step r = 1000:").expect("the first step"), said.find("step r = 2000:").expect("the second"));
    assert!(one < two && said[one..two].contains("tran: ") && said[two..].contains("tran: "), "{said}");
    // one line per file: tau ln 2, and no measurement in the operating point
    let table = std::fs::read_to_string(dir.join("steps.csv")).unwrap();
    let rows: Vec<Vec<&str>> = table.lines().map(|l| l.split(',').collect()).collect();
    assert_eq!(rows[0], ["file", "r", "t50"]);
    assert_eq!(rows[1..].iter().map(|r| (r[0], r[1])).collect::<Vec<_>>(), [("tran0.csv", "1e3"), ("op1.csv", "1e3"), ("tran2.csv", "2e3"), ("op3.csv", "2e3")]);
    assert!((rows[1][2].parse::<f64>().unwrap() / (1e-4 * 2f64.ln()) - 1.0).abs() < 1e-3 && (rows[3][2].parse::<f64>().unwrap() / (2e-4 * 2f64.ln()) - 1.0).abs() < 1e-3 && rows[2][2].is_empty(), "{table}");
    assert!(rows[1..].iter().all(|r| dir.join(r[0]).exists()));
    // S-parameters: a Touchstone file for every step
    std::fs::write(&p, "pad\nV1 a 0 dc 0 portnum 1 z0 50\nV2 b 0 dc 0 portnum 2 z0 50\nR1 a b {r}\n.sp lin 2 1meg 2meg\n.step param r 50 100 50\n").unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).arg(&p).arg("--out").arg(&dir).output().unwrap();
    assert!(st.status.success() && dir.join("rc.sp0.s2p").exists() && dir.join("rc.sp1.s2p").exists(), "{}", String::from_utf8_lossy(&st.stderr));
    // the batch of samples does not run them, and says so
    let st = Command::new(env!("CARGO_BIN_EXE_electronsim")).args(["mc", p.to_str().unwrap(), "--runs", "2"]).output().unwrap();
    assert!(String::from_utf8_lossy(&st.stderr).contains("the steps of the netlist"), "{}", String::from_utf8_lossy(&st.stderr));
    std::fs::remove_dir_all(&dir).ok();
}
