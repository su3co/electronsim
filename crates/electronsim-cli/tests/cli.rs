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

