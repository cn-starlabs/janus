use janus_io::JvtkReader;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Run(PathBuf);

impl Run {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("janus-test-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn execute(&self, case: &Value, options: &[&str]) -> Output {
        let config = self.0.join("case.json");
        fs::write(&config, case.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_janus-cli"))
            .arg("--config")
            .arg(config)
            .arg("--out")
            .arg(self.0.join("output"))
            .args(options)
            .output()
            .unwrap()
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.0.join("output").join(file)).unwrap()
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn small_case() -> Value {
    let mut case: Value =
        serde_json::from_str(include_str!("../../../examples/pulse.json")).unwrap();
    case["config"]["grid"] = json!({"nx":4,"ny":2,"dx":0.5,"dy":1.0,"origin":[-1.0,0.0]});
    case.as_object_mut().unwrap().remove("initial");
    case
}

#[test]
fn default_export_can_be_run_without_initial_or_velocity_settings() {
    let run = Run::new("defaults");
    let printed = Command::new(env!("CARGO_BIN_EXE_janus-cli"))
        .arg("--print-default")
        .output()
        .unwrap();
    assert!(printed.status.success());
    let case: Value = serde_json::from_slice(&printed.stdout).unwrap();
    let result = run.execute(
        &json!({"config":case["config"]}),
        &["--steps", "0", "--report"],
    );
    assert!(result.status.success(), "{:?}", result);
    let frame = JvtkReader::open(run.0.join("output/case.0000.jvtk")).unwrap();
    assert!((frame.cell_field_f64("temperature").unwrap()[0] - 300.0).abs() < 2.0);
    assert!((frame.cell_field_f64("rho").unwrap()[0] - 1.0).abs() < 0.01);
    let manifest: Value = serde_json::from_str(&run.read("manifest.json")).unwrap();
    assert_eq!(manifest["frames"].as_array().unwrap().len(), 1);
}

#[test]
fn regions_use_physical_centers_and_last_match_wins() {
    let run = Run::new("regions");
    let mut case = small_case();
    case["config"]["gas"]["internal_dof"] = json!(2.0);
    case["initial"] = json!({"regions":[
        {"shape":{"rectangle":{"min":[-1,0],"max":[0.25,2]}},"rho":2.0},
        {"shape":{"disk":{"center":[-0.25,1.5],"radius":0.1}},"rho":3.0}
    ]});
    let result = run.execute(
        &case,
        &[
            "--steps",
            "3",
            "--write-every",
            "2",
            "--scheme",
            "rk4",
            "--report",
        ],
    );
    assert!(result.status.success(), "{:?}", result);
    assert!(String::from_utf8_lossy(&result.stdout).contains("Dugks Rk4"));
    let manifest: Value = serde_json::from_str(&run.read("manifest.json")).unwrap();
    let frames = manifest["frames"].as_array().unwrap();
    assert_eq!(
        frames
            .iter()
            .map(|f| f["step"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [0, 2, 3]
    );
    let initial = JvtkReader::open(run.0.join("output/case.0000.jvtk")).unwrap();
    for (&rho, expected) in initial
        .cell_field_f64("rho")
        .unwrap()
        .iter()
        .zip([2., 2., 1., 1., 2., 3., 1., 1.])
    {
        assert!((rho - expected).abs() < 1e-10);
    }
    assert!(initial
        .cell_field_f64("temperature")
        .unwrap()
        .iter()
        .all(|t| (t - 300.).abs() < 1e-8));
    assert!(initial
        .cell_field_f64("kn_loc")
        .unwrap()
        .iter()
        .any(|&v| v > 0.0));
    let last = JvtkReader::open(run.0.join("output/case.0002.jvtk")).unwrap();
    assert_eq!(last.header().step, 3);
    assert!((last.cell_field_f64("rho").unwrap().iter().sum::<f64>() - 13.).abs() < 1e-8);
    let report = run.read("report.html");
    assert!(!report.contains("/*DATA*/"));
    assert!(report.contains("step:3,time:"));
    assert_eq!(report.matches("particle_count_density:[").count(), 3);
}

#[test]
fn invalid_options_never_panic_or_create_output() {
    let run = Run::new("invalid");
    for (flag, value) in [
        ("--steps", "bad"),
        ("--write-every", "0"),
        ("--scheme", "rk3"),
        ("--kernel", "unknown"),
        ("--kn-threshold", "NaN"),
        ("--cfl", "inf"),
    ] {
        let result = run.execute(&small_case(), &[flag, value]);
        assert_eq!(result.status.code(), Some(1), "{flag}");
        assert!(!String::from_utf8_lossy(&result.stderr).contains("panicked"));
    }
    for (key, value) in [
        ("/config/grid/nx", json!(u64::MAX)),
        ("/config/grid/ny", json!(0)),
        ("/config/grid/dy", json!(-1)),
        ("/config/bcs/north", json!("Outlet")),
        ("/config/gas/r_gas", json!(0)),
        ("/velocity_grid", json!({"n_per_dim":4})),
        ("/velocity_grid", json!({"v_max":0})),
    ] {
        let mut case = small_case();
        *case.pointer_mut(key).unwrap() = value;
        let result = run.execute(&case, &["--steps", "0"]);
        assert_eq!(result.status.code(), Some(1), "{key}");
    }
    assert!(!run.0.join("output").exists());
}

#[test]
fn seeded_particle_runs_repeat_exactly() {
    let mut case = small_case();
    case["kernel"] = json!("ugkwp");
    case["kn_threshold"] = json!(0.0);
    case["config"]["gas"]["mu_ref"] = json!(12.);
    case["initial"] =
        json!({"regions":[{"shape":{"rectangle":{"min":[-1,0],"max":[0,2]}},"rho":1.1}]});
    let sample = |name| {
        let run = Run::new(name);
        let result = run.execute(&case, &["--steps", "4", "--seed", "123"]);
        assert!(result.status.success(), "{:?}", result);
        let file = run.0.join("output/case.0001.jvtk");
        let reader = JvtkReader::open(&file).unwrap();
        assert!(!reader.particle_bytes().unwrap().is_empty());
        fs::read(file).unwrap()
    };
    assert_eq!(sample("seed1"), sample("seed2"));
}
