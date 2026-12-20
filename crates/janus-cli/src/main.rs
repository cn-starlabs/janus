//! janus-cli: headless batch runner for the janus-kinetic UGKWP / DUGKS solver.
//!
//! Loads a case.json or runs a default Couette-like case, runs the
//! time-stepper for N steps, and writes a `.jvtk` time series every M steps
//! containing both wave fields and particles (when UGKWP is selected).

mod report;

use janus_io::writer::{FieldData, NamedField};
use janus_io::JvtkWriter;
use janus_kinetic::case::SimulationCase;
use janus_kinetic::UgkwpSolver;
use serde::Serialize;
use std::path::Path;

#[derive(Serialize)]
struct ManifestFrame {
    index: u32,
    step: u64,
    time: f64,
    file: String,
}

#[derive(Serialize)]
struct JvtkManifest {
    case_name: String,
    write_every: u32,
    dims: [usize; 3],
    spacing: [f64; 3],
    origin: [f64; 3],
    frames: Vec<ManifestFrame>,
}

const HELP: &str = "Janus • 2D kinetic flow simulator

Usage: janus-cli [OUTPUT_DIR] [OPTIONS]

  --config FILE       Load JSON case (default: Couette flow)
  --print-default     Print a complete case for editing and exit
  --out DIR           Write frames and manifest here (default: janus_output)
  --steps N           Number of steps (default: 2000, zero for initial state only)
  --write-every N     Output interval (default: 200, always includes last step)
  --kernel NAME       ugkwp or dugks
  --scheme NAME       euler, rk2 or rk4
  --cfl NUMBER        CFL factor in (0, 1] (default: 0.4)
  --seed N            Particle random seed
  --kn-threshold K    Particle threshold (negative enables all Kn)
  --report            Include an offline interactive report.html
  -h, --help          Display this help";

fn main() {
    if let Err(message) = run() {
        eprintln!("janus-cli: {message}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    let mut out_dir = if args.peek().is_some_and(|s| !s.starts_with('-')) {
        args.next().unwrap()
    } else {
        "janus_output".to_string()
    };
    let mut path = None;
    let mut kernel = None;
    let mut scheme = None;
    let mut seed = None;
    let mut kn = None;
    let mut steps = 2000u32;
    let mut write_every = 200u32;
    let mut cfl = 0.4f64;
    let mut report = false;
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        let invalid = || format!("invalid number for {flag}");
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--print-default" => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&SimulationCase::default())
                        .map_err(|e| e.to_string())?
                );
                return Ok(());
            }
            "--out" => out_dir = value()?,
            "--config" => path = Some(value()?),
            "--kernel" => kernel = Some(value()?),
            "--scheme" => scheme = Some(value()?),
            "--steps" => steps = value()?.parse().map_err(|_| invalid())?,
            "--write-every" => write_every = value()?.parse().map_err(|_| invalid())?,
            "--cfl" => cfl = value()?.parse().map_err(|_| invalid())?,
            "--seed" => seed = Some(value()?.parse().map_err(|_| invalid())?),
            "--kn-threshold" => kn = Some(value()?.parse().map_err(|_| invalid())?),
            "--report" => report = true,
            _ => return Err(format!("unknown option '{flag}', see --help")),
        }
    }
    if write_every == 0 {
        return Err("--write-every must be positive".into());
    }
    if !(0.0 < cfl && cfl <= 1.0) {
        return Err("--cfl must be in (0, 1]".into());
    }
    let mut case = if let Some(path) = path {
        let content = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_str::<SimulationCase>(&content).map_err(|e| format!("{path}: {e}"))?
    } else {
        SimulationCase::default()
    };
    if let Some(value) = kernel {
        case.kernel = value;
    }
    if let Some(value) = scheme {
        case.time_scheme.scheme = value;
    }
    if let Some(value) = seed {
        case.seed = value;
    }
    if let Some(value) = kn {
        case.kn_threshold = value;
    }
    let (config, mut solver) = case.build()?;
    let dt = solver.wave.cfl_dt(cfl);
    if !dt.is_finite() || dt <= 0.0 || !(dt * steps as f64).is_finite() {
        return Err("invalid time step, check grid, velocity_grid and --cfl".into());
    }
    let grid = config.grid;
    let dir = Path::new(&out_dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("{out_dir}: {e}"))?;
    let mut manifest = JvtkManifest {
        case_name: "case".into(),
        write_every,
        dims: [grid.nx, grid.ny, 1],
        spacing: [grid.dx, grid.dy, 1.0],
        origin: [grid.origin[0], grid.origin[1], 0.0],
        frames: Vec::new(),
    };
    println!(
        "janus-cli: {:?} {:?} • {} × {} cells • {steps} steps • dt={dt:.6e} s • {out_dir}",
        solver.kernel, solver.wave.scheme, grid.nx, grid.ny
    );
    for step in 0..=steps {
        if step > 0 {
            solver.step(dt, &config.bcs);
        }
        if step % write_every != 0 && step != steps {
            continue;
        }
        let index = manifest.frames.len() as u32;
        let time = dt * step as f64;
        let step = u64::from(step);
        let path = write_frame(&out_dir, &manifest.case_name, index, &solver, time, step)
            .map_err(|e| format!("writing step {step} in {out_dir}: {e}"))?;
        manifest.frames.push(ManifestFrame {
            index,
            step,
            time,
            file: path.file_name().unwrap().to_string_lossy().into_owned(),
        });
    }
    let json = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("manifest.json"), json).map_err(|e| format!("manifest.json: {e}"))?;
    if report {
        report::write(dir, &manifest).map_err(|e| format!("report.html: {e}"))?;
        println!(
            "Open {} to explore the results",
            dir.join("report.html").display()
        );
    }
    println!(
        "janus-cli: wrote {} frames and manifest.json",
        manifest.frames.len()
    );
    Ok(())
}

fn kn_range(solver: &UgkwpSolver) -> [f64; 2] {
    let mut min_kn = f64::INFINITY;
    let mut max_kn = 0.0f64;
    for &k in &solver.wave.fields.kn_loc {
        if k.is_finite() {
            min_kn = min_kn.min(k);
            max_kn = max_kn.max(k);
        }
    }
    if min_kn.is_infinite() {
        [0.0, 0.0]
    } else {
        [min_kn, max_kn]
    }
}

fn write_frame(
    out_dir: &str,
    case_name: &str,
    frame_index: u32,
    solver: &UgkwpSolver,
    time: f64,
    step: u64,
) -> std::io::Result<std::path::PathBuf> {
    let wave = &solver.wave;
    let f = &wave.fields;
    let temperature: Vec<_> = (0..wave.grid.ncells())
        .map(|c| f.temperature(c, wave.gas_r, wave.dof_total))
        .collect();
    let mut particle_density = vec![0.0; wave.grid.ncells()];
    solver.particle_count_density(&mut particle_density);
    let fields = [
        ("rho", f.rho.as_slice()),
        ("mom_x", &f.mom[0]),
        ("mom_y", &f.mom[1]),
        ("energy", &f.energy),
        ("kn_loc", &f.kn_loc),
        ("temperature", &temperature),
        ("p_free", solver.p_free()),
        ("particle_count_density", &particle_density),
    ];
    for (name, values) in fields {
        if let Some(c) = values.iter().position(|v| !v.is_finite()) {
            return Err(std::io::Error::other(format!(
                "nonfinite {name} in cell {c}"
            )));
        }
    }
    let fields = fields.map(|(name, data)| NamedField {
        name: name.into(),
        comps: 1,
        data: FieldData::F64(data),
    });

    let particle_bytes = if !solver.particles.is_empty() {
        let n = solver.particles.len();
        let mut bytes = Vec::with_capacity(n * 40);
        for i in 0..n {
            let pos = solver.particles.pos[i];
            let vel = solver.particles.vel[i];
            let w = solver.particles.weight[i];
            bytes.extend_from_slice(bytemuck::bytes_of(&pos));
            bytes.extend_from_slice(bytemuck::bytes_of(&vel));
            bytes.extend_from_slice(bytemuck::bytes_of(&w));
        }
        Some(bytes)
    } else {
        None
    };

    let pb = particle_bytes
        .as_ref()
        .map(|b| janus_io::writer::ParticleBlock {
            count: solver.particles.len() as u64,
            stride: 40,
            layout: vec!["pos2".into(), "vel2".into(), "weight".into()],
            bytes: b,
        });

    let g = solver.wave.grid;

    JvtkWriter::write_series_step(
        out_dir,
        case_name,
        frame_index,
        [g.nx, g.ny, 1],
        [g.dx, g.dy, 1.0],
        [g.origin[0], g.origin[1], 0.0],
        time,
        step,
        kn_range(solver),
        &fields,
        &[],
        pb,
    )
}
