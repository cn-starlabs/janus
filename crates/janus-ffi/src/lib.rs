//! C-ABI exports for Blender / Python (`ctypes`) integration.
//!
//! Serialize access to each solver handle. Blender advances the solver on
//! timer callbacks and reads field views between steps. Copy borrowed data
//! before advancing, exporting or destroying the solver.

use janus_core::config::CaseConfig;
use janus_io::writer::{FieldData, NamedField, ParticleBlock};
use janus_io::JvtkWriter;
use janus_kinetic::case::SimulationCase;
use janus_kinetic::{TimeScheme, UgkwpSolver};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::os::raw::c_int;
use std::ptr;

/// ABI version — bump when breaking the C layout or semantics.
pub const JANUS_FFI_API_VERSION: u32 = 1;

#[repr(C)]
pub struct JanusFieldView {
    pub data: *const f64,
    pub len: usize,
}

#[repr(C)]
pub struct JanusGridInfo {
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub ncells: usize,
}

/// Opaque handle used by the C ABI. The actual solver state remains private
/// to Rust, but the type must be public so public FFI entry points do not
/// trigger Rust's private-interface warnings.
pub struct SolverHandle {
    pub solver: UgkwpSolver,
    pub config: CaseConfig,
    max_distribution_mib: u64,
    pub particle_density_scratch: Vec<f64>,
    pub temperature_scratch: Vec<f64>,
    pub output_dir: Option<std::path::PathBuf>,
}

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(msg: impl Into<String>) {
    let c =
        CString::new(msg.into()).unwrap_or_else(|_| CString::new("invalid error string").unwrap());
    LAST_ERROR.with(|e| *e.borrow_mut() = Some(c));
}

fn clear_error() {
    LAST_ERROR.with(|e| *e.borrow_mut() = None);
}

#[derive(Serialize, Deserialize, Default)]
struct SolverCreateJson {
    #[serde(flatten)]
    case: SimulationCase,
    #[serde(default)]
    output_dir: Option<String>,
}

fn build_solver(json: &SolverCreateJson) -> Result<SolverHandle, String> {
    let (config, solver) = json.case.build()?;
    let ncells = config.grid.ncells();
    let particle_density_scratch = vec![0.0; ncells];
    let temperature_scratch = vec![0.0; ncells];

    let output_dir = if let Some(dir) = json.output_dir.as_deref().filter(|p| !p.is_empty()) {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create output directory {dir}: {e}"))?;
        Some(
            std::fs::canonicalize(dir)
                .map_err(|e| format!("cannot resolve output directory {dir}: {e}"))?,
        )
    } else {
        None
    };

    Ok(SolverHandle {
        solver,
        config,
        max_distribution_mib: json.case.max_distribution_mib,
        particle_density_scratch,
        temperature_scratch,
        output_dir,
    })
}

fn kn_range(fields: &janus_core::fields::MacroFields) -> [f64; 2] {
    let mut min_kn = f64::INFINITY;
    let mut max_kn = 0.0f64;
    for &k in &fields.kn_loc {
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

fn temperature_field(solver: &UgkwpSolver, out: &mut [f64]) {
    for (c, t) in out.iter_mut().enumerate() {
        *t = solver
            .wave
            .fields
            .temperature(c, solver.wave.gas_r, solver.wave.dof_total);
    }
}

/// Returns `JANUS_FFI_API_VERSION`.
#[no_mangle]
pub extern "C" fn janus_ffi_api_version() -> u32 {
    JANUS_FFI_API_VERSION
}

/// Thread-local last error message, or null if none.
#[no_mangle]
pub extern "C" fn janus_last_error() -> *const c_char {
    LAST_ERROR.with(|e| {
        e.borrow()
            .as_ref()
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    })
}

/// Create a solver from UTF-8 case JSON. Returns null on error.
///
/// # Safety
/// A non-null config_json must point to a readable, NUL-terminated string
/// that remains valid and unchanged for this call.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_create(config_json: *const c_char) -> *mut SolverHandle {
    clear_error();
    if config_json.is_null() {
        set_error("config_json is null");
        return ptr::null_mut();
    }
    // SAFETY: The checked pointer references the caller’s NUL-terminated JSON.
    let json_str = unsafe {
        match CStr::from_ptr(config_json).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_error(format!("invalid UTF-8 in config_json: {e}"));
                return ptr::null_mut();
            }
        }
    };
    let parsed: SolverCreateJson = match serde_json::from_str(json_str) {
        Ok(p) => p,
        Err(e) => {
            set_error(format!("failed to parse config JSON: {e}"));
            return ptr::null_mut();
        }
    };
    match build_solver(&parsed) {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_error(e);
            ptr::null_mut()
        }
    }
}

/// Destroy a solver handle created by `janus_solver_create`.
///
/// # Safety
/// A non-null handle must come from janus_solver_create and still be owned
/// by the caller. End all borrows first and never use the handle again.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_destroy(handle: *mut SolverHandle) {
    if !handle.is_null() {
        // SAFETY: The caller transfers ownership of this live Box exactly once.
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Advance one time step. Returns 0 on success, -1 on error.
///
/// # Safety
/// A non-null handle must point to a live, exclusively accessible solver.
/// End all field borrows before stepping.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_step(handle: *mut SolverHandle, dt: f64) -> c_int {
    clear_error();
    if handle.is_null() {
        set_error("handle is null");
        return -1;
    }
    if !dt.is_finite() || dt <= 0.0 {
        set_error("dt must be positive");
        return -1;
    }
    // SAFETY: The checked handle is live and exclusively accessible.
    let h = unsafe { &mut *handle };
    h.solver.step(dt, &h.config.bcs);
    0
}

/// CFL-limited timestep suggestion.
///
/// # Safety
/// A non-null handle must point to a live solver with no concurrent mutation.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_cfl_dt(handle: *const SolverHandle, cfl: f64) -> f64 {
    if handle.is_null() || !cfl.is_finite() || cfl <= 0.0 {
        return 0.0;
    }
    // SAFETY: The checked handle is live and shared for this call.
    let h = unsafe { &*handle };
    h.solver.wave.cfl_dt(cfl)
}

/// Fill grid metadata. Returns 0 on success.
///
/// # Safety
/// A non-null handle must point to a live solver with no concurrent mutation.
/// A non-null out must point to writable, aligned JanusGridInfo storage
/// that does not overlap the solver.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_grid_info(
    handle: *const SolverHandle,
    out: *mut JanusGridInfo,
) -> c_int {
    clear_error();
    if handle.is_null() || out.is_null() {
        set_error("handle or out is null");
        return -1;
    }
    // SAFETY: The checked handle is live and shared for this call.
    let h = unsafe { &*handle };
    let g = h.solver.wave.grid;
    // SAFETY: The checked output is aligned, writable and disjoint from the inputs.
    unsafe {
        *out = JanusGridInfo {
            nx: g.nx,
            ny: g.ny,
            dx: g.dx,
            dy: g.dy,
            origin_x: g.origin[0],
            origin_y: g.origin[1],
            ncells: g.ncells(),
        };
    }
    0
}

/// Set time integrator: 0 = Euler, 1 = RK2, 2 = RK4. Returns 0 on success.
///
/// # Safety
/// A non-null handle must point to a live, exclusively accessible solver.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_set_scheme(
    handle: *mut SolverHandle,
    scheme: c_int,
) -> c_int {
    clear_error();
    if handle.is_null() {
        set_error("handle is null");
        return -1;
    }
    // SAFETY: The checked handle is live and exclusively accessible.
    let h = unsafe { &mut *handle };
    let selected = match scheme {
        0 => TimeScheme::Euler,
        1 => TimeScheme::Rk2,
        2 => TimeScheme::Rk4,
        _ => {
            set_error(format!(
                "unknown scheme id {scheme} (supported: 0=Euler, 1=RK2, 2=RK4)"
            ));
            return -1;
        }
    };
    if let Err(message) = janus_kinetic::case::check_distribution_budget(
        h.config.grid.ncells(),
        h.solver.wave.dist.nv,
        selected,
        h.max_distribution_mib,
    ) {
        set_error(message);
        return -1;
    }
    h.solver.wave.scheme = selected;
    0
}

/// Zero-copy view of a named cell field (`rho`, `mom_x`, `mom_y`, `energy`, `kn_loc`, `temperature`, `p_free`, `particle_count_density`).
/// Copy the read-only view before another call that can modify the solver or its scratch buffers.
///
/// # Safety
/// A non-null handle must point to a live, exclusively accessible solver.
/// A non-null name must be a readable NUL-terminated string for this call.
/// A non-null out must be writable, aligned JanusFieldView storage.
/// Keep these buffers disjoint from each other and the solver. Do not
/// write through or free the returned pointer. End borrows before mutation.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_field_view(
    handle: *const SolverHandle,
    name: *const c_char,
    out: *mut JanusFieldView,
) -> c_int {
    clear_error();
    if handle.is_null() || name.is_null() || out.is_null() {
        set_error("handle, name, or out is null");
        return -1;
    }
    // SAFETY: The caller grants exclusive access including mutable scratch space.
    let h = unsafe { &mut *(handle as *mut SolverHandle) };
    // SAFETY: The checked name is a readable C string for this call.
    let name_str = unsafe {
        match CStr::from_ptr(name).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_error(format!("invalid field name UTF-8: {e}"));
                return -1;
            }
        }
    };
    let (ptr, len): (*const f64, usize) = match name_str {
        "rho" => {
            let s = &h.solver.wave.fields.rho;
            (s.as_ptr(), s.len())
        }
        "mom_x" => {
            let s = &h.solver.wave.fields.mom[0];
            (s.as_ptr(), s.len())
        }
        "mom_y" => {
            let s = &h.solver.wave.fields.mom[1];
            (s.as_ptr(), s.len())
        }
        "energy" => {
            let s = &h.solver.wave.fields.energy;
            (s.as_ptr(), s.len())
        }
        "kn_loc" => {
            let s = &h.solver.wave.fields.kn_loc;
            (s.as_ptr(), s.len())
        }
        "temperature" => {
            let ncells = h.solver.wave.grid.ncells();
            if h.temperature_scratch.len() != ncells {
                h.temperature_scratch.resize(ncells, 0.0);
            }
            temperature_field(&h.solver, &mut h.temperature_scratch);
            (h.temperature_scratch.as_ptr(), ncells)
        }
        "p_free" => {
            let s = h.solver.p_free();
            (s.as_ptr(), s.len())
        }
        "particle_count_density" => {
            let ncells = h.solver.wave.grid.ncells();
            if h.particle_density_scratch.len() != ncells {
                h.particle_density_scratch.resize(ncells, 0.0);
            }
            h.solver
                .particle_count_density(&mut h.particle_density_scratch);
            (h.particle_density_scratch.as_ptr(), ncells)
        }
        _ => {
            set_error(format!("unknown field '{name_str}'"));
            return -1;
        }
    };
    // SAFETY: The checked output is aligned, writable and disjoint from the inputs.
    unsafe {
        *out = JanusFieldView { data: ptr, len };
    }
    0
}

/// Write the current state to a `.jvtk` file. Returns 0 on success.
///
/// # Safety
/// A non-null handle must point to a live, exclusively accessible solver.
/// A non-null path must be a readable NUL-terminated string, separate
/// from solver storage and valid throughout this call.
#[no_mangle]
pub unsafe extern "C" fn janus_solver_write_jvtk(
    handle: *const SolverHandle,
    path: *const c_char,
    time: f64,
    step: u64,
) -> c_int {
    clear_error();
    if handle.is_null() || path.is_null() {
        set_error("handle or path is null");
        return -1;
    }
    // SAFETY: The caller grants exclusive access including mutable scratch space.
    let h = unsafe { &mut *(handle as *mut SolverHandle) };
    // SAFETY: The checked path is a readable C string for this call.
    let path_str = unsafe {
        match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_error(format!("invalid path UTF-8: {e}"));
                return -1;
            }
        }
    };

    // Security Hardening: path sandboxing validation
    let target_path = std::path::Path::new(path_str);
    if target_path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        set_error("path contains parent directory traversal (..)");
        return -1;
    }
    // Use the resolved destination for both validation and writing. Relative
    // names are relative to the configured directory, not the host process.
    let destination = if let Some(allowed) = &h.output_dir {
        let path = allowed.join(target_path);
        let Some(parent) = path.parent().and_then(|p| p.canonicalize().ok()) else {
            set_error(format!(
                "cannot resolve output parent directory: {path_str}"
            ));
            return -1;
        };
        if !parent.starts_with(allowed) || path.is_symlink() || path.file_name().is_none() {
            set_error(format!(
                "invalid output path in configured directory: {path_str}"
            ));
            return -1;
        }
        path
    } else {
        target_path.to_owned()
    };

    temperature_field(&h.solver, &mut h.temperature_scratch);
    let rho = &h.solver.wave.fields.rho;
    let mom_x = &h.solver.wave.fields.mom[0];
    let mom_y = &h.solver.wave.fields.mom[1];
    let energy = &h.solver.wave.fields.energy;
    let kn_loc = &h.solver.wave.fields.kn_loc;
    let p_free = h.solver.p_free();

    h.solver
        .particle_count_density(&mut h.particle_density_scratch);

    let fields = vec![
        NamedField {
            name: "rho".into(),
            comps: 1,
            data: FieldData::F64(rho),
        },
        NamedField {
            name: "mom_x".into(),
            comps: 1,
            data: FieldData::F64(mom_x),
        },
        NamedField {
            name: "mom_y".into(),
            comps: 1,
            data: FieldData::F64(mom_y),
        },
        NamedField {
            name: "energy".into(),
            comps: 1,
            data: FieldData::F64(energy),
        },
        NamedField {
            name: "kn_loc".into(),
            comps: 1,
            data: FieldData::F64(kn_loc),
        },
        NamedField {
            name: "temperature".into(),
            comps: 1,
            data: FieldData::F64(&h.temperature_scratch),
        },
        NamedField {
            name: "p_free".into(),
            comps: 1,
            data: FieldData::F64(p_free),
        },
        NamedField {
            name: "particle_count_density".into(),
            comps: 1,
            data: FieldData::F64(&h.particle_density_scratch),
        },
    ];

    let particle_bytes = if !h.solver.particles.is_empty() {
        let n = h.solver.particles.len();
        let mut bytes = Vec::with_capacity(n * 40);
        for i in 0..n {
            let pos = h.solver.particles.pos[i];
            let vel = h.solver.particles.vel[i];
            let w = h.solver.particles.weight[i];
            bytes.extend_from_slice(bytemuck::bytes_of(&pos));
            bytes.extend_from_slice(bytemuck::bytes_of(&vel));
            bytes.extend_from_slice(bytemuck::bytes_of(&w));
        }
        Some(bytes)
    } else {
        None
    };

    let pb = particle_bytes.as_ref().map(|b| ParticleBlock {
        count: h.solver.particles.len() as u64,
        stride: 40,
        layout: vec!["pos2".into(), "vel2".into(), "weight".into()],
        bytes: b,
    });

    let g = h.solver.wave.grid;
    let kn_rng = kn_range(&h.solver.wave.fields);
    if let Err(e) = JvtkWriter::write_file(
        destination,
        [g.nx, g.ny, 1],
        [g.dx, g.dy, 1.0],
        [g.origin[0], g.origin[1], 0.0],
        time,
        step,
        kn_rng,
        &fields,
        &[],
        pb,
    ) {
        set_error(format!("jvtk write failed: {e}"));
        return -1;
    }
    0
}

/// Returns a JSON string describing the default Couette-like demo case. Caller must not free.
#[no_mangle]
pub extern "C" fn janus_default_case_json() -> *const c_char {
    thread_local! {
        static DEFAULT_JSON: RefCell<Option<CString>> = const { RefCell::new(None) };
    }
    DEFAULT_JSON.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            let cfg = SolverCreateJson::default();
            let json = serde_json::to_string_pretty(&cfg).expect("default case serializes");
            *borrow = Some(CString::new(json).expect("no interior nul in json"));
        }
        borrow.as_ref().unwrap().as_ptr()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_json_creates_live_solver_and_reuses_temperature_storage() {
        // SAFETY: The thread-local default string stays valid during creation.
        let handle = unsafe { janus_solver_create(janus_default_case_json()) };
        assert!(!handle.is_null());
        let mut view = JanusFieldView {
            data: ptr::null(),
            len: 0,
        };
        let temperature = c"temperature";
        assert_eq!(
            // SAFETY: The solver is live, the name is static and view is writable.
            unsafe { janus_solver_field_view(handle, temperature.as_ptr(), &mut view) },
            0
        );
        assert_eq!(view.len, 400);
        let first = view.data;
        // SAFETY: the live handle owns 400 initialized cell values.
        assert!((unsafe { *first } - 300.).abs() < 2.);
        assert_eq!(
            // SAFETY: The solver is live, the name is static and view is writable.
            unsafe { janus_solver_field_view(handle, temperature.as_ptr(), &mut view) },
            0
        );
        assert_eq!(first, view.data);
        // SAFETY: The solver is exclusively owned and no views are borrowed.
        assert_eq!(unsafe { janus_solver_step(handle, f64::INFINITY) }, -1);
        // SAFETY: Return the sole live handle once all field reads have ended.
        unsafe { janus_solver_destroy(handle) };
    }

    #[test]
    fn invalid_simpson_resolution_returns_an_ffi_error() {
        // SAFETY: the default JSON is a non-null thread-local C string.
        let bytes = unsafe { CStr::from_ptr(janus_default_case_json()) }.to_bytes();
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        json["velocity_grid"]["n_per_dim"] = serde_json::json!(4);
        let text = CString::new(json.to_string()).unwrap();
        // SAFETY: The CString lives through the call.
        assert!(unsafe { janus_solver_create(text.as_ptr()) }.is_null());
        assert!(!janus_last_error().is_null());
        // SAFETY: the last error remains valid until the next API call.
        assert!(unsafe { CStr::from_ptr(janus_last_error()) }
            .to_str()
            .unwrap()
            .contains("odd"));
    }

    #[test]
    fn live_scheme_switch_respects_distribution_budget() {
        let mut input = SolverCreateJson::default();
        input.case.max_distribution_mib = 8;
        let mut handle = build_solver(&input).unwrap();
        // SAFETY: The mutable reference grants exclusive access.
        assert_eq!(unsafe { janus_solver_set_scheme(&mut handle, 2) }, -1);
        assert_eq!(handle.solver.wave.scheme, TimeScheme::Euler);
    }

    #[test]
    fn scene_boundary_tags_override_edge_config() {
        let payload = r#"{
            "config": {
                "grid": {"nx": 2, "ny": 2, "dx": 0.5, "dy": 0.5, "origin": [0.0, 0.0]},
                "bcs": {
                    "west": "Periodic",
                    "east": "Periodic",
                    "south": "Periodic",
                    "north": "Periodic"
                },
                "gas": {
                    "r_gas": 208.13,
                    "molar_mass": 0.039948,
                    "vhs_omega": 0.81,
                    "mu_ref": 2.117e-5,
                    "t_ref": 273.15,
                    "prandtl": 0.6666666666666666
                }
            },
            "scene": {
                "boundary_tags": [
                    {
                        "role": "north",
                        "kind": "DiffuseWall",
                        "temperature": 400.0,
                        "velocity": [2.0, 0.0]
                    }
                ]
            }
        }"#;

        let parsed: SolverCreateJson = serde_json::from_str(payload).unwrap();
        let config = parsed.case.resolved_config();

        match config.bcs.north {
            janus_core::config::BoundaryKind::DiffuseWall {
                temperature,
                wall_velocity,
                ..
            } => {
                assert!((temperature - 400.0).abs() < 1e-12);
                assert_eq!(wall_velocity, [2.0, 0.0]);
            }
            other => panic!("expected diffuse wall, got {other:?}"),
        }
    }
}
