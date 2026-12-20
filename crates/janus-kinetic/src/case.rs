//! Shared 2D batch and live simulation setup. Validate before allocating the DVM.
use crate::coupled::{FluxKernel, UgkwpSolver, DEFAULT_KN_THRESHOLD};
use crate::maxwellian::{gh_equilibrium_with_k, k_reduced_with_internal};
use crate::{TimeScheme, VelocityGrid2D};
use janus_core::config::{
    BoundaryAssignment, BoundaryKind, CaseConfig, CollisionModelKind, Edge, GasProperties,
};
use janus_core::distribution::Distribution;
use janus_core::grid::Grid2D;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct SimulationCase {
    pub config: CaseConfig,
    #[serde(default)]
    initial: Initial,
    #[serde(default)]
    velocity_grid: VelocityGrid,
    #[serde(default)]
    pub time_scheme: Integration,
    #[serde(default = "default_kernel")]
    pub kernel: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_kn_threshold")]
    pub kn_threshold: f64,
    #[serde(default = "default_budget")]
    pub max_distribution_mib: u64,
    #[serde(default)]
    scene: Option<SceneJson>,
}

fn default_budget() -> u64 {
    4096
}

/// Preflight the two transport states plus on-demand Runge–Kutta storage.
/// This only counts the main g and h buffers, excluding particles and fields.
pub fn check_distribution_budget(
    cells: usize,
    nodes: usize,
    scheme: TimeScheme,
    limit_mib: u64,
) -> Result<(), String> {
    let states = match scheme {
        TimeScheme::Euler => 2,
        TimeScheme::Rk2 => 3,
        TimeScheme::Rk4 => 5,
    };
    let bytes = (cells as u128) * (nodes as u128) * 16 * states;
    let required = bytes.div_ceil(1 << 20);
    if required > u128::from(limit_mib) || bytes > isize::MAX as u128 {
        return Err(format!("distribution buffers require {required} MiB (max_distribution_mib = {limit_mib}), reduce the grid or n_per_dim"));
    }
    Ok(())
}

fn default_kernel() -> String {
    "ugkwp".into()
}
fn default_seed() -> u64 {
    12345
}
fn default_kn_threshold() -> f64 {
    DEFAULT_KN_THRESHOLD
}

#[derive(Serialize, Deserialize, Default)]
pub struct Integration {
    #[serde(default)]
    pub scheme: String,
}

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Initial {
    rho: f64,
    temperature: f64,
    velocity: [f64; 2],
    regions: Vec<Region>,
}

impl Default for Initial {
    fn default() -> Self {
        Self {
            rho: 1.0,
            temperature: 300.0,
            velocity: [0.0; 2],
            regions: Vec::new(),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Region {
    shape: Shape,
    rho: Option<f64>,
    temperature: Option<f64>,
    velocity: Option<[f64; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Shape {
    Rectangle { min: [f64; 2], max: [f64; 2] },
    Disk { center: [f64; 2], radius: f64 },
}

impl Shape {
    fn contains(&self, [x, y]: [f64; 2]) -> bool {
        match *self {
            Self::Rectangle { min, max } => {
                (min[0]..max[0]).contains(&x) && (min[1]..max[1]).contains(&y)
            }
            Self::Disk { center, radius } => (x - center[0]).hypot(y - center[1]) <= radius,
        }
    }
}

#[derive(Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum Quadrature {
    #[default]
    Simpson,
    GaussHermite,
}

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct VelocityGrid {
    quadrature: Quadrature,
    v_max: f64,
    n_per_dim: usize,
    t_ref: Option<f64>,
}

impl Default for VelocityGrid {
    fn default() -> Self {
        Self {
            quadrature: Quadrature::Simpson,
            v_max: 1800.0,
            n_per_dim: 25,
            t_ref: None,
        }
    }
}

impl Default for SimulationCase {
    fn default() -> Self {
        let wall = |u| BoundaryKind::DiffuseWall {
            temperature: 300.0,
            wall_velocity: [u, 0.0],
            accommodation: 1.0,
        };
        Self {
            config: CaseConfig {
                grid: Grid2D::new(20, 20, 1e-3 / 20.0, 1e-3 / 20.0, [0.0; 2]),
                bcs: BoundaryAssignment {
                    south: wall(0.0),
                    north: wall(50.0),
                    ..BoundaryAssignment::all_periodic()
                },
                gas: GasProperties::monatomic_default(),
            },
            initial: Initial::default(),
            velocity_grid: VelocityGrid::default(),
            time_scheme: Integration {
                scheme: "euler".into(),
            },
            kernel: default_kernel(),
            seed: default_seed(),
            kn_threshold: DEFAULT_KN_THRESHOLD,
            max_distribution_mib: default_budget(),
            scene: None,
        }
    }
}

fn positive(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be finite and positive, got {value}"))
    }
}

fn validate_boundaries(bcs: &BoundaryAssignment) -> Result<(), String> {
    use BoundaryKind::*;
    for (a, b) in [(Edge::West, Edge::East), (Edge::South, Edge::North)] {
        if (*bcs.get(a) == Periodic) != (*bcs.get(b) == Periodic) {
            return Err(format!(
                "periodic boundaries must be paired on {a:?} and {b:?}"
            ));
        }
        for edge in [a, b] {
            match *bcs.get(edge) {
                DiffuseWall {
                    temperature,
                    accommodation,
                    ..
                } => {
                    positive("wall temperature", temperature)?;
                    if !(0.0..=1.0).contains(&accommodation) {
                        return Err(format!("{edge:?} accommodation must be in [0, 1]"));
                    }
                }
                VelocityInlet {
                    temperature,
                    density,
                    ..
                } => {
                    positive("inlet temperature", temperature)?;
                    positive("inlet density", density)?;
                }
                PressureInlet {
                    temperature,
                    pressure,
                } => {
                    positive("inlet temperature", temperature)?;
                    positive("inlet pressure", pressure)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

impl SimulationCase {
    pub fn resolved_config(&self) -> CaseConfig {
        let mut config = self.config.clone();
        apply_scene_boundary_tags(&mut config, self.scene.as_ref());
        config
    }

    pub fn build(&self) -> Result<(CaseConfig, UgkwpSolver), String> {
        let config = self.resolved_config();
        let grid = config.grid;
        let gas = &config.gas;
        let kernel = match self.kernel.trim().to_ascii_lowercase().as_str() {
            "dugks" => FluxKernel::Dugks,
            "ugkwp" | "" => FluxKernel::Ugkwp,
            _ => {
                return Err(format!(
                    "unknown kernel '{}', expected ugkwp or dugks",
                    self.kernel
                ))
            }
        };
        let scheme = match self.time_scheme.scheme.trim().to_ascii_lowercase().as_str() {
            "euler" | "" => TimeScheme::Euler,
            "rk2" => TimeScheme::Rk2,
            "rk4" => TimeScheme::Rk4,
            _ => return Err("unknown time scheme, expected euler, rk2 or rk4".into()),
        };
        if !self.kn_threshold.is_finite() {
            return Err("kn_threshold must be finite".into());
        }
        let cells = grid
            .nx
            .checked_mul(grid.ny)
            .filter(|n| (1..=4096 * 4096).contains(n))
            .ok_or("grid must have between 1 and 16777216 cells")?;
        positive("grid.dx", grid.dx)?;
        positive("grid.dy", grid.dy)?;
        positive("cell area", grid.dx * grid.dy)?;
        for (start, delta, count) in [
            (grid.origin[0], grid.dx, grid.nx),
            (grid.origin[1], grid.dy, grid.ny),
        ] {
            let end = start + delta * count as f64;
            if !end.is_finite() || start + delta <= start || end - delta >= end {
                return Err("grid coordinates exceed floating point range or resolution".into());
            }
        }
        validate_boundaries(&config.bcs)?;
        for (name, value) in [
            ("r_gas", gas.r_gas),
            ("molar_mass", gas.molar_mass),
            ("mu_ref", gas.mu_ref),
            ("t_ref", gas.t_ref),
            ("prandtl", gas.prandtl),
            ("initial.rho", self.initial.rho),
            ("initial.temperature", self.initial.temperature),
        ] {
            positive(name, value)?;
        }
        if gas.internal_dof < 0.0 || !gas.internal_dof.is_finite() {
            return Err("internal_dof must be finite and nonnegative".into());
        }
        if !matches!(
            gas.gas_model_kind.to_ascii_lowercase().as_str(),
            "ideal_vhs" | "virial"
        ) {
            return Err("gas_model_kind must be ideal_vhs or virial".into());
        }
        if gas.collision_model_kind != CollisionModelKind::Shakhov {
            return Err("the 2D solver only supports shakhov collisions".into());
        }
        let vg = &self.velocity_grid;
        let n = vg.n_per_dim;
        if !(3..=128).contains(&n) {
            return Err("velocity_grid.n_per_dim must be in 3..=128".into());
        }
        check_distribution_budget(cells, n * n, scheme, self.max_distribution_mib)?;
        let (nodes, weights) = match vg.quadrature {
            Quadrature::Simpson => {
                if n.is_multiple_of(2) {
                    return Err("Simpson n_per_dim must be odd".into());
                }
                positive("v_max", vg.v_max)?;
                VelocityGrid2D::simpson(vg.v_max, n)
            }
            Quadrature::GaussHermite => {
                let t = vg.t_ref.unwrap_or(self.initial.temperature);
                positive("velocity_grid.t_ref", t)?;
                // A zero-centered grid allows reflection in both wall normals.
                VelocityGrid2D::gauss_hermite(gas.r_gas, t, [0.0; 2], n)
            }
        };
        let mut dist = Distribution::zeros(cells, nodes, weights);
        self.initial.populate(&mut dist, grid, gas)?;
        let mut solver = UgkwpSolver::new(&config, dist, self.seed);
        solver.kernel = kernel;
        solver.wave.scheme = scheme;
        solver.kn_threshold = self.kn_threshold;
        solver.wave.update_moments();
        for c in 0..cells {
            positive(
                "initial discrete density (check velocity_grid)",
                solver.wave.fields.rho[c],
            )?;
            positive(
                "initial discrete temperature (check velocity_grid)",
                solver
                    .wave
                    .fields
                    .temperature(c, gas.r_gas, solver.wave.dof_total),
            )?;
        }
        solver.refresh_kn();
        Ok((config, solver))
    }
}

impl Initial {
    fn populate(
        &self,
        dist: &mut Distribution,
        grid: Grid2D,
        gas: &GasProperties,
    ) -> Result<(), String> {
        // Evaluate the Maxwellian once per distinct region, then copy rows.
        let k_total = k_reduced_with_internal(gas.internal_dof);
        let mut g = vec![0.0; dist.nv];
        let mut h = vec![0.0; dist.nv];
        let mut fill = |rho, velocity, t, shape: Option<&Shape>| {
            for (i, &v) in dist.vgrid.iter().enumerate() {
                (g[i], h[i]) = gh_equilibrium_with_k(rho, velocity, t, gas.r_gas, v, k_total);
            }
            let mut matched = false;
            for c in 0..grid.ncells() {
                if let Some(shape) = shape {
                    let (i, j) = grid.coords(c);
                    if !shape.contains(grid.center(i, j)) {
                        continue;
                    }
                }
                dist.cell_slice_mut(c).copy_from_slice(&g);
                dist.h_slice_mut(c).copy_from_slice(&h);
                matched = true;
            }
            matched
        };
        fill(self.rho, self.velocity, self.temperature, None);
        for (i, r) in self.regions.iter().enumerate() {
            let rho = r.rho.unwrap_or(self.rho);
            let t = r.temperature.unwrap_or(self.temperature);
            positive("region rho", rho)?;
            positive("region temperature", t)?;
            if let Shape::Disk { radius, .. } = r.shape {
                positive("disk radius", radius)?;
            }
            if !fill(rho, r.velocity.unwrap_or(self.velocity), t, Some(&r.shape)) {
                return Err(format!(
                    "initial.regions[{i}] contains no cell centers, check physical coordinates"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize, Default, Clone)]
struct SceneJson {
    #[serde(default)]
    boundary_tags: Vec<BoundaryTagJson>,
}

#[derive(Serialize, Deserialize, Default, Clone)]
struct BoundaryTagJson {
    #[serde(default)]
    role: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    temperature: Option<f64>,
    accommodation: Option<f64>,
    density: Option<f64>,
    pressure: Option<f64>,
    #[serde(default)]
    velocity: Option<[f64; 2]>,
}

fn apply_scene_boundary_tags(config: &mut CaseConfig, scene: Option<&SceneJson>) {
    let Some(scene) = scene else {
        return;
    };

    for tag in &scene.boundary_tags {
        let Some(edge) = (match tag.role.as_str() {
            "west" => Some(Edge::West),
            "east" => Some(Edge::East),
            "south" => Some(Edge::South),
            "north" => Some(Edge::North),
            _ => None,
        }) else {
            continue;
        };

        let kind = match tag.kind.trim().to_lowercase().as_str() {
            "diffusewall" | "wall" => BoundaryKind::DiffuseWall {
                temperature: tag.temperature.unwrap_or(300.0),
                wall_velocity: tag.velocity.unwrap_or([0.0, 0.0]),
                accommodation: tag.accommodation.unwrap_or(1.0),
            },
            "specularwall" => BoundaryKind::SpecularWall,
            "velocityinlet" => BoundaryKind::VelocityInlet {
                velocity: tag.velocity.unwrap_or([0.0, 0.0]),
                density: tag.density.unwrap_or(1.0),
                temperature: tag.temperature.unwrap_or(300.0),
            },
            "pressureinlet" => BoundaryKind::PressureInlet {
                pressure: tag.pressure.unwrap_or(1.0),
                temperature: tag.temperature.unwrap_or(300.0),
            },
            "outlet" => BoundaryKind::Outlet,
            "symmetry" => BoundaryKind::Symmetry,
            "periodic" => BoundaryKind::Periodic,
            _ => continue,
        };

        match edge {
            Edge::West => config.bcs.west = kind,
            Edge::East => config.bcs.east = kind,
            Edge::South => config.bcs.south = kind,
            Edge::North => config.bcs.north = kind,
        }
    }
}
