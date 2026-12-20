# Configure a 2D simulation

[Build the CLI](../README.md) first. Run commands from the repository root. Start with a complete case so that you can change one setting at a time. The first command overwrites `target/my-case.json`.

```sh
target/release/janus-cli --print-default > target/my-case.json
target/release/janus-cli --config target/my-case.json --steps 0 --out target/demo/initial --report
```

Open `target/demo/initial/report.html`. Check the domain, initial density and temperature before increasing `--steps`. The solver samples a continuous distribution at discrete velocities, so the measured moments can differ from your inputs. A successful zero-step run checks initialization only.

## Command line

`janus-cli [OUTPUT_DIR] [OPTIONS]` accepts a leading output directory for compatibility. Use `--out` in scripts. Command-line values for the kernel, scheme, seed and Kn threshold override JSON. Save the original JSON and command together to reproduce a run.

| Option | Default | Effect |
| --- | --- | --- |
| `--config FILE` | Built-in Couette flow | Read a JSON case. The built-in grid spans 1 mm × 1 mm with periodic x edges and two 300 K walls. |
| `--print-default` | Off | Write the built-in JSON to stdout and exit. |
| `--out DIR` | `janus_output` | Write the [manifest and frames](results.md) here. Use a new directory per run. |
| `--steps N` | 2000 | Advance N steps. Zero writes only the initial frame. |
| `--write-every N` | 200 | Save every N steps. N must be positive. The initial and final steps are always saved. |
| `--cfl NUMBER` | 0.4 | Choose a constant time step. Use a value greater than zero and at most one. |
| `--kernel NAME` | `kernel` in JSON, otherwise `ugkwp` | Select `ugkwp` or `dugks`. |
| `--scheme NAME` | `time_scheme.scheme`, otherwise `euler` | Select `euler`, `rk2` or `rk4`. |
| `--seed N` | `seed`, otherwise 12345 | Unsigned 64-bit particle random seed. |
| `--kn-threshold K` | `kn_threshold`, otherwise 0.1 | Finite particle sampling threshold. A negative value bypasses the Kn test. |
| `--report` | Off | Embed the saved fields in an offline HTML report. |
| `-h`, `--help` | Off | Print usage and exit. |

## Physical domain

The required top-level `config` object contains `grid`, `gas` and `bcs`. Use SI units throughout. [pulse.json](../examples/pulse.json) and [shock-tube.json](../examples/shock-tube.json) are runnable cases.

In `config.grid`, set positive integer cell counts `nx`, `ny`, positive cell widths `dx`, `dy` in meters and a lower-left `origin` of `[x0, y0]`. The domain spans `nx × dx` by `ny × dy`. Cell `(i, j)` has center `[x0 + (i + 0.5) dx, y0 + (j + 0.5) dy]`. Indices start at zero. The grid may have at most 16,777,216 cells. Memory usually limits the grid first.

### Gas

Supply these properties in `config.gas`. Use positive values for the gas constant, molar mass, reference viscosity, reference temperature and Prandtl number. Keep the gas and reference state consistent.

| Key | Meaning | Example for argon |
| --- | --- | --- |
| `r_gas` | Specific gas constant, J/(kg K) | 208.13 |
| `molar_mass` | kg/mol | 0.039948 |
| `mu_ref` | Dynamic viscosity at `t_ref`, Pa s | 0.00002117 |
| `t_ref` | Reference temperature, K | 273.15 |
| `vhs_omega` | Variable hard sphere viscosity exponent | 0.81 |
| `prandtl` | Prandtl number | 0.6666666666666666 |

`gas_model_kind` defaults to `ideal_vhs`. For `virial`, pressure is `ρ R T (1 + Bρ + Cρ²)`. Set `b0`, `b1`, `b2` for `B = b0 + b1/T + b2/T²` and the corresponding `c0`, `c1`, `c2` for C. All six default to zero. Use coefficients consistent with mass density in kg/m³.

`internal_dof` adds nonnegative internal degrees of freedom and defaults to zero. For a rigid diatomic gas use 2 and update the gas properties. The 2D runner accepts only `shakhov` for `collision_model_kind`. The spectral collision implementation is separate.

### Boundaries

Set all four keys in `config.bcs` with the exact spelling below. Each value describes a whole edge. Periodic edges must form opposite pairs.

| Value for `west`, `east`, `south` or `north` | Meaning |
| --- | --- |
| `"Periodic"` | Wrap to the opposite edge. |
| `"SpecularWall"` | Reflect the normal velocity. |
| `"Symmetry"` | Mirror across the edge. |
| `"Outlet"` | Allow outflow. |
| `{"DiffuseWall":{"temperature":300,"wall_velocity":[50,0],"accommodation":1}}` | Moving wall. Accommodation ranges from 0 for specular reflection to 1 for fully diffuse reflection, the default. |
| `{"VelocityInlet":{"velocity":[10,0],"density":1,"temperature":300}}` | Prescribe velocity, density and temperature. |
| `{"PressureInlet":{"pressure":62439,"temperature":300}}` | Prescribe pressure in Pa and temperature in K. |

Velocity vectors are `[ux, uy]` in m/s in grid coordinates. For a Blender export, recognized `scene.boundary_tags` override the matching edge in list order before validation. Tag roles are lowercase edge names. Wall tags use `velocity`. When editing an exported case by hand, clear `scene` to use just `config.bcs`.

## Initial conditions

The optional top-level `initial` object defaults to 1 kg/m³, 300 K and zero velocity. To try two overlapping regions on a one-meter square with origin `[0, 0]`, use this fragment at the top level.

```json
{
  "initial": {
    "rho": 1.0,
    "temperature": 300.0,
    "velocity": [0.0, 0.0],
    "regions": [
      {"shape": {"rectangle": {"min": [0, 0], "max": [0.5, 1]}}, "rho": 2.0},
      {"shape": {"disk": {"center": [0.5, 0.5], "radius": 0.1}}, "temperature": 350.0}
    ]
  }
}
```

The last matching region wins. Omitted properties come from the background, so the entire hot disk has density 1, including its overlap with the left rectangle. Rectangles include lower edges and exclude upper edges. Disks include their circumference. Each region must contain a cell center. If none match, check units, origin and resolution.

## Numerical settings

The following settings sit alongside `config` and `initial`.

### Velocity grid

`velocity_grid.quadrature` defaults to `simpson` with `n_per_dim` of 25 and `v_max` of 1800 m/s. Use an odd node count from 3 to 127 and a positive speed limit. For `gauss_hermite`, choose 3 to 128 nodes per axis. The positive `velocity_grid.t_ref` sets its thermal scale and defaults to the background temperature. Both grids center on zero velocity. For fast or very hot flows, check step-zero moments again after increasing the velocity range and resolution.
### Transport

`kernel` selects deterministic wave transport (`dugks`) or combined wave and particle transport (`ugkwp`). UGKWP samples only when local Kn exceeds `kn_threshold` and the [free-transport fraction](results.md) reaches 0.001. Keep `seed` fixed for repeat runs on the same build.
### Time stepping

Set `"time_scheme": {"scheme": "rk2"}` for two split kinetic updates. Euler uses one and RK4 uses four. These counts alone do not establish the convergence order of the coupled model. The CLI uses `dt = CFL × min(dx, dy) / fastest discrete speed`. Compare at the same physical time when reducing CFL or changing quadrature.

## Estimate memory before a large run

The main distribution buffers require approximately `nx × ny × n_per_dim² × 16 × states` bytes. Euler uses two states, RK2 three and RK4 five. For example, a 256 × 256 grid with 25 nodes per velocity axis uses 1,250 MiB for Euler and 3,125 MiB for RK4.

The top-level `max_distribution_mib` defaults to 4096. This guard covers the distributions only. Leave room for particles, fields, output and the browser. Live solvers retain allocated stage buffers after switching schemes. Reduce the spatial grid first for a quick trial. Reducing the velocity grid also saves memory but requires another accuracy check.
