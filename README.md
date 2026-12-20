# Janus

Janus simulates gas flow on cell-centered Cartesian grids. The Rust library includes 2D and 3D solvers. The batch CLI and Blender interface run 2D cases and share the same case format.

## Run a first simulation

Use stable Rust and Cargo. The workspace needs a sibling checkout of the in-house `dtact` runtime at `../dtact/Cargo.toml`, even for CLI builds. This checkout was tested with dtact 0.3.1. From the Janus root, run

```sh
cargo build --release -p janus-cli
target/release/janus-cli --config examples/pulse.json --steps 60 --write-every 5 --out target/pulse --report
```

Open `target/pulse/report.html` in a browser. Press **Play** to watch the density pulse spread. Switch to **Wave speed** and move the probe across the map to inspect a horizontal profile. The arrow keys move the probe when the map has focus. **Fixed scale** uses the same range across all saved frames.

The report works offline and embeds the saved fields. Its size and browser memory use grow with cell count and frame count. For large simulations, increase `--write-every` or omit `--report` and inspect the memory-mappable frames in [Blender](BLENDER_ADDON_GUIDE.md).

## Try other cases

| Case | What to look for |
| --- | --- |
| [Pressure pulse](examples/pulse.json) | A circular density perturbation in a periodic box. Look for radial symmetry before the disturbance wraps around. |
| [Shock tube](examples/shock-tube.json) | A rectangular region sets the left state. Inspect density, temperature and x velocity near the initial discontinuity. |
| Built-in Couette flow | A moving top wall drives shear. Inspect x velocity at different heights. Short runs show startup and do not establish steady state. |

```sh
target/release/janus-cli --config examples/shock-tube.json --steps 80 --write-every 8 --out target/shock --report
target/release/janus-cli --steps 20 --write-every 5 --out target/couette --report
target/release/janus-cli --print-default > my-case.json
target/release/janus-cli --config my-case.json --steps 0 --out target/initial --report
target/release/janus-cli --help
```

Use a separate directory for each run. Reusing an output directory overwrites matching filenames. The manifest lists the current frames, including step zero and the exact final step. Index and step can differ. Playback advances one saved frame per tick, so a shorter final interval still takes one tick.

## Configure a case

Start from an example or the output of `--print-default`. The required `config` contains `grid`, `gas` and `bcs`. Use SI units. Grid origin is the lower-left corner, and x varies fastest in the output arrays.

- **Initial conditions** default to 1 kg/m³, 300 K and zero velocity. Each entry in `initial.regions` inherits omitted properties from the background. The last matching region wins. Selection uses physical cell centers. Rectangles include the lower edges and exclude the upper edges. Disks include their circumference. A region that misses every center is an error.
- **Boundaries** use `west`, `east`, `south` and `north`. Pair periodic boundaries on opposite edges. Other choices are `SpecularWall`, `Symmetry`, `Outlet`, `DiffuseWall`, `VelocityInlet` and `PressureInlet`. A diffuse wall takes `temperature`, `wall_velocity` and optional `accommodation` from zero (specular) to one (fully diffuse). Inlets take temperature and either pressure or density and velocity. Recognized scene tags override the corresponding case edges.
- **Gas** supports `ideal_vhs` and `virial` with Shakhov collisions. `internal_dof` defaults to zero. Set it to 2 for a rigid diatomic gas and supply the appropriate gas properties. The standalone spectral collision implementation is separate from this runner.
- **Velocity quadrature** defaults to `simpson` with 25 nodes per axis and `v_max` of 1800 m/s. Simpson needs an odd count from 3 to 127. For `gauss_hermite`, use 3 to 128 nodes per axis. The axes are centered on zero velocity, and `velocity_grid.t_ref` defaults to the initial background temperature. Check the discrete initial moments with `--steps 0` and refine the quadrature for fast flows or large temperature ranges.
- **Kernel** defaults to `ugkwp` for wave and particle transport. `dugks` runs the deterministic wave solver. The local density-gradient Knudsen number gates particle sampling. A negative `kn_threshold` lets every cell pass this gate. A small free-transport fraction can still suppress sampling. Set `seed` to repeat a particle run with the same build.
- **Time stepping** uses `time_scheme.scheme` with `euler`, `rk2` or `rk4`. The latter two combine two or four split kinetic updates. The scheme name alone does not establish a convergence order for the coupled model. The CLI uses a constant time step from the fastest discrete velocity and `--cfl` (default 0.4). Reduce CFL when checking stability and time resolution.
- **Memory** for the main distributions is `nx × ny × n_per_dim² × 16 × states` bytes. Euler needs two states, RK2 three and RK4 five. The top-level `max_distribution_mib` defaults to 4096. Particle storage, fields, output and browser memory are additional. A live solver retains stage buffers for reuse after switching schemes.

CLI flags `--kernel`, `--scheme`, `--seed` and `--kn-threshold` take precedence over JSON. An example region configuration for a one-meter square is

```json
{
  "initial": {
    "rho": 1.0,
    "temperature": 300.0,
    "regions": [
      {"shape": {"rectangle": {"min": [0, 0], "max": [0.5, 1]}}, "rho": 2.0},
      {"shape": {"disk": {"center": [0.5, 0.5], "radius": 0.1}}, "temperature": 350.0}
    ]
  }
}
```

## Interpret outputs

Each `case.NNNN.jvtk` contains wave density, momentum components, energy density, temperature, local Knudsen number, free-transport fraction and particle counts per cell. The particle block, when present, stores position, velocity and weight. Wave fields exclude explicit particles after splitting. Summing wave density alone can therefore undercount total mass. Use `UgkwpSolver::totals()` in Rust for combined conservation checks. Before the first step, `p_free` is zero. It stays zero in DUGKS.

## Validate changes

```sh
cargo test --release --workspace
cargo test -p janus-cli -p janus-ffi
python3 -m unittest discover -s tests
python3 -m unittest discover -s blender-addon/tests
cargo build --release -p janus-ffi -p janus-cli
python3 scripts/benchmark_schemes.py --nx 20 --ny 20 --steps 10
```

With Blender installed, compare all RK4 field arrays exported by the CLI and the live solver using Blender’s Python runtime.

```sh
blender --background --factory-startup --python-exit-code 1 --python scripts/smoke_blender.py
```

The Python unit tests and benchmark run outside Blender. The benchmark expects the Linux shared library. The long steady-state Couette check is opt-in with `cargo test --release -p janus-kinetic --test couette -- --ignored`.

The scheduler exchanges scalar halo samples. Call `SchedRunner::initialize_halos` with the initial block states before the first stencil update. The CLI runs a single domain. Full kinetic flux and particle exchange across scheduled blocks remains separate work.

See the [engineering specification](ENGINEERING_SPEC.md) for the design and the [Blender walkthrough](WORKFLOW_STEPS.md) for scene setup.
