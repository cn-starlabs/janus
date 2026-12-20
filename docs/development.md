# Develop and validate Janus

## Prepare the workspace

Use stable Rust with Cargo, rustfmt and Clippy. Place the in-house dtact checkout alongside Janus. The dependency in [janus-sched](../crates/janus-sched/Cargo.toml) is a relative path. Cargo loads it even when building a single member. The lockfile records registry dependency versions. Record the dtact commit separately for reproducible experiments.

```text
parent/
├── dtact/Cargo.toml
└── janus/Cargo.toml
```

Run from `janus/`. Release builds enable link-time optimization, so the first build can take a while.

```sh
cargo check --locked --workspace --all-targets
cargo build --locked --release -p janus-cli -p janus-ffi
```

If Cargo reports that it cannot load dtact, verify `../dtact/Cargo.toml` and the package name. If the lockfile needs updating, check the sibling checkout version first. The tested version is 0.3.1.

## Trace a run

| Component | Responsibility |
| --- | --- |
| [janus-core](../crates/janus-core/src/lib.rs) | Grids, units, configuration types, distributions and macroscopic fields |
| [janus-kinetic](../crates/janus-kinetic/src/lib.rs) | Shared case builder, velocity quadrature, boundaries, gas models, collisions and 2D/3D solvers |
| [janus-cli](../crates/janus-cli/src/main.rs) | Overrides, time loop, output schedule, manifest and [offline report](../crates/janus-cli/src/report.html) |
| [janus-ffi](../crates/janus-ffi/src/lib.rs) | C ABI for creating, advancing, reading and exporting a live 2D solver |
| [janus-io](../crates/janus-io/src/lib.rs) | JVTK headers, aligned output, mapped views and legacy VTK export |
| [janus-sched](../crates/janus-sched/src/lib.rs) | Block decomposition, scalar halos and dtact scheduling |
| [Blender add-on](../blender-addon/__init__.py) | Scene properties, operators, timeline handlers, material setup and live updates |

Both front ends use [SimulationCase::build](../crates/janus-kinetic/src/case.rs). When adding a parameter, update defaults, validation, serialization and [the case reference](cases.md). Check the Blender [scene payload](../blender-addon/operators/setup.py) if the setting should be editable there. For new fields, compare both exporters, the report and the Python reader.

### Integrate the live API

Follow the [Python bindings](../blender-addon/core/core_client.py) for exact signatures. Check `janus_ffi_api_version()` before binding. Version 1 uses opaque solver handles.

Direct Rust calls to the raw-pointer `janus_solver_*` exports require an `unsafe` block. Check the safety contract on each function first. The C ABI and Python calling convention are unchanged. Rust applications can use `janus-kinetic` directly to avoid raw pointers.

1. Pass a NUL-terminated UTF-8 case JSON string to `janus_solver_create`. Set top-level `output_dir` to an existing absolute directory for relative exports. Check for a null handle and copy `janus_last_error()` before another call.
2. Keep the handle on one thread. Get grid information and a positive time step with `janus_solver_grid_info` and `janus_solver_cfl_dt`. Use `janus_solver_step` to advance and track time and step count in the caller.
3. Treat each `JanusFieldView` as borrowed. Copy any data you need to keep before advancing or destroying the solver. Derived fields can use scratch storage.
4. Pass a filename, physical time and step to `janus_solver_write_jvtk`. Keep exports within the configured directory and avoid parent components. Destroy the handle exactly once, including on failure.

### Work on scheduling

The CLI advances one domain. The [block runner](../crates/janus-sched/src/runner.rs) exchanges scalar halo samples. Call `SchedRunner::initialize_halos` with the initial block states before the first stencil update. Initialize dtact before spawning fibers. Full kinetic flux and particle transfer across scheduled blocks remain separate integration work.

### Rust arithmetic operators

Use `a + b` for `Vec2` and `+`, `-` and `*` for FFT `Complex` values. Rust callers that use method syntax such as `a.add(b)` need the corresponding `std::ops` trait in scope.

## Run checks

The Python checks use Python 3 and NumPy outside Blender. Run the two discovery commands separately because the directories contain different suites.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --release --workspace
python3 -m unittest discover -s tests
python3 -m unittest discover -s blender-addon/tests
python3 scripts/validate_workflow.py
```

Use `cargo test -p janus-cli -p janus-ffi` for a narrower iteration. The workflow validator checks structure. For numerical changes, include conservation, positivity, boundary and reference-profile tests. 

The steady Couette profile comparison is opt-in. It starts from rest on a 4 × 16 grid with 625 velocity nodes per cell. The current case runs 400,000 steps. A release run on the development machine took about 60 minutes. Runtime varies with CPU and load. The test compares the final row-averaged x velocity to the linear profile. It requires the largest absolute deviation to stay below 15% of the wall speed. The step cap limits the simulated time, so this check alone does not measure convergence to steady state.

```sh
cargo test --release -p janus-kinetic --test couette -- --ignored
```

### Check Blender without opening a window

Use Blender on your PATH. The first check needs the packaged ZIP and the bundled sample. The second needs the release CLI and shared library. Both commands use factory startup and return a failure code on Python errors.

```sh
python3 scripts/package_blender.py
blender --background --factory-startup --python-exit-code 1 --python scripts/smoke_playback.py
blender --background --factory-startup --python-exit-code 1 --python scripts/smoke_blender.py
```

The playback test registers the extracted add-on, imports 400 faces and advances to the second frame. The solver test compares the step, time and all exported field arrays after two RK4 pulse steps. For a visual check, follow the [Blender walkthrough](blender.md).

### Benchmark the integrators

The benchmark loads the Linux release shared library and runs outside Blender. A short check is enough to confirm the reporting workflow.

```sh
python3 scripts/benchmark_schemes.py --nx 20 --ny 20 --steps 10 --output target/bench.html --json target/bench.json
```

For comparisons, increase `--steps`, keep `--warmup`, grid, machine and build flags fixed, and repeat runs. Compare median and p95 step time. Euler, RK2 and RK4 perform different amounts of work per step. Check accuracy at equal simulated times before choosing a scheme.

Keep generated reports, archives and build products in `target/`. The small [sample manifest](../tests/manifest.json) and its two frames are intentional playback fixtures. See the [engineering specification](../ENGINEERING_SPEC.md) for design requirements and the v1 roadmap.
