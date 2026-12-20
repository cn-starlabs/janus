# Janus

Janus simulates gas flow on cell-centered Cartesian grids. Run a 2D case from JSON, explore the saved fields in an offline browser report, or play them back in Blender. The Rust library also includes 3D solvers. The CLI and Blender live solver currently accept 2D cases.

| I want to… | Start here |
| --- | --- |
| Change the gas, grid, boundary conditions or solver | [Case and CLI reference](docs/cases.md) |
| Inspect a run, read arrays in Python or check mass | [Results and JVTK files](docs/results.md) |
| Install the add-on, animate frames or run a live simulation | [Blender guide](docs/blender.md) |
| Build, test, benchmark or integrate the solver | [Developer guide](docs/development.md) |
| Understand the physics goals and engineering constraints | [Engineering specification](ENGINEERING_SPEC.md) |

## Run a pressure pulse

You need stable Rust with Cargo and a local checkout of the in-house **dtact** runtime. Place the two repositories side by side so that `../dtact/Cargo.toml` exists from the Janus root. Cargo resolves this path even for CLI-only builds. This workspace has been tested with dtact 0.3.1. If you lack access to dtact, you can still [play the included frames in Blender](docs/blender.md).

Run these commands from the Janus root in a POSIX shell.

```sh
cargo build --release -p janus-cli
target/release/janus-cli --config examples/pulse.json --steps 60 --write-every 5 --out target/demo/pulse --report
```

Open `target/demo/pulse/report.html` in a browser. The report opens on the last of **13 frames**. Scrub back to step 0 to see the dense disk at the center of the box. Press **Play** and watch the disturbance expand. Switch to **Wave speed** and move the probe to compare horizontal profiles. The periodic edges let the disturbance re-enter on the opposite side.

## Compare two other flows

```sh
target/release/janus-cli --config examples/shock-tube.json --steps 80 --write-every 8 --out target/demo/shock --report
target/release/janus-cli --steps 20 --write-every 5 --out target/demo/couette --report
```

- In the [shock tube](examples/shock-tube.json), compare density, temperature and x velocity near the initial left–right discontinuity.
- The built-in Couette case has a stationary bottom wall and a top wall moving at 50 m/s. Inspect x velocity near the top. This short run shows startup. Reaching steady shear takes much longer.

Use a fresh output directory for each experiment. Matching names are overwritten and older files can remain. Follow `manifest.json` for the current frame list. For large runs, save fewer frames or omit `--report` to avoid embedding the full series in browser memory.

To create your own case, edit a copy of [pulse.json](examples/pulse.json) or [export the built-in defaults](docs/cases.md). Check the initial field at step zero before starting a long run.
