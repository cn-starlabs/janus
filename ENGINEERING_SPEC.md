# Janus engineering specification

This document defines the v1 design and acceptance criteria. For supported commands and settings, start with the [user guide](README.md). For crate entry points, builds and tests, see the [developer guide](docs/development.md).

**Current scope.** The workspace provides Rust libraries, a 2D batch CLI, an offline report and a live solver interface for Blender. The Rust library includes 3D solvers. The CLI uses one domain and Shakhov collisions. An integrated spectral collision option, complete parallel kinetic transport and a native desktop application remain design goals.

**Target.** Validate continuous operation across approximately Kn = 0.001–100 with a complete Unified Gas-Kinetic Wave-Particle (UGKWP) model. Demonstrating a case at a given Kn does not establish accuracy over the range. Section 10 defines the evidence and capabilities required for v1.

## 0. Engineering constraints

- Use current stable Rust, edition 2021 or later. Keep the simulation core pure Rust. Do not bind to C libraries, BLAS, LAPACK or VTK C libraries. The outward C ABI in `janus-ffi` lets hosts call Rust. Core features must avoid both linked and external ffmpeg. Use PNG sequences for baseline video export.
- Use `faer` for linear algebra and small local vector types for grid math. Keep `nalgebra` and `ndarray` out of the solver.
- Use the in-house `dtact` runtime at `../dtact` for parallel scheduling. Do not add Rayon or Tokio to the solver.
- Approved dependencies are `iced`, `faer`, `dtact`, `bincode` (bincode-next), `memmap2`, `bytemuck`, `wgpu`, `glam` and widely used, well-maintained pure-Rust utilities such as Serde, colormap helpers and logging facades. Ask the user before adding a dependency outside this list. Prefer small local utilities when practical.
- Use JSON for cases and JVTK headers. Reserve bincode zero-copy serialization for auxiliary structured data. Map bulk blocks with `memmap2` and cast with `bytemuck`.
- Use `wgpu` for the proposed native renderer and share Iced’s device.
- Encapsulate unsafe code in a sound, documented abstraction. Each unsafe block requires a `// SAFETY:` comment explaining its invariants.
- When the specification leaves a choice open, implement the simplest correct approach and record significant decisions with `// DESIGN:`.

## 1. Discretization

Use a cell-centered finite-volume method on structured Cartesian grids in 2D and 3D. Integrate kinetic fluxes across shared faces so adjacent cells use consistent exchanges. Keep the solver on this formulation. Finite differences and finite elements are outside the design.

Start with uniform grids. Preserve room for a future `Mesh` abstraction covering nonuniform, adaptive or unstructured meshes. Adaptive refinement is outside the current implementation scope.

## 2. Physics model

Full UGKWP is required for v1. The deterministic wave and stochastic particles coexist within cells. Local relaxation determines the collision-free fraction `exp(−Δt/τ)`. The current implementation also uses a density-gradient Knudsen number `λ |∇ρ| / ρ` and a minimum free fraction to gate sampling. Test the influence of those gates across regimes. See [case controls](docs/cases.md) for the exposed parameters.

Preserve a selectable deterministic Discrete Unified Gas Kinetic Scheme (DUGKS) kernel. Any substitution of simplified wave fluxes for the full multiscale UGKWP flux must carry a `// PHYSICS-DEBT:` marker until replaced. Validate the coupled flux directly.

- **Wave model.** Use discrete velocities and finite-volume face fluxes. The reduced `(g, h)` formulation in 2D must preserve all three translational degrees of freedom for monatomic gas and recover γ = 5/3 by M2.
- **Collision.** Shakhov relaxation must reproduce the intended Prandtl number, viscosity and heat flux. Keep the collision operator replaceable. The final model also requires an integrated fast-spectral Boltzmann operator.
- **Particles.** Sample the free-transport residual, move particles, resolve collisions and boundaries, and return moments consistently. Enforce conservation of mass, momentum and energy across internal exchanges. Account separately for fluxes through open boundaries and wall interactions.
- **Gas properties.** Begin with single-species monatomic gas and variable hard sphere or hard sphere viscosity. The advanced model includes virial pressure, user-defined gas properties and internal degrees of freedom. Multispecies transport and reactions are outside v1.
- **Boundaries.** Support periodic pairs, symmetry, specular reflection, diffuse walls with Maxwell accommodation, velocity and pressure inlets, and outlets.

Test the relaxation time, face reconstruction at the half step and wave–particle conservation independently. Check the continuum limit against shock-tube and Couette reference solutions. Include rarefied and transition cases before claiming cross-scale accuracy.

## 3. Workspace layout

The [Cargo workspace](Cargo.toml) contains six crates. `janus-core` defines shared types. `janus-kinetic` advances the solution. `janus-io` owns snapshots. `janus-sched` manages blocks and fibers. `janus-cli` and `janus-ffi` expose the simulation to batch and live callers.

Keep `janus-kinetic` independent of rendering and UI frameworks. The proposed `janus-ui` and `janus-viz` crates should receive immutable `FrameSnapshot` values containing shared field slices, particle points and metadata. Use a bounded channel and drop superseded preview frames when the renderer falls behind. Preserve the requested on-disk output schedule.

## 4. JVTK file format

The [version 1 layout](docs/results.md) and [header types](crates/janus-io/src/header.rs) define the on-disk contract. Keep the eight-byte versioned magic, little-endian header length, padded JSON and 64-byte-aligned raw data blocks. Field offsets are absolute byte positions. Array lengths count scalars. Readers must respect the particle descriptor’s layout and stride.

Use `JvtkWriter` to stream one numbered file per snapshot and `JvtkReader` to expose mapped views. Preserve the separate legacy VTK export for ParaView. Test format changes against both Rust and Python readers, including frames with and without particles.

## 5. Data structures

Use structure-of-arrays storage in hot paths. Keep layout definitions in Rust so changes are visible to the compiler and tests.

- [Grid2D](crates/janus-core/src/grid.rs) and [Grid3D](crates/janus-core/src/grid3d.rs) hold cell counts, spacing and origin. The x index varies fastest.
- [Macroscopic fields](crates/janus-core/src/fields.rs) separate density, momentum components, energy and diagnostics. Keep optional higher moments in independent arrays.
- [Distribution](crates/janus-core/src/distribution.rs) stores velocity ordinates, weights and contiguous distribution values. Keep the velocity loop contiguous with index `cell * nv + k`.
- [Particles](crates/janus-kinetic/src/particles.rs) separate position, velocity, weight and cell membership. Keep the solver’s internal state independent of the output record layout.

Use small plain-data vector types with stable representation and valid `bytemuck::Pod` implementations where byte casting is needed. Use `faer` for dense boundary solves and future implicit stepping.

## 6. Solver architecture

Keep collision, boundary and time integration behavior behind `Collision`, `BoundaryCondition` and `TimeStepper` interfaces. See the [kinetic module index](crates/janus-kinetic/src/lib.rs) for implementations and method references.

A DUGKS update reconstructs distributions at faces at the half step along kinetic characteristics, integrates face fluxes over velocity space, updates cell averages and moments, and applies Shakhov relaxation. Document the reconstruction derivation alongside the kernel.

The [coupled solver](crates/janus-kinetic/src/coupled.rs) must account for both wave and particle contributions throughout splitting, transport and recombination. Compare combined totals before and after each exchange in tests. Use the fastest discrete velocity for the explicit CFL limit. Keep the interface extensible to implicit stepping.

## 7. Scheduling with dtact

The [scheduler](crates/janus-sched/src/runner.rs) and [3D runner](crates/janus-sched/src/runner3d.rs) partition the domain into blocks. Initialize the runtime before spawning fibers and populate initial halos before the first stencil. Current scalar halo exchange leaves full inter-block kinetic fluxes and particle migration as integration work.

Schedule one compute fiber per block per step using `dtact::spawn_with()`. Prefer `SameCCX` affinity and normal priority for regular wave work. Use `SameNUMA` affinity and high priority for irregular particle-heavy blocks. Join before swapping halo buffers. Reweight blocks from measured cost, using particle count as a proxy where appropriate.

Double-buffer ghost data and isolate writes to prevent false sharing. Benchmark static assignment against dtact work deflection on a domain split between continuum and rarefied flow. Report load balance and elapsed time as the particle-heavy region moves.

## 8. Performance requirements

- Use flat arrays and contiguous inner loops. Align shared arrays and per-fiber accumulators to 64 bytes. Pad hot counters and atomics where adjacent writes would share a cache line.
- Keep allocations out of time stepping. Reuse scratch space, distribution stages and halo buffers.
- Use mapped views for bulk reads and aligned blocks for streaming output. Avoid intermediate copies of entire fields.
- Benchmark safe kernels before considering unchecked indexing. Document why each bound holds and keep the safe implementation as a correctness reference.
- Maintain repeatable microbenchmarks for face fluxes and particle motion. Measure full runs as well as kernel throughput. Record problem size, numerical settings, build, machine and memory use with timings.

## 9. Visualization and desktop goals

Today’s visualization paths are the [offline report](docs/results.md) and [Blender](docs/blender.md). The native desktop design calls for an Iced application with a shared-device wgpu viewport, a left scene tree, a right inspector, a bottom timeline and a dark theme.

- Provide guided geometry and boundary setup, including wall accommodation and inlet and outlet values.
- Show simulation progress, pause, resume, saved-frame scrubbing and live previews at configurable intervals.
- Support scalar colormaps including viridis, turbo and custom maps, isolines, streamlines, vector glyphs and particle points.
- Offer a translucent four-band Kn overlay for continuum, slip, transition and free-molecular flow. Distinguish the free-transport probability from the sampled particle population.
- Probe density, velocity, temperature, Kn and the wave–particle split at a cell. Export PNG sequences, JVTK and legacy VTK.

## 10. Milestones and acceptance criteria

These are design targets. A crate or type with the corresponding name supplies only part of the evidence required for acceptance.

| Milestone | Required outcome |
| --- | --- |
| M1 · Foundation | 2D DUGKS with Shakhov relaxation, CLI, mapped JVTK time series, legacy export, conservation and boundary tests, Sod and Couette comparisons |
| M2 · Coupled transport | Reduced 2D wave and particle model, conserved exchange, transition validation near Kn = 1 using a cavity or flat plate, dtact load-balance benchmark |
| M3 · Desktop visualization | Native renderer, streaming UI, regime overlay, probe, guided setup and export |
| M4 · Full transport and scaling | 3D extension, complete multiscale UGKWP flux, selectable DUGKS, verified halos, strong and weak scaling across cores and NUMA nodes, optional implicit stepping |
| M5 · Advanced physics | Integrated fast-spectral collision operator, virial and custom gas models, transport properties and internal degrees of freedom |

Completing v1 requires all five milestones, demonstrated accuracy across the target Kn range and retirement of temporary physics shortcuts.

## 10b. Engineering quality

Prioritize correctness and completeness, then performance, then brevity. Keep interfaces small, represent units explicitly and prefer static types in hot paths. Record any temporary approximation with its impact, replacement plan and validation criteria. Never present an approximation as a completed requirement.

## 11. Coding standards

- Format with rustfmt and check with Clippy. Document public items and explain the algorithm and references in each physics module.
- Justify every unsafe block with `// SAFETY:` and maintain the solver’s independence from the UI.
- Co-locate unit tests with the implementation. Use integration tests for reference cases, exported snapshots and numerical comparisons with explicit tolerances.
- Follow the [development checks](docs/development.md) when changing a shared case, output format or host interface.
