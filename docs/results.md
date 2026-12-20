# Read and interpret results

After the [pressure pulse tutorial](../README.md), open `target/demo/pulse/report.html`. You can share this self-contained file on its own. For Python or Blender, keep `manifest.json` and the numbered `.jvtk` files together.

## Explore the report

1. Scrub from the last frame back to the initial state. The map shows increasing y upward. Use **Play** to advance through saved frames.
2. Keep **Fixed scale** enabled to compare amplitudes across time. Turn it off to see small variations within one frame. Equal colors can then represent different values at different times.
3. Move the pointer across the map to inspect a cell and the horizontal profile through its row. Focus the map and use the arrow keys to move one cell at a time.
4. Compare density with x velocity, y velocity and speed. The report derives velocity from wave momentum divided by wave density.

A playback tick advances one saved frame. For example, `--steps 12 --write-every 5` produces steps 0, 5, 10 and 12. The last interval covers less physical time. Use the timestamps for measurements.

## Find a frame

The manifest records `case_name`, `write_every`, `dims`, `spacing`, `origin` and an ordered `frames` list. Each entry gives the zero-based `index`, solver `step`, `time` in seconds and `file` relative to the manifest. The CLI writes `case.0000.jvtk` and Blender writes `live_0000.jvtk`. Use the manifest to avoid loading stale files from earlier runs.

## Understand the fields

| Cell array | Interpretation |
| --- | --- |
| `rho` | Wave mass density in kg/m³ |
| `mom_x`, `mom_y` | Wave momentum per unit volume in kg/(m² s) |
| `energy` | Wave energy density in J/m³ |
| `temperature` | Temperature from wave moments in K |
| `kn_loc` | Local Knudsen number based on mean free path and the relative density gradient |
| `p_free` | Free-transport probability, exp(−Δt/τ), where τ is the local relaxation time |
| `particle_count_density` | Raw number of explicit simulation particles in the cell, without weighting or division by volume |

**Conservation checks require both components.** UGKWP can transfer mass, momentum and energy to explicit particles. Summing `rho` over cell volumes then gives only the wave mass. For combined totals use `UgkwpSolver::totals()` in Rust. In DUGKS the wave carries the entire state.

`p_free` is zero at initialization and stays zero in DUGKS. In UGKWP a positive value can coexist with zero sampled particles because of the [sampling thresholds](cases.md). A uniform density can have a small gradient-based Kn even in a dilute gas.

## Read a 2D array in Python

Use Python 3 with NumPy from the repository root. This reader works outside Blender. Run the snippet after the README pulse example or change `folder` to `Path("tests")` for the bundled two-frame sample.

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "blender-addon/core")
from jvtk_reader import JvtkReader

folder = Path("target/demo/pulse")
manifest = json.loads((folder / "manifest.json").read_text())
frame = manifest["frames"][-1]
reader = JvtkReader.open(folder / frame["file"])
try:
    nx, ny, nz = reader.header.dims
    assert nz == 1
    rho = reader.cell_field("rho").copy().reshape(ny, nx)
finally:
    reader.close()

print(frame["step"], frame["time"], rho.shape)
print("Density range (kg/m³)", rho.min(), rho.max())
```

For the pulse, expect step 60 and shape `(40, 60)`. The x index varies fastest, so use `rho[j, i]` and plot row zero at the bottom. The copy lets the array outlive the memory map. For large data, process one frame at a time and release all borrowed NumPy views before closing the reader.

## JVTK version 1

JVTK is a Janus snapshot format. It omits the full kinetic distribution and random generator state required for restart. For a legacy VTK export, see the Rust [legacy writer](../crates/janus-io/src/legacy_vtk.rs).

- Bytes 0–7 hold the magic `JVTK\x01\x00\x00\x00`. Bytes 8–15 hold the little-endian unsigned 64-bit header length.
- The UTF-8 JSON header starts at byte 16. Its length includes trailing zero padding to a 64-byte boundary. Strip that padding before parsing.
- The [header](../crates/janus-io/src/header.rs) contains geometry, `step`, `time`, `kn_range`, `cell_fields`, `point_fields` and optional `particles`. A 2D frame has one z cell with spacing 1 and origin 0.
- Each field descriptor gives `name`, component count `comps`, `dtype`, absolute byte `offset` and scalar count `len`. Blocks begin on 64-byte boundaries. The Rust writer uses native floating-point bytes. The field types are `f64` and `f32`.
- The optional particle descriptor gives `count`, `offset`, byte `stride` and `layout`. The 2D particle record contains five doubles in 40 bytes for x, y, vx, vy and weight. Read the descriptor before interpreting a block.

For a zero-copy Rust view use [JvtkReader](../crates/janus-io/src/reader.rs). Keep mapped files unchanged while readers are open.
