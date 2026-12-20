# Use Janus in Blender

Choose **playback** to inspect saved results or **live simulation** to start a new 2D run. Playback only needs the add-on, Blender 4.0 or later and NumPy in Blender’s Python environment. Live simulation also needs the Janus shared library.

## Package and install

1. From the repository root, run `python3 scripts/package_blender.py`. This creates `target/janus_cfd.zip` from the current Python modules. Rebuild the ZIP after changing the add-on.
2. In Blender, open **Edit → Preferences → Add-ons**. Choose **Install from Disk** from the menu, or **Install** in older versions. Select `target/janus_cfd.zip` and enable **Janus CFD**.
3. In the 3D Viewport press **N** to open the sidebar and select **Janus**. Look for **Simulation**, **Visualization** and **Boundaries**.

The archive contains the Python add-on only. A missing library warning under **Boundaries** does not prevent playback.

## Play a saved run

1. Under **Simulation → Data Import**, choose **Import Manifest**. Select the bundled [tests/manifest.json](../tests/manifest.json) for a two-frame check, or `target/demo/pulse/manifest.json` from the [CLI tutorial](../README.md).
2. The importer loads the first frame and creates or updates **JanusField**. Select it in the Outliner and use **View → Frame Selected**. The gas domain can be much smaller than the default cube. Hide any objects blocking the view.
3. Switch to **Material Preview**. In **Visualization → Field**, choose **Density (rho)**. Use **Refresh Viewport** and **Update Field Display** after changing the field. If the mesh has no preview material, choose **Setup Materials**.
4. Under **Simulation → Timeline**, enable **Auto Sync Timeline** and click **Sync Timeline**. Scrub or play. At the default **Frame Offset** of 1, the bundled sample occupies frames 1–2 and the tutorial pulse occupies frames 1–13.

Blender frame minus **Frame Offset** gives the zero-based manifest index. Each saved snapshot takes one Blender frame. For physical timestamps, read [the manifest](results.md). **Data Directory** defaults to the manifest’s parent. Change it if the frames were moved separately.

To inspect a single file, disable **Auto Sync Timeline** and use **Import JVTK Frame**. This prevents a previous manifest from replacing the frame as you scrub.

### Choose a field

Use **Temperature**, **Momentum X**, **Momentum Y** or **Energy** to follow the wave. **Kn (local)** shows the density-gradient diagnostic and **Kn Regime** groups it into bands. Compare **Particle Fraction (p_free)** with **Particle Density** to see where particles were actually sampled. The latter displays a particle count per cell.

The viewport uses normalized face attributes. For comparisons across frames, use the browser’s fixed scale or read the [raw arrays in Python](results.md).

## Start a live simulation

### Connect the library

Follow the [workspace prerequisites](../README.md) and run `cargo build --release -p janus-ffi`. In the Janus CFD add-on preferences, set **Janus FFI Library** to the absolute path for your platform.

| Platform | File relative to the repository |
| --- | --- |
| Linux | `target/release/libjanus_ffi.so` |
| macOS | `target/release/libjanus_ffi.dylib` |
| Windows | `target/release/janus_ffi.dll` |

Alternatively, set **Janus Repository Path** to the folder containing the workspace `Cargo.toml` and use **Simulation → Setup → Build Janus FFI**. Blender must be able to find Cargo and the sibling dtact checkout.

### Run and save

1. Start with a fresh scene and an empty **Manifest** field. Choose a new writable absolute **Sim Output Dir**. New scenes default to the `janus/output` folder under your home directory.
2. Choose **Solver Kernel**, **Integrator**, **CFL** and **Steps / Tick**. Start with Euler, 0.4 and 5 steps per tick. UGKWP also exposes **RNG Seed** and **Kn Cutoff**. See the [numerical settings](cases.md) for their effects.
3. Choose **Build Demo Grid** to preview the grid and write `case.json` in the output directory. With a fresh scene the default grid is 20 × 20 with stationary horizontal walls, periodic sides and uniform gas. A uniform field can remain still. Try the moving wall below to drive flow.
4. Press **Start** and check **Live Status** for advancing steps and time. The solver writes `live_0000.jvtk` at step zero. At startup the save interval is set to ten times **Steps / Tick**, or 50 steps with the defaults.
5. Wait for at least one save interval and press **Stop**. The manifest lists the saved frames. A stop between saves can leave the last viewport state out of the series. Use **Sync Timeline** for playback.

**Start creates a new solver from the scene.** With a manifest selected, setup can use the library’s default Couette case as its base. Importing results cannot restore their original configuration or resume a run. To run a hand-edited `case.json`, use the CLI with `--config`. **Build Demo Grid** overwrites the exported JSON and **Start** rebuilds its settings from the scene.

### Drive the top wall

1. Use a mesh object to identify the north edge. Under **Boundaries**, select it as **Boundary Object**, choose **North** as **Boundary Role**, set **Wall Temperature** to 300 K, **Wall Ux** to 50 m/s and **Wall Uy** to 0.
2. Click **Assign Boundary** and check **Tagged objects**. The operator can infer a different edge from local bounding boxes. Moving an object in world space alone may leave those bounds unchanged.
3. Click **Build Demo Grid** again. Verify `config.bcs.north.DiffuseWall.wall_velocity` is `[50, 0]` in `case.json` before starting. The panel’s default boundary summary alone cannot confirm the override.

Each tag sets a diffuse wall on a whole Cartesian edge. Use one object per edge. When replacing a periodic edge, change its opposite partner too. For inlets, outlets, other wall models or custom initial regions, use [case JSON](cases.md). An object inside the domain does not create an internal obstacle.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Timeline stays still | Confirm **Auto Sync Timeline**, the frame range and the frame filenames under **Data Directory**. A series with only step zero needs more saved frames. |
| Mesh looks blank | Frame the field object, check the viewport clipping distance and select Material Preview. Try a field with spatial variation. |
| Live solver fails to load | Check the absolute library path and platform. Rebuild from the same checkout as the add-on and restart Blender after replacing a loaded library. |
| Output goes to an old folder | Existing scenes can retain saved preferences. Set **Sim Output Dir** explicitly before rebuilding the grid. |

For background playback and solver checks, see [testing the integration](development.md).

### Blender reports a missing cattrs module

If a startup traceback names Blender’s built-in `bl_pkg` and `cattrs`, repair the Python environment used by Blender. The error occurs before Janus loads. For Debian’s system Blender, the distribution package is `python3-cattr`. For a user-only installation, put the compatible Python packages in `addons/modules` under Blender’s version-specific user scripts folder. A Blender upgrade can change that path.

Run this check in a fresh process. It prints the actual module location and confirms that the extension manager registered.

```sh
blender --background --factory-startup --python-exit-code 1 --python-expr 'import bpy, cattrs, addon_utils; print(cattrs.__file__); assert addon_utils.check("bl_pkg")[1]'
```
