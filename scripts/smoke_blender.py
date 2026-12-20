"""Check the batch and live paths with Blender's Python runtime.

Build janus-cli and janus-ffi in release mode, then run from the project root
with blender --background --factory-startup --python-exit-code 1 --python scripts/smoke_blender.py
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender-addon" / "core"))

from core_client import JanusLibrary, _platform_lib_name
from jvtk_reader import JvtkReader


def main():
    release = ROOT / "target" / "release"
    cli = release / ("janus-cli.exe" if sys.platform == "win32" else "janus-cli")
    library = JanusLibrary(str(release / _platform_lib_name()))
    source = ROOT / "examples" / "pulse.json"
    with tempfile.TemporaryDirectory() as output:
        subprocess.run(
            [cli, "--config", source, "--steps", "2", "--scheme", "rk4", "--out", output],
            check=True,
        )
        parameters = json.loads(source.read_text())
        parameters["output_dir"] = output
        handle = library.create_solver(parameters)
        live = Path(output) / "live.jvtk"
        try:
            library.set_scheme(handle, 2)
            dt = library.cfl_dt(handle, 0.4)
            for _ in range(2):
                library.step(handle, dt)
            library.write_jvtk(handle, live.name, 2 * dt, 2)
        finally:
            library.destroy_solver(handle)

        batch = JvtkReader.open(Path(output) / "case.0001.jvtk")
        exported = JvtkReader.open(live)
        try:
            assert batch.header.step == exported.header.step == 2
            assert batch.header.time == exported.header.time
            assert set(exported.available_fields()) == set(batch.available_fields())
            for name in batch.available_fields():
                np.testing.assert_allclose(
                    batch.cell_field(name), exported.cell_field(name),
                    rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=name,
                )
        finally:
            batch.close()
            exported.close()
    print("Batch and live RK4 exports match.")


if __name__ == "__main__":
    main()
