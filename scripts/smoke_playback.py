"""Load the packaged add-on and play the bundled sample in background Blender."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import bpy

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory() as folder:
        with ZipFile(ROOT / "target" / "janus_cfd.zip") as archive:
            archive.extractall(folder)
        sys.path.insert(0, folder)
        import janus_cfd

        janus_cfd.register()
        try:
            scene = bpy.context.scene
            manifest = ROOT / "tests" / "manifest.json"
            result = bpy.ops.janus.import_manifest(filepath=str(manifest))
            assert result == {"FINISHED"}
            mesh = bpy.data.objects[scene.janus.mesh_object_name].data
            assert len(mesh.polygons) == 400
            result = bpy.ops.janus.sync_timeline()
            assert result == {"FINISHED"}
            assert (scene.frame_start, scene.frame_end) == (1, 2)
            scene.frame_set(2)
            assert scene.janus.cached_frame_index == 1
            print("Packaged add-on loaded both sample frames.")
        finally:
            janus_cfd.unregister()
            sys.path.remove(folder)


if __name__ == "__main__":
    main()
