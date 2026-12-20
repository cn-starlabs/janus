"""Build the installable Janus add-on from the runtime Python modules."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "blender-addon"
ARCHIVE = ROOT / "target" / "janus_cfd.zip"


def main():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE, "w") as archive:
        for module in sorted(SOURCE.rglob("*.py")):
            relative = module.relative_to(SOURCE)
            if "tests" in relative.parts or "__pycache__" in relative.parts:
                continue
            # Fixed timestamps keep the archive independent of checkout time.
            entry = ZipInfo("janus_cfd/" + relative.as_posix())
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, module.read_bytes(), compress_type=ZIP_DEFLATED)
    print(ARCHIVE)


if __name__ == "__main__":
    main()
