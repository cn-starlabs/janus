//! Stream one mapped frame at a time into a self-contained offline viewer.
//! Only numeric data is embedded in the script, never paths or case text.
use super::JvtkManifest;
use janus_io::JvtkReader;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub fn write(dir: &Path, manifest: &JvtkManifest) -> io::Result<()> {
    let (head, tail) = include_str!("report.html").split_once("/*DATA*/").unwrap();
    let mut out = BufWriter::new(std::fs::File::create(dir.join("report.html"))?);
    out.write_all(head.as_bytes())?;
    serde_json::to_writer(
        &mut out,
        &(manifest.dims, manifest.spacing, manifest.origin),
    )?;
    write!(out, ", frames = [")?;
    for frame in &manifest.frames {
        let reader = JvtkReader::open(dir.join(&frame.file))?;
        write!(out, "{{step:{},time:{},", frame.step, frame.time)?;
        for name in [
            "rho",
            "mom_x",
            "mom_y",
            "temperature",
            "kn_loc",
            "p_free",
            "particle_count_density",
        ] {
            let values = reader
                .cell_field_f64(name)
                .ok_or_else(|| io::Error::other(format!("missing field {name}")))?;
            write!(out, "{name}:")?;
            serde_json::to_writer(&mut out, values)?;
            write!(out, ",")?;
        }
        writeln!(out, "}},")?;
    }
    out.write_all(b"];")?;
    out.write_all(tail.as_bytes())?;
    out.flush()
}
