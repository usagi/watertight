//! Tessellates a reference solid and prints it as a Wavefront OBJ file.
//!
//! `cargo run --release --example export_obj -- pockets 0.01 > pockets.obj`

#[path = "../tests/common/mod.rs"]
mod common;

use std::io::Write;
use watertight::{Options, tessellate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let mut args = std::env::args().skip(1);
	let name = args.next().unwrap_or_else(|| "pockets".into());
	let tolerance: f64 = args.next().map_or(Ok(0.01), |t| t.parse())?;
	let solids = common::reference_solids();
	let Some((_, brep, volume)) = solids.iter().find(|(n, ..)| *n == name) else {
		let names: Vec<_> = solids.iter().map(|(n, ..)| *n).collect();
		return Err(format!("unknown solid {name}; choose one of {}", names.join(", ")).into());
	};
	let start = std::time::Instant::now();
	let result = tessellate(brep, &Options::new(tolerance))?;
	let time = start.elapsed();
	let mut out = std::io::BufWriter::new(std::io::stdout().lock());
	for p in &result.mesh().positions {
		writeln!(out, "v {} {} {}", p.x, p.y, p.z)?;
	}
	let mut last = None;
	for (t, face) in result.mesh().triangles.iter().zip(result.triangle_faces()) {
		if last.replace(face) != Some(face) {
			writeln!(out, "g face{face}")?;
		}
		writeln!(out, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
	}
	eprintln!("{:#?}", result.report());
	eprintln!("exact volume {volume}, deviation {:e}, {time:?}", result.measure_deviation(brep));
	Ok(())
}
