//! Tessellates every solid of the given STEP files and prints one line for each:
//! file, solid, result, details.
//!
//! `cargo run --release -- [--obj DIRECTORY] FILE...`
//!
//! The chord tolerance is the size of the solid times the environment variable
//! `RELATIVE_TOLERANCE`, by default 0.001. `DEGREES` sets the angular tolerance.
//! `SHOW` prints the boundary of the faces with these numbers, separated by commas,
//! and with `x` also some triangles that cross. `SOLID` selects a solid by its number.
//! `UNCHECKED=1` skips the search for self-intersections.

mod convert;

use std::fmt::Write as _;
use std::panic::catch_unwind;
use std::path::Path;
use std::time::Instant;
use watertight::{Brep, Options, Surface, tessellate};

fn main() {
	let mut args: Vec<String> = std::env::args().skip(1).collect();
	let obj = (args.first().is_some_and(|a| a == "--obj"))
		.then(|| args.drain(..2).nth(1))
		.flatten();
	for path in args {
		let name = Path::new(&path)
			.file_stem()
			.map_or_else(String::new, |s| s.to_string_lossy().into_owned());
		let solids = match std::fs::read(&path)
			.map_err(|e| e.to_string())
			.and_then(|bytes| convert::solids(&String::from_utf8_lossy(&bytes)))
		{
			Ok(solids) => solids,
			Err(e) => {
				println!("{name}\t-\tunreadable\t{e}");
				continue;
			}
		};
		if solids.is_empty() {
			println!("{name}\t-\tno solid\t");
		}
		let only = std::env::var("SOLID").ok().and_then(|s| s.parse::<u64>().ok());
		for (id, solid) in solids.into_iter().filter(|(id, _)| only.is_none_or(|o| o == *id)) {
			let (result, details) = match solid {
				Err(e) => ("unsupported".into(), e),
				Ok((brep, tolerance)) => check(&brep, tolerance, obj.as_ref().map(|d| format!("{d}/{name}-{id}.obj"))),
			};
			println!("{name}\t#{id}\t{result}\t{details}");
		}
	}
}

fn check(brep: &Brep, tolerance: f64, obj: Option<String>) -> (String, String) {
	let size = brep
		.vertices
		.iter()
		.fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(low, high), v| {
			let v = [v.x, v.y, v.z];
			(
				std::array::from_fn(|i| low[i].min(v[i])),
				std::array::from_fn(|i| high[i].max(v[i])),
			)
		});
	let mut size = (0..3).map(|i| size.1[i] - size.0[i]).fold(0.0, f64::max);
	for face in &brep.faces {
		// A closed surface can be larger than its vertices, or have none.
		size = size.max(match &face.surface {
			Surface::Sphere(s) => s.radius() * 2.0,
			Surface::Torus(t) if face.loops.is_empty() || size == 0.0 => (t.major_radius() + t.minor_radius()) * 2.0,
			_ => 0.0,
		});
	}
	let setting = |name: &str| std::env::var(name).ok().and_then(|t| t.parse::<f64>().ok());
	let relative = setting("RELATIVE_TOLERANCE").unwrap_or(1e-3);
	let options = Options {
		input_tolerance: tolerance.max(size * 1e-4),
		..Options::new(size * relative)
	};
	let options = Options {
		angular_tolerance: setting("DEGREES").map_or(options.angular_tolerance, f64::to_radians),
		..options
	};
	let options = Options {
		check_self_intersection: setting("UNCHECKED").is_none(),
		..options
	};
	let start = Instant::now();
	if std::env::var("SHOW").is_ok_and(|s| s.contains('x'))
		&& let Ok(m) = tessellate(
			brep,
			&Options {
				check_self_intersection: false,
				..options
			},
		) {
		for t in m.mesh().self_intersections(2).into_iter().flatten() {
			let corners = m.mesh().triangles[t as usize].map(|v| (v, m.mesh().positions[v as usize]));
			eprintln!("triangle of face {}: {corners:?}", m.triangle_faces()[t as usize]);
		}
	}
	for face in std::env::var("SHOW").unwrap_or_default().split(',').filter_map(|f| f.parse().ok()) {
		show(brep, face);
	}
	let result = catch_unwind(|| tessellate(brep, &options));
	let time = start.elapsed().as_secs_f64() * 1e3;
	match result {
		Err(_) => ("PANIC".into(), String::new()),
		Ok(Err(e)) => (
			format!("{e:?}"),
			format!("{} faces, size {size:.3}, {time:.1} ms", brep.faces.len()),
		),
		Ok(Ok(mesh)) => {
			let r = mesh.report();
			let bad = mesh.measure_deviation(brep) > options.chord_tolerance * (1.0 + 1e-5) + options.input_tolerance;
			let state = if r.volume <= 0.0 {
				"INSIDE OUT"
			} else if bad {
				"INACCURATE"
			} else {
				"ok"
			};
			if let Some(path) = obj {
				let mut text = String::new();
				for p in &mesh.mesh().positions {
					let _ = writeln!(text, "v {} {} {}", p.x, p.y, p.z);
				}
				for (t, f) in mesh.mesh().triangles.iter().zip(mesh.triangle_faces()) {
					let _ = writeln!(text, "g face{f}\nf {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
				}
				if let Err(e) = std::fs::write(&path, text) {
					eprintln!("{path}: {e}");
				}
			}
			(
				state.into(),
				format!(
					"{} faces, {} triangles, volume {:.9e}, euler {}, slivers {}, {time:.1} ms",
					brep.faces.len(),
					r.triangles,
					r.volume,
					r.euler_characteristic(),
					r.zero_area_triangles
				),
			)
		}
	}
}

/// Prints the surface and the boundary of a face.
fn show(brep: &Brep, index: usize) {
	let Some(face) = brep.faces.get(index) else { return };
	let short = |text: String| text.chars().take(300).collect::<String>();
	eprintln!("face {index}, reversed {}: {}", face.reversed, short(format!("{:?}", face.surface)));
	for (i, l) in face.loops.iter().enumerate() {
		for c in l {
			let e = &brep.edges[c.edge];
			let (from, to) = if c.reversed { (e.end, e.start) } else { (e.start, e.end) };
			let curve = format!("{:?}", e.curve)
				.chars()
				.take_while(char::is_ascii_alphabetic)
				.collect::<String>();
			eprintln!(
				"  loop {i} edge {} {curve} from {from} {:?} to {to} {:?}",
				c.edge, brep.vertices[from], brep.vertices[to]
			);
		}
	}
}
