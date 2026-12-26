//! Repairs and rebuilds STL files and prints one line for each:
//! file, triangles, results of `repair`, of `remesh`, and of `simplify` after that.
//!
//! `cargo run --release -- FILE...`
//!
//! `TOLERANCE` and `CELL` set the tolerance and the cell size as parts of the size
//! of the mesh, by default 0.000001 and 0.01.
//! `THICKNESS` is what sheets get in `remesh`, by default nothing, and `OPENING` how large
//! openings may be to be filled then, by default 0.1.
//! `SIMPLIFY` is the tolerance of `simplify`, by default 0.0001. `OUT=DIRECTORY` saves the results.

use std::fmt::Write as _;
use std::panic::catch_unwind;
use std::path::Path;
use std::time::Instant;
use watertight::{Error, Mesh, RemeshOptions, RepairOptions, SimplifyOptions, Vec3, remesh, repair, simplify};

fn main() {
	let setting = |name: &str, default: f64| std::env::var(name).ok().and_then(|t| t.parse::<f64>().ok()).unwrap_or(default);
	let out = std::env::var("OUT").ok();
	for path in std::env::args().skip(1) {
		let name = Path::new(&path)
			.file_stem()
			.map_or_else(String::new, |s| s.to_string_lossy().into_owned());
		let mesh = match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| read_stl(&bytes)) {
			Ok(mesh) => mesh,
			Err(e) => {
				println!("{name}\t0\tunreadable: {e}\t");
				continue;
			}
		};
		let size = size(&mesh);
		let save = |kind: &str, mesh: &Mesh| {
			if let Some(d) = &out
				&& let Err(e) = std::fs::write(format!("{d}/{name}-{kind}.obj"), obj(mesh))
			{
				eprintln!("{name}: {e}");
			}
		};
		save("input", &mesh);

		let start = Instant::now();
		let repaired = catch_unwind(|| repair(&mesh, &RepairOptions::new(size * setting("TOLERANCE", 1e-6))));
		let time = start.elapsed().as_secs_f64() * 1e3;
		// Solids that merely touch are closed, too.
		let unchecked = || {
			repair(
				&mesh,
				&RepairOptions {
					check_self_intersection: false,
					..RepairOptions::new(size * setting("TOLERANCE", 1e-6))
				},
			)
		};
		let first = match &repaired {
			Err(_) => "PANIC".into(),
			Ok(Err(e)) if short(e) == "SelfIntersection" && unchecked().is_ok() => format!("closed but crossing ({time:.0} ms)"),
			Ok(Err(e)) => format!("{} ({time:.0} ms)", short(e)),
			Ok(Ok(r)) => {
				save("repaired", r.mesh.mesh());
				let c = r.changes;
				format!(
					"ok ({time:.0} ms) volume {:.6e}, euler {}, removed {}, divided {}, flipped {}, holes {}, added {}",
					r.mesh.report().volume,
					r.mesh.report().euler_characteristic(),
					c.removed_triangles,
					c.divided_triangles,
					c.flipped_triangles,
					c.filled_holes,
					c.added_triangles
				)
			}
		};

		let start = Instant::now();
		let rebuilt = catch_unwind(|| {
			let options = RemeshOptions {
				thickness: size * setting("THICKNESS", 0.0),
				opening: setting("OPENING", 0.1),
				..RemeshOptions::new(size * setting("CELL", 0.01))
			};
			remesh(&mesh, &options)
		});
		let time = start.elapsed().as_secs_f64() * 1e3;
		let second = match &rebuilt {
			Err(_) => "PANIC".into(),
			Ok(Err(e)) => format!("{} ({time:.0} ms)", short(e)),
			Ok(Ok(m)) => {
				save("rebuilt", m.mesh());
				format!(
					"ok ({time:.0} ms) volume {:.6e}, euler {}, {} triangles",
					m.report().volume,
					m.report().euler_characteristic(),
					m.report().triangles
				)
			}
		};
		let third = rebuilt.ok().and_then(Result::ok).map_or_else(String::new, |rebuilt| {
			let start = Instant::now();
			let simpler = catch_unwind(|| simplify(&rebuilt, &SimplifyOptions::new(size * setting("SIMPLIFY", 1e-4))));
			let time = start.elapsed().as_secs_f64() * 1e3;
			match &simpler {
				Err(_) => "PANIC".into(),
				Ok(Err(e)) => format!("{} ({time:.0} ms)", short(e)),
				Ok(Ok(m)) => {
					save("simplified", m.mesh());
					let crossing = if m.mesh().self_intersections(1).is_empty() {
						"ok"
					} else {
						"CROSSING"
					};
					let r = m.report();
					format!(
						"{crossing} ({time:.0} ms) volume {:.6e}, euler {}, {} triangles",
						r.volume,
						r.euler_characteristic(),
						r.triangles
					)
				}
			}
		});
		println!("{name}\t{}\t{first}\t{second}\t{third}", mesh.triangles.len());
	}
}

/// The error without positions, so that equal kinds can be counted.
fn short(e: &Error) -> String {
	let text = match e {
		Error::Unrepaired(e) => format!("{e:?}"),
		e => format!("{e:?}"),
	};
	text.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect()
}

fn size(mesh: &Mesh) -> f64 {
	let range = |f: fn(&Vec3) -> f64| {
		let (low, high) = mesh
			.positions
			.iter()
			.map(f)
			.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
		high - low
	};
	range(|p| p.x).max(range(|p| p.y)).max(range(|p| p.z))
}

/// Reads binary and text files. Every triangle gets its own vertices.
fn read_stl(bytes: &[u8]) -> Result<Mesh, String> {
	let count = bytes.get(80..84).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
	let mut positions = Vec::new();
	if let Some(n) = count.filter(|&n| bytes.len() as u64 == 84 + 50 * u64::from(n)) {
		for t in bytes[84..].as_chunks::<50>().0.iter().take(n as usize) {
			let number = |i: usize| f64::from(f32::from_le_bytes([t[i], t[i + 1], t[i + 2], t[i + 3]]));
			positions.extend(
				(0..3)
					.map(|v| 12 + 12 * v)
					.map(|i| Vec3::new(number(i), number(i + 4), number(i + 8))),
			);
		}
	} else {
		let text = String::from_utf8_lossy(bytes);
		let mut words = text.split_ascii_whitespace();
		while let Some(word) = words.next() {
			if word.eq_ignore_ascii_case("vertex") {
				let mut number = || words.next().and_then(|w| w.parse::<f64>().ok()).ok_or("malformed vertex");
				positions.push(Vec3::new(number()?, number()?, number()?));
			}
		}
	}
	if positions.is_empty() || positions.len() % 3 != 0 {
		return Err(format!("{} vertices", positions.len()));
	}
	let triangles = (0..positions.len() as u32 / 3).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
	Ok(Mesh { positions, triangles })
}

fn obj(mesh: &Mesh) -> String {
	let mut text = String::new();
	for p in &mesh.positions {
		let _ = writeln!(text, "v {} {} {}", p.x, p.y, p.z);
	}
	text.push_str("g face0\n");
	for t in &mesh.triangles {
		let _ = writeln!(text, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
	}
	text
}
