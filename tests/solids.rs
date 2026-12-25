//! Watertightness, accuracy and reproducibility on solids with known volume.

mod common;

use common::*;
use std::f64::consts::PI;
use watertight::{Brep, Error, FaceError, Options, TopologyError, Vec3, WatertightMesh, tessellate};

/// Genus-zero solids have an Euler characteristic of 2, the drilled box has 0.
fn euler(name: &str) -> i64 {
	if ["drilled", "ring"].contains(&name) || name.ends_with("donut") {
		0
	} else {
		2
	}
}

fn assert_sound(name: &str, mesh: &WatertightMesh) {
	let r = mesh.report();
	assert!(r.is_watertight(), "{name}: {r:?}");
	assert_eq!(
		(
			r.non_manifold_vertices,
			r.unused_vertices,
			r.repeated_positions,
			r.zero_area_triangles
		),
		(0, 0, 0, 0),
		"{name}"
	);
	assert_eq!(r.euler_characteristic(), euler(name), "{name}: {r:?}");
}

#[test]
fn solids_are_watertight_and_accurate() {
	for (name, brep, volume) in reference_solids() {
		let mut last_error = f64::INFINITY;
		for tolerance in [0.5, 0.1, 0.01, 0.001] {
			let mesh = tessellate(&brep, &Options::new(tolerance)).unwrap_or_else(|e| panic!("{name} at {tolerance}: {e}"));
			assert_sound(name, &mesh);
			let deviation = mesh.measure_deviation(&brep);
			assert!(
				deviation <= tolerance * (1.0 + 1e-6),
				"{name} at {tolerance}: deviation {deviation}"
			);
			let error = (mesh.report().volume - volume).abs() / volume;
			assert!(
				// Where hills and valleys cancel out, the error does not fall steadily.
				name == "landscape" || error <= last_error * 1.001 + 1e-12,
				"{name} at {tolerance}: volume error {error} after {last_error}"
			);
			last_error = error;
		}
		// A thin tube has much surface for its volume.
		let limit = if name == "thin-donut" { 0.02 } else { 4e-3 };
		assert!(last_error < limit, "{name}: volume error {last_error}");
	}
}

#[test]
fn faces_meet_exactly_at_the_edge_samples() {
	// Mesh edges between two different faces are the edge segments, and nothing else.
	for (name, brep, _) in reference_solids() {
		let mesh = tessellate(&brep, &Options::new(0.01)).unwrap();
		let mut owner = std::collections::BTreeMap::new();
		for (t, &f) in mesh.mesh().triangles.iter().zip(mesh.triangle_faces()) {
			for i in 0..3 {
				owner.insert((t[i], t[(i + 1) % 3]), f);
			}
		}
		let borders: Vec<_> = owner
			.iter()
			.filter(|((a, b), f)| a < b && owner[&(*b, *a)] != **f)
			.map(|(e, _)| *e)
			.collect();
		let positions = &mesh.mesh().positions;
		let on_edge = |p: Vec3, face: u32| brep.faces[face as usize].surface.distance(p) < 1e-9;
		for (a, b) in borders {
			for v in [a, b] {
				assert!(
					on_edge(positions[v as usize], owner[&(a, b)]) && on_edge(positions[v as usize], owner[&(b, a)]),
					"{name}"
				);
			}
		}
	}
}

#[test]
fn fine_tolerances_stay_watertight() {
	let (brep, volume) = pocketed_cylinder(1.0, 0.7, 3.0, &[[0.4, 0.4, 0.5, 1.2], [PI, 0.3, 1.0, 2.5]]);
	let mesh = tessellate(&brep, &Options::new(1e-7)).unwrap();
	assert_sound("fine", &mesh);
	assert!((mesh.report().volume - volume).abs() < 1e-5);
}

#[test]
fn windows_in_any_position_are_cut_around() {
	for i in 0..60 {
		let centre = -PI + f64::from(i) * 0.105;
		let pockets = [
			[centre, 0.5, 0.1, 0.9],
			[centre + 1.3, 0.55, 0.3, 0.6],
			[centre + 2.6, 0.6, 0.05, 0.95],
			[centre + 4.4, 1.0, 0.4, 0.5],
		];
		let (brep, volume) = pocketed_cylinder(1.0, 0.8, 1.0, &pockets);
		for tolerance in [0.3, 0.02, 0.002] {
			let mesh = tessellate(&brep, &Options::new(tolerance)).unwrap_or_else(|e| panic!("{centre} at {tolerance}: {e}"));
			assert_sound("windows", &mesh);
			assert!(mesh.measure_deviation(&brep) <= tolerance * (1.0 + 1e-6));
			assert!((mesh.report().volume - volume).abs() < 4.0 * tolerance);
		}
	}
}

#[test]
fn rounding_noise_of_tilted_axes_is_harmless() {
	let mut state = 1_u64;
	let mut random = |low: f64, high: f64| {
		state = state
			.wrapping_mul(6_364_136_223_846_793_005)
			.wrapping_add(1_442_695_040_888_963_407);
		low + (high - low) * ((state >> 11) as f64 / (1_u64 << 53) as f64)
	};
	for case in 0..200 {
		let mut vector = |s: f64| Vec3::new(random(-s, s), random(-s, s), random(-s, s));
		let (origin, z, hint) = (vector(1000.0), vector(1.0), vector(1.0));
		let unit = |v: Vec3| v * (1.0 / v.length());
		let z = unit(z);
		let x = unit(hint - z * hint.dot(z));
		let mut pockets = Vec::new();
		let mut start = random(-PI, PI);
		for _ in 0..3 {
			let half = random(0.02, 0.9);
			let low = random(0.05, 1.5);
			pockets.push([start + half, half, low, random(low + 0.01, 1.99)]);
			start += 2.0 * half + random(0.01, 0.2);
		}
		let (brep, volume) = placed_pocketed_cylinder([origin, x, z.cross(x), z], 1.0, random(0.2, 0.95), 2.0, &pockets);
		for tolerance in [0.2, 0.005, 1e-4] {
			let options = Options {
				input_tolerance: 1e-9,
				..Options::new(tolerance)
			};
			let mesh = tessellate(&brep, &options).unwrap_or_else(|e| panic!("case {case} at {tolerance}: {e}"));
			let report = mesh.report();
			assert!(
				report.is_watertight() && report.euler_characteristic() == 2 && report.non_manifold_vertices == 0,
				"{case}: {report:?}"
			);
			assert!(mesh.measure_deviation(&brep) <= tolerance * (1.0 + 1e-6));
			// The error is at most the curved area, below 8π here, times the deviation.
			assert!(
				(report.volume - volume).abs() < 8.0 * PI * tolerance,
				"case {case}: {} instead of {volume}",
				report.volume
			);
		}
	}
}

fn random_places(count: usize) -> Vec<Place> {
	let mut state = 7_u64;
	let mut random = |s: f64| {
		state = state
			.wrapping_mul(6_364_136_223_846_793_005)
			.wrapping_add(1_442_695_040_888_963_407);
		s * (2.0 * (state >> 11) as f64 / (1_u64 << 53) as f64 - 1.0)
	};
	let mut vector = |s: f64| Vec3::new(random(s), random(s), random(s));
	let unit = |v: Vec3| v * (1.0 / v.length());
	let place = |_| {
		let (origin, z, hint) = (vector(100.0), unit(vector(1.0)), vector(1.0));
		let x = unit(hint - z * hint.dot(z));
		[origin, x, z.cross(x), z]
	};
	(0..count).map(place).collect()
}

#[test]
fn round_solids_work_in_any_orientation() {
	for (case, place) in random_places(60).into_iter().enumerate() {
		for (name, brep, volume) in round_solids(place)
			.into_iter()
			.chain(if case < 12 { torus_solids(place) } else { vec![] })
		{
			for tolerance in [0.3, 0.01] {
				let options = Options {
					input_tolerance: 1e-9,
					..Options::new(tolerance)
				};
				let mesh = tessellate(&brep, &options).unwrap_or_else(|e| panic!("{name} {case} at {tolerance}: {e}"));
				let report = mesh.report();
				assert!(
					report.is_watertight() && report.non_manifold_vertices == 0,
					"{name} {case}: {report:?}"
				);
				assert_eq!(report.euler_characteristic(), euler(name), "{name} {case}");
				let deviation = mesh.measure_deviation(&brep);
				assert!(deviation <= tolerance * (1.0 + 1e-5), "{name} {case} at {tolerance}: {deviation}");
				// Only the needle has a curved area above 4π.
				let area = if name == "needle" { 100.0 * PI } else { 4.0 * PI };
				assert!(
					(report.volume - volume).abs() <= area * tolerance,
					"{name} {case}: {} for {volume}",
					report.volume
				);
			}
		}
	}
}

#[test]
fn no_triangle_is_inside_out() {
	// In a convex solid every triangle faces away from the middle.
	for place in random_places(30).into_iter().chain([HOME]) {
		for (name, brep, _) in round_solids(place) {
			if ["ring", "wide-slice"].contains(&name) {
				continue;
			}
			for tolerance in [0.3, 0.03, 0.003] {
				let mesh = tessellate(
					&brep,
					&Options {
						input_tolerance: 1e-9,
						..Options::new(tolerance)
					},
				)
				.unwrap();
				let positions = &mesh.mesh().positions;
				let middle = positions.iter().fold(O, |s, &p| s + p) * (1.0 / positions.len() as f64);
				for t in &mesh.mesh().triangles {
					let [a, b, c] = t.map(|v| positions[v as usize]);
					assert!((b - a).cross(c - a).dot(a - middle) > 0.0, "{name} at {tolerance}: {t:?}");
				}
			}
		}
	}
}

/// The smallest cosine between a triangle on a torus around the Z axis and the surface.
fn worst_alignment(mesh: &WatertightMesh, faces: &[u32], major: f64) -> f64 {
	let positions = &mesh.mesh().positions;
	let triangles = mesh
		.mesh()
		.triangles
		.iter()
		.zip(mesh.triangle_faces())
		.filter(|(_, f)| faces.contains(f));
	let cosine = |(t, _): (&[u32; 3], &u32)| {
		let [a, b, c] = t.map(|v| positions[v as usize]);
		let normal = (b - a).cross(c - a);
		let middle = (a + b + c) * (1.0 / 3.0);
		let radius = (middle.x * middle.x + middle.y * middle.y).sqrt();
		let out = middle - Vec3::new(middle.x, middle.y, 0.0) * (major / radius);
		normal.dot(out) / (normal.length() * out.length())
	};
	triangles.map(cosine).fold(1.0, f64::min)
}

#[test]
fn torus_triangles_follow_the_surface() {
	let solids = [
		(donut(HOME, 1.0, 0.4), vec![0]),
		(donut(HOME, 1.0, 0.95), vec![0]),
		(donut(HOME, 1.0, 0.03), vec![0]),
		(donut(HOME, 1.0, 0.001), vec![0]),
		(seamed_donut(HOME, 1.0, 0.4), vec![0]),
		(twisted_donut(HOME, 1.0, 0.4), vec![0, 1]),
		(twisted_donut(HOME, 1.0, 0.8), vec![0, 1]),
		(half_donut(HOME, 1.0, 0.5), vec![0]),
		(elbow(HOME, 1.0, 0.4, 1.5), vec![0]),
		(
			pocketed_donut(HOME, 1.0, 0.5, 0.3, &[[0.2, 1.4, 0.3, 1.2], [2.0, 5.5, 0.6, 1.0]]),
			vec![6 * 2],
		),
	];
	for (i, ((brep, _), faces)) in solids.iter().enumerate() {
		for tolerance in [0.3, 0.03, 0.003] {
			let mesh = tessellate(brep, &Options::new(tolerance)).unwrap_or_else(|e| panic!("{i} at {tolerance}: {e}"));
			let worst = worst_alignment(&mesh, faces, 1.0);
			assert!(worst > 0.5, "{i} at {tolerance}: {worst}");
		}
	}
}

#[test]
fn torus_pockets_in_any_position_are_cut_around() {
	let mut state = 11_u64;
	let mut random = |low: f64, high: f64| {
		state = state
			.wrapping_mul(6_364_136_223_846_793_005)
			.wrapping_add(1_442_695_040_888_963_407);
		low + (high - low) * ((state >> 11) as f64 / (1_u64 << 53) as f64)
	};
	for case in 0..40 {
		// Up to four pockets that leave narrow bars between them, all around the ring.
		let count = 1 + case % 4;
		let start = random(-PI, PI);
		let width = 2.0 * PI / f64::from(count);
		let pockets: Vec<[f64; 4]> = (0..count)
			.map(|i| {
				let (u, v) = (start + width * f64::from(i), random(0.05, 0.9));
				[u + random(0.02, 0.1), u + width - random(0.02, 0.1), v, random(v + 0.05, 1.5)]
			})
			.collect();
		let (minor, major) = (random(0.1, 0.9), 1.0);
		let (brep, volume) = pocketed_donut(HOME, major, minor, minor * random(0.3, 0.9), &pockets);
		for tolerance in [0.2, 0.01] {
			let mesh = tessellate(&brep, &Options::new(tolerance)).unwrap_or_else(|e| panic!("{case} at {tolerance}: {e}"));
			assert_sound("pocketed-donut", &mesh);
			assert!(mesh.measure_deviation(&brep) <= tolerance * (1.0 + 1e-5), "{case}");
			// Less than twice the area of the ring is curved.
			let area = 8.0 * PI * PI * major * minor;
			assert!((mesh.report().volume - volume).abs() < area * tolerance, "{case}");
		}
	}
}

fn area(mesh: &WatertightMesh) -> f64 {
	let positions = &mesh.mesh().positions;
	let triangle = |t: &[u32; 3]| {
		let [a, b, c] = t.map(|v| positions[v as usize]);
		(b - a).cross(c - a).length() * 0.5
	};
	mesh.mesh().triangles.iter().map(triangle).sum()
}

fn check_nurbs(group: usize) {
	for (name, brep, volume) in reference_solids()
		.into_iter()
		.filter(|s| !s.0.starts_with("nurbs"))
		.skip(group)
		.step_by(4)
	{
		let brep = as_nurbs(&brep);
		for (i, tolerance) in [0.3, 0.03, 0.005].into_iter().enumerate() {
			let options = Options {
				input_tolerance: 1e-9,
				..Options::new(tolerance)
			};
			let mesh = tessellate(&brep, &options).unwrap_or_else(|e| panic!("{name} at {tolerance}: {e}"));
			let report = mesh.report();
			assert!(
				report.is_watertight() && report.non_manifold_vertices == 0,
				"{name} at {tolerance}: {report:?}"
			);
			assert_eq!(report.euler_characteristic(), euler(name), "{name} at {tolerance}");
			let error = (report.volume - volume).abs();
			assert!(
				error <= area(&mesh) * tolerance * 1.1,
				"{name} at {tolerance}: {} for {volume}",
				report.volume
			);
			if i == 1 {
				let deviation = mesh.measure_deviation(&brep);
				assert!(deviation <= tolerance * 1.01, "{name} at {tolerance}: {deviation}");
			}
		}
	}
}

#[test]
fn nurbs_replacements_work_1() {
	check_nurbs(0);
}

#[test]
fn nurbs_replacements_work_2() {
	check_nurbs(1);
}

#[test]
fn nurbs_replacements_work_3() {
	check_nurbs(2);
}

#[test]
fn nurbs_replacements_work_4() {
	check_nurbs(3);
}

#[test]
fn nurbs_replacements_work_in_any_orientation() {
	for (case, place) in random_places(8).into_iter().enumerate() {
		for (name, brep, volume) in round_solids(place).into_iter().chain(torus_solids(place)) {
			let brep = as_nurbs(&brep);
			let tolerance = [0.2, 0.02][case % 2];
			let mesh = tessellate(
				&brep,
				&Options {
					input_tolerance: 1e-9,
					..Options::new(tolerance)
				},
			)
			.unwrap_or_else(|e| panic!("{name} {case}: {e}"));
			let report = mesh.report();
			assert!(
				report.is_watertight() && report.non_manifold_vertices == 0,
				"{name} {case}: {report:?}"
			);
			assert_eq!(report.euler_characteristic(), euler(name), "{name} {case}");
			assert!(
				(report.volume - volume).abs() <= area(&mesh) * tolerance * 1.1,
				"{name} {case}: {} for {volume}",
				report.volume
			);
		}
	}
}

#[test]
fn landscapes_have_the_right_volume() {
	let mut state = 3_u64;
	let mut random = |low: f64, high: f64| {
		state = state
			.wrapping_mul(6_364_136_223_846_793_005)
			.wrapping_add(1_442_695_040_888_963_407);
		low + (high - low) * ((state >> 11) as f64 / (1_u64 << 53) as f64)
	};
	let smooth = [0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 1.0, 1.0, 1.0, 1.0];
	let quadratic = [0.0, 0.0, 0.0, 0.4, 0.7, 1.0, 1.0, 1.0];
	// Creased along lines inside: a triple knot of a cubic, and all knots of degree one.
	let creased = [0.0, 0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0, 1.0];
	let straight = [0.0, 0.0, 0.25, 0.5, 1.0, 1.0];
	let kinds: [([usize; 2], [&[f64]; 2]); 6] = [
		([3, 3], [&smooth, &smooth]),
		([3, 2], [&smooth, &quadratic]),
		([3, 2], [&creased, &quadratic]),
		([1, 3], [&straight, &smooth]),
		([1, 1], [&straight, &straight]),
		([1, 1], [&[0.0, 0.0, 1.0, 1.0], &[0.0, 0.0, 1.0, 1.0]]),
	];
	for case in 0..18 {
		let (degrees, knots) = kinds[case % kinds.len()];
		let count = (knots[0].len() - degrees[0] - 1) * (knots[1].len() - degrees[1] - 1);
		let heights: Vec<f64> = (0..count).map(|_| random(0.5, 2.0)).collect();
		let brep = landscape(3.0, degrees, knots, &heights);
		let volume = landscape_volume(3.0, degrees, knots, &heights);
		for tolerance in [0.1, 0.01] {
			let mesh = tessellate(
				&brep,
				&Options {
					input_tolerance: 1e-9,
					..Options::new(tolerance)
				},
			)
			.unwrap_or_else(|e| panic!("{case} at {tolerance}: {e}"));
			assert_sound("landscape", &mesh);
			let error = (mesh.report().volume - volume).abs();
			assert!(
				error <= 9.0 * tolerance * 1.5,
				"{case} at {tolerance}: {} for {volume}",
				mesh.report().volume
			);
			assert!(mesh.measure_deviation(&brep) <= tolerance * 1.01, "{case} at {tolerance}");
		}
	}
}

#[test]
fn free_form_edges_far_below_the_tolerance_match_arcs() {
	// Both rims have to turn in equally small steps, however large the tolerance is.
	for (radius, tolerance) in [(1.0, 5.0), (1.0, 9.0), (0.1, 1.0)] {
		let (name, brep) = ("oblique", oblique_cylinder(radius, 20.0, 0.5));
		let mesh = tessellate(&brep, &Options::new(tolerance)).unwrap_or_else(|e| panic!("{radius} at {tolerance}: {e}"));
		assert_sound(name, &mesh);
	}
}

#[test]
fn thin_and_tiny_round_parts_work() {
	for exponent in 1..=6 {
		let small: f64 = (0..exponent).fold(1.0, |s, _| s * 0.1);
		let solids = [
			("cut-ball", sphere_slab(HOME, -2.0, 1.0 - small)),
			("slab", sphere_slab(HOME, 0.0, small)),
			("draft", frustum(HOME, 1.0, 1.0 + small, 1.0)),
			("frustum", frustum(HOME, small, 1.0, 1.0)),
			("ice-cream", ice_cream(HOME, small)),
			("slice", cone_slice(HOME, 1.0, 1.0, small)),
		];
		for (name, (brep, _)) in solids {
			let options = Options {
				input_tolerance: 1e-10,
				..Options::new(0.01)
			};
			let mesh = tessellate(&brep, &options).unwrap_or_else(|e| panic!("{name} {small}: {e}"));
			assert!(mesh.report().is_watertight(), "{name} {small}");
			assert_eq!(mesh.report().euler_characteristic(), euler(name), "{name} {small}");
			assert!(mesh.measure_deviation(&brep) <= 0.01 * (1.0 + 1e-5), "{name} {small}");
		}
	}
}

#[test]
fn walls_thinner_than_the_tolerance_are_refused() {
	for height in [0.1_f64, 0.01] {
		let (brep, volume) = napkin_ring(HOME, (1.0 - height * height).sqrt());
		let thickness = height * height * 0.5;
		// Both sides of the wall get the same triangles, which is not a solid.
		assert!(matches!(
			tessellate(&brep, &Options::new(thickness * 2.0)),
			Err(Error::NotWatertight(_))
		));
		let options = Options {
			input_tolerance: 1e-10,
			..Options::new(thickness * 0.1)
		};
		let mesh = tessellate(&brep, &options).unwrap();
		assert_sound("ring", &mesh);
		assert!((mesh.report().volume - volume).abs() < 0.3 * volume);
	}
}

#[test]
fn extreme_sizes_work() {
	for scale in [1e-6, 1.0, 1e6] {
		for height in [1e-3, 1.0, 1e4] {
			let brep = seamless_cylinder(frame(O, Z), scale, height * scale, [0.0, 0.05]);
			let mesh = tessellate(&brep, &Options::new(1e-3 * scale)).unwrap_or_else(|e| panic!("{scale} {height}: {e}"));
			assert_sound("extreme", &mesh);
			assert!(mesh.measure_deviation(&brep) <= 1e-3 * scale * (1.0 + 1e-6));
		}
	}
}

#[test]
fn shallow_arc_next_to_its_chord_does_not_collapse() {
	let brep = half_cylinder(1.0, 1.0, 0.1);
	let mesh = tessellate(&brep, &Options::new(0.1)).unwrap();
	assert_sound("shallow", &mesh);
}

#[test]
fn a_flat_pillow_is_refused() {
	// Both sides triangulate the same region alike, so inner edges would be used four times.
	let mut b = Builder::default();
	let v = [O, X, X * 2.0 + Y * 2.0, Y].map(|p| b.vertex(p));
	b.polygon(&v, vec![]);
	b.polygon(&[v[3], v[2], v[1], v[0]], vec![]);
	assert!(matches!(tessellate(&b.brep, &Options::new(0.1)), Err(Error::NotWatertight(r)) if r.non_manifold_edges == 1));
}

#[test]
fn solids_that_cross_or_touch_themselves_are_refused() {
	let shifted = |by: Vec3| [by, X, Y, Z];
	let options = Options::new(0.05);
	let crosses = |brep: &Brep, options: &Options| match tessellate(brep, options) {
		Ok(mesh) => {
			assert!(mesh.report().is_watertight());
			false
		}
		Err(Error::SelfIntersection { faces: [a, b] }) => {
			assert_ne!(a, b);
			true
		}
		Err(e) => panic!("{e}"),
	};
	let ball_at = |x: f64| join(ball(HOME, 1.0).0, &ball(shifted(X * x), 1.0).0, false);
	assert!(crosses(&ball_at(1.9), &options));
	assert!(!crosses(&ball_at(2.1), &options));

	// A corner that just touches the middle of a side, and one that just does not.
	let cube = cuboid(Vec3::new(2.0, 2.0, 2.0));
	let cone_at = |z: f64| join(cube.clone(), &tipped_cone([Vec3::new(1.0, 0.75, z), X, -Y, -Z], 0.5, 1.0).0, false);
	assert!(crosses(&cone_at(3.0), &options));
	assert!(!crosses(&cone_at(3.0 + 1e-12), &options));

	// The check can be turned off, and the mesh can still be asked.
	let unchecked = tessellate(
		&ball_at(1.9),
		&Options {
			check_self_intersection: false,
			..options
		},
	)
	.unwrap();
	assert!(unchecked.mesh().self_intersections(usize::MAX).len() > 3);
	assert_eq!(unchecked.mesh().self_intersections(3).len(), 3);
	assert_eq!(unchecked.mesh().self_intersections(0), Vec::<[u32; 2]>::new());
}

#[test]
fn gaps_smaller_than_the_tolerance_are_refused_until_it_is_fine_enough() {
	// A ball in a cavity that is only slightly larger.
	let shell = join(ball(HOME, 2.0).0, &ball(HOME, 1.0).0, true);
	// The seam gives it other triangles; scaled copies of one mesh would never cross.
	let brep = join(shell, &seamed_ball(HOME, 0.99).0, false);
	assert!(matches!(
		tessellate(&brep, &Options::new(0.2)),
		Err(Error::SelfIntersection { faces: [1, 2] })
	));
	let mesh = tessellate(&brep, &Options::new(0.003)).unwrap();
	assert_eq!(mesh.report().euler_characteristic(), 6);
	let volume = 4.0 / 3.0 * PI * (8.0 - 1.0 + 0.99 * 0.99 * 0.99);
	assert!((mesh.report().volume - volume).abs() < 0.25);
}

#[test]
fn invalid_input_is_refused() {
	let options = Options::new(0.1);
	let mut open = cuboid(Vec3::new(1.0, 1.0, 1.0));
	open.faces.pop();
	assert!(matches!(
		tessellate(&open, &options),
		Err(Error::Topology(TopologyError::OpenEdge { .. }))
	));

	let mut nan = cuboid(Vec3::new(1.0, 1.0, 1.0));
	nan.vertices[3].x = f64::NAN;
	assert_eq!(tessellate(&nan, &options), Err(Error::Topology(TopologyError::InvalidVertex(3))));

	let mut bent = cuboid(Vec3::new(1.0, 1.0, 1.0));
	bent.vertices[7].z = 1.5;
	assert!(matches!(
		tessellate(&bent, &options),
		Err(Error::Face {
			error: FaceError::BoundaryOffSurface { .. },
			..
		})
	));

	// The hole is larger than the box.
	let burst = drilled_box(Vec3::new(1.0, 1.0, 1.0), 0.6);
	assert!(matches!(tessellate(&burst, &options), Err(Error::Face { .. })));

	assert!(matches!(tessellate(&open, &Options::new(0.0)), Err(Error::InvalidOptions(_))));
	assert!(matches!(tessellate(&open, &Options::new(f64::NAN)), Err(Error::InvalidOptions(_))));
}

#[test]
fn narrow_gap_between_circles_is_resolved() {
	// Coarse chords of the hole would cross the outer circle without refinement.
	let mut b = Builder::default();
	let (low, high) = (frame(O, Z), frame(Z, Z));
	let shift = Vec3::new(0.045, 0.0, 0.0);
	let (hole_low, hole_high) = (frame(shift, Z), frame(shift + Z, Z));
	let (a0, a1) = (b.circle(low, 1.0, 0.0), b.circle(high, 1.0, 0.0));
	let (h0, h1) = (b.circle(hole_low, 0.95, 0.4), b.circle(hole_high, 0.95, 0.4));
	b.face(cylinder(low, 1.0), false, vec![vec![fwd(a0)], vec![rev(a1)]]);
	b.face(cylinder(hole_low, 0.95), true, vec![vec![rev(h0)], vec![fwd(h1)]]);
	b.face(plane(O, -Z), false, vec![vec![rev(a0)], vec![fwd(h0)]]);
	b.face(plane(Z, Z), false, vec![vec![fwd(a1)], vec![rev(h1)]]);
	let mesh = tessellate(
		&b.brep,
		&Options {
			angular_tolerance: PI / 2.0,
			..Options::new(0.5)
		},
	)
	.unwrap();
	assert!(mesh.report().is_watertight());
	assert_eq!(mesh.report().euler_characteristic(), 0);
	assert!((mesh.report().volume - PI * (1.0 - 0.95 * 0.95)).abs() < 0.1);
}

#[test]
fn fingerprints_match_on_every_platform() {
	let actual: Vec<String> = reference_solids()
		.iter()
		.map(|(name, brep, _)| {
			format!(
				"{name} {:016x}",
				tessellate(brep, &Options::new(0.01)).unwrap().mesh().fingerprint()
			)
		})
		.collect();
	let expected = include_str!("fingerprints.txt");
	assert_eq!(actual.join("\n"), expected.trim_end(), "\nactual:\n{}\n", actual.join("\n"));
}
