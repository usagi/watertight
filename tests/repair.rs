//! Repairing and rebuilding broken meshes.

mod common;

use common::*;
use std::f64::consts::PI;
use watertight::{
	Bones, Changes, Error, Mesh, Options, RemeshOptions, RepairOptions, SimplifyOptions, Unrepaired, Vec3, WatertightMesh, locate, remesh,
	repair, simplify, simplify_open, simplify_skinned, tessellate,
};

struct Random(u64);

impl Random {
	fn next(&mut self) -> f64 {
		self.0 = self
			.0
			.wrapping_mul(6_364_136_223_846_793_005)
			.wrapping_add(1_442_695_040_888_963_407);
		(self.0 >> 11) as f64 / (1_u64 << 53) as f64
	}

	fn below(&mut self, n: usize) -> usize {
		(self.next() * n as f64) as usize
	}

	fn point(&mut self, size: f64) -> Vec3 {
		Vec3::new(self.next() - 0.5, self.next() - 0.5, self.next() - 0.5) * (2.0 * size)
	}
}

/// A few solids of about unit size with exact volumes, as meshes.
fn meshes(tolerance: f64) -> Vec<(&'static str, Mesh)> {
	let wanted = [
		"cuboid",
		"drilled",
		"pockets",
		"frustum",
		"ring",
		"capsule",
		"donut",
		"rounded-slice",
		"pulley",
	];
	let solids = reference_solids().into_iter().filter(|s| wanted.contains(&s.0));
	solids
		.map(|(name, brep, _)| (name, tessellate(&brep, &Options::new(tolerance)).unwrap().into_mesh()))
		.collect()
}

/// Every triangle with vertices of its own, as in an STL file.
fn unshared(mesh: &Mesh) -> Mesh {
	let positions = mesh.triangles.iter().flat_map(|t| t.map(|v| mesh.positions[v as usize])).collect();
	Mesh {
		positions,
		triangles: (0..mesh.triangles.len() as u32).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
	}
}

fn volume(mesh: &Mesh) -> f64 {
	mesh.check().volume
}

fn assert_sound(name: &str, mesh: &WatertightMesh) {
	let r = mesh.report();
	assert!(
		r.is_watertight() && r.non_manifold_vertices == 0 && r.unused_vertices == 0,
		"{name}: {r:?}"
	);
	assert_eq!(mesh.mesh().self_intersections(1), Vec::<[u32; 2]>::new(), "{name}");
}

#[test]
fn a_fine_mesh_is_left_alone() {
	for (name, mesh) in meshes(0.02) {
		let repaired = repair(&mesh, &RepairOptions::new(1e-9)).unwrap_or_else(|e| panic!("{name}: {e}"));
		assert_eq!(repaired.changes, Changes::default(), "{name}");
		assert_eq!(repaired.mesh.mesh(), &mesh, "{name}");
	}
}

#[test]
fn separate_triangles_are_joined() {
	let mut random = Random(1);
	for (name, mesh) in meshes(0.02) {
		let mut soup = unshared(&mesh);
		// Move every corner a little, so that nothing matches exactly any more.
		for p in &mut soup.positions {
			*p = *p + random.point(1e-7);
		}
		let repaired = repair(&soup, &RepairOptions::new(1e-6)).unwrap_or_else(|e| panic!("{name}: {e}"));
		assert_sound(name, &repaired.mesh);
		assert_eq!(repaired.mesh.report().vertices, mesh.positions.len(), "{name}");
		assert_eq!(
			(repaired.changes.filled_holes, repaired.changes.removed_triangles),
			(0, 0),
			"{name}"
		);
		assert!((repaired.mesh.report().volume - volume(&mesh)).abs() < 1e-4, "{name}");
	}
}

#[test]
fn holes_flips_and_doubles_are_repaired() {
	let mut random = Random(2);
	for round in 0..20 {
		for (name, mesh) in meshes(0.05) {
			let mut broken = unshared(&mesh);
			for _ in 0..3 {
				broken.triangles.remove(random.below(broken.triangles.len()));
			}
			for _ in 0..broken.triangles.len() / 5 {
				let i = random.below(broken.triangles.len());
				broken.triangles[i].swap(0, 1);
			}
			for _ in 0..4 {
				broken.triangles.push(broken.triangles[random.below(broken.triangles.len())]);
			}
			let repaired = repair(&broken, &RepairOptions::new(1e-9)).unwrap_or_else(|e| panic!("{name} {round}: {e}"));
			assert_sound(name, &repaired.mesh);
			let changes = repaired.changes;
			assert!(
				(1..=3).contains(&changes.filled_holes) && changes.added_triangles == 3 && changes.removed_triangles == 4,
				"{name} {round}: {changes:?}"
			);
			// Single missing triangles come back exactly; pairs may be split the other way.
			assert!((repaired.mesh.report().volume - volume(&mesh)).abs() < 0.02, "{name} {round}");
		}
	}
}

#[test]
fn an_inside_out_mesh_is_turned_but_cavities_stay() {
	let shell = join(ball(HOME, 2.0).0, &ball(HOME, 1.0).0, true);
	let mesh = tessellate(&shell, &Options::new(0.05)).unwrap().into_mesh();
	let expected = volume(&mesh);
	assert!((expected - 4.0 / 3.0 * PI * 7.0).abs() < 2.0);
	assert_eq!(repair(&mesh, &RepairOptions::new(0.0)).unwrap().changes, Changes::default());
	let mut turned = mesh.clone();
	turned.triangles.iter_mut().for_each(|t| t.swap(0, 1));
	let repaired = repair(&turned, &RepairOptions::new(0.0)).unwrap();
	assert_eq!(repaired.changes.flipped_triangles, mesh.triangles.len());
	assert!((repaired.mesh.report().volume - expected).abs() < 1e-9);
}

#[test]
fn seams_with_different_vertices_are_closed() {
	// The side of a box that is divided more finely than its neighbours.
	let mut mesh = tessellate(&cuboid(Vec3::new(1.0, 1.0, 1.0)), &Options::new(0.1))
		.unwrap()
		.into_mesh();
	let top = |m: &Mesh, t: &[u32; 3]| t.iter().all(|&v| m.positions[v as usize].z > 0.5);
	let copy = mesh.clone();
	mesh.triangles.retain(|t| !top(&copy, t));
	let n = 5_u32;
	let first = mesh.positions.len() as u32;
	for i in 0..=n {
		for j in 0..=n {
			mesh.positions
				.push(Vec3::new(f64::from(i) / f64::from(n), f64::from(j) / f64::from(n), 1.0));
		}
	}
	for i in 0..n {
		for j in 0..n {
			let k = first + i * (n + 1) + j;
			mesh.triangles.extend([[k, k + n + 1, k + n + 2], [k, k + n + 2, k + 1]]);
		}
	}
	let repaired = repair(&mesh, &RepairOptions::new(1e-9)).unwrap();
	assert_sound("seam", &repaired.mesh);
	assert_eq!(repaired.changes.merged_vertices, 4);
	assert_eq!((repaired.changes.divided_triangles > 0, repaired.changes.filled_holes), (true, 0));
	assert!((repaired.mesh.report().volume - 1.0).abs() < 1e-12);

	// The same with a triangle without area along one edge.
	let sliver = [first, first + 2, first + 1];
	let mut with_sliver = mesh.clone();
	with_sliver.triangles.push(sliver);
	assert_eq!(repair(&with_sliver, &RepairOptions::new(1e-9)).unwrap().mesh, repaired.mesh);
}

#[test]
fn whatever_cannot_be_repaired_is_reported() {
	let options = RepairOptions::new(1e-9);
	let cube = tessellate(&cuboid(Vec3::new(1.0, 1.0, 1.0)), &Options::new(0.1))
		.unwrap()
		.into_mesh();
	let unrepaired = |mesh: &Mesh, options: &RepairOptions| match repair(mesh, options) {
		Err(Error::Unrepaired(e)) => e,
		other => panic!("{other:?}"),
	};

	// A wall in the middle, between two opposite edges.
	let mut walled = cube.clone();
	let find = |x: f64, y: f64, z: f64| {
		cube.positions
			.iter()
			.position(|p| (*p - Vec3::new(x, y, z)).length() < 1e-9)
			.unwrap() as u32
	};
	let (a, b, c, d) = (find(0.0, 0.0, 0.0), find(1.0, 1.0, 0.0), find(1.0, 1.0, 1.0), find(0.0, 0.0, 1.0));
	walled.triangles.extend([[a, b, c], [a, c, d]]);
	assert!(matches!(unrepaired(&walled, &options), Unrepaired::NonManifoldEdge(_)));

	let mut open = cube.clone();
	open.triangles.truncate(10);
	assert!(matches!(
		unrepaired(
			&open,
			&RepairOptions {
				max_hole_edges: 3,
				..options
			}
		),
		Unrepaired::LargeHole { edges: 4, .. }
	));
	assert_sound("open", &repair(&open, &options).unwrap().mesh);

	// Two overlapping cubes.
	let mut crossing = cube.clone();
	crossing
		.positions
		.extend(cube.positions.iter().map(|&p| p + Vec3::new(0.5, 0.4, 0.3)));
	crossing.triangles.extend(cube.triangles.iter().map(|t| t.map(|v| v + 8)));
	assert!(matches!(unrepaired(&crossing, &options), Unrepaired::SelfIntersection(_)));

	let strip = |twist: bool| {
		let n = 24_u32;
		let mut mesh = Mesh::default();
		for i in 0..n {
			let angle = f64::from(i) / f64::from(n) * 2.0 * PI;
			let tilt = if twist { angle * 0.5 } else { 0.0 };
			let out = Vec3::new(angle.cos_(), angle.sin_(), 0.0);
			let across = (out * tilt.cos_() + Z * tilt.sin_()) * 0.3;
			mesh.positions.extend([out - across, out + across]);
		}
		for i in 0..n {
			let (a, b) = (2 * i, 2 * i + 1);
			let (c, d) = if i + 1 < n {
				(a + 2, b + 2)
			} else if twist {
				(1, 0)
			} else {
				(0, 1)
			};
			mesh.triangles.extend([[a, b, d], [a, d, c]]);
		}
		mesh
	};
	assert_eq!(unrepaired(&strip(true), &options), Unrepaired::OneSided);

	let mut nothing = cube.clone();
	nothing.triangles = vec![[0, 0, 1], [1, 2, 2]];
	assert_eq!(unrepaired(&nothing, &options), Unrepaired::Empty);
	assert!(matches!(repair(&Mesh::default(), &options), Err(Error::InvalidMesh(_))));
	nothing.triangles = vec![[0, 1, 99]];
	assert!(matches!(repair(&nothing, &options), Err(Error::InvalidMesh(_))));
}

#[test]
fn rebuilt_solids_keep_their_volume() {
	for (name, mesh) in meshes(0.01) {
		let expected = volume(&mesh);
		let mut last = f64::INFINITY;
		for cell in [0.2, 0.1, 0.05] {
			let rebuilt = remesh(&unshared(&mesh), &RemeshOptions::new(cell)).unwrap_or_else(|e| panic!("{name} at {cell}: {e}"));
			assert_sound(name, &rebuilt);
			let error = (rebuilt.report().volume - expected).abs() / expected;
			assert!(error < last.max(0.01), "{name} at {cell}: {error} after {last}");
			last = error;
		}
		assert!(last < 0.02, "{name}: {last}");
	}
}

/// Turns a mesh by angles that have nothing to do with the lattice.
fn turned(mesh: &Mesh, random: &mut Random) -> Mesh {
	let z = random.point(1.0);
	let z = z * (1.0 / z.length());
	let x = z.cross(random.point(1.0));
	let x = x * (1.0 / x.length());
	let y = z.cross(x);
	let positions = mesh.positions.iter().map(|p| x * p.x + y * p.y + z * p.z).collect();
	Mesh {
		positions,
		triangles: mesh.triangles.clone(),
	}
}

#[test]
fn sharp_edges_and_corners_are_kept() {
	let mut random = Random(21);
	let step = cubes(&[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]);
	// On the edges where two cubes are flush, there are vertices, but no corners.
	let is_corner = |p: Vec3| [p.x, p.y, p.z].iter().filter(|&&x| x == 0.0).count() != 2 || p.length() > 1.5;
	let (mut corners, mut exact) = (0, 0);
	for case in 0..12 {
		// A step with concave edges as well.
		let mesh = turned(&step, &mut random);
		let rebuilt = remesh(&mesh, &RemeshOptions::new(0.11)).unwrap();
		assert_sound("step", &rebuilt);
		let error = (rebuilt.report().volume - 4.0).abs();
		assert!(error < 1e-3, "{case}: {error}");
		// Real corners of the step, in the order of its positions before turning.
		for (p, _) in mesh.positions.iter().zip(&step.positions).filter(|(_, p)| is_corner(**p)) {
			let nearest = rebuilt
				.mesh()
				.positions
				.iter()
				.map(|&q| (q - *p).length())
				.fold(f64::INFINITY, f64::min);
			assert!(nearest < 0.055, "{case}: {nearest}");
			corners += 1;
			exact += usize::from(nearest < 1e-9);
		}
	}
	assert!(exact * 100 >= corners * 85, "{exact} of {corners}");
}

#[test]
fn sharp_edges_do_not_make_tunnels() {
	// The volume and the check for closed surfaces do not reveal those.
	let mut random = Random(77);
	for (name, mesh) in meshes(0.02) {
		let expected = mesh.check().euler_characteristic();
		for cell in [0.2, 0.174, 0.151, 0.132, 0.115, 0.1, 0.087, 0.075, 0.066, 0.057, 0.05, 0.043] {
			let options = RemeshOptions {
				check_self_intersection: false,
				..RemeshOptions::new(cell)
			};
			let rebuilt = remesh(&turned(&mesh, &mut random), &options).unwrap();
			assert_eq!(rebuilt.report().euler_characteristic(), expected, "{name} at {cell}");
		}
	}
}

#[test]
fn walls_thinner_than_a_cell_are_kept() {
	let mut random = Random(8);
	for thickness in [0.05, 0.02] {
		let mut plate = cubes(&[[0, 0, 0]]);
		for p in &mut plate.positions {
			p.z *= thickness;
		}
		let rebuilt = remesh(&turned(&plate, &mut random), &RemeshOptions::new(0.1)).unwrap();
		assert_sound("plate", &rebuilt);
		let ratio = rebuilt.report().volume / thickness;
		assert!((ratio - 1.0).abs() < 0.05, "{thickness}: {ratio}");
	}
}

#[test]
fn crossing_solids_meet_in_sharp_edges() {
	let mut random = Random(33);
	for case in 0..8 {
		// Two bars that form a cross; their common part is a unit cube.
		let mut mesh = cubes(&[[-1, 0, 0], [0, 0, 0], [1, 0, 0]]);
		let other = cubes(&[[0, -1, 0], [0, 0, 0], [0, 1, 0]]);
		let first = mesh.positions.len() as u32;
		// A bit lower and thinner, so that no sides are flush.
		mesh.positions
			.extend(other.positions.iter().map(|p| Vec3::new(0.1 + 0.8 * p.x, p.y, 0.1 + 0.8 * p.z)));
		mesh.triangles.extend(other.triangles.iter().map(|t| t.map(|v| v + first)));
		let rebuilt = remesh(&turned(&mesh, &mut random), &RemeshOptions::new(0.09)).unwrap();
		assert_sound("cross", &rebuilt);
		let error = (rebuilt.report().volume - (3.0 + 2.0 * 0.64)).abs();
		assert!(error < 2e-3, "{case}: {error}");
	}
}

#[test]
fn overlapping_solids_are_united() {
	let distance = 1.2;
	let two = join(ball(HOME, 1.0).0, &seamed_ball([X * distance, X, Y, Z], 1.0).0, false);
	let mesh = tessellate(
		&two,
		&Options {
			check_self_intersection: false,
			..Options::new(0.002)
		},
	)
	.unwrap()
	.into_mesh();
	let rebuilt = remesh(&mesh, &RemeshOptions::new(0.04)).unwrap();
	assert_sound("union", &rebuilt);
	assert_eq!(rebuilt.report().euler_characteristic(), 2);
	let lens = PI * (4.0 + distance) * (2.0 - distance) * (2.0 - distance) / 12.0;
	let expected = 8.0 / 3.0 * PI - lens;
	assert!(
		(rebuilt.report().volume - expected).abs() < 0.03 * expected,
		"{} for {expected}",
		rebuilt.report().volume
	);
}

#[test]
fn large_holes_are_bridged() {
	// A ball without a tenth of its triangles, all in one place, and one with many gaps.
	let mesh = tessellate(&ball(HOME, 1.0).0, &Options::new(0.003)).unwrap().into_mesh();
	let mut capless = mesh.clone();
	capless.triangles.retain(|t| t.iter().all(|&v| mesh.positions[v as usize].z < 0.8));
	let mut random = Random(5);
	let mut sieve = mesh.clone();
	sieve.triangles.retain(|_| random.next() > 0.1);
	for (name, broken, tolerance) in [("capless", capless, 0.05), ("sieve", sieve, 0.02)] {
		let rebuilt = remesh(&broken, &RemeshOptions::new(0.07)).unwrap();
		assert_sound(name, &rebuilt);
		assert_eq!(rebuilt.report().euler_characteristic(), 2, "{name}");
		let expected = 4.0 / 3.0 * PI;
		assert!(
			(rebuilt.report().volume - expected).abs() < tolerance * expected,
			"{name}: {}",
			rebuilt.report().volume
		);
	}
}

/// Rebuilds every fourth of 60 random sets of triangles. The larger ones get larger
/// cells, so that even more triangles cross within each of them.
fn check_garbage(part: usize) {
	let mut random = Random(9);
	let mut rebuilt = 0;
	for case in 0..60 {
		let count = 3 + 2 * case;
		let positions: Vec<Vec3> = (0..count).map(|_| random.point(1.0)).collect();
		let triangles = (0..count * 3).map(|_| [0; 3].map(|_| random.below(count) as u32)).collect();
		if case % 4 != part {
			continue;
		}
		let cell = if case < 30 { 0.19 } else { 0.38 };
		let mesh = Mesh { positions, triangles };
		match remesh(&mesh, &RemeshOptions::new(cell)) {
			Ok(mesh) => {
				assert_sound("garbage", &mesh);
				assert!(mesh.report().volume > 0.0);
				rebuilt += 1;
			}
			Err(e) => assert_eq!(e, Error::Unrepaired(Unrepaired::Empty), "{case}"),
		}
		// With a thickness, something always remains.
		let options = RemeshOptions {
			thickness: 0.05,
			..RemeshOptions::new(cell)
		};
		assert_sound("thick garbage", &remesh(&mesh, &options).unwrap());
	}
	assert!(rebuilt > 10, "{rebuilt}");
}

#[test]
fn garbage_gives_a_sound_mesh_or_nothing_1() {
	check_garbage(0);
}

#[test]
fn garbage_gives_a_sound_mesh_or_nothing_2() {
	check_garbage(1);
}

#[test]
fn garbage_gives_a_sound_mesh_or_nothing_3() {
	check_garbage(2);
}

#[test]
fn garbage_gives_a_sound_mesh_or_nothing_4() {
	check_garbage(3);
}

/// Unit cubes at whole positions, without the sides that two of them share.
fn cubes(at: &[[i32; 3]]) -> Mesh {
	let mut mesh = Mesh::default();
	for &cube in at {
		for axis in 0..3 {
			for side in 0..2 {
				let mut beyond = cube;
				beyond[axis] += 2 * side - 1;
				if at.contains(&beyond) {
					continue;
				}
				let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
				let first = mesh.positions.len() as u32;
				for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
					let mut p = cube;
					p[axis] += side;
					p[u] += i;
					p[v] += j;
					let [x, y, z] = p.map(f64::from);
					mesh.positions.push(Vec3::new(x, y, z));
				}
				let quad = if side == 1 { [0, 1, 2, 3] } else { [0, 3, 2, 1] };
				let [a, b, c, d] = quad.map(|i| first + i);
				mesh.triangles.extend([[a, b, c], [a, c, d]]);
			}
		}
	}
	mesh
}

#[test]
fn solids_that_touch_along_edges_are_separated() {
	// Two cubes with a common edge, and two that are also connected at both of its ends.
	let apart = [[0, 0, 1], [1, 1, 1]];
	let mut connected = apart.to_vec();
	for z in [0, 2] {
		connected.extend([[0, 0, z], [1, 0, z], [0, 1, z], [1, 1, z]]);
	}
	for at in [apart.as_slice(), &connected] {
		let mesh = cubes(at);
		let options = RepairOptions::new(1e-9);
		// They still touch, which only the strict check minds.
		assert!(matches!(
			repair(&mesh, &options),
			Err(Error::Unrepaired(Unrepaired::SelfIntersection(_)))
		));
		let options = RepairOptions {
			check_self_intersection: false,
			..options
		};
		let repaired = repair(&mesh, &options).unwrap();
		assert!(repaired.mesh.report().is_watertight());
		assert!(repaired.changes.separated_edges > 0);
		assert!((volume(repaired.mesh.mesh()) - at.len() as f64).abs() < 1e-12);
	}
}

#[test]
fn details_smaller_than_the_tolerance_survive_where_nothing_is_open() {
	let mut mesh = cubes(&[[0, 0, 0]]);
	let small = cubes(&[[0, 0, 0]]);
	let first = mesh.positions.len() as u32;
	mesh.positions
		.extend(small.positions.iter().map(|&p| p * 1e-4 + Vec3::new(2.0, 0.0, 0.0)));
	mesh.triangles.extend(small.triangles.iter().map(|t| t.map(|v| v + first)));
	let repaired = repair(&mesh, &RepairOptions::new(1e-3)).unwrap();
	assert_eq!(repaired.mesh.report().triangles, 24);
	assert_eq!(repaired.changes.removed_triangles, 0);
}

#[test]
fn shallow_overlaps_are_merged() {
	let mut mesh = cubes(&[[0, 0, 0]]);
	let other = cubes(&[[0, 0, 0]]);
	let first = mesh.positions.len() as u32;
	mesh.positions
		.extend(other.positions.iter().map(|&p| p + Vec3::new(1.0 - 1e-5, 0.0, 0.0)));
	mesh.triangles.extend(other.triangles.iter().map(|t| t.map(|v| v + first)));
	let repaired = repair(&mesh, &RepairOptions::new(1e-3)).unwrap();
	assert_sound("cubes", &repaired.mesh);
	assert!((volume(repaired.mesh.mesh()) - 2.0).abs() < 1e-4);
}

/// A sheet of n by n squares above the unit square.
fn sheet(n: u32, height: impl Fn(f64, f64) -> f64) -> Mesh {
	let at = |i: u32| f64::from(i) / f64::from(n);
	let mut mesh = Mesh::default();
	for (i, j) in (0..=n).flat_map(|i| (0..=n).map(move |j| (i, j))) {
		mesh.positions.push(Vec3::new(at(i), at(j), height(at(i), at(j))));
	}
	for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
		let k = i * (n + 1) + j;
		mesh.triangles.extend([[k, k + n + 1, k + n + 2], [k, k + n + 2, k + 1]]);
	}
	mesh
}

fn wave(x: f64, y: f64) -> f64 {
	x * (x - 0.4) * (x - 0.9) * 6.0 + y * y * 0.3
}

#[test]
fn sheets_get_a_thickness() {
	let mut random = Random(11);
	let flat = sheet(1, |_, _| 0.0);
	// Both layers of a bag that is empty: closed, but flat.
	let mut bag = flat.clone();
	bag.triangles.extend(flat.triangles.iter().map(|t| [t[1], t[0], t[2]]));
	// Neighbours that do not agree about the outside.
	let mut confused = sheet(4, |_, _| 0.0);
	for i in [1, 6, 7, 20] {
		confused.triangles[i].swap(0, 1);
	}
	for (name, mesh) in [("flat", flat), ("bag", bag), ("confused", unshared(&confused))] {
		let mesh = turned(&mesh, &mut random);
		// Thicker than a cell, thinner, and far thinner.
		for (thickness, cell) in [(0.2, 0.04), (0.03, 0.05), (0.002, 0.05)] {
			let options = RemeshOptions {
				thickness,
				..RemeshOptions::new(cell)
			};
			let rebuilt = remesh(&mesh, &options).unwrap();
			assert_sound(name, &rebuilt);
			let r = rebuilt.report();
			assert_eq!(r.euler_characteristic(), 2, "{name} {thickness}");
			// The sides are half cylinders, and the corners make up a ball.
			let h: f64 = thickness * 0.5;
			let expected = thickness + 2.0 * PI * h * h + 4.0 / 3.0 * PI * h * h * h;
			let ratio = r.volume / expected;
			assert!((0.9..1.03).contains(&ratio), "{name} {thickness}: {ratio}");
		}
		assert_eq!(remesh(&mesh, &RemeshOptions::new(0.05)), Err(Error::Unrepaired(Unrepaired::Empty)));
	}
}

#[test]
fn folds_and_curves_have_no_gaps() {
	let fold = |x: f64, _: f64| (x - 0.5).abs() * 4.0;
	let mut random = Random(12);
	for (name, mesh) in [("fold", sheet(2, fold)), ("wave", sheet(24, wave))] {
		let area: f64 = mesh
			.triangles
			.iter()
			.map(|t| t.map(|v| mesh.positions[v as usize]))
			.map(|[a, b, c]| (b - a).cross(c - a).length() * 0.5)
			.sum();
		let options = RemeshOptions {
			thickness: 0.02,
			..RemeshOptions::new(0.03)
		};
		let rebuilt = remesh(&turned(&mesh, &mut random), &options).unwrap();
		assert_sound(name, &rebuilt);
		assert_eq!(rebuilt.report().euler_characteristic(), 2, "{name}");
		let ratio = rebuilt.report().volume / (area * 0.02);
		assert!((0.95..1.08).contains(&ratio), "{name}: {ratio}");
	}
}

#[test]
fn open_boxes_can_be_filled_next_to_flags() {
	let mut random = Random(16);
	// A unit cube that lacks one side, and a flag of 1 by 1 away from it.
	let mut mesh = cubes(&[[0, 0, 0]]);
	mesh.triangles.truncate(10);
	let flag = sheet(3, |_, _| 0.5);
	let first = mesh.positions.len() as u32;
	mesh.positions.extend(flag.positions.iter().map(|p| *p + Vec3::new(3.0, 0.0, 0.0)));
	mesh.triangles.extend(flag.triangles.iter().map(|t| t.map(|v| v + first)));
	let mesh = turned(&mesh, &mut random);
	let volume = |opening: f64, thickness: f64| {
		let options = RemeshOptions {
			thickness,
			opening,
			..RemeshOptions::new(0.05)
		};
		let rebuilt = remesh(&mesh, &options).unwrap();
		assert_sound("box", &rebuilt);
		rebuilt.report().volume
	};
	// Five sides and a flag, or the whole box and a flag, each with a little for the rims.
	let (hollow, filled) = (volume(0.1, 0.06), volume(0.5, 0.06));
	assert!((0.34..0.39).contains(&hollow), "{hollow}");
	assert!((1.05..1.08).contains(&filled), "{filled}");
	// Without a thickness, there is no flag, and the box is filled in any case.
	for opening in [0.0, 0.1, 0.5] {
		assert!((volume(opening, 0.0) - 1.0).abs() < 0.01);
	}
}

#[test]
fn solids_stay_the_same_next_to_sheets() {
	let options = RemeshOptions {
		thickness: 0.04,
		..RemeshOptions::new(0.07)
	};
	// Nothing changes without a sheet: neither for a wall between two solids, nor if
	// some triangles are missing.
	let mut pair = cubes(&[[0, 0, 0]]);
	let other = cubes(&[[1, 0, 0]]);
	let first = pair.positions.len() as u32;
	pair.positions.extend(other.positions);
	pair.triangles.extend(other.triangles.iter().map(|t| t.map(|v| v + first)));
	assert_eq!(remesh(&pair, &options), remesh(&pair, &RemeshOptions::new(0.07)));
	let ball = tessellate(&ball(HOME, 1.0).0, &Options::new(0.002)).unwrap().into_mesh();
	let mut open = ball.clone();
	open.triangles.truncate(ball.triangles.len() - 20);
	assert_eq!(remesh(&open, &options), remesh(&open, &RemeshOptions::new(0.07)));
	// A sheet that starts inside the ball becomes one part with it.
	let mut both = ball.clone();
	let first = both.positions.len() as u32;
	let flag = sheet(1, |_, _| 0.0);
	both.positions.extend(flag.positions.iter().map(|&p| p * 2.0));
	both.triangles.extend(flag.triangles.iter().map(|t| t.map(|v| v + first)));
	let rebuilt = remesh(&both, &options).unwrap();
	assert_sound("flag", &rebuilt);
	assert_eq!(rebuilt.report().euler_characteristic(), 2);
	let expected = 4.0 / 3.0 * PI + (4.0 - PI / 4.0) * 0.04;
	assert!(
		(rebuilt.report().volume / expected - 1.0).abs() < 0.02,
		"{}",
		rebuilt.report().volume
	);
}

#[test]
fn rebuilding_does_not_depend_on_the_orientation() {
	let mut random = Random(12);
	for (name, mesh) in meshes(0.05) {
		let options = RemeshOptions::new(0.1);
		let expected = remesh(&mesh, &options).unwrap().report().volume;
		let mut broken = unshared(&mesh);
		for t in broken.triangles.iter_mut().filter(|_| random.next() < 0.4) {
			t.swap(1, 2);
		}
		let rebuilt = remesh(&broken, &options).unwrap();
		assert_sound(name, &rebuilt);
		assert!((rebuilt.report().volume / expected - 1.0).abs() < 1e-6, "{name}");
	}
}

#[test]
fn unusable_sizes_are_refused() {
	let mesh = meshes(0.1).remove(0).1;
	for cell in [0.0, -1.0, f64::NAN, f64::INFINITY] {
		assert!(matches!(remesh(&mesh, &RemeshOptions::new(cell)), Err(Error::InvalidOptions(_))));
	}
	for thickness in [-1.0, f64::NAN, f64::INFINITY] {
		let options = RemeshOptions {
			thickness,
			..RemeshOptions::new(0.1)
		};
		assert!(matches!(remesh(&mesh, &options), Err(Error::InvalidOptions(_))));
	}
	for opening in [-1.0, f64::NAN, f64::INFINITY] {
		let options = RemeshOptions {
			opening,
			..RemeshOptions::new(0.1)
		};
		assert!(matches!(remesh(&mesh, &options), Err(Error::InvalidOptions(_))));
	}
	assert_eq!(remesh(&mesh, &RemeshOptions::new(1e-9)), Err(Error::TooManyCells));
	assert_eq!(remesh(&mesh, &RemeshOptions::new(50.0)), Err(Error::Unrepaired(Unrepaired::Empty)));
}

/// The largest distance of points all over the first surface from the second one, or
/// the allowed one if none is larger.
fn distance(from: &Mesh, to: &Mesh, allowed: f64) -> f64 {
	let corners = |m: &Mesh| -> Vec<[Vec3; 3]> { m.triangles.iter().map(|t| t.map(|v| m.positions[v as usize])).collect() };
	let targets = corners(to);
	let segment = |p: Vec3, a: Vec3, b: Vec3| {
		let t = ((p - a).dot(b - a) / (b - a).dot(b - a)).clamp(0.0, 1.0);
		(p - a - (b - a) * t).length()
	};
	let to_triangle = |p: Vec3, &[a, b, c]: &[Vec3; 3]| {
		let n = (b - a).cross(c - a);
		let sides = [(a, b), (b, c), (c, a)];
		if sides.iter().all(|&(a, b)| (b - a).cross(p - a).dot(n) >= 0.0) {
			return (p - a).dot(n).abs() / n.length();
		}
		sides.iter().map(|&(a, b)| segment(p, a, b)).fold(f64::INFINITY, f64::min)
	};
	let mut largest = allowed;
	let mut last = 0;
	for [a, b, c] in corners(from) {
		for (u, v) in [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5), (0.33, 0.33), (0.2, 0.7), (0.7, 0.1)] {
			let p = a + (b - a) * u + (c - a) * v;
			// Points that do not change the result need no exact distance.
			let mut nearest = f64::INFINITY;
			for i in std::iter::once(last).chain(0..targets.len()) {
				nearest = nearest.min(to_triangle(p, &targets[i]));
				if nearest <= largest {
					last = i;
					break;
				}
			}
			largest = largest.max(nearest);
		}
	}
	largest
}

/// Simplifies every third of the solids.
fn check_simpler(part: usize) {
	for (name, mesh) in meshes(0.01).into_iter().skip(part).step_by(3) {
		let rebuilt = remesh(&mesh, &RemeshOptions::new(0.2)).unwrap();
		let mut last = rebuilt.report().triangles;
		for tolerance in [0.0, 1e-3, 1e-2, 5e-2] {
			let simpler = simplify(&rebuilt, &SimplifyOptions::new(tolerance)).unwrap();
			assert_sound(name, &simpler);
			let (before, after) = (rebuilt.report(), simpler.report());
			assert_eq!(before.euler_characteristic(), after.euler_characteristic(), "{name}");
			assert!(after.triangles <= last, "{name}: {} after {last}", after.triangles);
			last = after.triangles;
			let allowed = tolerance + 1e-12;
			let there = distance(rebuilt.mesh(), simpler.mesh(), allowed);
			let back = distance(simpler.mesh(), rebuilt.mesh(), allowed);
			assert!(there.max(back) <= allowed, "{name} at {tolerance}: {there}, {back}");
			// No new positions.
			assert!(simpler.mesh().positions.iter().all(|p| rebuilt.mesh().positions.contains(p)));
		}
		assert!(
			last * 5 < rebuilt.report().triangles,
			"{name}: {last} of {}",
			rebuilt.report().triangles
		);
	}
}

#[test]
fn simpler_meshes_stay_within_the_tolerance_1() {
	check_simpler(0);
}

#[test]
fn simpler_meshes_stay_within_the_tolerance_2() {
	check_simpler(1);
}

#[test]
fn simpler_meshes_stay_within_the_tolerance_3() {
	check_simpler(2);
}

#[test]
fn flat_sides_need_few_triangles() {
	let mut random = Random(3);
	let block = turned(&cubes(&[[0, 0, 0]]), &mut random);
	let rebuilt = remesh(&block, &RemeshOptions::new(0.05)).unwrap();
	let simpler = simplify(&rebuilt, &SimplifyOptions::new(1e-3)).unwrap();
	assert!(rebuilt.report().triangles > 10_000);
	assert!(simpler.report().triangles < 200, "{}", simpler.report().triangles);
}

#[test]
fn close_shells_do_not_cross_when_simplified() {
	// The wall is far thinner than the tolerance, so only the exact check keeps the
	// inner and the outer shell apart.
	let outer = tessellate(&ball(HOME, 1.0).0, &Options::new(0.002)).unwrap().into_mesh();
	let mut mesh = outer.clone();
	let first = mesh.positions.len() as u32;
	mesh.positions.extend(outer.positions.iter().map(|&p| p * 0.99));
	mesh.triangles
		.extend(outer.triangles.iter().map(|t| [t[0] + first, t[2] + first, t[1] + first]));
	let shell = repair(&mesh, &RepairOptions::new(0.0)).unwrap().mesh;
	let simpler = simplify(&shell, &SimplifyOptions::new(0.1)).unwrap();
	assert_sound("shell", &simpler);
	assert_eq!(simpler.report().euler_characteristic(), 4);
	assert!(simpler.report().triangles * 2 < shell.report().triangles);
}

#[test]
fn faces_keep_their_borders() {
	for (name, brep, _) in reference_solids()
		.into_iter()
		.filter(|s| ["drilled", "pockets", "pulley"].contains(&s.0))
	{
		let mesh = tessellate(&brep, &Options::new(0.0001)).unwrap();
		let simpler = simplify(&mesh, &SimplifyOptions::new(0.01)).unwrap();
		assert_sound(name, &simpler);
		assert_eq!(simpler.triangle_faces().len(), simpler.report().triangles);
		let (before, after) = (mesh.report().triangles, simpler.report().triangles);
		assert!(after * 3 < before * 2, "{name}: {after} of {before}");
		// Every triangle still lies on the surface of its face.
		let deviation = simpler.measure_deviation(&brep);
		assert!(deviation <= 0.0101, "{name}: {deviation}");
	}
}

/// A number that grows with the angle around the z axis, from 0 to 1 for a whole turn.
fn angle(p: Vec3) -> f64 {
	libm::atan2(p.y, p.x).rem_euclid(2.0 * PI) / (2.0 * PI)
}

/// A closed tube along z with 64 sides, cut open along a line, and with separate lids.
/// Also returns texture coordinates: the angle and the height around the tube, and a
/// place far away from it on the lids.
fn labelled_can() -> (Mesh, Vec<[f64; 2]>) {
	let mut mesh = Mesh::default();
	let mut labels = Vec::new();
	let turn = |i: u32| f64::from(i) / 64.0 * 2.0 * PI;
	let circle: Vec<Vec3> = (0..64).map(|i| Vec3::new(libm::cos(turn(i)), libm::sin(turn(i)), 0.0)).collect();
	let n = circle.len() as u32;
	for i in 0..=n {
		let p = circle[(i % n) as usize];
		for z in [0.0, 1.0, 2.0] {
			mesh.positions.push(Vec3::new(p.x, p.y, z));
			labels.push([f64::from(i) / f64::from(n), z]);
		}
	}
	for i in 0..n {
		for z in 0..2 {
			let (a, b) = (3 * i + z, 3 * i + 3 + z);
			mesh.triangles.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
		}
	}
	for z in [0.0, 2.0] {
		let first = mesh.positions.len() as u32;
		for p in &circle {
			mesh.positions.push(Vec3::new(p.x, p.y, z));
			labels.push([10.0 + p.x, 10.0 + p.y + 5.0 * z]);
		}
		for i in 1..n - 1 {
			let t = if z > 0.0 { [0, i, i + 1] } else { [0, i + 1, i] };
			mesh.triangles.push(t.map(|v| v + first));
		}
	}
	(mesh, labels)
}

#[test]
fn seams_are_never_crossed() {
	let (can, labels) = labelled_can();
	let rebuilt = remesh(&can, &RemeshOptions::new(0.09)).unwrap();
	let simpler = simplify(&rebuilt, &SimplifyOptions::new(1e-3)).unwrap();
	for (name, mesh) in [("rebuilt", rebuilt.mesh()), ("simpler", simpler.mesh())] {
		let places = locate(mesh, &can).unwrap();
		assert_eq!(
			(places.vertices.len(), places.corners.len()),
			(mesh.positions.len(), mesh.triangles.len())
		);
		let mut both = [0; 2];
		for (t, places) in mesh.triangles.iter().zip(&places.corners) {
			let corners = t.map(|v| mesh.positions[v as usize]);
			let found = places.map(|p| p.blend(can.triangles[p.triangle as usize].map(|v| labels[v as usize])));
			let is_lid = found[0][0] > 5.0;
			both[usize::from(is_lid)] += 1;
			let size = |f: fn(&[f64; 2]) -> f64| {
				let x = found.map(|l| f(&l));
				x.iter().fold(f64::NEG_INFINITY, |m, x| m.max(*x)) - x.iter().fold(f64::INFINITY, |m, x| m.min(*x))
			};
			let longest = (0..3).map(|i| (corners[i] - corners[(i + 1) % 3]).length()).fold(0.0, f64::max);
			// An angle of 0.16 of a turn belongs to one unit. Lids are as large as they look.
			assert!(
				size(|l| l[0]) <= longest * if is_lid { 1.01 } else { 0.17 } + 0.01,
				"{name}: {found:?}"
			);
			assert!(size(|l| l[1]) <= longest * 1.01, "{name}: {found:?}");
			// Unless the corner is beyond a seam, its label fits its position.
			for (p, l) in corners.iter().zip(found) {
				let expected = if is_lid {
					[10.0 + p.x, 10.0 + p.y + 5.0 * p.z]
				} else {
					[angle(*p), p.z]
				};
				let off = (0..2).map(|k| (l[k] - expected[k]).abs()).fold(0.0, f64::max);
				let is_at_seam = p.y.abs() < longest && p.x > 0.0 || (p.x * p.x + p.y * p.y).sqrt() > 1.0 - longest;
				assert!(off < 0.02 || is_at_seam || is_lid, "{name}: {p:?} {l:?}");
			}
		}
		assert!(both.iter().all(|&n| n > 10), "{name}: {both:?}");
	}
}

/// The mesh with vertices at the same position united, and nothing unused.
fn welded(mesh: &Mesh) -> Mesh {
	let mut result = Mesh::default();
	for t in &mesh.triangles {
		let t = t.map(|v| {
			let p = mesh.positions[v as usize];
			let known = result.positions.iter().position(|&q| q == p);
			known.unwrap_or_else(|| {
				result.positions.push(p);
				result.positions.len() - 1
			}) as u32
		});
		result.triangles.push(t);
	}
	result
}

#[test]
fn flat_cloth_needs_two_triangles() {
	let mut random = Random(14);
	let cloth = sheet(20, |_, _| 0.0);
	let labels: Vec<[f64; 2]> = cloth.positions.iter().map(|p| [p.x * 100.0, p.y * 70.0 - p.x * 30.0]).collect();
	let cloth = turned(&cloth, &mut random);
	let options = SimplifyOptions::new(1e-6);
	let result = simplify_open(&cloth, &[], &labels, &options).unwrap();
	assert_eq!((result.triangles.len(), result.faces.len()), (2, 0));
	assert_eq!(simplify_open(&cloth, &[], &[[]; 0], &options).unwrap().triangles.len(), 2);
	// A bent picture on flat cloth has to stay, and so do two materials.
	let bent: Vec<[f64; 2]> = labels.iter().map(|[u, v]| [*u, v + u * u * 0.01]).collect();
	let count = simplify_open(&cloth, &[], &bent, &options).unwrap().triangles.len();
	assert!((10..400).contains(&count), "{count}");
	let faces: Vec<u32> = (0..800).map(|i| if i % 40 < 14 { 5 } else { 9 }).collect();
	let result = simplify_open(&cloth, &faces, &labels, &options).unwrap();
	assert_eq!(result.triangles.len(), 6 - 2);
	assert_eq!(result.faces.iter().filter(|&&f| f == 5).count(), 2);
	for (faces, labels) in [(&faces[1..], &labels[..]), (&faces[..], &labels[1..])] {
		assert!(matches!(
			simplify_open(&cloth, faces, labels, &options),
			Err(Error::InvalidOptions(_))
		));
	}
}

#[test]
fn cloth_stays_within_the_tolerance() {
	let mut random = Random(15);
	let cloth = turned(&sheet(30, wave), &mut random);
	let mut last = cloth.triangles.len();
	for tolerance in [0.0, 1e-3, 1e-2, 4e-2] {
		let result = simplify_open(&cloth, &[], &[[]; 0], &SimplifyOptions::new(tolerance)).unwrap();
		let simpler = Mesh {
			positions: cloth.positions.clone(),
			triangles: result.triangles,
		};
		let r = simpler.check();
		assert_eq!((r.non_manifold_edges, r.misoriented_edges, r.euler_characteristic()), (0, 0, 1));
		assert_eq!(simpler.self_intersections(1), Vec::<[u32; 2]>::new());
		assert!(r.triangles <= last);
		last = r.triangles;
		let allowed = tolerance + 1e-9;
		let off = distance(&cloth, &simpler, allowed).max(distance(&simpler, &cloth, allowed));
		assert!(off <= allowed, "{tolerance}: {off}");
	}
	assert!(last * 10 < cloth.triangles.len(), "{last}");
}

#[test]
fn seams_stay_closed_and_pictures_in_place() {
	let (can, labels) = labelled_can();
	// Finer, so that there is something to remove.
	let (mut fine, mut values) = (can.clone(), labels.clone());
	fine.triangles.clear();
	for t in &can.triangles {
		let mut middle = |a: u32, b: u32| {
			let (p, q) = (can.positions[a as usize], can.positions[b as usize]);
			fine.positions.push((p + q) * 0.5);
			let (l, m) = (labels[a as usize], labels[b as usize]);
			values.push([(l[0] + m[0]) * 0.5, (l[1] + m[1]) * 0.5]);
			fine.positions.len() as u32 - 1
		};
		// The smaller number first, so both sides get the same bits.
		let [d, e, f] = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| middle(a.min(b), a.max(b)));
		fine.triangles.extend([[t[0], d, f], [d, t[1], e], [f, e, t[2]], [d, e, f]]);
	}
	// Vertices with equal positions and labels are the same one.
	let same: Vec<u32> = (0..fine.positions.len())
		.map(|i| {
			(0..=i)
				.find(|&j| fine.positions[j] == fine.positions[i] && values[j].map(f64::to_bits) == values[i].map(f64::to_bits))
				.unwrap() as u32
		})
		.collect();
	fine.triangles.iter_mut().flatten().for_each(|v| *v = same[*v as usize]);
	assert!(welded(&fine).check().is_watertight());
	// A value may be off by 0.02.
	let scaled: Vec<[f64; 2]> = values.iter().map(|l| l.map(|x| x * 50.0)).collect();
	let result = simplify_open(&fine, &[], &scaled, &SimplifyOptions::new(0.01)).unwrap();
	assert!(result.triangles.len() * 6 < fine.triangles.len(), "{}", result.triangles.len());
	let simpler = Mesh {
		positions: fine.positions.clone(),
		triangles: result.triangles,
	};
	let r = welded(&simpler).check();
	assert!(r.is_watertight() && r.euler_characteristic() == 2, "{r:?}");
	for t in &simpler.triangles {
		let (corners, found) = (t.map(|v| simpler.positions[v as usize]), t.map(|v| values[v as usize]));
		let is_lid = found[0][0] > 5.0;
		assert!(found.iter().all(|l| (l[0] > 5.0) == is_lid));
		for (u, v) in [(0.33, 0.33), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)] {
			let mix = |x: [f64; 3]| x[0] * (1.0 - u - v) + x[1] * u + x[2] * v;
			let p = [mix(corners.map(|p| p.x)), mix(corners.map(|p| p.y)), mix(corners.map(|p| p.z))];
			let l = [mix(found.map(|l| l[0])), mix(found.map(|l| l[1]))];
			let expected = if is_lid {
				[10.0 + p[0], 10.0 + p[1] + 5.0 * p[2]]
			} else {
				[angle(Vec3::new(p[0], p[1], p[2])), p[2]]
			};
			// The angle starts again at the seam.
			let turn = (l[0] - expected[0]).abs();
			let off = turn.min((1.0 - turn).abs()).max((l[1] - expected[1]).abs());
			assert!(off < 0.025, "{p:?}: {l:?} instead of {expected:?}");
		}
	}
}

/// A sleeve along x that is bent in the middle by two bones, straight and bent by a
/// right angle.
fn sleeve() -> (Mesh, Vec<Vec<(u32, f64)>>) {
	let mut mesh = sheet(48, |_, _| 0.0);
	let mut weights = Vec::new();
	for p in &mut mesh.positions {
		let x = p.x * 2.0 - 1.0;
		// The seam below stays open.
		let turn = p.y * 1.99 * PI;
		*p = Vec3::new(x, libm::sin(turn) * 0.1, libm::cos(turn) * -0.1);
		let second = (x / 0.24 + 0.5).clamp(0.0, 1.0);
		weights.push([(3, 1.0 - second), (8, second)].into_iter().filter(|b| b.1 > 0.0).collect());
	}
	(mesh, weights)
}

fn bent(mesh: &Mesh, weights: &[Vec<(u32, f64)>]) -> Mesh {
	let place = |(p, bones): (&Vec3, &Vec<(u32, f64)>)| {
		let moved = |bone: u32| if bone == 8 { Vec3::new(-p.z, p.y, p.x) } else { *p };
		bones.iter().fold(Vec3::default(), |sum, &(bone, w)| sum + moved(bone) * w)
	};
	Mesh {
		positions: mesh.positions.iter().zip(weights).map(place).collect(),
		triangles: mesh.triangles.clone(),
	}
}

#[test]
fn joints_keep_what_they_need_to_bend() {
	let (mesh, weights) = sleeve();
	let options = SimplifyOptions::new(0.01);
	let off = |triangles: Vec<[u32; 3]>| {
		let simpler = Mesh {
			positions: mesh.positions.clone(),
			triangles,
		};
		let (a, b) = (bent(&mesh, &weights), bent(&simpler, &weights));
		distance(&a, &b, 1e-3).max(distance(&b, &a, 1e-3))
	};
	let without = simplify_open(&mesh, &[], &[[]; 0], &options).unwrap().triangles;
	let least = without.len();
	let far = off(without);
	assert!(far > 0.04, "{far}");
	for tolerance in [0.2, 0.05] {
		let bones = Bones {
			weights: &weights,
			tolerance,
		};
		let triangles = simplify_skinned(&mesh, &[], &[[]; 0], &bones, &options).unwrap().triangles;
		assert!(
			triangles.len() > least && triangles.len() * 10 < mesh.triangles.len(),
			"{}",
			triangles.len()
		);
		// Where the weights change, the second bone moves points by less than 0.31, and
		// both weights are off by the same amount. The products count for each bone.
		let far = off(triangles);
		assert!(far <= (0.01 + tolerance * 0.31 / 2.0) * 2.0_f64.sqrt(), "{tolerance}: {far}");
	}
	// Weights that do not matter do not change anything.
	let bones = Bones {
		weights: &vec![vec![(1, 1.0)]; mesh.positions.len()],
		tolerance: 0.2,
	};
	assert_eq!(
		simplify_skinned(&mesh, &[], &[[]; 0], &bones, &options),
		simplify_open(&mesh, &[], &[[]; 0], &options)
	);
	let refused = |weights: &[Vec<(u32, f64)>], tolerance| {
		let result = simplify_skinned(&mesh, &[], &[[]; 0], &Bones { weights, tolerance }, &options);
		assert!(matches!(result, Err(Error::InvalidOptions(_))));
	};
	refused(&weights[1..], 0.2);
	refused(&weights, 0.0);
	refused(&weights, f64::NAN);
	refused(&vec![vec![(1, -1.0)]; mesh.positions.len()], 0.2);
}

#[test]
fn layers_do_not_start_to_cross() {
	// Two layers of cloth, closer to each other than the tolerance.
	let mut both = sheet(24, wave);
	let upper = sheet(24, |x, y| wave(x, y) + 0.004);
	let first = both.positions.len() as u32;
	both.positions.extend(upper.positions);
	both.triangles.extend(upper.triangles.iter().map(|t| t.map(|v| v + first)));
	let reduce = |mesh: &Mesh| Mesh {
		positions: mesh.positions.clone(),
		triangles: simplify_open(mesh, &[], &[[]; 0], &SimplifyOptions::new(0.02)).unwrap().triangles,
	};
	let simpler = reduce(&both);
	assert!(simpler.triangles.len() * 4 < both.triangles.len(), "{}", simpler.triangles.len());
	assert_eq!(simpler.self_intersections(1), Vec::<[u32; 2]>::new());
	// What crosses already is no obstacle.
	let mut crossing = sheet(24, |_, _| 0.0);
	let other = sheet(24, |x, _| x - 0.5);
	crossing.positions.extend(other.positions);
	crossing.triangles.extend(other.triangles.iter().map(|t| t.map(|v| v + first)));
	let count = reduce(&crossing).triangles.len();
	assert!(count * 20 < crossing.triangles.len(), "{count}");
}

#[test]
fn values_move_with_the_surface() {
	let mut random = Random(13);
	for (name, mesh) in meshes(0.01) {
		let rebuilt = remesh(&mesh, &RemeshOptions::new(0.1)).unwrap();
		let simpler = simplify(&rebuilt, &SimplifyOptions::new(0.01)).unwrap();
		let places = locate(simpler.mesh(), &mesh).unwrap();
		// Positions are values as well, so this is the distance to the original.
		let at = |v: u32| mesh.positions[v as usize];
		for (p, place) in simpler.mesh().positions.iter().zip(&places.vertices) {
			let [x, y, z] = place.blend(mesh.triangles[place.triangle as usize].map(|v| [at(v).x, at(v).y, at(v).z]));
			let off = (Vec3::new(x, y, z) - *p).length();
			assert!(off < 0.06, "{name}: {off}");
		}
		// The original lies on itself, also if its triangles are in another place.
		let k = random.below(mesh.triangles.len());
		let mut moved = mesh.clone();
		moved.triangles.rotate_left(k);
		let places = locate(&moved, &mesh).unwrap();
		for (t, places) in moved.triangles.iter().zip(&places.corners) {
			for (v, place) in t.iter().zip(places) {
				let [x, y, z] = place.blend(mesh.triangles[place.triangle as usize].map(|v| [at(v).x, at(v).y, at(v).z]));
				assert!((Vec3::new(x, y, z) - at(*v)).length() < 1e-9, "{name}");
			}
		}
	}
	assert!(matches!(locate(&Mesh::default(), &cubes(&[[0, 0, 0]])), Err(Error::InvalidMesh(_))));
}

#[test]
fn unusable_tolerances_are_refused() {
	let mesh = remesh(&cubes(&[[0, 0, 0]]), &RemeshOptions::new(0.3)).unwrap();
	for tolerance in [-1.0, f64::NAN, f64::INFINITY] {
		assert!(matches!(
			simplify(&mesh, &SimplifyOptions::new(tolerance)),
			Err(Error::InvalidOptions(_))
		));
	}
}

#[test]
fn fingerprints_match_on_every_platform() {
	let mut random = Random(4);
	let mut actual = Vec::new();
	for (name, mesh) in meshes(0.02) {
		let mut broken = unshared(&mesh);
		broken.triangles.retain(|_| random.next() > 0.02);
		let repaired =
			repair(&broken, &RepairOptions::new(1e-9)).map_or_else(|e| e.to_string(), |r| format!("{:016x}", r.mesh.mesh().fingerprint()));
		let rebuilt = remesh(&broken, &RemeshOptions::new(0.08)).unwrap();
		let simpler = simplify(&rebuilt, &SimplifyOptions::new(1e-3)).unwrap();
		actual.push(format!(
			"{name} {repaired} {:016x} {:016x}",
			rebuilt.mesh().fingerprint(),
			simpler.mesh().fingerprint()
		));
	}
	let options = RemeshOptions {
		thickness: 0.03,
		..RemeshOptions::new(0.04)
	};
	let rebuilt = remesh(&turned(&sheet(12, wave), &mut random), &options).unwrap();
	let simpler = simplify(&rebuilt, &SimplifyOptions::new(1e-3)).unwrap();
	actual.push(format!(
		"wave sheet {:016x} {:016x}",
		rebuilt.mesh().fingerprint(),
		simpler.mesh().fingerprint()
	));
	// The weights as if they were positions.
	let (can, _) = labelled_can();
	let rebuilt = remesh(&can, &RemeshOptions::new(0.09)).unwrap();
	let found = locate(rebuilt.mesh(), &can).unwrap();
	let places = Mesh {
		positions: found
			.corners
			.iter()
			.flatten()
			.map(|p| Vec3::new(p.weights[0], p.weights[1], p.weights[2]))
			.collect(),
		triangles: found.corners.iter().map(|c| c.map(|p| p.triangle)).collect(),
	};
	actual.push(format!("can places {:016x}", places.fingerprint()));
	let cloth = turned(&sheet(30, wave), &mut random);
	let labels: Vec<[f64; 2]> = cloth.positions.iter().map(|p| [p.x * 30.0, p.y * p.y * 30.0]).collect();
	let simpler = Mesh {
		triangles: simplify_open(&cloth, &[], &labels, &SimplifyOptions::new(0.01)).unwrap().triangles,
		positions: cloth.positions,
	};
	actual.push(format!("cloth open {:016x}", simpler.fingerprint()));
	let (mesh, weights) = sleeve();
	let bones = Bones {
		weights: &weights,
		tolerance: 0.2,
	};
	let simpler = Mesh {
		triangles: simplify_skinned(&mesh, &[], &[[]; 0], &bones, &SimplifyOptions::new(0.01))
			.unwrap()
			.triangles,
		positions: mesh.positions,
	};
	actual.push(format!("sleeve skinned {:016x}", simpler.fingerprint()));
	let expected = include_str!("repair-fingerprints.txt");
	assert_eq!(actual.join("\n"), expected.trim_end(), "\nactual:\n{}\n", actual.join("\n"));
}
