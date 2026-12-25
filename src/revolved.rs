//! Triangulation of faces on cylinders and cones.
//!
//! Both are unrolled into the angle and the length along the rulings. The apex
//! of a cone becomes a line there: the same vertex appears at many angles, and
//! the triangles between two of its appearances vanish.

use crate::edge::max_turn;
use crate::face::{BoundaryPoint, FaceMesh, FaceVertex, Failure, bounds, constrain, split_by_area, with_holes};
use crate::math::{Vec3, atan2, cos, sin};
use crate::planar::{Loop, Node, Planar, key, snap};
use crate::tessellate::Options;
use crate::unroll::{cut_open, divide_evenly, wrap};
use crate::{Cone, Cylinder, FaceError, Frame};
use spade::handles::FixedVertexHandle;
use spade::{Point2, PositionInTriangulation, Triangulation};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

const MAX_REFINEMENT_ROUNDS: usize = 64;

/// A surface swept by a ruling that turns around the Z axis.
#[derive(Clone, Copy)]
pub(crate) struct Revolved {
	frame: Frame,
	/// Radius where the ruling length is zero.
	radius: f64,
	/// Direction of the ruling: away from the axis, and along it.
	ruling: [f64; 2],
	/// The chart maps ruling lengths from here on to non-negative values.
	origin: f64,
	/// Chart units per unit of ruling length.
	scale: f64,
	has_apex: bool,
	max_turn: f64,
	angular_tolerance: f64,
	chord_tolerance: f64,
}

impl Revolved {
	pub fn cylinder(s: &Cylinder) -> Self {
		Self::new(s.frame, s.radius, [0.0, 1.0])
	}

	pub fn cone(s: &Cone) -> Self {
		Self::new(s.frame, s.radius, s.ruling)
	}

	fn new(frame: Frame, radius: f64, ruling: [f64; 2]) -> Self {
		let unset = f64::NAN;
		Self {
			frame,
			radius,
			ruling,
			origin: unset,
			scale: unset,
			has_apex: false,
			max_turn: unset,
			angular_tolerance: unset,
			chord_tolerance: unset,
		}
	}

	/// Ruling length of the apex.
	fn apex(&self) -> f64 {
		-self.radius / self.ruling[0]
	}

	fn is_apex(&self, node: &Node) -> bool {
		self.has_apex && node.base[1] == 0.0
	}

	fn radius_at(&self, y: f64) -> f64 {
		self.radius + (y / self.scale + self.origin) * self.ruling[0]
	}

	/// The point for a chart position.
	fn point(&self, [x, y]: [f64; 2]) -> Vec3 {
		let (length, radius) = (y / self.scale + self.origin, self.radius_at(y));
		self.frame
			.to_world(Vec3::new(radius * cos(x), radius * sin(x), length * self.ruling[1]))
	}

	/// Where to split an inner edge that strays too far from the surface.
	///
	/// The distance of a flat triangle from the surface grows linearly along the
	/// rulings, so it is largest somewhere on an edge.
	fn split(&self, a: &Node, b: &Node) -> Option<[f64; 2]> {
		if self.is_apex(a) || self.is_apex(b) {
			return None;
		}
		let ([ax, ay], [bx, by]) = (a.position(), b.position());
		let turn = (bx - ax).abs();
		let at = |t: f64| Some([ax + (bx - ax) * t, ay + (by - ay) * t]);
		if turn > self.angular_tolerance * (1.0 + 1e-9) {
			return at(0.5);
		}
		// Seen along the axis: from (p, 0) to (q cos turn, q sin turn).
		let (p, q) = (self.radius_at(ay), self.radius_at(by));
		let (vx, vy) = (q * cos(turn) - p, q * sin(turn));
		let length = (vx * vx + vy * vy).sqrt();
		if turn == 0.0 || length == 0.0 {
			return None;
		}
		let slope = (q - p) / length;
		let height = p * vy / length;
		// Position on the chord, from the foot of the perpendicular, of the largest gap.
		let u = height * slope / ((1.0 - slope) * (1.0 + slope)).sqrt();
		let t = ((u - p * vx / length) / length).clamp(0.0, 1.0);
		let gap = p + t * (q - p) - (u * u + height * height).sqrt();
		if gap * self.ruling[1] <= self.chord_tolerance * (1.0 + 1e-6) {
			return None;
		}
		at((atan2(t * vy, p + t * vx) / turn).clamp(0.1, 0.9))
	}
}

pub(crate) fn triangulate(mut surface: Revolved, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	let mut mesh = FaceMesh::default();
	let boundary = arrange(&mut surface, loops, options, &mut mesh)?;
	let mut planar = constrain(&boundary)?;
	refine(&mut planar, &surface, &mut mesh)?;
	mesh.collect(&planar)?;
	if surface.has_apex {
		// Triangles between two appearances of the apex have no area in space.
		mesh.triangles.retain(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
	}
	Ok(mesh)
}

/// Unrolls the loops and turns them into one outer boundary with holes inside it.
fn arrange(surface: &mut Revolved, loops: &[Vec<BoundaryPoint>], options: &Options, mesh: &mut FaceMesh) -> Result<Vec<Loop>, Failure> {
	surface.angular_tolerance = options.angular_tolerance;
	surface.chord_tolerance = options.chord_tolerance;
	let apex = (surface.ruling[0] > 0.0).then(|| surface.apex());
	let radius = loops
		.iter()
		.flatten()
		.map(|p| radius(surface.frame.to_local(p.position)))
		.fold(0.0, f64::max);
	if radius <= 0.0 {
		return Err(FaceError::Degenerate.into());
	}
	surface.max_turn = max_turn(radius, options);

	// The second coordinate stays a ruling length until its range is known.
	let mut around = Vec::new();
	let mut closed = Vec::new();
	for l in loops {
		let l = unroll(surface, apex, l, options)?;
		match winding(&l)? {
			0 => closed.push(l),
			turns => around.push((turns, l)),
		}
	}
	around.sort_by_key(|(turns, _)| -turns);
	if let (Some(apex), [(-1, _)]) = (apex, around.as_slice()) {
		// Nothing bounds the face towards the apex, so the apex is part of it.
		let local = Vec3::new(0.0, 0.0, apex * surface.ruling[1]);
		let id = mesh.add_interior(surface.frame.to_world(local));
		let count = (TAU / surface.max_turn).ceil().max(4.0);
		let row = (0..count as u32).map(|i| (Node::new(id, [f64::from(i) / count * TAU - PI, apex]), None));
		around.insert(0, (1, row.collect()));
	}

	let all = || around.iter().map(|(_, l)| l).chain(&closed).flatten().map(|(n, _)| n.base[1]);
	let (low, high) = bounds(all());
	if high <= low {
		return Err(FaceError::Degenerate.into());
	}
	surface.origin = low;
	surface.has_apex = apex.is_some_and(|a| all().any(|y| y.to_bits() == a.to_bits()));
	// Rulings are straight, so only turning costs accuracy. Compressing them
	// makes the Delaunay criterion prefer triangles along rulings.
	surface.scale = (1.0 / radius).min(surface.max_turn / (high - low));
	for (node, _) in around.iter_mut().map(|(_, l)| l).chain(&mut closed).flatten() {
		node.base[1] = (node.base[1] - low) * surface.scale;
	}

	let boundary = match around.as_slice() {
		[] => split_by_area(closed)?,
		[(1, lower), (-1, upper)] => {
			let outer = closed.iter().filter(|l| crate::face::signed_area(l) > 0.0).count();
			if outer > 0 {
				return Err(FaceError::OuterLoopCount(outer).into());
			}
			// Start in the middle copy, away from the open ends of the band.
			let is_start = |n: &Node| (-PI..PI).contains(&n.position()[0]);
			let surface = &*surface;
			let mut divide = |a: &Node, b: &Node| {
				// Rulings, which lead to the apex, are straight.
				let turn = (b.position()[0] - a.position()[0]).abs();
				let pieces = if surface.is_apex(a) {
					1.0
				} else {
					(turn / surface.max_turn * (1.0 - 1e-9)).ceil()
				};
				divide_evenly(a, b, pieces, |base| Node::new(mesh.add_interior(surface.point(base)), base))
			};
			let mut loops = vec![cut_open(lower, upper, &closed, [1, 0], &is_start, &mut divide)?];
			loops.extend(closed);
			loops
		}
		_ => return Err(FaceError::InconsistentWinding.into()),
	};
	with_holes(boundary)
}

fn radius(local: Vec3) -> f64 {
	(local.x * local.x + local.y * local.y).sqrt()
}

/// Moves a loop into angles and ruling lengths. Where it passes through the
/// apex, a row of appearances of the apex joins both sides.
fn unroll(surface: &Revolved, apex: Option<f64>, points: &[BoundaryPoint], options: &Options) -> Result<Loop, Failure> {
	let place = |p: &BoundaryPoint| {
		let q = surface.frame.to_local(p.position);
		let radius = radius(q);
		if let Some(apex) = apex {
			let (dr, dz) = (radius, q.z - apex * surface.ruling[1]);
			if (dr * dr + dz * dz).sqrt() <= options.input_tolerance {
				return None;
			}
		}
		let length = (radius - surface.radius) * surface.ruling[0] + q.z * surface.ruling[1];
		Some([atan2(q.y + 0.0, q.x + 0.0), length])
	};
	let places: Vec<Option<[f64; 2]>> = points.iter().map(place).collect();
	let first = places.iter().position(Option::is_some).ok_or(FaceError::Degenerate)?;
	let mut nodes = Loop::with_capacity(points.len());
	for i in 0..points.len() {
		let index = (first + i) % points.len();
		let (point, id) = (&points[index], FaceVertex::Boundary(points[index].id));
		if let Some(base) = places[index] {
			let mut node = Node::new(id, base);
			if let Some((last, edge)) = nodes.last() {
				node.turn = last.turn;
				node.turn[0] += wrap(node.position()[0] - last.position()[0], *edge)?;
			}
			nodes.push((node, Some(point.edge)));
			continue;
		}
		let next = places[(index + 1) % points.len()].ok_or(FaceError::Degenerate)?;
		let (last, y) = (nodes[nodes.len() - 1].0, apex.unwrap_or_default());
		// The face lies on the left, away from the apex, so the angle increases.
		let mut span = next[0] - last.base[0];
		while span <= 0.0 {
			span += TAU;
		}
		let count = (span / surface.max_turn).ceil().max(1.0);
		for j in 0..=count as u32 {
			let base = [last.base[0] + span * (f64::from(j) / count), y];
			nodes.push((
				Node {
					turn: last.turn,
					..Node::new(id, base)
				},
				None,
			));
		}
		let end = nodes.len() - 1;
		nodes[end].1 = Some(point.edge);
	}
	Ok(nodes)
}

/// Number of turns a loop makes around a periodic surface.
fn winding(l: &Loop) -> Result<i32, Failure> {
	let (last, edge) = l[l.len() - 1];
	let first = l[0].0;
	let step = Node { turn: last.turn, ..first }.position()[0] - last.position()[0];
	Ok(last.turn[0] + wrap(step, edge)? - first.turn[0])
}

/// Splits inner edges until the triangles are close enough to the surface.
fn refine(planar: &mut Planar, surface: &Revolved, mesh: &mut FaceMesh) -> Result<(), Failure> {
	for _ in 0..MAX_REFINEMENT_ROUNDS {
		let inside = planar.inside()?;
		let mut long: BTreeMap<(usize, usize), [f64; 2]> = BTreeMap::new();
		for face in planar.cdt.inner_faces().filter(|f| inside[f.fix().index()]) {
			for edge in face.adjacent_edges() {
				let (a, b) = (edge.from().index(), edge.to().index());
				// Visit every edge in one direction only, to split it at one place.
				let (from, to) = if a < b {
					(edge.from(), edge.to())
				} else {
					(edge.to(), edge.from())
				};
				if !planar.has_constraint(a, b)
					&& let Some(base) = surface.split(from.data(), to.data())
				{
					long.insert(key(a, b).0, base);
				}
			}
		}
		if long.is_empty() {
			return Ok(());
		}
		let mut progress = false;
		for ((near, _), base) in long {
			let near = FixedVertexHandle::from_index(near);
			let free = match planar.cdt.locate_with_hint(Point2::new(snap(base[0]), snap(base[1])), near) {
				PositionInTriangulation::OnFace(_) => true,
				PositionInTriangulation::OnEdge(e) => !planar.cdt.is_constraint_edge(e.as_undirected()),
				_ => false,
			};
			if free {
				let id = mesh.add_interior(surface.point(base));
				planar.insert(Node::new(id, base), Some(near))?;
				progress = true;
			}
		}
		if !progress {
			break;
		}
	}
	Err(FaceError::RefinementLimit.into())
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Surface;

	#[test]
	fn inner_edges_are_refined_and_the_boundary_is_kept() {
		let frame = Frame::new(Vec3::default(), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
		let cylinder = Cylinder::new(frame, 1.0).unwrap();
		let ring = |z: f64, first: u32, step: f64| -> Vec<BoundaryPoint> {
			let point = |i: u32| {
				let angle = step * f64::from(i) * TAU / 24.0;
				BoundaryPoint {
					id: first + i,
					position: Vec3::new(cos(angle), sin(angle), z),
					edge: first as usize,
				}
			};
			(0..24).map(point).collect()
		};
		let loops = [ring(0.0, 0, 1.0), ring(1.0, 24, -1.0)];
		let mut surface = Revolved::cylinder(&cylinder);
		let mut mesh = FaceMesh::default();
		let boundary = arrange(&mut surface, &loops, &Options::new(0.1), &mut mesh).unwrap();
		let mut planar = constrain(&boundary).unwrap();
		// Stricter than the boundary samples, so that inner edges must be split.
		let limit = 0.6 * TAU / 24.0;
		surface.angular_tolerance = limit;
		refine(&mut planar, &surface, &mut mesh).unwrap();
		assert_ne!(mesh.interior, []);
		assert!(mesh.interior.iter().all(|p| Surface::Cylinder(cylinder).distance(*p) < 1e-12));
		let inside = planar.inside().unwrap();
		let mut boundary = 0;
		for face in planar.cdt.inner_faces().filter(|f| inside[f.fix().index()]) {
			for edge in face.adjacent_edges() {
				let turn = (edge.from().data().position()[0] - edge.to().data().position()[0]).abs();
				let constraint = edge.is_constraint_edge();
				boundary += usize::from(constraint);
				assert!(constraint || turn <= limit * 1.001);
			}
		}
		// Both rims and both sides of the cut.
		assert_eq!(boundary, 50);
	}

	#[test]
	fn split_finds_the_largest_gap_of_a_cone_chord() {
		let frame = Frame::new(Vec3::default(), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
		for angle in [0.01, 0.5, 1.5] {
			let cone = Cone::new(frame, 1.0, angle).unwrap();
			let mut surface = Revolved::cone(&cone);
			surface.origin = 0.0;
			surface.scale = 1.0;
			surface.angular_tolerance = PI / 2.0;
			let node = |x: f64, y: f64| Node::new(FaceVertex::Interior(0), [x, y]);
			for (turn, length) in [(0.3, 0.0), (0.3, 2.0), (1.2, 0.4), (0.01, 5.0)] {
				let (a, b) = (surface.point([0.2, 0.0]), surface.point([0.2 + turn, length]));
				let distance = |i: u32| Surface::Cone(cone).distance(a + (b - a) * (f64::from(i) / 10000.0));
				let largest = (0..=10000).map(distance).fold(0.0, f64::max);
				surface.chord_tolerance = largest * 1.001;
				assert!(
					surface.split(&node(0.2, 0.0), &node(0.2 + turn, length)).is_none(),
					"{angle} {turn} {length}"
				);
				surface.chord_tolerance = largest * 0.999;
				assert!(
					surface.split(&node(0.2, 0.0), &node(0.2 + turn, length)).is_some(),
					"{angle} {turn} {length}"
				);
			}
		}
	}
}
