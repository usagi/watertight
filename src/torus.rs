//! Triangulation of faces on tori.
//!
//! A torus is unrolled into its two angles, the first around the axis and the
//! second around the tube. The second one is scaled so that the same distance in
//! both directions costs about the same accuracy.

use crate::edge::max_turn;
use crate::face::{BoundaryPoint, FaceMesh, FaceVertex, Failure, bounds, constrain, signed_area, split_by_area, with_holes};
use crate::math::{Vec3, atan2, cos, sin};
use crate::planar::{Loop, Node, Planar, snap};
use crate::tessellate::Options;
use crate::unroll::{cut_open, divide_evenly, wrap};
use crate::{FaceError, Torus};
use spade::handles::FixedVertexHandle;
use spade::{Point2, PositionInTriangulation, Triangulation};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const MAX_REFINEMENT_ROUNDS: usize = 256;
const MAX_VERTICES: usize = 1 << 22;
/// Longest segment of a boundary made up here, as a part of the tolerated length.
/// Like the edges of the B-rep, it has to leave room for inner vertices.
const SEGMENT: f64 = 0.5;

struct Chart<'a> {
	surface: &'a Torus,
	/// Chart units per radian around the tube.
	scale: f64,
	/// Longest tolerated chart distance.
	reach: f64,
	angular_tolerance: f64,
	chord_tolerance: f64,
}

impl Chart<'_> {
	fn node(&self, id: FaceVertex, base: [f64; 2]) -> Node {
		Node {
			rise: TAU * self.scale,
			..Node::new(id, base)
		}
	}

	fn point(&self, [x, y]: [f64; 2]) -> Vec3 {
		let (v, s) = (y / self.scale, self.surface);
		let radius = s.major + s.minor * cos(v);
		s.frame.to_world(Vec3::new(radius * cos(x), radius * sin(x), s.minor * sin(v)))
	}

	/// Whether a flat triangle is close enough to the surface.
	///
	/// Linear interpolation over a triangle is off by at most an eighth of the
	/// second derivatives times the extents of the triangle: the error at a point
	/// is half the mean of the second order terms towards the corners, and a value
	/// between two bounds has a variance of at most a quarter of their distance squared.
	fn is_fine(&self, corners: [[f64; 2]; 3]) -> bool {
		let (x0, x1) = bounds(corners.iter().map(|c| c[0]));
		let (y0, y1) = bounds(corners.iter().map(|c| c[1] / self.scale));
		let (du, dv) = (x1 - x0, y1 - y0);
		let s = self.surface;
		let uu = s.major + s.minor * largest_cosine(y0, y1);
		let uv = s.minor * largest_cosine(y0 - FRAC_PI_2, y1 - FRAC_PI_2).max(largest_cosine(y0 + FRAC_PI_2, y1 + FRAC_PI_2));
		let error = (uu * du * du + 2.0 * uv * du * dv + s.minor * dv * dv) / 8.0;
		error <= self.chord_tolerance && du.max(dv) <= self.angular_tolerance
	}

	/// Splits a made-up boundary into segments that are short enough.
	fn divide(&self, mesh: &mut FaceMesh, a: &Node, b: &Node) -> Vec<Node> {
		let ([ax, ay], [bx, by]) = (a.position(), b.position());
		let pieces = (((bx - ax).abs() + (by - ay).abs()) / (self.reach * SEGMENT)).ceil();
		divide_evenly(a, b, pieces, |base| self.node(mesh.add_interior(self.point(base)), base))
	}
}

/// Largest cosine between two angles, at most two turns away from zero.
fn largest_cosine(low: f64, high: f64) -> f64 {
	let peak = (low / TAU).ceil() * TAU;
	if peak <= high { 1.0 } else { cos(low).max(cos(high)) }
}

/// The chord tolerance that keeps triangles on a thin tube from folding over.
///
/// Where the tube runs around the axis like a flat ring, chords along it are
/// displaced sideways. That has to stay well below the width of one step around
/// the tube, or neighbouring rows of triangles cross each other.
pub(crate) fn chord_tolerance(surface: &Torus, options: &Options) -> f64 {
	options.chord_tolerance.min(0.25 * surface.minor * max_turn(surface.minor, options))
}

pub(crate) fn triangulate(surface: &Torus, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	let options = &Options {
		chord_tolerance: chord_tolerance(surface, options),
		..*options
	};
	// The step that uses up the tolerance in one direction alone.
	let steps = [surface.major + surface.minor, surface.minor].map(|r| max_turn(r, options));
	let chart = Chart {
		surface,
		scale: steps[0] / steps[1],
		reach: steps[0],
		angular_tolerance: options.angular_tolerance,
		chord_tolerance: options.chord_tolerance,
	};
	let mut mesh = FaceMesh::default();
	let boundary = arrange(&chart, loops, &mut mesh)?;
	let mut planar = constrain(&with_holes(boundary)?)?;
	refine(&mut planar, &chart, &mut mesh)?;
	mesh.collect(&planar)?;
	Ok(mesh)
}

/// Unrolls the loops and turns them into one outer boundary, followed by holes.
fn arrange(chart: &Chart, loops: &[Vec<BoundaryPoint>], mesh: &mut FaceMesh) -> Result<Vec<Loop>, Failure> {
	let mut around = Vec::new();
	let mut closed = Vec::new();
	for l in loops {
		let l = unroll(chart, l)?;
		match winding(&l)? {
			[0, 0] => closed.push(l),
			turns => around.push((turns, l)),
		}
	}
	let outer = closed.iter().filter(|l| signed_area(l) > 0.0).count();
	if around.is_empty() {
		if outer > 0 {
			return split_by_area(closed);
		}
		// The face is the whole torus except for holes. A made-up line around it,
		// used in both directions, turns it into a band.
		let (turns, line) = line_between(chart, &closed, mesh)?;
		let back = |n: Node| n.shifted([-turns[0], -turns[1]]);
		let mut reversed = vec![line[0]];
		reversed.extend(line[1..].iter().rev().map(|&(n, e)| (back(n), e)));
		around = vec![(turns, line), ([-turns[0], -turns[1]], reversed)];
	} else if outer > 0 {
		return Err(FaceError::OuterLoopCount(outer).into());
	}
	let [(turns, lower), (back, upper)] = around.as_slice() else {
		return Err(FaceError::InconsistentWinding.into());
	};
	if *back != [-turns[0], -turns[1]] {
		return Err(FaceError::InconsistentWinding.into());
	}
	let lattice = Lattice::new(*turns, TAU * chart.scale).ok_or(FaceError::InconsistentWinding)?;

	// The band ends at the first copy of the upper boundary above the lower one.
	// If both are the same line, that is one full turn above.
	let low = lattice.mean_height(lower);
	let gap = (lattice.mean_height(upper) - low) / lattice.height;
	let upper = lattice.shift(upper, 1 - (gap - 1e-9).ceil() as i32, &lower[0].0);
	let copies: Vec<Loop> = closed
		.iter()
		.flat_map(|hole| {
			let row = ((lattice.locate(&hole[0].0)[1] - low) / lattice.height).floor() as i32;
			(-2..=2).map(move |i| (hole, i - row))
		})
		.map(|(hole, row)| lattice.shift(hole, row, &lower[0].0))
		.collect();
	let start = lattice.locate(&lower[0].0)[0];
	let is_start = |n: &Node| (0.0..1.0).contains(&(lattice.locate(n)[0] - start));
	let mut divide = |a: &Node, b: &Node| chart.divide(mesh, a, b);
	let mut result = vec![cut_open(lower, &upper, &copies, *turns, &is_start, &mut divide)?];
	result.extend(closed);
	Ok(result)
}

fn unroll(chart: &Chart, points: &[BoundaryPoint]) -> Result<Loop, Failure> {
	let s = chart.surface;
	let mut nodes = Loop::with_capacity(points.len());
	for p in points {
		let q = s.frame.to_local(p.position);
		let radius = (q.x * q.x + q.y * q.y).sqrt();
		let base = [atan2(q.y + 0.0, q.x + 0.0), atan2(q.z + 0.0, radius - s.major) * chart.scale];
		let mut node = chart.node(FaceVertex::Boundary(p.id), base);
		if let Some((last, edge)) = nodes.last() {
			node.turn = turns_between(last, node, *edge)?;
		}
		nodes.push((node, Some(p.edge)));
	}
	Ok(nodes)
}

/// The turns that make `node` a neighbour of `last`.
fn turns_between(last: &Node, node: Node, edge: Option<usize>) -> Result<[i32; 2], Failure> {
	let (from, to) = (last.position(), Node { turn: last.turn, ..node }.position());
	let x = wrap(to[0] - from[0], edge)?;
	let y = wrap((to[1] - from[1]) / node.rise * TAU, edge)?;
	Ok([last.turn[0] + x, last.turn[1] + y])
}

fn winding(l: &Loop) -> Result<[i32; 2], Failure> {
	let (last, edge) = l[l.len() - 1];
	let turns = turns_between(&last, l[0].0, edge)?;
	Ok([turns[0] - l[0].0.turn[0], turns[1] - l[0].0.turn[1]])
}

/// A straight line once around the torus that avoids all holes.
fn line_between(chart: &Chart, holes: &[Loop], mesh: &mut FaceMesh) -> Result<([i32; 2], Loop), Failure> {
	let gaps = [(0, 1.0), (1, chart.scale)]
		.map(|(i, scale)| widest_gap(holes.iter().map(|l| bounds(l.iter().map(|(n, _)| n.position()[i] / scale)))));
	// Prefer the line around the axis, unless the other one has more room.
	let (axis, (low, high)) = if gaps[1].1 - gaps[1].0 >= gaps[0].1 - gaps[0].0 {
		(0, gaps[1])
	} else {
		(1, gaps[0])
	};
	if high - low < 1e-6 {
		return Err(FaceError::NoCut.into());
	}
	let at = (low + high) * 0.5;
	let start = if axis == 0 { [0.0, at * chart.scale] } else { [at, 0.0] };
	let turns = if axis == 0 { [1, 0] } else { [0, 1] };
	let first = chart.node(mesh.add_interior(chart.point(start)), start);
	let mut line = vec![(first, None)];
	line.extend(chart.divide(mesh, &first, &first.shifted(turns)).into_iter().map(|n| (n, None)));
	Ok((turns, line))
}

/// The widest part of a circle that no interval covers.
fn widest_gap(intervals: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
	let mut intervals: Vec<(f64, f64)> = intervals
		.map(|(low, high)| {
			let turns = (low / TAU).floor() * TAU;
			(low - turns, high - turns)
		})
		.collect();
	intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
	let Some(&(first, _)) = intervals.first() else { return (-PI, PI) };
	let mut covered = f64::NEG_INFINITY;
	let mut best = (0.0, 0.0);
	// Intervals that pass a full turn cover the beginning as well.
	for &(_, high) in &intervals {
		covered = covered.max(high - TAU);
	}
	covered = covered.max(first);
	for (low, high) in intervals.into_iter().chain([(first + TAU, first + TAU)]) {
		if low - covered > best.1 - best.0 {
			best = (covered, low);
		}
		covered = covered.max(high);
	}
	best
}

/// Coordinates along and across a closed direction on the torus.
struct Lattice {
	/// Turns that move a copy across the direction, by `height`.
	across: [i32; 2],
	turns: [i32; 2],
	direction: [f64; 2],
	length: f64,
	height: f64,
}

impl Lattice {
	/// Fails if the turns have a common divisor, because no simple loop has them.
	fn new(turns: [i32; 2], rise: f64) -> Option<Self> {
		let [p, q] = turns;
		// Find turns [a, b] with p b - q a = 1.
		let across = if p == 0 {
			(q.abs() == 1).then_some([-q, 0])
		} else {
			(0..p.abs()).find(|a| (1 + q * a) % p == 0).map(|a| [a, (1 + q * a) / p])
		}?;
		let direction = [f64::from(p) * TAU, f64::from(q) * rise];
		let length = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
		Some(Self {
			across,
			turns,
			direction,
			length,
			height: TAU * rise / length,
		})
	}

	/// Turns along the direction, and the distance to its left.
	fn locate(&self, n: &Node) -> [f64; 2] {
		let ([x, y], [dx, dy]) = (n.position(), self.direction);
		[(x * dx + y * dy) / (self.length * self.length), (y * dx - x * dy) / self.length]
	}

	/// The mean height along a loop that runs once along or against the direction.
	fn mean_height(&self, l: &Loop) -> f64 {
		let places: Vec<[f64; 2]> = l.iter().map(|(n, _)| self.locate(n)).collect();
		let (first, last) = (places[0], places[places.len() - 1]);
		let sum: f64 = places.windows(2).map(|w| (w[1][0] - w[0][0]) * (w[0][1] + w[1][1]) * 0.5).sum();
		// The closing segment ends one turn away from the start.
		let end = first[0] + (last[0] - first[0]).signum();
		(sum + (end - last[0]) * (first[1] + last[1]) * 0.5) / (end - first[0])
	}

	/// Moves a loop across the direction, and along it to the start of `near`.
	fn shift(&self, l: &Loop, rows: i32, near: &Node) -> Loop {
		let across = [self.across[0] * rows, self.across[1] * rows];
		let along = (self.locate(near)[0] - self.locate(&l[0].0.shifted(across))[0] + 0.5).floor() as i32;
		let turns = [across[0] + self.turns[0] * along, across[1] + self.turns[1] * along];
		l.iter().map(|&(n, e)| (n.shifted(turns), e)).collect()
	}
}

/// Inserts vertices until every triangle is close enough to the surface.
fn refine(planar: &mut Planar, chart: &Chart, mesh: &mut FaceMesh) -> Result<(), Failure> {
	for _ in 0..MAX_REFINEMENT_ROUNDS {
		let inside = planar.inside()?;
		let coarse: Vec<[FixedVertexHandle; 3]> = planar
			.cdt
			.inner_faces()
			.filter(|f| inside[f.fix().index()] && !chart.is_fine(f.vertices().map(|v| v.data().position())))
			.map(|f| f.vertices().map(|v| v.fix()))
			.collect();
		if coarse.is_empty() {
			return Ok(());
		}
		for corners in coarse {
			let [a, b, c] = corners;
			// An earlier insertion may have replaced the triangle.
			let face = planar.cdt.get_edge_from_neighbors(a, b).and_then(|e| e.face().as_inner());
			if !face.is_some_and(|f| f.vertices().iter().any(|v| v.fix() == c)) {
				continue;
			}
			let base = place_vertex(planar, corners)?;
			let place = planar.cdt.locate_with_hint(Point2::new(snap(base[0]), snap(base[1])), a);
			let free = match place {
				PositionInTriangulation::OnFace(_) => true,
				PositionInTriangulation::OnEdge(e) => !planar.cdt.is_constraint_edge(e.as_undirected()),
				_ => false,
			};
			if !free || mesh.interior.len() >= MAX_VERTICES {
				return Err(FaceError::RefinementLimit.into());
			}
			let id = mesh.add_interior(chart.point(base));
			planar.insert(chart.node(id, base), Some(a))?;
		}
	}
	Err(FaceError::RefinementLimit.into())
}

/// The centre of the circumscribed circle if it lies inside the triangle, or
/// else the middle of the longest edge.
fn place_vertex(planar: &Planar, corners: [FixedVertexHandle; 3]) -> Result<[f64; 2], Failure> {
	let p = corners.map(|v| planar.cdt.vertex(v).data().position());
	let difference = |i: usize, j: usize| [p[j][0] - p[i][0], p[j][1] - p[i][1]];
	let square = |d: [f64; 2]| d[0] * d[0] + d[1] * d[1];
	// Edge `i` is opposite to corner `i`.
	let lengths = [0, 1, 2].map(|i| square(difference((i + 1) % 3, (i + 2) % 3)));
	let longest = (0..3).fold(0, |m, i| if lengths[i] > lengths[m] { i } else { m });
	let (from, to) = ((longest + 1) % 3, (longest + 2) % 3);
	if lengths[longest] * (1.0 + 1e-9) >= lengths[from] + lengths[to] {
		// A boundary segment that is too long by itself needs more samples.
		if let Some(edges) = planar.edges_at(corners[from].index(), corners[to].index()) {
			return Err(Failure::Refine(edges.to_vec(), FaceError::RefinementLimit));
		}
		return Ok([(p[from][0] + p[to][0]) * 0.5, (p[from][1] + p[to][1]) * 0.5]);
	}
	let (b, c) = (difference(0, 1), difference(0, 2));
	let double_area = b[0] * c[1] - b[1] * c[0];
	let (b2, c2) = (square(b), square(c));
	Ok([
		p[0][0] + (c[1] * b2 - b[1] * c2) / (2.0 * double_area),
		p[0][1] + (b[0] * c2 - c[0] * b2) / (2.0 * double_area),
	])
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Frame;

	#[test]
	fn the_error_bound_holds() {
		let frame = Frame::new(Vec3::default(), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
		let mut state = 5_u64;
		let mut random = |low: f64, high: f64| {
			state = state
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			low + (high - low) * ((state >> 11) as f64 / (1_u64 << 53) as f64)
		};
		let mut tightest: f64 = 0.0;
		for _ in 0..3000 {
			let torus = Torus::new(frame, 1.0, random(0.05, 0.95)).unwrap();
			let mut chart = Chart {
				surface: &torus,
				scale: 1.0,
				reach: 1.0,
				angular_tolerance: 1.0,
				chord_tolerance: 1.0,
			};
			let (x, y) = (random(-3.0, 3.0), random(-6.0, 6.0));
			let corners: [[f64; 2]; 3] = std::array::from_fn(|_| [x + random(0.0, 0.6), y + random(0.0, 0.6)]);
			let [a, b, c] = corners.map(|p| chart.point(p));
			let mut largest: f64 = 0.0;
			for i in 0..=12 {
				for j in 0..=12 - i {
					let [s, t] = [i, j].map(|k| f64::from(k) / 12.0);
					largest = largest.max(crate::Surface::Torus(torus).distance(a * s + b * t + c * (1.0 - s - t)));
				}
			}
			// Must not accept anything that is farther away than the tolerance.
			chart.chord_tolerance = largest * 0.999;
			assert!(largest < 1e-9 || !chart.is_fine(corners));
			let (mut low, mut high) = (0.0, 1.0);
			for _ in 0..40 {
				chart.chord_tolerance = (low + high) * 0.5;
				if chart.is_fine(corners) {
					high = chart.chord_tolerance;
				} else {
					low = chart.chord_tolerance;
				}
			}
			tightest = tightest.max(largest / high);
		}
		// The bound is not needlessly loose either.
		assert!(tightest > 0.5, "{tightest}");
	}

	#[test]
	fn the_widest_gap_wraps_around() {
		let gap = |i: &[(f64, f64)]| widest_gap(i.iter().copied());
		let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12;
		assert!(close(gap(&[(1.0, 2.0)]), (2.0, 1.0 + TAU)));
		assert!(close(gap(&[(1.0, 2.0), (4.0, 5.0)]), (5.0, 1.0 + TAU)));
		// Passes the full turn, and lies a turn away.
		assert!(close(gap(&[(5.0, 7.0), (1.0 - TAU, 2.0 - TAU)]), (2.0, 5.0)));
		let covered = gap(&[(0.0, 4.0), (3.0, 6.3)]);
		assert!(covered.1 - covered.0 < 1e-12);
	}

	#[test]
	fn lattice_directions_are_complementary() {
		for turns in [[1, 0], [0, 1], [0, -1], [-1, 0], [1, 1], [1, -1], [2, 3], [-3, 2], [5, -7]] {
			let l = Lattice::new(turns, 2.0).unwrap();
			assert_eq!(turns[0] * l.across[1] - turns[1] * l.across[0], 1, "{turns:?}");
		}
		for turns in [[2, 0], [0, 3], [2, 2], [4, -6]] {
			assert!(Lattice::new(turns, 2.0).is_none());
		}
	}
}
