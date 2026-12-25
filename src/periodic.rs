//! Faces on surfaces that are unrolled into a rectangle, which may be closed in
//! one or both directions and may have sides that shrink to a single point.

use crate::FaceError;
use crate::face::{BoundaryPoint, FaceMesh, FaceVertex, Failure, bounds, constrain, signed_area, split_by_area, with_holes};
use crate::math::Vec3;
use crate::planar::{Loop, Node, Planar, snap};
use crate::unroll::{cut_open, divide_evenly, wrap};
use spade::handles::FixedVertexHandle;
use spade::{Point2, PositionInTriangulation, Triangulation};
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

const MAX_REFINEMENT_ROUNDS: usize = 256;
/// Rounds in which triangles are improved that are close enough already.
const MAX_OPTIONAL_ROUNDS: usize = 24;
const MAX_VERTICES: usize = 1 << 22;

/// A side of the rectangle that is a single point in space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pole {
	/// The coordinate that is constant along the side.
	pub axis: usize,
	/// Whether the rest of the surface lies towards lower values of it.
	pub far: bool,
	/// Its value.
	pub at: f64,
	/// Length of the side.
	pub length: f64,
	/// Longest step along the side for which the directions away from the pole stay close.
	pub step: f64,
	pub position: Vec3,
}

impl Pole {
	/// Direction along the side that keeps the surface on the left.
	fn sign(&self) -> f64 {
		if (self.axis == 1) == self.far { -1.0 } else { 1.0 }
	}

	fn contains(&self, node: &Node) -> bool {
		node.position()[self.axis].to_bits() == snap(self.at).to_bits()
	}

	fn base(&self, along: f64) -> [f64; 2] {
		if self.axis == 1 { [along, self.at] } else { [self.at, along] }
	}
}

/// Where a boundary point lies on the surface.
pub(crate) enum Place {
	At([f64; 2]),
	/// Index of a pole.
	Pole(usize),
}

/// Whether a triangle is good enough, and if not, what to do.
pub(crate) enum Fit {
	Fine,
	/// Too far away from the surface.
	Coarse,
	/// Close enough, but its direction is off. Not worth failing for.
	Skewed,
	/// Too far away, and best split between two of its corners at this position.
	Split([f64; 2], usize, usize),
	/// The same, but not worth failing for.
	SkewedAt([f64; 2], usize, usize),
}

/// The unrolled surface. The first period is always 2π.
pub(crate) trait Chart {
	/// What to remember about every vertex.
	type Vertex;

	fn closed(&self) -> [bool; 2];
	/// The second period, or zero.
	fn rise(&self) -> f64;
	/// Chart units per radian in the second direction, if it is closed.
	fn scale(&self) -> f64 {
		self.rise() / TAU
	}
	/// Longest distance that is tolerable in either direction.
	fn reach(&self) -> f64;
	/// Longest segment of a made-up boundary. Like the edges of the B-rep, it has
	/// to leave room for inner vertices.
	fn segment(&self) -> f64 {
		self.reach() * 0.5
	}
	fn point(&self, base: [f64; 2]) -> Vec3;
	fn vertex(&self, position: [f64; 2]) -> Self::Vertex;
	fn assess(&self, corners: [[f64; 2]; 3], vertices: [&Self::Vertex; 3]) -> Fit;

	fn poles(&self) -> &[Pole] {
		&[]
	}

	fn node(&self, id: FaceVertex, base: [f64; 2]) -> Node {
		Node {
			rise: self.rise(),
			..Node::new(id, base)
		}
	}

	/// Splits a made-up boundary into segments that are short enough.
	fn divide(&self, mesh: &mut FaceMesh, a: &Node, b: &Node) -> Vec<Node> {
		let ([ax, ay], [bx, by]) = (a.position(), b.position());
		let pieces = (((bx - ax).abs() + (by - ay).abs()) / self.segment()).ceil();
		divide_evenly(a, b, pieces, |base| self.node(mesh.add_interior(self.point(base)), base))
	}
}

pub(crate) fn triangulate(chart: &impl Chart, loops: Vec<Loop>) -> Result<FaceMesh, Failure> {
	let mut mesh = FaceMesh::default();
	let boundary = arrange(chart, loops, &mut mesh)?;
	let mut planar = constrain(&with_holes(boundary)?)?;
	enclose_poles(&mut planar, chart, &mut mesh)?;
	refine(&mut planar, chart, &mut mesh)?;
	mesh.collect(&planar)?;
	if !chart.poles().is_empty() {
		// Triangles between two appearances of a pole have no area in space.
		mesh.triangles.retain(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
	}
	Ok(mesh)
}

/// Connects the places of a boundary loop. Where it passes through a pole, a
/// row of appearances of the pole joins both sides.
pub(crate) fn unroll(chart: &impl Chart, points: &[BoundaryPoint], places: &[Place]) -> Result<Loop, Failure> {
	let first = places.iter().position(|p| matches!(p, Place::At(_))).ok_or(FaceError::Degenerate)?;
	let mut nodes = Loop::with_capacity(points.len());
	for i in 0..points.len() {
		let index = (first + i) % points.len();
		let (point, id) = (&points[index], FaceVertex::Boundary(points[index].id));
		let pole = match places[index] {
			Place::At(base) => {
				let mut node = chart.node(id, base);
				if let Some((last, edge)) = nodes.last() {
					node.turn = turns_between(chart, last, node, *edge)?;
				}
				nodes.push((node, Some(point.edge)));
				continue;
			}
			Place::Pole(pole) => chart.poles()[pole],
		};
		let Place::At(next) = places[(index + 1) % points.len()] else {
			return Err(FaceError::Degenerate.into());
		};
		let (last, along) = (nodes[nodes.len() - 1].0, 1 - pole.axis);
		let mut span = (next[along] - last.base[along]) * pole.sign();
		if chart.closed()[along] {
			while span <= 0.0 {
				span += pole.length;
			}
		}
		// Without a period, a loop that turns back at the pole only leaves noise.
		let span = span.max(0.0);
		let count = if span > 0.0 { (span / pole.step).ceil().max(3.0) } else { 0.0 };
		for j in 0..=count as u32 {
			let part = if count > 0.0 { f64::from(j) / count } else { 0.0 };
			let base = pole.base(last.base[along] + pole.sign() * span * part);
			let mut node = chart.node(id, base);
			node.turn[along] = last.turn[along];
			nodes.push((node, None));
		}
		let end = nodes.len() - 1;
		nodes[end].1 = Some(point.edge);
	}
	Ok(nodes)
}

/// The turns that make `node` a neighbour of `last`.
fn turns_between(chart: &impl Chart, last: &Node, node: Node, edge: Option<usize>) -> Result<[i32; 2], Failure> {
	let (from, to) = (last.position(), Node { turn: last.turn, ..node }.position());
	let closed = chart.closed();
	let x = if closed[0] { wrap(to[0] - from[0], edge)? } else { 0 };
	let y = if closed[1] {
		wrap((to[1] - from[1]) / node.rise * TAU, edge)?
	} else {
		0
	};
	Ok([last.turn[0] + x, last.turn[1] + y])
}

fn winding(chart: &impl Chart, l: &Loop) -> Result<[i32; 2], Failure> {
	let (last, edge) = l[l.len() - 1];
	let turns = turns_between(chart, &last, l[0].0, edge)?;
	Ok([turns[0] - l[0].0.turn[0], turns[1] - l[0].0.turn[1]])
}

/// A pole as a closed boundary of its own.
fn pole_row(chart: &impl Chart, pole: &Pole, mesh: &mut FaceMesh) -> ([i32; 2], Loop) {
	let id = mesh.add_interior(pole.position);
	let count = (pole.length / pole.step).ceil().max(4.0);
	let at = |i: u32| pole.base(pole.sign() * f64::from(i) / count * pole.length);
	let row = (0..count as u32).map(|i| (chart.node(id, at(i)), None)).collect();
	let turn = pole.sign() as i32;
	(if pole.axis == 1 { [turn, 0] } else { [0, turn] }, row)
}

/// Turns the loops into one outer boundary, followed by holes.
fn arrange(chart: &impl Chart, loops: Vec<Loop>, mesh: &mut FaceMesh) -> Result<Vec<Loop>, Failure> {
	let mut around = Vec::new();
	let mut closed = Vec::new();
	for l in loops {
		match winding(chart, &l)? {
			[0, 0] => closed.push(l),
			turns => around.push((turns, l)),
		}
	}
	let outer = closed.iter().filter(|l| signed_area(l) > 0.0).count();
	let periods = chart.closed();
	if around.is_empty() {
		if outer > 0 {
			return split_by_area(closed);
		}
		if periods == [true, true] {
			// The face is the whole surface except for holes. A made-up line around it,
			// used in both directions, turns it into a band.
			let (turns, line) = line_between(chart, &closed, mesh)?;
			let back = |n: Node| n.shifted([-turns[0], -turns[1]]);
			let mut reversed = vec![line[0]];
			reversed.extend(line[1..].iter().rev().map(|&(n, e)| (back(n), e)));
			around = vec![(turns, line), ([-turns[0], -turns[1]], reversed)];
		} else if let ([true, false] | [false, true], [first, second]) = (periods, chart.poles()) {
			around = vec![pole_row(chart, first, mesh), pole_row(chart, second, mesh)];
		} else {
			return Err(FaceError::OuterLoopCount(0).into());
		}
	} else if outer > 0 {
		return Err(FaceError::OuterLoopCount(outer).into());
	}
	if let [(turns, _)] = around.as_slice() {
		// Nothing else bounds the face, so it reaches the pole on its other side.
		let missing = [-turns[0], -turns[1]];
		let towards = |p: &&Pole| (if p.axis == 1 { [p.sign() as i32, 0] } else { [0, p.sign() as i32] }) == missing;
		let pole = chart.poles().iter().find(towards).ok_or(FaceError::InconsistentWinding)?;
		around.push(pole_row(chart, pole, mesh));
	}
	let [(turns, lower), (back, upper)] = around.as_slice() else {
		return Err(FaceError::InconsistentWinding.into());
	};
	if *back != [-turns[0], -turns[1]] {
		return Err(FaceError::InconsistentWinding.into());
	}
	let lattice = Lattice::new(*turns, chart.rise()).ok_or(FaceError::InconsistentWinding)?;
	let (upper, copies) = if periods == [true, true] {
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
		(upper, copies)
	} else {
		let near = |l: &Loop| lattice.shift(l, 0, &lower[0].0);
		(near(upper), closed.iter().map(near).collect())
	};
	let start = lattice.locate(&lower[0].0)[0];
	let is_start = |n: &Node| (0.0..1.0).contains(&(lattice.locate(n)[0] - start));
	let mut divide = |a: &Node, b: &Node| chart.divide(mesh, a, b);
	let mut result = vec![cut_open(lower, &upper, &copies, *turns, &is_start, &mut divide)?];
	result.extend(closed);
	Ok(result)
}

/// A straight line once around the surface that avoids all holes.
fn line_between(chart: &impl Chart, holes: &[Loop], mesh: &mut FaceMesh) -> Result<([i32; 2], Loop), Failure> {
	let scale = chart.scale();
	let gaps =
		[(0, 1.0), (1, scale)].map(|(i, scale)| widest_gap(holes.iter().map(|l| bounds(l.iter().map(|(n, _)| n.position()[i] / scale)))));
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
	let start = if axis == 0 { [0.0, at * scale] } else { [at, 0.0] };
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

/// Puts a ring of vertices closely around every pole.
///
/// An edge towards a pole follows the surface straight, wherever along its side
/// the pole appears in the plane. If other vertices lay between both ways,
/// triangles would overlap in space. So nothing but this ring may touch the pole.
fn enclose_poles(planar: &mut Planar, chart: &impl Chart, mesh: &mut FaceMesh) -> Result<(), Failure> {
	for pole in chart.poles() {
		let distance = |n: &Node| (n.position()[pole.axis] - pole.at).abs();
		let nearest = planar
			.cdt
			.vertices()
			.map(|v| distance(v.data()))
			.filter(|&d| d > 0.0)
			.fold(chart.segment(), f64::min);
		let place = pole.at + nearest * if pole.far { -0.5 } else { 0.5 };
		// Not below the ends of the side, where the boundary goes on.
		let inner = |v: &&spade::handles::VertexHandle<'_, Node, (), spade::CdtEdge<()>>| {
			let ends = v
				.out_edges()
				.filter(|e| e.is_constraint_edge() && !pole.contains(e.to().data()))
				.count();
			pole.contains(v.data()) && ends == 0
		};
		let below: Vec<(FixedVertexHandle, [f64; 2])> = planar
			.cdt
			.vertices()
			.filter(|v| inner(&v))
			.map(|v| (v.fix(), v.data().position()))
			.collect();
		for (near, mut base) in below {
			base[pole.axis] = place;
			let id = mesh.add_interior(chart.point(base));
			planar.insert(chart.node(id, base), Some(near))?;
		}
	}
	Ok(())
}

/// Inserts vertices until every triangle is close enough to the surface.
fn refine<C: Chart>(planar: &mut Planar, chart: &C, mesh: &mut FaceMesh) -> Result<(), Failure> {
	let mut vertices: Vec<C::Vertex> = planar.cdt.vertices().map(|v| chart.vertex(v.data().position())).collect();
	for round in 0..MAX_REFINEMENT_ROUNDS {
		let inside = planar.inside()?;
		let mut poor: Vec<([FixedVertexHandle; 3], Fit)> = Vec::new();
		for face in planar.cdt.inner_faces().filter(|f| inside[f.fix().index()]) {
			let corners = face.vertices();
			if chart
				.poles()
				.iter()
				.any(|p| corners.iter().filter(|v| p.contains(v.data())).count() == 2)
			{
				// Vanishes at the pole.
				continue;
			}
			let fit = chart.assess(corners.map(|v| v.data().position()), corners.map(|v| &vertices[v.index()]));
			let optional = matches!(fit, Fit::Skewed | Fit::SkewedAt(..));
			if !(matches!(fit, Fit::Fine) || optional && round >= MAX_OPTIONAL_ROUNDS) {
				poor.push((corners.map(|v| v.fix()), fit));
			}
		}
		let mut progress = false;
		let mut coarse_edges: BTreeSet<usize> = BTreeSet::new();
		for (corners, fit) in poor {
			let [a, b, c] = corners;
			// An earlier insertion may have replaced the triangle.
			let face = planar.cdt.get_edge_from_neighbors(a, b).and_then(|e| e.face().as_inner());
			if !face.is_some_and(|f| f.vertices().iter().any(|v| v.fix() == c)) {
				progress = true;
				continue;
			}
			let optional = matches!(fit, Fit::Skewed | Fit::SkewedAt(..));
			let place = match fit {
				Fit::Split(_, i, j) | Fit::SkewedAt(_, i, j) if planar.has_constraint(corners[i].index(), corners[j].index()) => {
					Err((i, j))
				}
				Fit::Split(base, ..) | Fit::SkewedAt(base, ..) => Ok(base),
				_ => place_vertex(planar, corners),
			};
			let base = match place {
				Ok(base) => base,
				Err(_) if optional => continue,
				Err((i, j)) => {
					// A boundary segment that is too long by itself needs more samples.
					let edges = planar.edges_at(corners[i].index(), corners[j].index()).unwrap_or_default();
					if edges.is_empty() {
						return Err(FaceError::RefinementLimit.into());
					}
					coarse_edges.extend(edges);
					continue;
				}
			};
			let place = planar.cdt.locate_with_hint(Point2::new(snap(base[0]), snap(base[1])), a);
			let free = match place {
				PositionInTriangulation::OnFace(_) => true,
				PositionInTriangulation::OnEdge(e) => !planar.cdt.is_constraint_edge(e.as_undirected()),
				_ => false,
			};
			// Next to a boundary segment or in the middle of three vertices in a row, a
			// vertex only makes flat triangles, which are skewed again.
			if optional && (!free || crowds_boundary(planar, place, base) || crowds_corner(planar, corners, base)) {
				continue;
			}
			if !free || mesh.interior.len() >= MAX_VERTICES {
				return Err(FaceError::RefinementLimit.into());
			}
			let id = mesh.add_interior(chart.point(base));
			let node = chart.node(id, base);
			planar.insert(node, Some(a))?;
			vertices.push(chart.vertex(node.position()));
			progress = true;
		}
		if !coarse_edges.is_empty() {
			return Err(Failure::Refine(coarse_edges.into_iter().collect(), FaceError::RefinementLimit));
		}
		if !progress {
			return Ok(());
		}
	}
	Err(FaceError::RefinementLimit.into())
}

/// Whether a position is much closer to a corner of the triangle than the corners
/// are to each other.
fn crowds_corner(planar: &Planar, corners: [FixedVertexHandle; 3], base: [f64; 2]) -> bool {
	let p = corners.map(|v| planar.cdt.vertex(v).data().position());
	let square = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
	let longest = square(p[0], p[1]).max(square(p[1], p[2])).max(square(p[2], p[0]));
	p.iter().any(|&q| square(q, base) < longest / 16.0)
}

/// Whether a position lies in the smallest circle around a boundary segment of
/// the triangle that contains it.
fn crowds_boundary(planar: &Planar, place: PositionInTriangulation, base: [f64; 2]) -> bool {
	let faces = match place {
		PositionInTriangulation::OnFace(f) => vec![planar.cdt.face(f)],
		PositionInTriangulation::OnEdge(e) => {
			let e = planar.cdt.directed_edge(e);
			[e.face().as_inner(), e.rev().face().as_inner()].into_iter().flatten().collect()
		}
		_ => return true,
	};
	faces
		.iter()
		.flat_map(spade::handles::FaceHandle::adjacent_edges)
		.filter(|e| e.is_constraint_edge())
		.any(|e| {
			let ([ax, ay], [bx, by]) = (e.from().data().position(), e.to().data().position());
			(ax - base[0]) * (bx - base[0]) + (ay - base[1]) * (by - base[1]) < 0.0
		})
}

/// The centre of the circumscribed circle if it lies inside the triangle, or
/// else the middle of the longest edge. Fails if that edge belongs to the boundary.
fn place_vertex(planar: &Planar, corners: [FixedVertexHandle; 3]) -> Result<[f64; 2], (usize, usize)> {
	let p = corners.map(|v| planar.cdt.vertex(v).data().position());
	let difference = |i: usize, j: usize| [p[j][0] - p[i][0], p[j][1] - p[i][1]];
	let square = |d: [f64; 2]| d[0] * d[0] + d[1] * d[1];
	// Edge `i` is opposite to corner `i`.
	let lengths = [0, 1, 2].map(|i| square(difference((i + 1) % 3, (i + 2) % 3)));
	let longest = (0..3).fold(0, |m, i| if lengths[i] > lengths[m] { i } else { m });
	let (from, to) = ((longest + 1) % 3, (longest + 2) % 3);
	if lengths[longest] * (1.0 + 1e-9) >= lengths[from] + lengths[to] {
		if planar.has_constraint(corners[from].index(), corners[to].index()) {
			return Err((from, to));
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
