//! Triangulation of one face from fixed boundary samples.
//!
//! A pure function of its input: it never moves, adds or removes a boundary
//! vertex, so faces can be processed in any order, or concurrently.

use crate::FaceError;
use crate::edge::max_turn;
use crate::math::{Vec3, atan2, cos, sin};
use crate::surface::Surface;
use crate::tessellate::Options;
use robust::{Coord, orient2d};
use spade::handles::FixedVertexHandle;
use spade::{ConstrainedDelaunayTriangulation, HasPosition, Point2, PositionInTriangulation, Triangulation};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::f64::consts::{PI, TAU};

const MAX_REFINEMENT_ROUNDS: usize = 64;
/// A boundary segment that turns farther than this cannot be unrolled safely.
const MAX_UNROLL: f64 = 0.7 * PI;

/// A vertex of the triangulated face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FaceVertex {
	/// Global index of a boundary vertex.
	Boundary(u32),
	/// Index into [`FaceMesh::interior`].
	Interior(u32),
}

/// A boundary sample and the edge that leads to the next one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundaryPoint {
	pub id: u32,
	pub position: Vec3,
	pub edge: usize,
}

#[derive(Debug, Default)]
pub(crate) struct FaceMesh {
	pub interior: Vec<Vec3>,
	pub triangles: Vec<[FaceVertex; 3]>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Failure {
	/// Finer sampling of these edges may resolve the problem.
	Refine(Vec<usize>, FaceError),
	Fatal(FaceError),
}

impl From<FaceError> for Failure {
	fn from(e: FaceError) -> Self {
		Self::Fatal(e)
	}
}

/// A vertex in parameter space. On a periodic surface the same vertex appears
/// once per turn; the position is always derived in the same way, so equal
/// `base` and `turn` give equal bits.
#[derive(Clone, Copy, Debug)]
struct Node {
	id: FaceVertex,
	base: [f64; 2],
	turn: i32,
}

impl Node {
	fn position(&self) -> [f64; 2] {
		[snap(self.base[0] + f64::from(self.turn) * TAU), snap(self.base[1])]
	}

	fn shifted(self, turns: i32) -> Self {
		Self {
			turn: self.turn + turns,
			..self
		}
	}
}

impl HasPosition for Node {
	type Scalar = f64;
	fn position(&self) -> Point2<f64> {
		let [x, y] = Node::position(self);
		Point2::new(x, y)
	}
}

/// Coordinates are of order one. Anything below this is noise, and would
/// underflow inside the exact predicates.
fn snap(x: f64) -> f64 {
	if x.abs() < 1e-30 { 0.0 } else { x }
}

/// A closed loop; the edge belongs to the segment towards the next node.
type Loop = Vec<(Node, Option<usize>)>;

/// Maps between space and normalized parameters.
enum Chart {
	Planar,
	Cylindrical {
		surface: crate::Cylinder,
		v_min: f64,
		/// Parameter units per unit of length along the axis.
		v_scale: f64,
		/// Largest turn between two connected vertices.
		max_turn: f64,
	},
}

pub(crate) fn triangulate(surface: &Surface, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	for p in loops.iter().flatten() {
		let distance = surface.distance(p.position);
		if distance.is_nan() || distance > options.input_tolerance {
			return Err(FaceError::BoundaryOffSurface { edge: p.edge, distance }.into());
		}
	}
	let (chart, loops) = unroll(surface, loops, options)?;
	let mut mesh = FaceMesh::default();
	let loops = arrange(&chart, loops, &mut mesh)?;
	let mut planar = Planar::default();
	for l in &loops {
		planar.insert_loop(l)?;
	}
	for l in &loops {
		planar.constrain_loop(l)?;
	}
	if let Chart::Cylindrical { max_turn, .. } = chart {
		planar.refine(&chart, max_turn, &mut mesh)?;
	}
	let inside = planar.inside()?;
	for face in planar.cdt.inner_faces() {
		if inside[face.fix().index()] {
			mesh.triangles.push(face.vertices().map(|v| v.data().id));
		}
	}
	if mesh.triangles.is_empty() {
		Err(FaceError::Degenerate.into())
	} else {
		Ok(mesh)
	}
}

/// Moves the boundary into parameter space.
fn unroll(surface: &Surface, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<(Chart, Vec<Loop>), Failure> {
	let bounds = |values: &mut dyn Iterator<Item = f64>| values.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
	match surface {
		Surface::Plane(s) => {
			let local: Vec<Vec<Vec3>> = loops
				.iter()
				.map(|l| l.iter().map(|p| s.frame.to_local(p.position)).collect())
				.collect();
			let (x_min, x_max) = bounds(&mut local.iter().flatten().map(|p| p.x));
			let (y_min, y_max) = bounds(&mut local.iter().flatten().map(|p| p.y));
			let size = (x_max - x_min).max(y_max - y_min);
			if size <= 0.0 {
				return Err(FaceError::Degenerate.into());
			}
			let nodes = loops.iter().zip(&local).map(|(l, local)| {
				let nodes = l.iter().zip(local).map(|(p, q)| {
					let base = [(q.x - x_min) / size, (q.y - y_min) / size];
					(
						Node {
							id: FaceVertex::Boundary(p.id),
							base,
							turn: 0,
						},
						Some(p.edge),
					)
				});
				nodes.collect()
			});
			Ok((Chart::Planar, nodes.collect()))
		}
		Surface::Cylinder(s) => {
			let local = |p: &BoundaryPoint| s.frame.to_local(p.position);
			let (v_min, v_max) = bounds(&mut loops.iter().flatten().map(|p| local(p).z));
			let height = v_max - v_min;
			if height <= 0.0 {
				return Err(FaceError::Degenerate.into());
			}
			let max_turn = max_turn(s.radius, options);
			// Rulings are straight, so only turning costs accuracy. Compressing the
			// axis makes the Delaunay criterion prefer triangles along rulings.
			let v_scale = (1.0 / s.radius).min(max_turn / height);
			let nodes = loops.iter().map(|l| {
				let nodes = l.iter().map(|p| {
					let q = local(p);
					let base = [atan2(q.y + 0.0, q.x + 0.0), (q.z - v_min) * v_scale];
					(
						Node {
							id: FaceVertex::Boundary(p.id),
							base,
							turn: 0,
						},
						Some(p.edge),
					)
				});
				unwrap_turns(nodes.collect())
			});
			let nodes = nodes.collect::<Result<_, _>>()?;
			Ok((
				Chart::Cylindrical {
					surface: *s,
					v_min,
					v_scale,
					max_turn,
				},
				nodes,
			))
		}
	}
}

/// Assigns turns so that consecutive nodes are neighbours.
fn unwrap_turns(mut nodes: Loop) -> Result<Loop, Failure> {
	for i in 1..nodes.len() {
		nodes[i].0.turn = nodes[i - 1].0.turn;
		let step = Node::position(&nodes[i].0)[0] - Node::position(&nodes[i - 1].0)[0];
		nodes[i].0.turn += wrap(step, nodes[i - 1].1)?;
	}
	Ok(nodes)
}

/// Turns to add to the end of a step so that it becomes the short way round.
fn wrap(step: f64, edge: Option<usize>) -> Result<i32, Failure> {
	let turn = i32::from(step < -PI) - i32::from(step > PI);
	if (step + f64::from(turn) * TAU).abs() > MAX_UNROLL {
		return Err(Failure::Refine(edge.into_iter().collect(), FaceError::IntersectingBoundary));
	}
	Ok(turn)
}

/// Number of turns a loop makes around a periodic surface.
fn winding(l: &Loop) -> Result<i32, Failure> {
	let (last, edge) = l[l.len() - 1];
	let first = l[0].0;
	let step = Node { turn: last.turn, ..first }.position()[0] - Node::position(&last)[0];
	Ok(last.turn + wrap(step, edge)? - first.turn)
}

/// Turns the loops into one outer boundary with holes inside it.
fn arrange(chart: &Chart, loops: Vec<Loop>, mesh: &mut FaceMesh) -> Result<Vec<Loop>, Failure> {
	let mut around = Vec::new();
	let mut outer = Vec::new();
	let mut holes = Vec::new();
	for l in loops {
		let turns = if matches!(chart, Chart::Planar) { 0 } else { winding(&l)? };
		if turns != 0 {
			around.push((turns, l));
		} else if signed_area(&l) > 0.0 {
			outer.push(l);
		} else {
			holes.push(l);
		}
	}
	let boundary = if around.is_empty() {
		if outer.len() != 1 {
			return Err(FaceError::OuterLoopCount(outer.len()).into());
		}
		outer.remove(0)
	} else {
		around.sort_by_key(|(turns, _)| Reverse(*turns));
		let [(1, lower), (-1, upper)] = around.as_slice() else {
			return Err(FaceError::InconsistentWinding.into());
		};
		if !outer.is_empty() {
			return Err(FaceError::OuterLoopCount(outer.len()).into());
		}
		cut_open(chart, lower, upper, &holes, mesh)?
	};
	let reach = if matches!(chart, Chart::Planar) { 0 } else { 4 };
	let mut result = vec![boundary];
	for hole in holes {
		let placed = (-reach..=reach)
			.map(|turns| hole.iter().map(|&(n, e)| (n.shifted(turns), e)).collect::<Loop>())
			.find(|hole| hole.iter().any(|(n, _)| strictly_inside(Node::position(n), &result[0])));
		let Some(placed) = placed else {
			// Coarse chords of a narrow gap can put the hole outside its boundary.
			let edges: BTreeSet<usize> = hole.iter().chain(&result[0]).filter_map(|(_, edge)| *edge).collect();
			return Err(Failure::Refine(edges.into_iter().collect(), FaceError::LoopOutside));
		};
		result.push(placed);
	}
	Ok(result)
}

fn signed_area(l: &Loop) -> f64 {
	let [ox, oy] = Node::position(&l[0].0);
	(1..l.len().saturating_sub(1))
		.map(|i| {
			let ([ax, ay], [bx, by]) = (Node::position(&l[i].0), Node::position(&l[i + 1].0));
			(ax - ox) * (by - oy) - (ay - oy) * (bx - ox)
		})
		.sum()
}

/// Exact point-in-polygon test. Points on the boundary count as outside.
fn strictly_inside(p: [f64; 2], polygon: &Loop) -> bool {
	let mut turns = 0;
	for (i, (a, _)) in polygon.iter().enumerate() {
		let (a, b) = (Node::position(a), Node::position(&polygon[(i + 1) % polygon.len()].0));
		let side = orient2d(Coord { x: a[0], y: a[1] }, Coord { x: b[0], y: b[1] }, Coord { x: p[0], y: p[1] });
		let within = |k: usize| p[k] >= a[k].min(b[k]) && p[k] <= a[k].max(b[k]);
		if side == 0.0 && within(0) && within(1) {
			return false;
		}
		if a[1] <= p[1] && b[1] > p[1] && side > 0.0 {
			turns += 1;
		} else if a[1] > p[1] && b[1] <= p[1] && side < 0.0 {
			turns -= 1;
		}
	}
	turns != 0
}

/// Cuts a band around the cylinder along existing vertices, so that it becomes
/// a single polygon one turn wide.
///
/// The cut follows edges of a triangulation of several copies of the band, so
/// it cannot cross the boundary, even if holes are in the way.
fn cut_open(chart: &Chart, lower: &Loop, upper: &Loop, holes: &[Loop], mesh: &mut FaceMesh) -> Result<Loop, Failure> {
	const COPIES: std::ops::RangeInclusive<i32> = -2..=2;
	let mut band = Planar::default();
	let mut chains: Vec<(usize, Loop)> = Vec::new();
	for (owner, l) in [lower, upper].into_iter().chain(holes).enumerate() {
		let turns = [1, -1].get(owner).copied().unwrap_or(0);
		for copy in COPIES {
			let mut chain: Loop = l.iter().map(|&(n, e)| (n.shifted(copy), e)).collect();
			chain.push((l[0].0.shifted(copy + turns), None));
			chains.push((owner, chain));
		}
	}
	let mut nodes: BTreeMap<usize, (usize, Node)> = BTreeMap::new();
	// A flat rim is a single straight line here, and inserting into a triangulation
	// without any area takes linear time. One vertex of every chain avoids that.
	for (_, chain) in &chains {
		band.insert(chain[0].0, None)?;
	}
	for (owner, chain) in &chains {
		band.insert_loop(chain)?;
		for (node, _) in chain {
			nodes.insert(band.find(node)?.index(), (*owner, *node));
		}
	}
	for (_, chain) in &chains {
		for pair in chain.windows(2) {
			band.constrain(&pair[0].0, &pair[1].0, pair[0].1)?;
		}
	}
	let path = band.shortest_path(&nodes).ok_or(FaceError::NoCut)?;

	let Chart::Cylindrical { max_turn, .. } = chart else {
		return Err(FaceError::NoCut.into());
	};
	let mut cut: Vec<Node> = vec![path[0]];
	for pair in path.windows(2) {
		let ([ax, ay], [bx, by]) = (Node::position(&pair[0]), Node::position(&pair[1]));
		let pieces = if band.is_constraint(&pair[0], &pair[1]) {
			1.0
		} else {
			((bx - ax).abs() / max_turn * (1.0 - 1e-9)).ceil().max(1.0)
		};
		for i in 1..pieces as usize {
			let t = i as f64 / pieces;
			let base = [ax + (bx - ax) * t, ay + (by - ay) * t];
			cut.push(Node {
				id: mesh.add_interior(chart, base),
				base,
				turn: 0,
			});
		}
		cut.push(pair[1]);
	}

	let (first, last) = (cut[0], cut[cut.len() - 1]);
	let mut polygon = walk(lower, 1, first);
	polygon.extend(cut[..cut.len() - 1].iter().map(|n| (n.shifted(1), None)));
	polygon.extend(walk(upper, -1, last.shifted(1)));
	polygon.extend(cut[1..].iter().rev().map(|n| (*n, None)));
	Ok(polygon)
}

/// The nodes of a loop from `start` once around, without the closing node.
fn walk(l: &Loop, turns: i32, start: Node) -> Loop {
	let first = l.iter().position(|(n, _)| n.id == start.id).unwrap_or(0);
	let offset = start.turn - l[first].0.turn;
	(0..l.len())
		.map(|i| {
			let index = first + i;
			let (node, edge) = l[index % l.len()];
			(node.shifted(offset + if index < l.len() { 0 } else { turns }), edge)
		})
		.collect()
}

impl FaceMesh {
	fn add_interior(&mut self, chart: &Chart, [x, y]: [f64; 2]) -> FaceVertex {
		if let Chart::Cylindrical {
			surface, v_min, v_scale, ..
		} = chart
		{
			let local = Vec3::new(surface.radius * cos(x), surface.radius * sin(x), y / v_scale + v_min);
			self.interior.push(surface.frame.to_world(local).canonical());
		}
		FaceVertex::Interior(self.interior.len() as u32 - 1)
	}
}

/// A constrained triangulation that knows how often its regions are enclosed.
#[derive(Default)]
struct Planar {
	cdt: ConstrainedDelaunayTriangulation<Node>,
	/// For a constraint between vertices `a < b`: how often loops run from `a`
	/// to `b` minus how often they run back, and the edges it came from.
	constraints: BTreeMap<(usize, usize), (i32, Vec<usize>)>,
	handles: BTreeMap<(FaceVertex, i32), FixedVertexHandle>,
}

impl Planar {
	/// Inserts a node, searching its place from the vertex `near`.
	fn insert(&mut self, node: Node, near: Option<FixedVertexHandle>) -> Result<FixedVertexHandle, Failure> {
		if let Some(&v) = self.handles.get(&(node.id, node.turn)) {
			return Ok(v);
		}
		let position = HasPosition::position(&node);
		let place = match near {
			Some(v) => self.cdt.locate_with_hint(position, v),
			None => self.cdt.locate(position),
		};
		if let PositionInTriangulation::OnVertex(_) = place {
			return Err(FaceError::CoincidentVertices.into());
		}
		let inserted = match near {
			Some(v) => self.cdt.insert_with_hint(node, v),
			None => self.cdt.insert(node),
		};
		let v = inserted.map_err(|_| FaceError::Degenerate)?;
		self.handles.insert((node.id, node.turn), v);
		Ok(v)
	}

	/// Inserts the nodes of a chain from coarse to fine. Inserting them in order
	/// would grow huge fans, in which every further search takes linear time.
	fn insert_loop(&mut self, l: &Loop) -> Result<(), Failure> {
		let mut handles: Vec<Option<FixedVertexHandle>> = vec![None; l.len()];
		let mut stride = l.len().next_power_of_two();
		while stride > 0 {
			for i in (0..l.len()).step_by(stride) {
				if handles[i].is_none() {
					let near = i.checked_sub(stride).and_then(|j| handles[j]);
					handles[i] = Some(self.insert(l[i].0, near)?);
				}
			}
			stride /= 2;
		}
		Ok(())
	}

	fn constrain_loop(&mut self, l: &Loop) -> Result<(), Failure> {
		(0..l.len()).try_for_each(|i| self.constrain(&l[i].0, &l[(i + 1) % l.len()].0, l[i].1))
	}

	fn find(&self, node: &Node) -> Result<FixedVertexHandle, Failure> {
		self.handles.get(&(node.id, node.turn)).copied().ok_or(FaceError::Degenerate.into())
	}

	fn is_constraint(&self, a: &Node, b: &Node) -> bool {
		let (Ok(a), Ok(b)) = (self.find(a), self.find(b)) else {
			return false;
		};
		self.constraints.contains_key(&key(a.index(), b.index()).0)
	}

	fn constrain(&mut self, a: &Node, b: &Node, edge: Option<usize>) -> Result<(), Failure> {
		let (from, to) = (self.find(a)?, self.find(b)?);
		if from == to {
			return Err(FaceError::Degenerate.into());
		}
		if !self.cdt.can_add_constraint(from, to) {
			let crossed: Vec<_> = self
				.cdt
				.get_conflicting_edges_between_vertices(from, to)
				.map(|e| key(e.from().index(), e.to().index()).0)
				.collect();
			let mut edges: BTreeSet<usize> = edge.into_iter().collect();
			for pair in crossed {
				edges.extend(self.constraints.get(&pair).iter().flat_map(|(_, edges)| edges));
			}
			return Err(Failure::Refine(edges.into_iter().collect(), FaceError::IntersectingBoundary));
		}
		self.cdt.add_constraint(from, to);
		// A constraint through a third vertex is split there, which would leave
		// that vertex in the middle of a boundary segment of the neighbour.
		if self.cdt.get_edge_from_neighbors(from, to).is_none() {
			return Err(Failure::Refine(edge.into_iter().collect(), FaceError::IntersectingBoundary));
		}
		let (pair, sign) = key(from.index(), to.index());
		let entry = self.constraints.entry(pair).or_default();
		entry.0 += sign;
		entry.1.extend(edge);
		Ok(())
	}

	/// Marks the triangles that are enclosed exactly once.
	fn inside(&self) -> Result<Vec<bool>, Failure> {
		let mut enclosed: Vec<Option<i32>> = vec![None; self.cdt.num_all_faces()];
		enclosed[self.cdt.outer_face().fix().index()] = Some(0);
		// Every queued edge has a visited region on its right. Hull edges have the
		// outer face on their left, so they are reversed.
		let mut queue: Vec<_> = self.cdt.convex_hull().map(|e| e.rev().fix()).collect();
		while let Some(edge) = queue.pop() {
			let edge = self.cdt.directed_edge(edge);
			let next = edge.face().fix().index();
			if enclosed[next].is_some() {
				continue;
			}
			// Loops keep their region on the left.
			let (pair, sign) = key(edge.from().index(), edge.to().index());
			let step = self.constraints.get(&pair).map_or(0, |(net, _)| net * sign);
			enclosed[next] = enclosed[edge.rev().face().fix().index()].map(|w| w + step);
			if let Some(face) = edge.face().as_inner() {
				queue.extend(face.adjacent_edges().map(|e| e.rev().fix()));
			}
		}
		if enclosed.iter().flatten().any(|w| !(0..=1).contains(w)) {
			return Err(FaceError::OverlappingLoops.into());
		}
		Ok(enclosed.into_iter().map(|w| w == Some(1)).collect())
	}

	/// Splits inner edges that turn too far around the axis.
	fn refine(&mut self, chart: &Chart, max_turn: f64, mesh: &mut FaceMesh) -> Result<(), Failure> {
		let limit = max_turn * (1.0 + 1e-9);
		for _ in 0..MAX_REFINEMENT_ROUNDS {
			let inside = self.inside()?;
			let mut long: BTreeMap<(usize, usize), [f64; 2]> = BTreeMap::new();
			for face in self.cdt.inner_faces().filter(|f| inside[f.fix().index()]) {
				for edge in face.adjacent_edges() {
					let (a, b) = (Node::position(edge.from().data()), Node::position(edge.to().data()));
					let pair = key(edge.from().index(), edge.to().index()).0;
					if (b[0] - a[0]).abs() > limit && !self.constraints.contains_key(&pair) {
						long.insert(pair, [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
					}
				}
			}
			if long.is_empty() {
				return Ok(());
			}
			let mut progress = false;
			for ((near, _), base) in long {
				let near = FixedVertexHandle::from_index(near);
				let free = match self.cdt.locate_with_hint(Point2::new(snap(base[0]), snap(base[1])), near) {
					PositionInTriangulation::OnFace(_) => true,
					PositionInTriangulation::OnEdge(e) => !self.cdt.is_constraint_edge(e.as_undirected()),
					_ => false,
				};
				if free {
					self.insert(
						Node {
							id: mesh.add_interior(chart, base),
							base,
							turn: 0,
						},
						Some(near),
					)?;
					progress = true;
				}
			}
			if !progress {
				break;
			}
		}
		Err(FaceError::RefinementLimit.into())
	}

	/// Shortest way from the lower (owner 0) to the upper (owner 1) boundary
	/// along triangulation edges that lie inside the band.
	fn shortest_path(&self, nodes: &BTreeMap<usize, (usize, Node)>) -> Option<Vec<Node>> {
		let handles: BTreeMap<usize, FixedVertexHandle> = self.cdt.vertices().map(|v| (v.index(), v.fix())).collect();
		let mut best: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
		let mut queue = BinaryHeap::new();
		for (&v, (owner, node)) in nodes {
			// Start in the middle copy, away from the open ends of the band.
			if *owner == 0 && (-PI..PI).contains(&Node::position(node)[0]) {
				best.insert(v, (0.0, v));
				queue.push(Reverse((Length(0.0), v)));
			}
		}
		while let Some(Reverse((Length(length), v))) = queue.pop() {
			if length > best[&v].0 {
				continue;
			}
			let (owner, node) = nodes[&v];
			if owner == 1 {
				let mut path = vec![node];
				let mut at = v;
				while best[&at].1 != at {
					at = best[&at].1;
					path.push(nodes[&at].1);
				}
				path.reverse();
				return Some(path);
			}
			for edge in self.cdt.vertex(handles[&v]).out_edges() {
				let next = edge.to().index();
				let (next_owner, next_node) = nodes[&next];
				let constraint = self.constraints.contains_key(&key(v, next).0);
				// Between vertices of one hole an edge may run through the hole.
				if next_owner == 0 || (next_owner == owner && !constraint) {
					continue;
				}
				let ([ax, ay], [bx, by]) = (Node::position(&node), Node::position(&next_node));
				let total = length + ((bx - ax) * (bx - ax) + (by - ay) * (by - ay)).sqrt();
				if best.get(&next).is_none_or(|(old, _)| total < *old) {
					best.insert(next, (total, v));
					queue.push(Reverse((Length(total), next)));
				}
			}
		}
		None
	}
}

/// Unordered key of a vertex pair, and the sign of its direction.
fn key(a: usize, b: usize) -> ((usize, usize), i32) {
	if a < b { ((a, b), 1) } else { ((b, a), -1) }
}

#[derive(Clone, Copy)]
struct Length(f64);

impl PartialEq for Length {
	fn eq(&self, other: &Self) -> bool {
		self.cmp(other).is_eq()
	}
}
impl Eq for Length {}
impl PartialOrd for Length {
	fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
		Some(self.cmp(other))
	}
}
impl Ord for Length {
	fn cmp(&self, other: &Self) -> std::cmp::Ordering {
		self.0.total_cmp(&other.0)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{Cylinder, Frame};

	#[test]
	fn inner_edges_are_refined_and_the_boundary_is_kept() {
		let frame = Frame::new(Vec3::default(), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
		let surface = Surface::Cylinder(Cylinder::new(frame, 1.0).unwrap());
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
		let options = Options::new(0.1);
		let (chart, unrolled) = unroll(&surface, &loops, &options).unwrap();
		let mut mesh = FaceMesh::default();
		let loops = arrange(&chart, unrolled, &mut mesh).unwrap();
		let mut planar = Planar::default();
		for l in &loops {
			planar.insert_loop(l).unwrap();
			planar.constrain_loop(l).unwrap();
		}
		// Stricter than the boundary samples, so that inner edges must be split.
		let limit = 0.6 * TAU / 24.0;
		planar.refine(&chart, limit, &mut mesh).unwrap();
		assert_ne!(mesh.interior, []);
		assert!(mesh.interior.iter().all(|p| surface.distance(*p) < 1e-12));
		let inside = planar.inside().unwrap();
		let mut boundary = 0;
		for face in planar.cdt.inner_faces().filter(|f| inside[f.fix().index()]) {
			for edge in face.adjacent_edges() {
				let turn = (Node::position(edge.from().data())[0] - Node::position(edge.to().data())[0]).abs();
				let constraint = edge.is_constraint_edge();
				boundary += usize::from(constraint);
				assert!(constraint || turn <= limit * 1.001);
			}
		}
		// Both rims and both sides of the cut.
		assert_eq!(boundary, 50);
	}
}
