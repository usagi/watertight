//! Constrained triangulation in a parameter plane.

use crate::FaceError;
use crate::face::{FaceVertex, Failure};
use spade::handles::FixedVertexHandle;
use spade::{ConstrainedDelaunayTriangulation, HasPosition, Point2, PositionInTriangulation, Triangulation};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::f64::consts::TAU;

/// A vertex in parameter space. On a periodic surface the same vertex appears
/// once per turn; the position is always derived in the same way, so equal
/// `base` and `turn` give equal bits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
	pub id: FaceVertex,
	pub base: [f64; 2],
	/// Whole turns in both directions. The first period is always 2π.
	pub turn: [i32; 2],
	/// Length of the second period, or zero if there is none.
	pub rise: f64,
}

impl Node {
	/// A node on a surface that is periodic in the first direction at most.
	pub fn new(id: FaceVertex, base: [f64; 2]) -> Self {
		Self {
			id,
			base,
			turn: [0; 2],
			rise: 0.0,
		}
	}

	/// Identifies one appearance of a vertex. The apex of a cone appears at many angles.
	pub fn key(&self) -> (FaceVertex, [i32; 2], [u64; 2]) {
		(self.id, self.turn, self.base.map(f64::to_bits))
	}

	pub fn position(&self) -> [f64; 2] {
		[
			snap(self.base[0] + f64::from(self.turn[0]) * TAU),
			snap(self.base[1] + f64::from(self.turn[1]) * self.rise),
		]
	}

	pub fn shifted(self, turns: [i32; 2]) -> Self {
		Self {
			turn: [self.turn[0] + turns[0], self.turn[1] + turns[1]],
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
pub(crate) fn snap(x: f64) -> f64 {
	if x.abs() < 1e-30 { 0.0 } else { x }
}

/// A closed loop; the edge belongs to the segment towards the next node.
pub(crate) type Loop = Vec<(Node, Option<usize>)>;

/// A constrained triangulation that knows how often its regions are enclosed.
#[derive(Default)]
pub(crate) struct Planar {
	pub cdt: ConstrainedDelaunayTriangulation<Node>,
	/// For a constraint between vertices `a < b`: how often loops run from `a`
	/// to `b` minus how often they run back, and the edges it came from.
	constraints: BTreeMap<(usize, usize), (i32, Vec<usize>)>,
	handles: BTreeMap<(FaceVertex, [i32; 2], [u64; 2]), FixedVertexHandle>,
}

impl Planar {
	/// Inserts a node, searching its place from the vertex `near`.
	pub fn insert(&mut self, node: Node, near: Option<FixedVertexHandle>) -> Result<FixedVertexHandle, Failure> {
		if let Some(&v) = self.handles.get(&node.key()) {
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
		self.handles.insert(node.key(), v);
		Ok(v)
	}

	/// Inserts the nodes of a chain from coarse to fine. Inserting them in order
	/// would grow huge fans, in which every further search takes linear time.
	pub fn insert_loop(&mut self, l: &Loop) -> Result<(), Failure> {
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

	pub fn constrain_loop(&mut self, l: &Loop) -> Result<(), Failure> {
		(0..l.len()).try_for_each(|i| self.constrain(&l[i].0, &l[(i + 1) % l.len()].0, l[i].1))
	}

	pub fn find(&self, node: &Node) -> Result<FixedVertexHandle, Failure> {
		self.handles.get(&node.key()).copied().ok_or(FaceError::Degenerate.into())
	}

	pub fn is_constraint(&self, a: &Node, b: &Node) -> bool {
		let (Ok(a), Ok(b)) = (self.find(a), self.find(b)) else {
			return false;
		};
		self.constraints.contains_key(&key(a.index(), b.index()).0)
	}

	pub fn constrain(&mut self, a: &Node, b: &Node, edge: Option<usize>) -> Result<(), Failure> {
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

	/// How often every region is enclosed, relative to the outer face.
	pub fn levels(&self) -> Vec<i32> {
		let mut levels: Vec<Option<i32>> = vec![None; self.cdt.num_all_faces()];
		levels[self.cdt.outer_face().fix().index()] = Some(0);
		// Every queued edge has a visited region on its right. Hull edges have the
		// outer face on their left, so they are reversed.
		let mut queue: Vec<_> = self.cdt.convex_hull().map(|e| e.rev().fix()).collect();
		while let Some(edge) = queue.pop() {
			let edge = self.cdt.directed_edge(edge);
			let next = edge.face().fix().index();
			if levels[next].is_some() {
				continue;
			}
			// Loops keep their region on the left.
			let (pair, sign) = key(edge.from().index(), edge.to().index());
			let step = self.constraints.get(&pair).map_or(0, |(net, _)| net * sign);
			levels[next] = levels[edge.rev().face().fix().index()].map(|w| w + step);
			if let Some(face) = edge.face().as_inner() {
				queue.extend(face.adjacent_edges().map(|e| e.rev().fix()));
			}
		}
		levels.into_iter().map(|l| l.unwrap_or(0)).collect()
	}

	/// Marks the triangles that are enclosed exactly once.
	pub fn inside(&self) -> Result<Vec<bool>, Failure> {
		let levels = self.levels();
		if levels.iter().any(|w| !(0..=1).contains(w)) {
			return Err(FaceError::OverlappingLoops.into());
		}
		Ok(levels.into_iter().map(|w| w == 1).collect())
	}

	/// The B-rep edges behind a constraint, or `None` if there is no constraint.
	pub fn edges_at(&self, a: usize, b: usize) -> Option<&[usize]> {
		self.constraints.get(&key(a, b).0).map(|(_, edges)| edges.as_slice())
	}

	pub fn has_constraint(&self, a: usize, b: usize) -> bool {
		self.constraints.contains_key(&key(a, b).0)
	}

	/// Shortest way from the lower (owner 0) to the upper (owner 1) boundary
	/// along triangulation edges that lie inside the band.
	pub fn shortest_path(&self, nodes: &BTreeMap<usize, (usize, Node)>, is_start: &dyn Fn(&Node) -> bool) -> Option<Vec<Node>> {
		let handles: BTreeMap<usize, FixedVertexHandle> = self.cdt.vertices().map(|v| (v.index(), v.fix())).collect();
		let mut best: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
		let mut queue = BinaryHeap::new();
		for (&v, (owner, node)) in nodes {
			if *owner == 0 && is_start(node) {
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
pub(crate) fn key(a: usize, b: usize) -> ((usize, usize), i32) {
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
