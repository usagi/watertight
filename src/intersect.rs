//! Exact detection of triangles that meet anywhere but in shared vertices or edges.

use crate::{Mesh, Vec3, parallel};
use robust::{Coord, Coord3D, orient2d, orient3d};
use std::cmp::Ordering;

type Triangle = [Vec3; 3];

/// Whether two triangles of a mesh touch outside the vertices they share.
pub(crate) fn collide(mesh: &Mesh, s: [u32; 3], t: [u32; 3]) -> bool {
	let at = |v: u32| mesh.positions[v as usize];
	let shared = s.iter().filter(|v| t.contains(v)).count();
	let (a, b) = (s.map(at), t.map(at));
	match shared {
		0 => {
			let separate = |a: &Triangle, b: &Triangle| {
				let side = b.map(|p| side(a, p));
				side.iter().all(|&s| s > 0.0) || side.iter().all(|&s| s < 0.0)
			};
			let edges_hit = |a: &Triangle, b: &Triangle| (0..3).any(|i| segment_hits(a[i], a[(i + 1) % 3], b));
			!clearly_apart(&a, &b, &a, &b) && !separate(&a, &b) && !separate(&b, &a) && (edges_hit(&a, &b) || edges_hit(&b, &a))
		}
		1 => {
			// What both triangles have in common is convex and contains the shared
			// vertex. If it is more than that, it reaches one of the opposite edges.
			let opposite = |s: [u32; 3], t: [u32; 3], other: &Triangle| {
				let i = (0..3).find(|&i| t.contains(&s[i])).unwrap_or(0);
				let (p, q) = (at(s[(i + 1) % 3]), at(s[(i + 2) % 3]));
				!clearly_apart(&[p, q], other, &a, &b) && segment_hits(p, q, other)
			};
			opposite(s, t, &b) || opposite(t, s, &a)
		}
		2 => {
			// Only triangles folded flat onto each other share more than the edge.
			let i = (0..3).find(|&i| !t.contains(&s[i])).unwrap_or(0);
			let j = (0..3).find(|&j| !s.contains(&t[j])).unwrap_or(0);
			let (u, v) = (a[(i + 1) % 3], a[(i + 2) % 3]);
			side(&a, b[j]) == 0.0
				&& projection(&a).is_none_or(|axis| {
					let turn = |p: Vec3| orient2d(flat(u, axis), flat(v, axis), flat(p, axis));
					let (first, second) = (turn(a[i]), turn(b[j]));
					second == 0.0 || (first > 0.0) == (second > 0.0)
				})
		}
		_ => true,
	}
}

/// Quickly proves that two sets of points have disjoint convex hulls, in most
/// cases where they do. Only a shortcut: `false` means nothing.
///
/// Tries the directions in the planes of both triangles across their edges. Any
/// direction is valid, however inexact, as long as the gap exceeds the rounding
/// error of the projections.
fn clearly_apart(p: &[Vec3], q: &[Vec3], a: &Triangle, b: &Triangle) -> bool {
	let origin = a[0];
	let size = |v: Vec3| v.x.abs().max(v.y.abs()).max(v.z.abs());
	let scale = p.iter().chain(q).map(|&v| size(v)).fold(size(origin), f64::max);
	[a, b].into_iter().any(|t| {
		let normal = (t[1] - t[0]).cross(t[2] - t[0]);
		(0..3).any(|i| {
			let direction = normal.cross(t[(i + 1) % 3] - t[i]);
			let range = |points: &[Vec3]| {
				let along = points.iter().map(|&v| (v - origin).dot(direction));
				along.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| (low.min(x), high.max(x)))
			};
			let ((p0, p1), (q0, q1)) = (range(p), range(q));
			// Every projection is off by less than 24 units of 2⁻⁵³ · scale · size.
			let error = 1e-14 * scale * size(direction);
			p1 + error < q0 - error || q1 + error < p0 - error
		})
	})
}

fn side(t: &Triangle, p: Vec3) -> f64 {
	let c = |p: Vec3| Coord3D { x: p.x, y: p.y, z: p.z };
	orient3d(c(t[0]), c(t[1]), c(t[2]), c(p))
}

/// Drops one coordinate, which is exact.
fn flat(p: Vec3, axis: usize) -> Coord<f64> {
	match axis {
		0 => Coord { x: p.y, y: p.z },
		1 => Coord { x: p.z, y: p.x },
		_ => Coord { x: p.x, y: p.y },
	}
}

/// An axis along which the triangle keeps an area, unless it has none at all.
fn projection(t: &Triangle) -> Option<usize> {
	(0..3).find(|&axis| orient2d(flat(t[0], axis), flat(t[1], axis), flat(t[2], axis)) != 0.0)
}

/// Whether a segment and a triangle with an area have a point in common.
fn segment_hits(p: Vec3, q: Vec3, t: &Triangle) -> bool {
	let (from, to) = (side(t, p), side(t, q));
	if (from > 0.0 && to > 0.0) || (from < 0.0 && to < 0.0) {
		return false;
	}
	if from == 0.0 && to == 0.0 {
		let Some(axis) = projection(t) else { return false };
		return flat_segment_hits(flat(p, axis), flat(q, axis), t.map(|v| flat(v, axis)));
	}
	// The line crosses the plane once, inside if it passes all edges on the same side.
	let turns: [f64; 3] = std::array::from_fn(|i| side(&[p, q, t[i]], t[(i + 1) % 3]));
	turns.iter().all(|&s| s >= 0.0) || turns.iter().all(|&s| s <= 0.0)
}

fn flat_segment_hits(p: Coord<f64>, q: Coord<f64>, t: [Coord<f64>; 3]) -> bool {
	let contains = |p: Coord<f64>| {
		let turns: [f64; 3] = std::array::from_fn(|i| orient2d(t[i], t[(i + 1) % 3], p));
		turns.iter().all(|&s| s >= 0.0) || turns.iter().all(|&s| s <= 0.0)
	};
	contains(p) || contains(q) || (0..3).any(|i| flat_segments_meet(p, q, t[i], t[(i + 1) % 3]))
}

fn flat_segments_meet(p: Coord<f64>, q: Coord<f64>, a: Coord<f64>, b: Coord<f64>) -> bool {
	let sign = |x: f64| x.partial_cmp(&0.0).unwrap_or(Ordering::Equal);
	let [pa, pb, ap, aq] = [orient2d(p, q, a), orient2d(p, q, b), orient2d(a, b, p), orient2d(a, b, q)].map(sign);
	if pa != pb && ap != aq {
		return true;
	}
	let within = |r: Coord<f64>, s: Coord<f64>, p: Coord<f64>| {
		p.x >= r.x.min(s.x) && p.x <= r.x.max(s.x) && p.y >= r.y.min(s.y) && p.y <= r.y.max(s.y)
	};
	(pa.is_eq() && within(p, q, a)) || (pb.is_eq() && within(p, q, b)) || (ap.is_eq() && within(a, b, p)) || (aq.is_eq() && within(a, b, q))
}

/// An axis-aligned box.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Bounds {
	pub low: [f64; 3],
	pub high: [f64; 3],
}

impl Bounds {
	/// Overlaps nothing.
	pub const EMPTY: Self = Self {
		low: [f64::INFINITY; 3],
		high: [f64::NEG_INFINITY; 3],
	};

	pub fn of(t: &Triangle) -> Self {
		Self::of_points(t)
	}

	pub fn of_points(points: &[Vec3]) -> Self {
		let point = |p: &Vec3| Self {
			low: [p.x, p.y, p.z],
			high: [p.x, p.y, p.z],
		};
		points.iter().fold(Self::EMPTY, |b, p| b.union(&point(p)))
	}

	/// Grown by a distance on all sides.
	pub fn grown(&self, by: f64) -> Self {
		Self {
			low: self.low.map(|x| x - by),
			high: self.high.map(|x| x + by),
		}
	}

	pub fn union(&self, o: &Self) -> Self {
		Self {
			low: std::array::from_fn(|i| self.low[i].min(o.low[i])),
			high: std::array::from_fn(|i| self.high[i].max(o.high[i])),
		}
	}

	pub fn overlaps(&self, o: &Self) -> bool {
		(0..3).all(|i| self.low[i] <= o.high[i] && o.low[i] <= self.high[i])
	}

	/// The distance of a point, which is zero inside.
	fn distance(&self, p: Vec3) -> f64 {
		let p = [p.x, p.y, p.z];
		let away = |i: usize| (self.low[i] - p[i]).max(p[i] - self.high[i]).max(0.0);
		Vec3::new(away(0), away(1), away(2)).length()
	}

	fn middle(&self, axis: usize) -> f64 {
		self.low[axis] + self.high[axis]
	}
}

const LEAF: usize = 4;
/// Meshes with fewer triangles are not worth several threads.
const SMALL: usize = 10_000;
/// Into how many parts the search for pairs is divided.
const TASKS: usize = 512;

/// The number of a node, and which items it covers.
type Range = (usize, usize, usize);
type Pair = (Range, Range);

/// A balanced tree over `items`: the children of node `i` are `2 i + 1` and `2 i + 2`,
/// and every node covers one half of the items of its parent.
pub(crate) struct Tree {
	items: Vec<(u32, Bounds)>,
	nodes: Vec<Bounds>,
}

impl Tree {
	pub fn new(items: Vec<(u32, Bounds)>) -> Self {
		let mut depth = 0;
		while items.len() >> depth > LEAF {
			depth += 1;
		}
		let mut tree = Self {
			items,
			nodes: vec![Bounds::EMPTY; (2 << depth) - 1],
		};
		let end = tree.items.len();
		tree.build(0, 0, end);
		tree
	}

	/// Number of nodes.
	pub fn len(&self) -> usize {
		self.nodes.len()
	}

	/// The items of a node that covers this range.
	pub fn items(&self, start: usize, end: usize) -> impl Iterator<Item = u32> + '_ {
		self.items[start..end].iter().map(|(i, _)| *i)
	}

	/// Calls `visit` for every item whose box overlaps another one.
	pub fn query(&self, bounds: &Bounds, mut visit: impl FnMut(u32)) {
		self.query_boxes(bounds, |i, _| visit(i));
	}

	/// The same, but also passes the box of the item.
	pub fn query_boxes(&self, bounds: &Bounds, mut visit: impl FnMut(u32, &Bounds)) {
		// Every level leaves one node behind, and there are fewer levels than bits.
		let mut stack = [(0, 0, 0); usize::BITS as usize];
		stack[0].2 = self.items.len();
		let mut waiting = 1;
		while waiting > 0 {
			waiting -= 1;
			let (node, start, end) = stack[waiting];
			if !self.nodes[node].overlaps(bounds) {
				continue;
			}
			if self.is_leaf(node) {
				self.items[start..end]
					.iter()
					.filter(|(_, b)| b.overlaps(bounds))
					.for_each(|(i, b)| visit(*i, b));
			} else {
				let middle = start + (end - start) / 2;
				stack[waiting] = (2 * node + 2, middle, end);
				stack[waiting + 1] = (2 * node + 1, start, middle);
				waiting += 2;
			}
		}
	}

	/// Calls `visit` for items close to a point, until all others are farther away than
	/// what it last returned. That must not be more than before.
	pub fn nearest(&self, p: Vec3, mut visit: impl FnMut(u32) -> f64) {
		let mut limit = f64::INFINITY;
		let mut stack = vec![(self.nodes[0].distance(p), 0, 0, self.items.len())];
		while let Some((distance, node, start, end)) = stack.pop() {
			// Boxes at the same distance count, too. They may have an equal item.
			if distance > limit {
				continue;
			}
			if self.is_leaf(node) {
				for (i, b) in &self.items[start..end] {
					if b.distance(p) <= limit {
						limit = visit(*i);
					}
				}
				continue;
			}
			let middle = start + (end - start) / 2;
			let mut halves =
				[(2 * node + 1, start, middle), (2 * node + 2, middle, end)].map(|(n, s, e)| (self.nodes[n].distance(p), n, s, e));
			// The closer one comes first.
			if halves[0].0 <= halves[1].0 {
				halves.reverse();
			}
			stack.extend(halves);
		}
	}

	/// Changes the box of the item at a place, as counted by `items`.
	pub fn replace(&mut self, place: usize, bounds: &Bounds) {
		self.items[place].1 = *bounds;
		let (mut node, mut start, mut end) = (0, 0, self.items.len());
		while !self.is_leaf(node) {
			let middle = start + (end - start) / 2;
			(node, start, end) = if place < middle {
				(2 * node + 1, start, middle)
			} else {
				(2 * node + 2, middle, end)
			};
		}
		self.nodes[node] = self.items[start..end].iter().fold(Bounds::EMPTY, |b, (_, i)| b.union(i));
		while node > 0 {
			node = (node - 1) / 2;
			let bounds = self.nodes[2 * node + 1].union(&self.nodes[2 * node + 2]);
			if bounds == self.nodes[node] {
				break;
			}
			self.nodes[node] = bounds;
		}
	}

	pub fn is_leaf(&self, node: usize) -> bool {
		2 * node + 1 >= self.nodes.len()
	}

	fn build(&mut self, node: usize, start: usize, end: usize) {
		let items = &mut self.items[start..end];
		let bounds = items.iter().fold(Bounds::EMPTY, |b, (_, i)| b.union(i));
		self.nodes[node] = bounds;
		if 2 * node + 1 >= self.nodes.len() {
			return;
		}
		let size = |axis: usize| bounds.high[axis] - bounds.low[axis];
		let axis = (1..3).fold(0, |best, axis| if size(axis) > size(best) { axis } else { best });
		let half = items.len() / 2;
		// The index breaks ties, so the tree does not depend on the sorting algorithm.
		items.select_nth_unstable_by(half, |a, b| a.1.middle(axis).total_cmp(&b.1.middle(axis)).then(a.0.cmp(&b.0)));
		self.build(2 * node + 1, start, start + half);
		self.build(2 * node + 2, start + half, end);
	}

	/// Pairs of nodes, at least a certain number of them if possible, that together
	/// have all pairs of items with overlapping boxes.
	fn tasks(&self, count: usize) -> Vec<Pair> {
		let all = (0, 0, self.items.len());
		let mut tasks = vec![(all, all)];
		// All tasks are on the same level.
		while tasks.len() < count && tasks.first().is_some_and(|t| !self.is_leaf(t.0.0)) {
			tasks = tasks.into_iter().flat_map(|t| self.divided(t)).collect();
		}
		tasks
	}

	/// The pairs of children that overlap. Both nodes are on the same level.
	fn divided(&self, (a, b): Pair) -> impl DoubleEndedIterator<Item = Pair> {
		let halves = |(node, start, end): Range| {
			let middle = start + (end - start) / 2;
			[(2 * node + 1, start, middle), (2 * node + 2, middle, end)]
		};
		let ([a0, a1], [b0, b1]) = (halves(a), halves(b));
		let pairs = [(a1, b0), (a1, b1), (a0, b1), (a0, b0)];
		let overlap = |(a, b): &Pair| a.0 == b.0 || self.nodes[a.0].overlaps(&self.nodes[b.0]);
		pairs.into_iter().skip(usize::from(a.0 == b.0)).filter(overlap)
	}

	/// Calls `visit` for every pair of items with overlapping boxes, until it returns `false`.
	fn pairs(&self, task: Pair, mut visit: impl FnMut(u32, u32) -> bool) {
		let mut stack = vec![task];
		while let Some((a, b)) = stack.pop() {
			if !self.is_leaf(a.0) {
				stack.extend(self.divided((a, b)).rev());
				continue;
			}
			for (i, (s, first)) in self.items[a.1..a.2].iter().enumerate() {
				let skip = if a.0 == b.0 { i + 1 } else { 0 };
				for (t, second) in &self.items[b.1 + skip..b.2] {
					if first.overlaps(second) && !visit(*s, *t) {
						return;
					}
				}
			}
		}
	}
}

/// Finds up to `limit` pairs of triangles that touch outside their shared vertices.
///
/// All vertex indices must be valid.
pub(crate) fn self_intersections(mesh: &Mesh, limit: usize) -> Vec<[u32; 2]> {
	let items = mesh.triangles.iter().enumerate();
	let items = items
		.map(|(i, t)| (i as u32, Bounds::of(&t.map(|v| mesh.positions[v as usize]))))
		.collect();
	let mut found: Vec<[u32; 2]> = Vec::new();
	if limit > 0 {
		let tree = Tree::new(items);
		let search = |&task: &Pair| {
			let mut found = Vec::new();
			tree.pairs(task, |s, t| {
				if collide(mesh, mesh.triangles[s as usize], mesh.triangles[t as usize]) {
					found.push([s.min(t), s.max(t)]);
				}
				found.len() < limit
			});
			found
		};
		let tasks = tree.tasks(if mesh.triangles.len() < SMALL { 1 } else { TASKS });
		found = parallel::map(&tasks, 1, search).into_iter().flatten().take(limit).collect();
	}
	found.sort_unstable();
	found
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::collections::BTreeSet;

	type Point = [i64; 3];

	fn sub(a: Point, b: Point) -> Point {
		std::array::from_fn(|i| a[i] - b[i])
	}

	fn cross(a: Point, b: Point) -> Point {
		[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
	}

	/// Independent test in integers. The difference of two convex sets is convex,
	/// so disjoint sets are separated along the normal of one of its sides.
	fn disjoint(a: &[Point], b: &[Point]) -> bool {
		let edges = |t: &[Point]| -> Vec<Point> { (0..t.len()).map(|i| sub(t[(i + 1) % t.len()], t[i])).collect() };
		let (ea, eb) = (edges(a), edges(b));
		let all: Vec<Point> = ea.iter().chain(&eb).copied().collect();
		let mut axes: Vec<Point> = all.iter().flat_map(|&e| all.iter().map(move |&f| cross(e, f))).collect();
		let normals = axes.clone();
		axes.extend(normals.iter().flat_map(|&n| all.iter().map(move |&e| cross(n, e))));
		axes.extend(all);
		axes.iter().any(|axis| {
			let range = |t: &[Point]| {
				let along = t.iter().map(|p| (0..3).map(|i| p[i] * axis[i]).sum::<i64>());
				(along.clone().min(), along.max())
			};
			let ((a0, a1), (b0, b1)) = (range(a), range(b));
			a1 < b0 || b1 < a0
		})
	}

	fn has_area(t: &[Point]) -> bool {
		cross(sub(t[1], t[0]), sub(t[2], t[0])) != [0, 0, 0]
	}

	struct Random(u64);

	impl Random {
		fn point(&mut self, size: u64) -> Point {
			std::array::from_fn(|_| {
				self.0 = self
					.0
					.wrapping_mul(6_364_136_223_846_793_005)
					.wrapping_add(1_442_695_040_888_963_407);
				((self.0 >> 33) % size) as i64
			})
		}
	}

	/// Scaling by a power of two is exact, so every coincidence is kept.
	fn mesh(points: &[Point], triangles: &[[u32; 3]]) -> Mesh {
		let at = |p: &Point| Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64) * 0.125;
		Mesh {
			positions: points.iter().map(at).collect(),
			triangles: triangles.to_vec(),
		}
	}

	#[test]
	fn separate_triangles_agree_with_integer_arithmetic() {
		let mut random = Random(1);
		let mut counts = [0; 2];
		// The small grid is full of touching, parallel and coplanar triangles.
		for (size, rounds) in [(3, 60_000), (5, 60_000), (40, 30_000)] {
			for _ in 0..rounds {
				let p: [Point; 6] = std::array::from_fn(|_| random.point(size));
				if !has_area(&p[..3]) || !has_area(&p[3..]) {
					continue;
				}
				let expected = !disjoint(&p[..3], &p[3..]);
				let m = mesh(&p, &[[0, 1, 2], [3, 4, 5]]);
				assert_eq!(collide(&m, [0, 1, 2], [3, 4, 5]), expected, "{p:?}");
				assert_eq!(collide(&m, [4, 3, 5], [2, 1, 0]), expected, "{p:?}");
				assert_eq!(self_intersections(&m, 9).len(), usize::from(expected), "{p:?}");
				counts[usize::from(expected)] += 1;
			}
		}
		assert!(counts.iter().all(|&c| c > 10_000), "{counts:?}");
	}

	#[test]
	fn triangles_with_a_shared_vertex_agree_with_integer_arithmetic() {
		const N: i64 = 1000;
		let mut random = Random(2);
		let mut counts = [0; 2];
		for size in [3, 4, 9] {
			for _ in 0..60_000 {
				let p: [Point; 5] = std::array::from_fn(|_| random.point(size));
				let (a, b) = ([p[0], p[1], p[2]], [p[0], p[3], p[4]]);
				if !has_area(&a) || !has_area(&b) {
					continue;
				}
				// Cut the common corner off both triangles, far closer to it than any
				// other lattice point, and scale back up to integers.
				let cut = |t: [Point; 3]| {
					let towards = |q: Point| -> Point { std::array::from_fn(|i| t[0][i] * N + (q[i] - t[0][i])) };
					[towards(t[1]), t[1].map(|c| c * N), t[2].map(|c| c * N), towards(t[2])]
				};
				// Beyond the corner they meet if a truncated one meets the other whole one.
				let whole = |t: [Point; 3]| t.map(|p| p.map(|c| c * N));
				let expected = !disjoint(&cut(a), &whole(b)) || !disjoint(&whole(a), &cut(b));
				let m = mesh(&p, &[]);
				assert_eq!(collide(&m, [0, 1, 2], [0, 3, 4]), expected, "{p:?}");
				assert_eq!(collide(&m, [4, 0, 3], [1, 2, 0]), expected, "{p:?}");
				counts[usize::from(expected)] += 1;
			}
		}
		assert!(counts.iter().all(|&c| c > 10_000), "{counts:?}");
	}

	#[test]
	fn triangles_with_a_shared_edge_only_collide_when_folded_flat() {
		let cases = [
			// Opposite sides of the edge, flat and bent.
			([1, -2, 0], false),
			([1, -2, 1], false),
			// Bent sharply, but not flat.
			([1, 2, 1], false),
			// The same side of the edge.
			([1, 2, 0], true),
			([9, 1, 0], true),
			// On the line of the edge.
			([1, 0, 0], true),
		];
		for (p, expected) in cases {
			let m = mesh(&[[0, 0, 0], [3, 0, 0], [0, 3, 0], p], &[]);
			for t in [[1, 0, 3], [0, 3, 1], [3, 1, 0]] {
				assert_eq!(collide(&m, [0, 1, 2], t), expected, "{p:?}");
				assert_eq!(collide(&m, t, [2, 0, 1]), expected, "{p:?}");
			}
		}
		let m = mesh(&[[0, 0, 0], [3, 0, 0], [0, 3, 0]], &[]);
		assert!(collide(&m, [0, 1, 2], [2, 1, 0]));
	}

	#[test]
	fn the_tree_finds_every_overlapping_pair_once() {
		let mut random = Random(3);
		for count in [0, 1, 2, 4, 5, 9, 63, 300] {
			let boxes: Vec<(u32, Bounds)> = (0..count)
				.map(|i| {
					let (p, size) = (random.point(60), random.point(9));
					let low = p.map(|c| c as f64);
					(
						i,
						Bounds {
							low,
							high: std::array::from_fn(|k| low[k] + size[k] as f64),
						},
					)
				})
				.collect();
			let mut expected = BTreeSet::new();
			for (i, a) in &boxes {
				expected.extend(boxes.iter().filter(|(j, b)| i < j && a.overlaps(b)).map(|(j, _)| (*i, *j)));
			}
			let tree = Tree::new(boxes);
			let mut first = Vec::new();
			for tasks in [1, 5, 100] {
				let mut found = Vec::new();
				for task in tree.tasks(tasks) {
					tree.pairs(task, |a, b| {
						found.push((a.min(b), a.max(b)));
						true
					});
				}
				assert_eq!(found.len(), expected.len());
				assert_eq!(found.iter().copied().collect::<BTreeSet<_>>(), expected);
				// Dividing the search does not even change the order.
				if tasks == 1 {
					first = found;
				} else {
					assert_eq!(found, first);
				}
			}
		}
	}
}
