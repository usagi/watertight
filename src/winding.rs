//! The generalized winding number of any set of triangles, and segments through them.

use crate::Mesh;
use crate::intersect::{Bounds, Tree};
use crate::math::{Vec3, atan2, segment_distance};
use robust::{Coord, orient2d};
use std::f64::consts::PI;

/// A group of triangles is replaced by a single dipole beyond this many radii.
const FAR: f64 = 3.0;
/// Points closer to the plane of a triangle than this part of its distance are not
/// counted along a ray.
const TOUCHING: f64 = 1e-9;

pub(crate) type Triangle = [Vec3; 3];

/// What a group of triangles looks like from far away.
#[derive(Clone, Copy, Default)]
struct Moment {
	center: Vec3,
	/// Sum of the normals, each as long as the area.
	normal: Vec3,
	radius: f64,
}

/// How often a set of triangles surrounds a point. For a closed surface this is a
/// whole number; holes and other defects only blur it close to them.
pub(crate) struct Field {
	triangles: Vec<Triangle>,
	tree: Tree,
	moments: Vec<Moment>,
	closed: Option<Closed>,
}

/// The same triangles, closed by some more.
///
/// The winding number of a closed surface is the number of times that any ray leaves
/// it. The lids are all it takes to get from there to that of the original triangles,
/// and mostly there are few or none.
struct Closed {
	/// The original triangles, followed by the lids.
	triangles: Vec<Triangle>,
	tree: Tree,
	lids: Option<Box<Field>>,
}

impl Field {
	/// All indices must be valid.
	pub fn new(mesh: &Mesh, selection: impl Iterator<Item = [u32; 3]>) -> Self {
		Self::of(selection.map(|t| t.map(|v| mesh.positions[v as usize])).collect())
	}

	/// Takes longer to prepare, but `contains` is far quicker and more accurate.
	pub fn for_many_points(triangles: Vec<Triangle>) -> Self {
		let field = Self::of(triangles);
		Self {
			closed: Closed::new(&field.triangles),
			..field
		}
	}

	pub fn of(triangles: Vec<Triangle>) -> Self {
		let tree = tree(&triangles);
		let mut field = Self {
			triangles,
			moments: vec![Moment::default(); tree.len()],
			tree,
			closed: None,
		};
		field.summarize(0, 0, field.triangles.len());
		field
	}

	fn summarize(&mut self, node: usize, start: usize, end: usize) {
		let mut moment = Moment::default();
		let mut weight = 0.0;
		let group: Vec<Triangle> = self.tree.items(start, end).map(|i| self.triangles[i as usize]).collect();
		for [a, b, c] in &group {
			let normal = (*b - *a).cross(*c - *a) * 0.5;
			let area = normal.length();
			moment.normal = moment.normal + normal;
			moment.center = moment.center + (*a + *b + *c) * (area / 3.0);
			weight += area;
		}
		moment.center = if weight > 0.0 {
			moment.center * (1.0 / weight)
		} else {
			group.first().map_or(Vec3::default(), |t| t[0])
		};
		moment.radius = group.iter().flatten().map(|p| (*p - moment.center).length()).fold(0.0, f64::max);
		self.moments[node] = moment;
		if !self.tree.is_leaf(node) {
			let middle = start + (end - start) / 2;
			self.summarize(2 * node + 1, start, middle);
			self.summarize(2 * node + 2, middle, end);
		}
	}

	/// The winding number at a point.
	fn winding(&self, q: Vec3) -> f64 {
		let mut total = 0.0;
		let mut stack = vec![(0, 0, self.triangles.len())];
		while let Some((node, start, end)) = stack.pop() {
			let moment = &self.moments[node];
			let d = moment.center - q;
			let distance = d.length();
			if distance > FAR * moment.radius {
				if distance > 0.0 {
					total += moment.normal.dot(d) / (distance * distance * distance);
				}
			} else if self.tree.is_leaf(node) {
				total += self
					.tree
					.items(start, end)
					.map(|i| solid_angle(q, &self.triangles[i as usize]))
					.sum::<f64>();
			} else {
				let middle = start + (end - start) / 2;
				stack.push((2 * node + 2, middle, end));
				stack.push((2 * node + 1, start, middle));
			}
		}
		total / (4.0 * PI)
	}

	/// Whether a point is inside. Surfaces that are inside out count as well.
	pub fn contains(&self, q: Vec3) -> bool {
		let quick = self.closed.as_ref().and_then(|c| c.winding(q));
		quick.unwrap_or_else(|| self.winding(q)).abs() > 0.5
	}

	/// Where a segment passes through triangles, as sorted fractions of its length,
	/// and the numbers of the triangles.
	pub fn crossings(&self, a: Vec3, b: Vec3) -> Vec<(f64, u32)> {
		let mut found = Vec::new();
		self.tree.query(&Bounds::of_points(&[a, b]), |i| {
			if let Some(t) = crossing(a, b - a, &self.triangles[i as usize]) {
				found.push((t, i));
			}
		});
		found.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
		found
	}

	/// The direction in which a triangle faces, unless it has no area.
	pub fn normal(&self, triangle: u32) -> Option<Vec3> {
		let [a, b, c] = self.triangles[triangle as usize];
		let normal = (b - a).cross(c - a);
		let length = normal.length();
		(length > 0.0).then(|| normal * (1.0 / length))
	}

	/// The planes of the triangles that pass through a flat side, each of them once and
	/// with a point where it meets the plane of the side.
	pub fn planes_through(&self, side: &Triangle, smooth: f64) -> Vec<(Vec3, Vec3)> {
		let normal = (side[1] - side[0]).cross(side[2] - side[0]);
		let near = (side[1] - side[0]).length() * 1e-3;
		let mut planes: Vec<(Vec3, Vec3)> = Vec::new();
		self.tree.query(&Bounds::of(side), |i| {
			let t = &self.triangles[i as usize];
			let heights = t.map(|p| (p - side[0]).dot(normal));
			let crossed = [(0, 1), (1, 2), (2, 0)]
				.into_iter()
				.find(|&(j, k)| (heights[j] < 0.0) != (heights[k] < 0.0));
			let (Some((j, k)), Some(n)) = (crossed, self.normal(i)) else {
				return;
			};
			let point = t[j] + (t[k] - t[j]) * (heights[j] / (heights[j] - heights[k]));
			let is_new = |(p, m): &(Vec3, Vec3)| m.dot(n).abs() < smooth || (point - *p).dot(n).abs() > near;
			if planes.iter().all(is_new) {
				planes.push((point, n));
			}
		});
		planes
	}

	/// Calls `visit` for all triangles whose boxes overlap another one.
	pub fn visit(&self, bounds: &Bounds, visit: impl FnMut(u32)) {
		self.tree.query(bounds, visit);
	}

	/// Whether any triangle is within a distance of a point.
	pub fn is_near(&self, p: Vec3, distance: f64) -> bool {
		let mut found = false;
		self.tree.query(&Bounds::of_points(&[p]).grown(distance), |i| {
			found = found || self.is_near_triangle(p, distance, i);
		});
		found
	}

	fn is_near_triangle(&self, p: Vec3, distance: f64, triangle: u32) -> bool {
		let t = self.triangles[triangle as usize];
		let sides = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
		if sides.iter().any(|&(a, b)| segment_distance(p, a, b) <= distance) {
			return true;
		}
		self.normal(triangle)
			.is_some_and(|n| (p - t[0]).dot(n).abs() <= distance && sides.iter().all(|&(a, b)| (b - a).cross(p - a).dot(n) >= 0.0))
	}
}

impl Closed {
	/// Returns nothing if there would be so many lids that they are not worth it.
	fn new(triangles: &[Triangle]) -> Option<Self> {
		let lids = lids(triangles);
		if lids.len() > triangles.len() / 2 {
			return None;
		}
		let all = [triangles, &lids].concat();
		Some(Self {
			tree: tree(&all),
			triangles: all,
			lids: (!lids.is_empty()).then(|| Box::new(Field::of(lids))),
		})
	}

	/// The winding number of the original triangles, unless all rays that are tried
	/// pass too close to an edge.
	fn winding(&self, q: Vec3) -> Option<f64> {
		let count = (0..3).find_map(|axis| self.leaving(q, axis))?;
		Some(f64::from(count) - self.lids.as_ref().map_or(0.0, |f| f.winding(q)))
	}

	/// How often the ray from a point along an axis leaves the surface, minus how often
	/// it enters.
	fn leaving(&self, q: Vec3, axis: usize) -> Option<i32> {
		let mut ray = Bounds::of_points(&[q]);
		ray.high[axis] = f64::INFINITY;
		let from = along(q, axis);
		let mut count = Some(0);
		self.tree.query(&ray, |i| {
			if count.is_none() {
				return;
			}
			let t = &self.triangles[i as usize];
			let [a, b, c] = t.map(|p| along(p, axis));
			let turns = [orient2d(a.0, b.0, from.0), orient2d(b.0, c.0, from.0), orient2d(c.0, a.0, from.0)];
			if turns.iter().any(|&t| t > 0.0) && turns.iter().any(|&t| t < 0.0) {
				return;
			}
			if turns.contains(&0.0) {
				count = None;
				return;
			}
			// Where the ray meets the plane, as a mean of the corners.
			let sum = turns[0] + turns[1] + turns[2];
			let height = ((a.1 - from.1) * turns[1] + (b.1 - from.1) * turns[2] + (c.1 - from.1) * turns[0]) / sum;
			let reach = [a, b, c].iter().map(|p| (p.1 - from.1).abs()).fold(0.0, f64::max);
			if height.abs() > TOUCHING * reach {
				if height > 0.0 {
					count = count.map(|n| if sum > 0.0 { n + 1 } else { n - 1 });
				}
			} else {
				count = None;
			}
		});
		count
	}
}

fn tree(triangles: &[Triangle]) -> Tree {
	Tree::new(triangles.iter().enumerate().map(|(i, t)| (i as u32, Bounds::of(t))).collect())
}

/// Splits a point into its place across an axis and that along it.
fn along(p: Vec3, axis: usize) -> (Coord<f64>, f64) {
	match axis {
		0 => (Coord { x: p.y, y: p.z }, p.x),
		1 => (Coord { x: p.z, y: p.x }, p.y),
		_ => (Coord { x: p.x, y: p.y }, p.z),
	}
}

/// Triangles that close all holes, whatever their shape, for one simple loop of open
/// edges after the other. Where only the corners of neighbours do not match, these are tiny.
pub(crate) fn lids(triangles: &[Triangle]) -> Vec<Triangle> {
	let bits = |p: Vec3| {
		let p = p.canonical();
		[p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
	};
	let corners = triangles.iter().flatten().copied();
	let mut points: Vec<([u64; 3], Vec3)> = corners.map(|p| (bits(p), p)).collect();
	points.sort_unstable_by_key(|p| p.0);
	points.dedup_by_key(|p| p.0);
	let number = |p: Vec3| points.partition_point(|q| q.0 < bits(p));
	// Every edge from its lower to its higher end, and whether it is used that way.
	let mut edges: Vec<(usize, usize, i32)> = Vec::with_capacity(3 * triangles.len());
	for t in triangles {
		let t = t.map(number);
		let sides = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
		edges.extend(sides.map(|(a, b)| if a < b { (a, b, 1) } else { (b, a, -1) }));
	}
	edges.sort_unstable();
	// What is missing, in the direction in which the lids must use it. As many of these
	// lead to every point as away from it.
	let mut open: Vec<(usize, usize)> = Vec::new();
	for same in edges.chunk_by(|e, f| (e.0, e.1) == (f.0, f.1)) {
		let (a, b, _) = same[0];
		let uses: i32 = same.iter().map(|e| e.2).sum();
		if a != b {
			let missing = if uses > 0 { (b, a) } else { (a, b) };
			open.extend((0..uses.unsigned_abs()).map(|_| missing));
		}
	}
	open.sort_unstable();
	let mut next: Vec<usize> = (0..points.len()).map(|v| open.partition_point(|e| e.0 < v)).collect();
	// The place of every point on the path so far.
	let mut places: Vec<Option<usize>> = vec![None; points.len()];
	let mut lids = Vec::new();
	for start in 0..points.len() {
		let mut path = vec![start];
		places[start] = Some(0);
		while let Some(&(from, to)) = path.last().and_then(|&v| open.get(next[v]).filter(|e| e.0 == v)) {
			next[from] += 1;
			let Some(place) = places[to] else {
				places[to] = Some(path.len());
				path.push(to);
				continue;
			};
			// Halving the loop again and again keeps most of them small.
			let mut parts = vec![(place, path.len() - 1)];
			while let Some((first, last)) = parts.pop() {
				let middle = first + (last - first) / 2;
				if middle > first {
					lids.push([first, middle, last].map(|i| points[path[i]].1));
					parts.extend([(first, middle), (middle, last)]);
				}
			}
			for v in path.drain(place + 1..) {
				places[v] = None;
			}
		}
		places[start] = None;
	}
	lids
}

/// The part of the view from a point that a triangle covers, positive if its back is seen.
fn solid_angle(q: Vec3, t: &Triangle) -> f64 {
	let [a, b, c] = t.map(|p| p - q);
	let (la, lb, lc) = (a.length(), b.length(), c.length());
	let volume = a.dot(b.cross(c));
	let base = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
	if volume == 0.0 { 0.0 } else { 2.0 * atan2(volume, base) }
}

fn crossing(from: Vec3, along: Vec3, [a, b, c]: &Triangle) -> Option<f64> {
	let (u, v) = (*b - *a, *c - *a);
	let p = along.cross(v);
	let det = u.dot(p);
	if det == 0.0 {
		return None;
	}
	let s = from - *a;
	let q = s.cross(u);
	let (x, y, t) = (s.dot(p) / det, along.dot(q) / det, v.dot(q) / det);
	(x >= 0.0 && y >= 0.0 && x + y <= 1.0 && (0.0..=1.0).contains(&t)).then_some(t)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn cube() -> Mesh {
		let positions = (0..8)
			.map(|i| Vec3::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2)))
			.collect();
		let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
		Mesh {
			positions,
			triangles: quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect(),
		}
	}

	#[test]
	fn a_closed_surface_has_whole_winding_numbers() {
		let mesh = cube();
		let field = Field::new(&mesh, mesh.triangles.iter().copied());
		for i in -6..=16 {
			for j in [-0.3, 0.21, 0.77, 1.4] {
				let q = Vec3::new(f64::from(i) * 0.1 + 0.03, j, 0.4);
				let inside = (0.0..1.0).contains(&q.x) && (0.0..1.0).contains(&q.y);
				let expected = if inside { 1.0 } else { 0.0 };
				assert!((field.winding(q) - expected).abs() < 0.05, "{q:?}: {}", field.winding(q));
			}
		}
	}

	#[test]
	fn far_groups_are_replaced_accurately() {
		// A bumpy open sheet; the exact sum is the reference.
		let mut mesh = Mesh::default();
		for i in 0..40_u32 {
			for j in 0..40_u32 {
				mesh.positions
					.push(Vec3::new(f64::from(i), f64::from(j), f64::from((i * 7 + j * 3) % 5) * 0.3));
			}
		}
		for i in 0..39 {
			for j in 0..39 {
				let k = i * 40 + j;
				mesh.triangles.extend([[k, k + 40, k + 41], [k, k + 41, k + 1]]);
			}
		}
		let field = Field::new(&mesh, mesh.triangles.iter().copied());
		for i in 0..60 {
			let q = Vec3::new(f64::from(i % 9) * 5.0, f64::from(i % 7) * 6.0, f64::from(i) - 30.0);
			let exact: f64 = field.triangles.iter().map(|t| solid_angle(q, t)).sum::<f64>() / (4.0 * PI);
			assert!(
				(field.winding(q) - exact).abs() < 0.02,
				"{q:?}: {} instead of {exact}",
				field.winding(q)
			);
		}
	}

	#[test]
	fn rays_agree_with_solid_angles() {
		// Closed, with a hole, with a triangle turned over, doubled, and with two holes.
		let whole = cube();
		let mut meshes = vec![whole.clone(); 5];
		meshes[1].triangles.remove(3);
		meshes[2].triangles[5].reverse();
		meshes[3].triangles.extend(&whole.triangles);
		meshes[4].triangles.remove(11);
		meshes[4].triangles.remove(0);
		for (n, mesh) in meshes.iter().enumerate() {
			let field = Field::for_many_points(Field::new(mesh, mesh.triangles.iter().copied()).triangles);
			let closed = field.closed.as_ref().expect("there are few lids");
			assert_eq!(closed.lids.is_some(), ![0, 3].contains(&n));
			for i in 0..1000 {
				let at = |k: i32| f64::from(i * k % 1009) / 1009.0 * 1.6 - 0.3;
				let q = Vec3::new(at(1), at(37), at(411));
				let exact = field.triangles.iter().map(|t| solid_angle(q, t)).sum::<f64>() / (4.0 * PI);
				let quick = closed.winding(q).expect("no edge is that close");
				assert!((quick - exact).abs() < 0.05, "{n}, {q:?}: {quick} instead of {exact}");
			}
		}
	}

	#[test]
	fn rays_through_edges_do_not_count() {
		let mesh = cube();
		let field = Field::for_many_points(Field::new(&mesh, mesh.triangles.iter().copied()).triangles);
		let closed = field.closed.as_ref().expect("it is closed");
		// Along every axis there is a diagonal, or the point is on the surface.
		assert_eq!(closed.winding(Vec3::new(0.5, 0.5, 0.5)), None);
		assert_eq!(closed.leaving(Vec3::new(1.0, 0.3, 0.6), 0), None);
		assert!(field.contains(Vec3::new(0.5, 0.5, 0.5)));
	}

	#[test]
	fn crossings_are_sorted() {
		let mesh = cube();
		let field = Field::new(&mesh, mesh.triangles.iter().copied());
		let found = field.crossings(Vec3::new(-1.0, 0.3, 0.6), Vec3::new(3.0, 0.3, 0.6));
		assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [0.25, 0.5]);
		assert_eq!(field.crossings(Vec3::new(-1.0, 1.3, 0.6), Vec3::new(3.0, 1.3, 0.6)), []);
	}
}
