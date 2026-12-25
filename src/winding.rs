//! The generalized winding number of any set of triangles, and segments through them.

use crate::Mesh;
use crate::intersect::{Bounds, Tree};
use crate::math::{Vec3, atan2, segment_distance};
use std::f64::consts::PI;

/// A group of triangles is replaced by a single dipole beyond this many radii.
const FAR: f64 = 3.0;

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
}

impl Field {
	/// All indices must be valid.
	pub fn new(mesh: &Mesh, selection: impl Iterator<Item = [u32; 3]>) -> Self {
		let triangles: Vec<Triangle> = selection.map(|t| t.map(|v| mesh.positions[v as usize])).collect();
		let items = triangles.iter().enumerate().map(|(i, t)| (i as u32, Bounds::of(t))).collect();
		let tree = Tree::new(items);
		let mut field = Self {
			triangles,
			moments: vec![Moment::default(); tree.len()],
			tree,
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
	pub fn winding(&self, q: Vec3) -> f64 {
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
		self.winding(q).abs() > 0.5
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
	fn crossings_are_sorted() {
		let mesh = cube();
		let field = Field::new(&mesh, mesh.triangles.iter().copied());
		let found = field.crossings(Vec3::new(-1.0, 0.3, 0.6), Vec3::new(3.0, 0.3, 0.6));
		assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [0.25, 0.5]);
		assert_eq!(field.crossings(Vec3::new(-1.0, 1.3, 0.6), Vec3::new(3.0, 1.3, 0.6)), []);
	}
}
