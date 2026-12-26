//! Which place of one mesh corresponds to each point of another one.
//!
//! Texture coordinates jump at seams, where the original has different vertices at the
//! same position. A triangle of the new mesh must not take its corners from both sides
//! of a seam, or it would show everything in between. So each triangle chooses a place
//! for its center first. Its corners then only use what can be reached from there
//! without crossing a seam, and without going far away.

use crate::intersect::{Bounds, Tree};
use crate::lookup::Known;
use crate::math::Vec3;
use crate::{Error, Mesh, parallel};
use std::collections::BTreeMap;

type Triangle = [Vec3; 3];

/// Of layers at almost the same distance, the one that faces the same way wins. This is
/// how much farther it may be, as a part of the size of the new triangle.
const FACING: f64 = 0.05;
/// Every thread handles this many points at a time.
const GRAIN: usize = 1024;

/// A point on a triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
	/// The number of the triangle.
	pub triangle: u32,
	/// How much each corner of the triangle counts. None is negative, and they add up
	/// to one.
	pub weights: [f64; 3],
}

impl Place {
	/// The value at this point, from those at the corners of the triangle. This works for
	/// texture coordinates, colors, normals and the offsets of blend shapes.
	#[must_use]
	pub fn blend<const N: usize>(&self, corners: [[f64; N]; 3]) -> [f64; N] {
		std::array::from_fn(|i| (0..3).map(|k| self.weights[k] * corners[k][i]).sum())
	}

	/// The bones that move this point, from those at the corners of the triangle, each
	/// with its number and its weight.
	///
	/// Keeps the `limit` strongest ones, starting with these, and makes their weights add
	/// up to one. Bones without a weight are left out.
	#[must_use]
	pub fn blend_bones(&self, corners: [&[(u32, f64)]; 3], limit: usize) -> Vec<(u32, f64)> {
		let mut sums: BTreeMap<u32, f64> = BTreeMap::new();
		for (corner, share) in corners.iter().zip(self.weights) {
			for &(bone, weight) in *corner {
				*sums.entry(bone).or_default() += share * weight;
			}
		}
		let mut bones: Vec<(u32, f64)> = sums.into_iter().filter(|b| b.1 > 0.0).collect();
		bones.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
		bones.truncate(limit);
		let sum: f64 = bones.iter().map(|b| b.1).sum();
		bones.into_iter().map(|(bone, weight)| (bone, weight / sum)).collect()
	}
}

/// Where a mesh lies on another one. See [`locate`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Places {
	/// The place of every vertex, for what is continuous: the weights of bones, and
	/// blend shapes.
	pub vertices: Vec<Place>,
	/// The places of the corners of every triangle, for what has seams: texture
	/// coordinates. All three are on the same side of each seam.
	pub corners: Vec<[Place; 3]>,
}

/// Finds the places on an original mesh that correspond to those of a new one, such as
/// the result of [`repair`](crate::repair), [`remesh`](crate::remesh) or
/// [`simplify`](crate::simplify).
///
/// With these, whatever is known about the vertices of the original can be carried
/// over: see [`Place::blend`] and [`Place::blend_bones`].
///
/// Each point goes to the closest place, preferably on a triangle that faces the same
/// way. Seams are where triangles of the original meet without sharing vertices. If a
/// triangle of the new mesh lies across a seam, it uses the side of its center, and
/// stretches its rim a little. So triangles should be small near seams.
///
/// # Errors
/// Fails if one of the meshes has no triangles, or has unusable positions or indices.
pub fn locate(mesh: &Mesh, original: &Mesh) -> Result<Places, Error> {
	mesh.validate()?;
	original.validate()?;
	let target = Target::new(original);
	let at = |v: u32| mesh.positions[v as usize];
	let mut normals = vec![Vec3::default(); mesh.positions.len()];
	let mut sizes = vec![0.0_f64; mesh.positions.len()];
	for t in &mesh.triangles {
		let corners = t.map(at);
		for v in t.map(|v| v as usize) {
			normals[v] = normals[v] + normal(&corners);
			sizes[v] = sizes[v].max(size(&corners));
		}
	}
	let numbers: Vec<u32> = (0..mesh.positions.len() as u32).collect();
	let vertices = parallel::map(&numbers, GRAIN, |&v| target.nearest(at(v), normals[v as usize], sizes[v as usize]));
	let corners = parallel::map(&mesh.triangles, GRAIN, |t| {
		let corners = t.map(at);
		let center = (corners[0] + corners[1] + corners[2]) * (1.0 / 3.0);
		let first = target.nearest(center, normal(&corners), size(&corners));
		let known = t.map(|v| vertices[v as usize].1);
		let reach = known.iter().fold(first.1, |m, d| m.max(*d));
		target.around(first.0.triangle, &corners, reach)
	});
	Ok(Places {
		vertices: vertices.into_iter().map(|v| v.0).collect(),
		corners,
	})
}

struct Target {
	triangles: Vec<Triangle>,
	tree: Tree,
	/// The triangles that share two vertices with each one.
	neighbours: Vec<Vec<u32>>,
}

impl Target {
	fn new(mesh: &Mesh) -> Self {
		let triangles: Vec<Triangle> = mesh.triangles.iter().map(|t| t.map(|v| mesh.positions[v as usize])).collect();
		let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(3 * triangles.len());
		for (i, t) in mesh.triangles.iter().enumerate() {
			edges.extend([(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| (a.min(b), a.max(b), i as u32)));
		}
		edges.sort_unstable();
		let mut neighbours = vec![Vec::new(); triangles.len()];
		for same in edges.chunk_by(|e, f| (e.0, e.1) == (f.0, f.1)) {
			// Where more than two meet, a row of them is enough to get to all.
			for pair in same.windows(2) {
				neighbours[pair[0].2 as usize].push(pair[1].2);
				neighbours[pair[1].2 as usize].push(pair[0].2);
			}
		}
		Self {
			tree: Tree::new(triangles.iter().enumerate().map(|(i, t)| (i as u32, Bounds::of(t))).collect()),
			triangles,
			neighbours,
		}
	}

	/// The place closest to a point with a normal, and its distance.
	fn nearest(&self, p: Vec3, facing: Vec3, size: f64) -> (Place, f64) {
		let length = facing.length();
		let mut best = (f64::INFINITY, u32::MAX, [1.0, 0.0, 0.0], 0.0);
		self.tree.nearest(p, |i| {
			let t = &self.triangles[i as usize];
			let (weights, distance) = closest(p, t);
			let n = normal(t);
			let lengths = n.length() * length;
			let cosine = if lengths > 0.0 { n.dot(facing) / lengths } else { 0.0 };
			let cost = distance + FACING * size * (1.0 - cosine).max(0.0);
			if cost.total_cmp(&best.0).then(i.cmp(&best.1)).is_lt() {
				best = (cost, i, weights, distance);
			}
			best.0
		});
		(
			Place {
				triangle: best.1,
				weights: best.2,
			},
			best.3,
		)
	}

	/// The places closest to the corners of a triangle, among those connected with a
	/// certain one within a distance of the triangle.
	fn around(&self, first: u32, corners: &Triangle, reach: f64) -> [Place; 3] {
		// A little more, against rounding errors.
		let bounds = Bounds::of(corners).grown(reach + size(corners) * 1e-6);
		let mut seen = Known::default();
		seen.insert(first);
		let mut waiting = vec![first];
		let mut best = [(f64::INFINITY, first, [1.0, 0.0, 0.0]); 3];
		while let Some(i) = waiting.pop() {
			let t = &self.triangles[i as usize];
			for (best, p) in best.iter_mut().zip(corners) {
				let (weights, distance) = closest(*p, t);
				if distance.total_cmp(&best.0).then(i.cmp(&best.1)).is_lt() {
					*best = (distance, i, weights);
				}
			}
			for &j in &self.neighbours[i as usize] {
				if Bounds::of(&self.triangles[j as usize]).overlaps(&bounds) && seen.insert(j) {
					waiting.push(j);
				}
			}
		}
		best.map(|(_, triangle, weights)| Place { triangle, weights })
	}
}

fn normal([a, b, c]: &Triangle) -> Vec3 {
	(*b - *a).cross(*c - *a)
}

fn size([a, b, c]: &Triangle) -> f64 {
	(*b - *a).length().max((*c - *b).length()).max((*a - *c).length())
}

/// The point of a triangle closest to another one, as the shares of the corners, and
/// its distance.
fn closest(p: Vec3, t: &Triangle) -> ([f64; 3], f64) {
	let normal = normal(t);
	let area = normal.dot(normal);
	// Every corner counts as much as the part of the triangle opposite to it.
	let parts: [f64; 3] = std::array::from_fn(|i| {
		let (a, b) = (t[(i + 1) % 3], t[(i + 2) % 3]);
		(b - a).cross(p - a).dot(normal)
	});
	let weights = if area > 0.0 && parts.iter().all(|&w| w >= 0.0) {
		let sum: f64 = parts.iter().sum();
		parts.map(|w| w / sum)
	} else {
		let on_side = |i: usize| {
			let (a, along) = (t[i], t[(i + 1) % 3] - t[i]);
			let length = along.dot(along);
			let s = if length > 0.0 {
				((p - a).dot(along) / length).clamp(0.0, 1.0)
			} else {
				0.0
			};
			let mut weights = [0.0; 3];
			weights[i] = 1.0 - s;
			weights[(i + 1) % 3] = s;
			(weights, (p - (a + along * s)).length())
		};
		return (1..3).map(on_side).fold(on_side(0), |m, s| if s.1 < m.1 { s } else { m });
	};
	let q = t[0] * weights[0] + t[1] * weights[1] + t[2] * weights[2];
	(weights, (p - q).length())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_closest_place_is_found() {
		let mut state = 3_u64;
		let mut next = || {
			state = state
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			(state >> 11) as f64 / (1_u64 << 53) as f64
		};
		let mut point = |size: f64| Vec3::new(next(), next(), next()) * size;
		let mut mesh = Mesh::default();
		for i in 0..300 {
			let at = point(1.0);
			mesh.positions.extend([at, at + point(0.2), at + point(0.2)]);
			mesh.triangles.push([3 * i, 3 * i + 1, 3 * i + 2]);
		}
		let target = Target::new(&mesh);
		for _ in 0..500 {
			let p = point(1.4);
			let (place, distance) = target.nearest(p, Vec3::default(), 0.0);
			let expected = target.triangles.iter().map(|t| closest(p, t).1).fold(f64::INFINITY, f64::min);
			assert_eq!(distance, expected);
			assert!(place.weights.iter().all(|w| *w >= 0.0) && (place.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
			// No other point of the triangle is closer.
			let t = target.triangles[place.triangle as usize];
			for i in 0..=20 {
				for j in 0..=20 - i {
					let (u, v) = (f64::from(i) / 20.0, f64::from(j) / 20.0);
					let q = t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * v;
					assert!((p - q).length() >= distance - 1e-12);
				}
			}
		}
	}

	#[test]
	fn the_strongest_bones_stay() {
		let place = Place {
			triangle: 0,
			weights: [0.5, 0.25, 0.25],
		};
		let bones = place.blend_bones([&[(7, 1.0)], &[(2, 0.6), (7, 0.4)], &[(9, 1.0), (4, 0.0)]], 2);
		assert_eq!(bones.iter().map(|b| b.0).collect::<Vec<_>>(), [7, 9]);
		assert!((bones[0].1 - 0.6 / 0.85).abs() < 1e-12 && (bones[1].1 - 0.25 / 0.85).abs() < 1e-12);
		assert_eq!(place.blend([[1.0, 0.0], [3.0, 4.0], [5.0, 8.0]]), [2.5, 3.0]);
	}
}
