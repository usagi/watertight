//! Fewer triangles for surfaces that need not be closed, with everything known about
//! their vertices.
//!
//! Vertices at the same position are one point. Each corner of a triangle remembers
//! which of them it uses, so both sides of a seam move together, but keep their own
//! texture coordinates. Borders of the surface, seams, and borders between faces only
//! become shorter along themselves.

use super::{MAX_FAN, SimplifyOptions, Work};
use crate::intersect::collide;
use crate::math::{Vec3, segment_distance};
use crate::{Error, Mesh, parallel};

/// If the tolerance is zero, values may be off by this part of what is allowed.
const NOISE: f64 = 1e-6;

/// What [`simplify_open`] leaves.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Reduced {
	/// The remaining triangles. They refer to the vertices of the original mesh.
	pub triangles: Vec<[u32; 3]>,
	/// The face of every triangle, or nothing if none were given.
	pub faces: Vec<u32>,
}

/// The bones that move the vertices of a mesh. See [`simplify_skinned`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bones<'a> {
	/// For each vertex, the numbers of its bones and their weights, which add up to one.
	pub weights: &'a [Vec<(u32, f64)>],
	/// How much the weights may be off. All bones count together, as the root of the sum
	/// of squares. 0.2 is a good start: at that value, a sleeve still bends smoothly.
	pub tolerance: f64,
}

/// Removes triangles that the shape does not need, from surfaces with borders, seams
/// and texture coordinates, such as clothes and avatars.
///
/// The result refers to the original vertices. Whatever belongs to them remains valid:
/// texture coordinates, normals, weights of bones and blend shapes.
///
/// * Both surfaces stay within the tolerance of each other, including their borders.
/// * Vertices at the same position stay together, so seams do not open.
/// * `faces` has a number for every triangle, such as that of its material, and may be
///   empty. The borders between faces are kept within the tolerance.
/// * `values` belong to the vertices, for example texture coordinates, and may be empty,
///   as in `&[[]; 0]`. They must be scaled so that a difference of 1 is as much as may
///   be tolerated. With a texture of 2048 pixels, multiplying by 512 allows 4 pixels.
/// * Triangles do not start to cross others, but those that do so already are no obstacle.
///
/// Only the given positions count. Whether layers cross in another pose is not checked.
/// If bones move the mesh, use [`simplify_skinned`]. Otherwise joints like elbows can lose
/// the vertices they need for bending.
///
/// Where more than two triangles share an edge, or neighbours disagree about the
/// outside, nothing changes. For closed meshes, [`simplify`](crate::simplify)
/// guarantees more.
///
/// # Errors
/// Fails if the mesh or the tolerance is unusable, or if there is a wrong number of
/// faces or values.
pub fn simplify_open<const N: usize>(mesh: &Mesh, faces: &[u32], values: &[[f64; N]], options: &SimplifyOptions) -> Result<Reduced, Error> {
	reduce(mesh, faces, values, None, options.tolerance)
}

/// The same as [`simplify_open`], for meshes that are moved by bones.
///
/// A bone moves a point by its weight times a function of the position. So this limits
/// how much the weights are off, as given by [`Bones::tolerance`], and also how much their
/// products with the positions are off, by the tolerance for distances. Together, that
/// limits the distance of the surfaces in all poses, not only in the given one.
///
/// # Errors
/// As [`simplify_open`], and if there is a wrong number of weights, if one of them is
/// negative or not finite, or if their tolerance is not positive.
pub fn simplify_skinned<const N: usize>(
	mesh: &Mesh,
	faces: &[u32],
	values: &[[f64; N]],
	bones: &Bones,
	options: &SimplifyOptions,
) -> Result<Reduced, Error> {
	if bones.weights.len() != mesh.positions.len() {
		return Err(Error::InvalidOptions("there must be weights for each vertex"));
	}
	if bones.weights.iter().flatten().any(|b| !(b.1 >= 0.0 && b.1.is_finite())) {
		return Err(Error::InvalidOptions("the weights must be non-negative and finite"));
	}
	if !(bones.tolerance > 0.0 && bones.tolerance.is_finite()) {
		return Err(Error::InvalidOptions("the tolerance of the weights must be positive and finite"));
	}
	reduce(mesh, faces, values, Some(bones), options.tolerance)
}

fn reduce<const N: usize>(
	mesh: &Mesh,
	faces: &[u32],
	values: &[[f64; N]],
	bones: Option<&Bones>,
	tolerance: f64,
) -> Result<Reduced, Error> {
	SimplifyOptions::new(tolerance).validate()?;
	mesh.validate()?;
	if !faces.is_empty() && faces.len() != mesh.triangles.len() {
		return Err(Error::InvalidOptions("there must be one face for each triangle"));
	}
	if !values.is_empty() && values.len() != mesh.positions.len() {
		return Err(Error::InvalidOptions("there must be one value for each vertex"));
	}
	if values.iter().flatten().any(|v| !v.is_finite()) {
		return Err(Error::InvalidOptions("the values must be finite"));
	}
	let (welded, labels, numbers) = weld(mesh);
	let labels = Labels {
		corners: labels,
		values: values.as_flattened().to_vec(),
		width: if values.is_empty() { 0 } else { N },
		weights: bones.map_or_else(Vec::new, |b| {
			let scaled = |v: &Vec<(u32, f64)>| v.iter().map(|&(bone, w)| (bone, w / b.tolerance)).collect();
			b.weights.iter().map(scaled).collect()
		}),
		positions: if bones.is_some() { mesh.positions.clone() } else { Vec::new() },
		weight_tolerance: bones.map_or(1.0, |b| b.tolerance),
		scale: tolerance,
	};
	let faces = if faces.is_empty() {
		Vec::new()
	} else {
		numbers.iter().map(|&i| faces[i]).collect()
	};
	let mut work = Work::new(welded, faces, parallel::threads() > 1);
	work.labels = Some(labels);
	work.reduce(tolerance);
	let alive: Vec<usize> = (0..work.mesh.triangles.len())
		.filter(|&i| super::is_alive(work.mesh.triangles[i]))
		.collect();
	let corners = work.labels.map_or_else(Vec::new, |l| l.corners);
	Ok(Reduced {
		triangles: alive.iter().map(|&i| corners[i]).collect(),
		faces: if work.faces.is_empty() {
			Vec::new()
		} else {
			alive.iter().map(|&i| work.faces[i]).collect()
		},
	})
}

/// One vertex for each position, the original vertices of all triangles that still
/// have three corners, and their original numbers.
fn weld(mesh: &Mesh) -> (Mesh, Vec<[u32; 3]>, Vec<usize>) {
	let bits = |v: u32| {
		let p = mesh.positions[v as usize].canonical();
		[p.x, p.y, p.z].map(f64::to_bits)
	};
	let mut order: Vec<u32> = (0..mesh.positions.len() as u32).collect();
	order.sort_unstable_by_key(|&v| (bits(v), v));
	let mut numbers = vec![0; mesh.positions.len()];
	let mut welded = Mesh::default();
	for same in order.chunk_by(|&a, &b| bits(a) == bits(b)) {
		for &v in same {
			numbers[v as usize] = welded.positions.len() as u32;
		}
		welded.positions.push(mesh.positions[same[0] as usize]);
	}
	let (mut labels, mut kept) = (Vec::new(), Vec::new());
	for (i, t) in mesh.triangles.iter().enumerate() {
		let [a, b, c] = t.map(|v| numbers[v as usize]);
		if a != b && b != c && c != a {
			welded.triangles.push([a, b, c]);
			labels.push(*t);
			kept.push(i);
		}
	}
	(welded, labels, kept)
}

/// What the corners of the triangles refer to.
pub(super) struct Labels {
	/// The original vertices at the corners of every triangle.
	corners: Vec<[u32; 3]>,
	/// The values of all original vertices, one after the other.
	values: Vec<f64>,
	/// How many values each vertex has.
	width: usize,
	/// The bones of all original vertices, scaled like the values, or nothing.
	weights: Vec<Vec<(u32, f64)>>,
	/// The positions of all original vertices, if they have bones.
	positions: Vec<Vec3>,
	/// What the weights were divided by.
	weight_tolerance: f64,
	/// A difference of 1 between values counts as much as this distance.
	scale: f64,
}

impl Labels {
	fn values(&self, label: u32) -> &[f64] {
		&self.values[label as usize * self.width..][..self.width]
	}

	/// How far the mean of two vertices is from that of two others, as a distance.
	fn difference(&self, origin: Vec3, (a, b, t): (u32, u32, f64), (c, d, s): (u32, u32, f64)) -> f64 {
		let first = self.values(a).iter().zip(self.values(b)).map(|(a, b)| a + (b - a) * t);
		let second = self.values(c).iter().zip(self.values(d)).map(|(c, d)| c + (d - c) * s);
		let values = first.zip(second).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
		self.distance(values)
			.max(self.bones(origin, &[(a, 1.0 - t), (b, t), (c, s - 1.0), (d, -s)]))
	}

	/// What a difference of values counts.
	fn distance(&self, off: f64) -> f64 {
		if self.scale == 0.0 && off > NOISE {
			f64::INFINITY
		} else {
			off * self.scale
		}
	}

	/// How far bones could move the sum of some vertices, each multiplied by a factor. The
	/// factors add up to zero, so this is the difference between two places.
	fn bones(&self, origin: Vec3, vertices: &[(u32, f64)]) -> f64 {
		if self.weights.is_empty() {
			return 0.0;
		}
		let of = |&(v, factor): &(u32, f64)| {
			let p = self.positions[v as usize] - origin;
			self.weights[v as usize]
				.iter()
				.map(move |&(bone, w)| (bone, w * factor, p * (w * factor)))
		};
		let mut all: Vec<(u32, f64, Vec3)> = vertices.iter().flat_map(of).collect();
		// This keeps the order of equal bones, so the sums always have the same bits.
		all.sort_by_key(|b| b.0);
		let (mut weights, mut products) = (0.0, 0.0);
		for same in all.chunk_by(|a, b| a.0 == b.0) {
			let (w, p) = same.iter().fold((0.0, Vec3::default()), |(w, p), b| (w + b.1, p + b.2));
			weights += w * w;
			products += p.dot(p);
		}
		// The weights are scaled already, which the products must not be.
		self.distance(weights.sqrt()).max(products.sqrt() * self.weight_tolerance)
	}

	fn is_empty(&self) -> bool {
		self.width == 0 && self.weights.is_empty()
	}
}

/// The triangles around a vertex in counterclockwise order.
struct Fan {
	/// The other ends of the edges. Triangle `i` is between edges `i` and `i + 1`.
	ends: Vec<u32>,
	triangles: Vec<u32>,
	/// Whether the last triangle is next to the first one.
	is_closed: bool,
}

/// Triangles around a vertex between two borders, or all of them.
struct Sector {
	/// The vertices around, starting with the target, and what their corners refer to.
	ring: Vec<(u32, u32)>,
	/// What the corners at the vertex itself refer to.
	from: u32,
	triangles: Vec<u32>,
}

/// What a step along open surfaces would do.
pub(super) struct Reshaped {
	pub ring: Vec<u32>,
	pub error: f64,
	pub triangles: Vec<[u32; 3]>,
	/// What the corners of the remaining triangles refer to after they moved.
	pub labels: Vec<(u32, u32)>,
}

impl Work {
	fn label(&self, triangle: u32, vertex: u32) -> u32 {
		let t = self.mesh.triangles[triangle as usize];
		let k = (0..3).find(|&k| t[k] == vertex).unwrap_or(0);
		self.labels.as_ref().map_or(vertex, |l| l.corners[triangle as usize][k])
	}

	/// Fails unless the triangles form a single fan with a common orientation.
	fn fan(&self, v: u32) -> Option<Fan> {
		let all = &self.fans[v as usize];
		// Every triangle leads from one edge to the next one.
		let steps: Vec<(u32, u32, u32)> = all
			.iter()
			.map(|&i| {
				let t = self.mesh.triangles[i as usize];
				let k = (0..3).find(|&k| t[k] == v).unwrap_or(0);
				(t[(k + 1) % 3], t[(k + 2) % 3], i)
			})
			.collect();
		let mut starts = steps.iter().filter(|s| steps.iter().all(|t| t.1 != s.0));
		let first = starts.next();
		if starts.next().is_some() {
			return None;
		}
		let start = first.or(steps.first())?.0;
		let mut fan = Fan {
			ends: vec![start],
			triangles: Vec::with_capacity(all.len()),
			is_closed: first.is_none(),
		};
		let mut at = start;
		for _ in 0..all.len() {
			let mut next = steps.iter().filter(|s| s.0 == at);
			let step = next.next()?;
			if next.next().is_some() {
				return None;
			}
			fan.triangles.push(step.2);
			at = step.1;
			fan.ends.push(at);
		}
		if fan.is_closed {
			fan.ends.pop();
		}
		// A second fan would have been left out, or the first one repeated.
		let mut ends = fan.ends.clone();
		ends.sort_unstable();
		ends.dedup();
		(ends.len() == fan.ends.len() && (at == start) == fan.is_closed).then_some(fan)
	}

	/// Whether something ends at an edge of a fan: the surface, a face, or a part of the texture.
	fn is_border(&self, v: u32, fan: &Fan, edge: usize) -> bool {
		let n = fan.triangles.len();
		if !fan.is_closed && (edge == 0 || edge == n) {
			return true;
		}
		let (i, j) = (fan.triangles[(edge + n - 1) % n], fan.triangles[edge]);
		let w = fan.ends[edge];
		self.label(i, v) != self.label(j, v)
			|| self.label(i, w) != self.label(j, w)
			|| (!self.faces.is_empty() && self.faces[i as usize] != self.faces[j as usize])
	}

	/// The part of a fan from one edge to another one, which may be the same.
	fn sector(&self, from: u32, fan: &Fan, first: usize, last: usize, to: u32) -> Sector {
		let n = fan.triangles.len();
		let count = if last > first { last - first } else { last + n - first };
		let triangles: Vec<u32> = (0..count).map(|k| fan.triangles[(first + k) % n]).collect();
		let end = |k: usize| {
			let w = fan.ends[(first + k) % fan.ends.len()];
			// The last edge has a triangle on the other side only.
			(w, self.label(triangles[k.min(count - 1)], w))
		};
		let mut ring: Vec<(u32, u32)> = (0..=count).map(end).collect();
		if first == last {
			ring.pop();
		} else if ring[count].0 == to {
			ring.rotate_right(1);
		}
		Sector {
			ring,
			from: self.label(triangles[0], from),
			triangles,
		}
	}

	/// The same as `reshape`, for surfaces with borders.
	pub(super) fn reshape_open(&self, from: u32, to: u32) -> Option<Reshaped> {
		let labels = self.labels.as_ref()?;
		let around = &self.fans[from as usize];
		let is_shared = |v: u32, w: u32| {
			self.fans[v as usize]
				.iter()
				.filter(|&&i| self.mesh.triangles[i as usize].contains(&w))
				.count()
		};
		if around.is_empty() || around.len() > MAX_FAN || is_shared(from, to) == 0 {
			return None;
		}
		let fan = self.fan(from)?;
		let target = fan.ends.iter().position(|&w| w == to)?;
		let borders: Vec<usize> = (0..fan.ends.len()).filter(|&i| self.is_border(from, &fan, i)).collect();
		let (sectors, other) = match borders[..] {
			[] if fan.triangles.len() >= 3 => (vec![self.sector(from, &fan, target, target, to)], None),
			[a, b] if a == target || b == target => {
				let mut sectors = vec![self.sector(from, &fan, a, b, to)];
				if fan.is_closed {
					sectors.push(self.sector(from, &fan, b, a, to));
				}
				(sectors, Some(fan.ends[if a == target { b } else { a }]))
			}
			_ => return None,
		};
		let up = self.direction(from, to)?;

		// Beyond the vertices next to the edge, both ends must not have common neighbours.
		let wings = is_shared(from, to);
		let common = fan.ends.iter().filter(|&&w| w != to && is_shared(to, w) > 0).count();
		if common != wings {
			return None;
		}
		let ring: Vec<u32> = (0..fan.ends.len()).map(|i| fan.ends[(target + i) % fan.ends.len()]).collect();
		if let ([_, w], false) = (&ring[..], fan.is_closed) {
			// A triangle at a corner may go, but not the last one of its part.
			if is_shared(to, *w) < 2 {
				return None;
			}
		} else if fan.is_closed && ring.len() == 3 && self.closes_up(&ring) {
			return None;
		}

		let used = around.iter().map(|&i| self.errors[i as usize]).fold(0.0, f64::max);
		let allowed = self.tolerance - used;
		let mut largest = if fan.is_closed {
			self.distance(from, &ring, up, allowed)?
		} else {
			self.gaps(from, &sectors[0], up, None)?
		};
		if let Some(other) = other {
			// How far the border moves, on the surface or beyond it.
			let moved = segment_distance(self.at(from), self.at(other), self.at(to));
			largest = if fan.is_closed { largest.max(moved) } else { largest + moved };
		}
		if !labels.is_empty() {
			for sector in &sectors {
				let mut off = self.gaps(from, sector, up, Some(labels))?;
				if let Some(other) = other {
					off = off.max(self.border_change(from, sector, other, labels));
				}
				largest = largest.max(off);
			}
		}
		let error = used + largest;
		if error.is_nan() || error > self.tolerance {
			return None;
		}

		let mut result = Reshaped {
			ring,
			error,
			triangles: Vec::new(),
			labels: Vec::new(),
		};
		for sector in &sectors {
			for &i in &sector.triangles {
				let t = self.mesh.triangles[i as usize];
				if !t.contains(&to) {
					result.triangles.push(t.map(|w| if w == from { to } else { w }));
					result.labels.push((i, sector.ring[0].1));
				}
			}
		}
		Some(result)
	}

	/// The largest difference between the old and the new triangles of a sector, seen
	/// from above: of their heights, or else of their values, as a distance.
	fn gaps(&self, from: u32, sector: &Sector, up: Vec3, labels: Option<&Labels>) -> Option<f64> {
		let origin = self.at(from);
		let hint = if up.x.abs() < 0.6 {
			Vec3::new(1.0, 0.0, 0.0)
		} else {
			Vec3::new(0.0, 1.0, 0.0)
		};
		let x = up.cross(hint);
		let x = x * (1.0 / x.length());
		let y = up.cross(x);
		let ring = &sector.ring;
		let flat: Vec<[f64; 3]> = ring
			.iter()
			.map(|r| self.at(r.0) - origin)
			.map(|p| [p.dot(x), p.dot(y), p.dot(up)])
			.collect();
		let cross = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
		// More than one turn around the vertex would cover something twice.
		let count = sector.triangles.len();
		let turned = |i: usize| {
			let t = self.mesh.triangles[sector.triangles[i] as usize];
			let k = (0..3).find(|&k| t[k] == from).unwrap_or(0);
			let place = |w: u32| ring.iter().position(|r| r.0 == w).map_or([0.0; 3], |i| flat[i]);
			(place(t[(k + 1) % 3]), place(t[(k + 2) % 3]))
		};
		let start = turned(0).0;
		if (1..count).any(|i| {
			let (a, b) = turned(i);
			cross(start, a) < 0.0 && cross(start, b) > 0.0
		}) {
			return None;
		}
		let v = flat[0];
		let mut largest: f64 = 0.0;
		// The new edges against all old edges.
		for i in 1..ring.len() {
			let a = [flat[i][0] - v[0], flat[i][1] - v[1], flat[i][2] - v[2]];
			for (j, w) in flat.iter().enumerate() {
				let d = cross(a, *w);
				let (t, s) = (cross(*w, v) / d, cross(a, v) / d);
				if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
					let gap = match labels {
						None => (v[2] + t * a[2] - s * w[2]).abs(),
						Some(l) => l.difference(origin, (ring[0].1, ring[i].1, t), (sector.from, ring[j].1, s)),
					};
					largest = largest.max(gap);
				}
			}
		}
		// The vertex itself is at the origin, and may be within a new triangle.
		let mut middle = f64::INFINITY;
		for i in 1..ring.len().saturating_sub(1) {
			let [a, b] = [i, i + 1].map(|i| [flat[i][0] - v[0], flat[i][1] - v[1], flat[i][2] - v[2]]);
			let area = cross(a, b);
			let (s, t) = (cross(b, v) / area, cross(v, a) / area);
			if s >= -1e-9 && t >= -1e-9 && s + t <= 1.0 + 1e-9 {
				let gap = match labels {
					None => (v[2] + s * a[2] + t * b[2]).abs(),
					Some(l) => {
						let [p, q, r] = [ring[0].1, ring[i].1, ring[i + 1].1].map(|v| l.values(v));
						let own = l.values(sector.from);
						let off = (0..l.width).map(|k| p[k] + s * (q[k] - p[k]) + t * (r[k] - p[k]) - own[k]);
						let values = off.map(|d| d * d).sum::<f64>().sqrt();
						let corners = [(ring[0].1, 1.0 - s - t), (ring[i].1, s), (ring[i + 1].1, t), (sector.from, -1.0)];
						l.distance(values).max(l.bones(origin, &corners))
					}
				};
				middle = middle.min(gap);
			}
		}
		Some(if middle.is_finite() { largest.max(middle) } else { largest })
	}

	/// How much the values at a vertex on a border differ from those at the closest
	/// place of the new border, as a distance.
	fn border_change(&self, from: u32, sector: &Sector, other: u32, labels: &Labels) -> f64 {
		let end = sector.ring[0];
		let Some(start) = sector.ring.iter().find(|r| r.0 == other) else {
			return f64::INFINITY;
		};
		let (a, along) = (self.at(other), self.at(end.0) - self.at(other));
		let t = ((self.at(from) - a).dot(along) / along.dot(along)).clamp(0.0, 1.0);
		labels.difference(self.at(from), (start.1, end.1, t), (sector.from, sector.from, 0.0))
	}

	/// Whether one of the old triangles around a vertex already hits another one.
	pub(super) fn already_hits(&self, from: u32, other: [u32; 3]) -> bool {
		self.labels.is_some()
			&& self.fans[from as usize]
				.iter()
				.any(|&i| collide(&self.mesh, self.mesh.triangles[i as usize], other))
	}

	pub(super) fn relabel(&mut self, vertex: u32, changes: &[(u32, u32)]) {
		for &(i, label) in changes {
			let t = self.mesh.triangles[i as usize];
			if let (Some(k), Some(l)) = ((0..3).find(|&k| t[k] == vertex), self.labels.as_mut()) {
				l.corners[i as usize][k] = label;
			}
		}
	}
}
