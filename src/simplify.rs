//! Fewer triangles for the same shape.
//!
//! Moves one vertex after the other onto a neighbour, which removes it together with
//! two triangles. All other vertices stay where they are. The triangles around the
//! vertex before and after such a step have the same outline. Seen from a direction in
//! which none of them is turned over, both cover it exactly once, so the largest
//! distance between them along that direction bounds the distance of the surfaces.
//! These bounds are added up for every triangle.

use crate::intersect::{Bounds, Tree, collide};
use crate::{Error, Mesh, Vec3, WatertightMesh};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Smallest cosine between a triangle and the direction from which it is seen.
const FACING: f64 = 0.02;
/// Triangles thinner than this part of their longest side may not get any thinner.
const SLIM: f64 = 0.01;
/// Vertices with more triangles than this stay, to bound the effort.
const MAX_FAN: usize = 48;
/// Parts of the tolerance to use one after the other, before all of it. Flat areas come first that way.
/// Otherwise, short steps would wear down sharp edges, which then block longer ones.
const STAGES: [f64; 3] = [0.01, 0.1, 0.4];
/// Another round only starts if the last one removed more than this part.
const PROGRESS: usize = 100;

/// Settings for [`simplify`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SimplifyOptions {
	/// How far the surfaces may be apart, anywhere and in both directions.
	pub tolerance: f64,
}

impl SimplifyOptions {
	/// Options with the given tolerance.
	#[must_use]
	pub fn new(tolerance: f64) -> Self {
		Self { tolerance }
	}
}

/// Removes triangles that the shape does not need.
///
/// Every point of the result is within the tolerance of the original surface, and the
/// other way round. The result is closed and has the same topology. It does not touch
/// itself unless the original does. Its vertices are some of the original ones, with
/// their exact positions.
///
/// If the triangles belong to faces ([`WatertightMesh::triangle_faces`]), the borders
/// between these are kept within the tolerance as well.
///
/// # Errors
/// Fails if the tolerance is negative or not finite.
pub fn simplify(mesh: &WatertightMesh, options: &SimplifyOptions) -> Result<WatertightMesh, Error> {
	if !(options.tolerance >= 0.0 && options.tolerance.is_finite()) {
		return Err(Error::InvalidOptions("the tolerance must be non-negative and finite"));
	}
	let mut work = Work::new(mesh);
	for part in STAGES {
		work.tolerance = options.tolerance * part;
		work.round();
	}
	work.tolerance = options.tolerance;
	loop {
		let before = work.alive;
		work.round();
		if (before - work.alive) * PROGRESS <= before {
			break;
		}
	}
	work.finish()
}

/// An edge along which its first vertex could move onto the second one. The shortest
/// come first, and the numbers decide between equal ones.
#[derive(PartialEq)]
struct Step {
	length: f64,
	from: u32,
	to: u32,
}

impl Eq for Step {}

impl Ord for Step {
	fn cmp(&self, o: &Self) -> Ordering {
		self.length.total_cmp(&o.length).then((self.from, self.to).cmp(&(o.from, o.to)))
	}
}

impl PartialOrd for Step {
	fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
		Some(self.cmp(o))
	}
}

struct Work {
	tolerance: f64,
	/// Removed triangles have three equal corners.
	mesh: Mesh,
	/// The face of every triangle, or nothing.
	faces: Vec<u32>,
	/// How far every triangle may be from the original surface.
	errors: Vec<f64>,
	/// The triangles around every vertex.
	fans: Vec<Vec<u32>>,
	alive: usize,
	tree: Tree,
	/// The places of the triangles in the tree.
	places: Vec<usize>,
}

impl Work {
	fn new(mesh: &WatertightMesh) -> Self {
		let faces = mesh.triangle_faces().to_vec();
		let mesh = mesh.mesh().clone();
		let mut fans = vec![Vec::new(); mesh.positions.len()];
		for (i, t) in mesh.triangles.iter().enumerate() {
			for &v in t {
				fans[v as usize].push(i as u32);
			}
		}
		Self {
			tolerance: 0.0,
			errors: vec![0.0; mesh.triangles.len()],
			fans,
			alive: mesh.triangles.len(),
			tree: Tree::new(Vec::new()),
			places: vec![0; mesh.triangles.len()],
			mesh,
			faces,
		}
	}

	fn at(&self, v: u32) -> Vec3 {
		self.mesh.positions[v as usize]
	}

	fn bounds(&self, t: [u32; 3]) -> Bounds {
		Bounds::of(&t.map(|v| self.at(v)))
	}

	/// Tries all edges once, and those that change in between again.
	fn round(&mut self) {
		let alive = (0..self.mesh.triangles.len() as u32).filter(|&i| is_alive(self.mesh.triangles[i as usize]));
		self.tree = Tree::new(alive.map(|i| (i, self.bounds(self.mesh.triangles[i as usize]))).collect());
		for (place, i) in self.tree.items(0, self.alive).enumerate() {
			self.places[i as usize] = place;
		}
		let steps = self.mesh.triangles.iter().filter(|t| is_alive(**t));
		// The opposite direction of every edge belongs to the neighbour.
		let steps = steps.flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]);
		let mut queue: BinaryHeap<Reverse<Step>> = steps.map(|(a, b)| Reverse(self.step(a, b))).collect();
		while let Some(Reverse(Step { from, to, .. })) = queue.pop() {
			if let Some((ring, error)) = self.examine(from, to) {
				self.apply(from, &ring, error);
				for &w in &ring[1..] {
					queue.extend([Reverse(self.step(to, w)), Reverse(self.step(w, to))]);
				}
			}
		}
	}

	fn step(&self, from: u32, to: u32) -> Step {
		Step {
			length: (self.at(to) - self.at(from)).length(),
			from,
			to,
		}
	}

	/// The vertices around one, counterclockwise and starting with a certain one.
	fn ring(&self, v: u32, first: u32) -> Option<Vec<u32>> {
		let fan = &self.fans[v as usize];
		let after = |w: u32| {
			fan.iter().find_map(|&i| {
				let t = self.mesh.triangles[i as usize];
				(0..3).find(|&k| t[k] == v && t[(k + 1) % 3] == w).map(|k| t[(k + 2) % 3])
			})
		};
		let mut ring = vec![first];
		while ring.len() < fan.len() {
			ring.push(after(ring[ring.len() - 1])?);
		}
		(after(ring[ring.len() - 1]) == Some(first)).then_some(ring)
	}

	/// Whether a vertex can move onto a neighbour. If so, returns the vertices around it
	/// and the bound for the error of the new triangles.
	fn examine(&self, from: u32, to: u32) -> Option<(Vec<u32>, f64)> {
		let fan = &self.fans[from as usize];
		if fan.len() < 3 || fan.len() > MAX_FAN || !self.keeps_faces(from, to) {
			return None;
		}
		// The cheapest conditions come first, as most edges fail one of them.
		let up = self.direction(from, to)?;
		let ring = self.ring(from, to)?;
		let n = ring.len();
		// Beyond the two vertices next to the edge, both ends must not have common
		// neighbours. Otherwise the surface would be pinched together there.
		let is_neighbour = |w: u32| self.fans[w as usize].iter().any(|&i| self.mesh.triangles[i as usize].contains(&to));
		if ring[2..n - 1].iter().any(|&w| is_neighbour(w)) || (n == 3 && self.closes_up(&ring)) {
			return None;
		}
		let used = fan.iter().map(|&i| self.errors[i as usize]).fold(0.0, f64::max);
		let error = used + self.distance(from, &ring, up, self.tolerance - used)?;
		if error > self.tolerance {
			return None;
		}
		let new: Vec<[u32; 3]> = (1..n - 1).map(|i| [to, ring[i], ring[i + 1]]).collect();
		// One search for all of them, as they are close together.
		let bounds: Vec<Bounds> = new.iter().map(|&t| self.bounds(t)).collect();
		let all = bounds.iter().fold(Bounds::EMPTY, |all, b| all.union(b));
		let mut is_free = (1..new.len()).all(|k| new[..k].iter().all(|&s| !collide(&self.mesh, s, new[k])));
		self.tree.query(&all, |i| {
			let other = self.mesh.triangles[i as usize];
			if is_free && !other.contains(&from) {
				let place = self.bounds(other);
				is_free = new
					.iter()
					.zip(&bounds)
					.all(|(&t, b)| !b.overlaps(&place) || !collide(&self.mesh, other, t));
			}
		});
		is_free.then_some((ring, error))
	}

	/// Whether the three vertices around another one have a triangle on the other side.
	fn closes_up(&self, ring: &[u32]) -> bool {
		self.fans[ring[0] as usize]
			.iter()
			.any(|&i| ring.iter().all(|w| self.mesh.triangles[i as usize].contains(w)))
	}

	/// Within a face, vertices can move anywhere, and on a border only along it. Where
	/// more than two faces meet, they stay.
	fn keeps_faces(&self, from: u32, to: u32) -> bool {
		if self.faces.is_empty() {
			return true;
		}
		let fan = &self.fans[from as usize];
		let face = |i: u32| self.faces[i as usize];
		if fan.iter().all(|&i| face(i) == face(fan[0])) {
			return true;
		}
		// Every edge from the vertex, with the faces of its two triangles.
		let mut sides: Vec<(u32, u32)> = Vec::with_capacity(2 * fan.len());
		for &i in fan {
			let others = self.mesh.triangles[i as usize].into_iter().filter(|&w| w != from);
			sides.extend(others.map(|w| (w, face(i))));
		}
		sides.sort_unstable();
		let borders = || sides.chunks(2).filter(|s| s[0].1 != s[1].1).map(|s| s[0].0);
		borders().count() == 2 && borders().any(|w| w == to)
	}

	/// A direction from which no triangle around a vertex is turned over, neither now nor
	/// after it moves onto a neighbour. Also refuses triangles that would be too thin.
	fn direction(&self, from: u32, to: u32) -> Option<Vec3> {
		let origin = self.at(from);
		let target = self.at(to) - origin;
		let fan = || {
			self.fans[from as usize].iter().map(|&i| {
				let t = self.mesh.triangles[i as usize];
				let k = (0..3).find(|&k| t[k] == from).unwrap_or(0);
				let (a, b) = (t[(k + 1) % 3], t[(k + 2) % 3]);
				(self.at(a) - origin, self.at(b) - origin, a != to && b != to)
			})
		};
		let shape = |normal: Vec3, sides: [Vec3; 3]| normal.length() / sides.iter().map(|s| s.dot(*s)).fold(0.0, f64::max);
		// Both have the same outline and therefore the same sum of normals.
		let (mut sum, mut worst) = (Vec3::default(), SLIM);
		for (a, b, _) in fan() {
			let normal = a.cross(b);
			sum = sum + normal;
			worst = worst.min(shape(normal, [a, b, b - a]));
		}
		let length = sum.length();
		if length == 0.0 {
			return None;
		}
		let up = sum * (1.0 / length);
		let faces_up = |n: Vec3| n.dot(up) > FACING * n.length();
		let fits = |(a, b, stays): (Vec3, Vec3, bool)| {
			let (c, d) = (a - target, b - target);
			let normal = c.cross(d);
			faces_up(a.cross(b)) && (!stays || (faces_up(normal) && shape(normal, [c, d, d - c]) >= worst))
		};
		fan().all(fits).then_some(up)
	}

	/// A bound for the distance between the triangles around a vertex and those that
	/// remain if it moves onto the first one of its ring, seen from above.
	fn distance(&self, from: u32, ring: &[u32], up: Vec3, allowed: f64) -> Option<f64> {
		let n = ring.len();
		let origin = self.at(from);
		let points: Vec<Vec3> = ring.iter().map(|&w| self.at(w) - origin).collect();
		// The vertex is in the middle.
		let hint = if up.x.abs() < 0.6 {
			Vec3::new(1.0, 0.0, 0.0)
		} else {
			Vec3::new(0.0, 1.0, 0.0)
		};
		let x = up.cross(hint);
		let x = x * (1.0 / x.length());
		let y = up.cross(x);
		let flat: Vec<[f64; 3]> = points.iter().map(|p| [p.dot(x), p.dot(y), p.dot(up)]).collect();
		// The outline must go around the vertex once only.
		let turns = (0..n).filter(|&i| flat[i][1] < 0.0 && flat[(i + 1) % n][1] >= 0.0).count();
		if turns != 1 {
			return None;
		}
		// The distance is linear between the points where edges cross, seen from above.
		let mut largest: f64 = 0.0;
		let mut middle = f64::INFINITY;
		let v = flat[0];
		for i in 1..n - 1 {
			let (a, b) = (minus(flat[i], v), minus(flat[i + 1], v));
			let area = a[0] * b[1] - a[1] * b[0];
			// The vertex itself is at the origin.
			let (s, t) = ((v[1] * b[0] - v[0] * b[1]) / area, (v[0] * a[1] - v[1] * a[0]) / area);
			let height = v[2] + s * a[2] + t * b[2];
			if s >= -1e-9 && t >= -1e-9 && s + t <= 1.0 + 1e-9 {
				middle = middle.min(height.abs());
			}
			if i == 1 {
				continue;
			}
			// The new edge to vertex i against all old edges.
			for w in &flat[1..] {
				let d = a[0] * w[1] - a[1] * w[0];
				let t = (v[1] * w[0] - v[0] * w[1]) / d;
				let s = (v[1] * a[0] - v[0] * a[1]) / d;
				if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
					largest = largest.max((v[2] + t * a[2] - s * w[2]).abs());
				}
			}
			if largest > allowed {
				return None;
			}
		}
		let largest = largest.max(middle);
		largest.is_finite().then_some(largest)
	}

	fn apply(&mut self, from: u32, ring: &[u32], error: f64) {
		let to = ring[0];
		for i in std::mem::take(&mut self.fans[from as usize]) {
			let t = &mut self.mesh.triangles[i as usize];
			if t.contains(&to) {
				for w in *t {
					self.fans[w as usize].retain(|&j| j != i);
				}
				*t = [to; 3];
				self.tree.replace(self.places[i as usize], &Bounds::EMPTY);
				self.alive -= 1;
			} else {
				*t = t.map(|w| if w == from { to } else { w });
				let t = *t;
				self.fans[to as usize].push(i);
				self.errors[i as usize] = error;
				self.tree.replace(self.places[i as usize], &self.bounds(t));
			}
		}
	}

	/// The remaining vertices and triangles, in their original order.
	fn finish(self) -> Result<WatertightMesh, Error> {
		let mut numbers = vec![0; self.fans.len()];
		let mut result = Mesh::default();
		for (v, _) in self.fans.iter().enumerate().filter(|(_, fan)| !fan.is_empty()) {
			numbers[v] = result.positions.len() as u32;
			result.positions.push(self.mesh.positions[v]);
		}
		let alive = |i: &usize| is_alive(self.mesh.triangles[*i]);
		let kept: Vec<usize> = (0..self.mesh.triangles.len()).filter(alive).collect();
		result.triangles = kept.iter().map(|&i| self.mesh.triangles[i].map(|v| numbers[v as usize])).collect();
		let faces = if self.faces.is_empty() {
			Vec::new()
		} else {
			kept.iter().map(|&i| self.faces[i]).collect()
		};
		WatertightMesh::new(result, faces)
	}
}

fn is_alive(t: [u32; 3]) -> bool {
	t[0] != t[1]
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
	std::array::from_fn(|i| a[i] - b[i])
}
