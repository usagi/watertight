use crate::intersect::self_intersections;
use crate::{Brep, Error, Surface, Vec3};
use std::collections::BTreeMap;

/// An indexed triangle mesh without any guarantee.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
	/// Vertex positions.
	pub positions: Vec<Vec3>,
	/// Vertex indices, counter-clockwise seen from outside.
	pub triangles: Vec<[u32; 3]>,
}

/// Result of checking the connectivity of a mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct MeshReport {
	/// Number of vertices.
	pub vertices: usize,
	/// Number of distinct edges.
	pub edges: usize,
	/// Number of triangles.
	pub triangles: usize,
	/// Triangles that refer to a missing vertex.
	pub invalid_triangles: usize,
	/// Triangles that use a vertex more than once.
	pub collapsed_triangles: usize,
	/// Edges used by a single triangle.
	pub boundary_edges: usize,
	/// Edges used by more than two triangles.
	pub non_manifold_edges: usize,
	/// Edges whose two triangles disagree about the orientation.
	pub misoriented_edges: usize,
	/// Vertices with several separate fans of triangles. The mesh is still closed.
	pub non_manifold_vertices: usize,
	/// Vertices without triangles.
	pub unused_vertices: usize,
	/// Vertices whose position repeats that of another vertex. The mesh is still closed.
	pub repeated_positions: usize,
	/// Triangles with an area of exactly zero. The mesh is still closed.
	pub zero_area_triangles: usize,
	/// Enclosed volume; negative if the mesh is inside out.
	pub volume: f64,
}

impl MeshReport {
	/// Whether every edge is shared by exactly two consistently oriented triangles.
	#[must_use]
	pub fn is_watertight(&self) -> bool {
		self.triangles > 0
			&& self.invalid_triangles == 0
			&& self.collapsed_triangles == 0
			&& self.boundary_edges == 0
			&& self.non_manifold_edges == 0
			&& self.misoriented_edges == 0
	}

	/// Euler characteristic, `V - E + F`.
	#[must_use]
	pub fn euler_characteristic(&self) -> i64 {
		(self.vertices - self.unused_vertices) as i64 - self.edges as i64 + self.triangles as i64
	}
}

impl Mesh {
	/// Checks the connectivity of the mesh.
	#[must_use]
	pub fn check(&self) -> MeshReport {
		let mut report = MeshReport {
			vertices: self.positions.len(),
			triangles: self.triangles.len(),
			..MeshReport::default()
		};
		let mut half_edges = Vec::with_capacity(self.triangles.len() * 3);
		let mut fans: Vec<Vec<[u32; 2]>> = vec![Vec::new(); self.positions.len()];
		let origin = self.positions.first().copied().unwrap_or_default();
		let mut volume = 0.0;
		for t in &self.triangles {
			if t.iter().any(|&v| v as usize >= self.positions.len()) {
				report.invalid_triangles += 1;
				continue;
			}
			if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
				report.collapsed_triangles += 1;
				continue;
			}
			for i in 0..3 {
				let (a, b, c) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
				half_edges.push((a.min(b), a.max(b), a < b));
				fans[a as usize].push([b, c]);
			}
			let [a, b, c] = t.map(|v| self.positions[v as usize] - origin);
			let normal = (b - a).cross(c - a);
			report.zero_area_triangles += usize::from(normal.dot(normal) == 0.0);
			volume += a.dot(b.cross(c));
		}
		report.volume = volume / 6.0;
		half_edges.sort_unstable();
		for uses in half_edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
			report.edges += 1;
			match uses {
				[_] => report.boundary_edges += 1,
				[a, b] => report.misoriented_edges += usize::from(a.2 == b.2),
				_ => report.non_manifold_edges += 1,
			}
		}
		report.unused_vertices = fans.iter().filter(|f| f.is_empty()).count();
		report.non_manifold_vertices = fans.iter().filter(|f| !f.is_empty() && !is_single_fan(f)).count();
		let mut bits: Vec<_> = self
			.positions
			.iter()
			.map(|p| [p.x + 0.0, p.y + 0.0, p.z + 0.0].map(f64::to_bits))
			.collect();
		bits.sort_unstable();
		report.repeated_positions = bits.windows(2).filter(|w| w[0] == w[1]).count();
		report
	}

	/// Fails if a position or an index is unusable.
	pub(crate) fn validate(&self) -> Result<(), Error> {
		if self.triangles.is_empty() {
			return Err(Error::InvalidMesh("there are no triangles"));
		}
		if self.positions.len() >= u32::MAX as usize / 4 || self.triangles.len() >= u32::MAX as usize / 4 {
			return Err(Error::InvalidMesh("there are too many elements"));
		}
		if self.positions.iter().any(|p| !p.is_valid()) {
			return Err(Error::InvalidMesh("a position is not finite or too large"));
		}
		if self.triangles.iter().flatten().any(|&v| v as usize >= self.positions.len()) {
			return Err(Error::InvalidMesh("a triangle refers to a missing vertex"));
		}
		Ok(())
	}

	/// Finds pairs of triangles that touch anywhere but in shared vertices or
	/// edges, and stops after `limit` pairs. The result is exact and sorted.
	///
	/// Triangles without an area always touch a neighbour like this.
	///
	/// # Panics
	/// Panics if a triangle refers to a missing vertex.
	#[must_use]
	pub fn self_intersections(&self, limit: usize) -> Vec<[u32; 2]> {
		self_intersections(self, limit)
	}

	/// A 64-bit FNV-1a hash of all positions and indices, to compare runs bit by bit.
	#[must_use]
	pub fn fingerprint(&self) -> u64 {
		let counts = [self.positions.len() as u64, self.triangles.len() as u64];
		let positions = self.positions.iter().flat_map(|p| [p.x, p.y, p.z]).map(f64::to_bits);
		let indices = self.triangles.iter().flatten().map(|&i| u64::from(i));
		let bytes = counts.into_iter().chain(positions).chain(indices).flat_map(u64::to_le_bytes);
		bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
			(hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
		})
	}
}

/// Whether the triangles around a vertex form one connected strip or ring.
fn is_single_fan(spokes: &[[u32; 2]]) -> bool {
	let next: BTreeMap<u32, u32> = spokes.iter().map(|s| (s[0], s[1])).collect();
	let ends: std::collections::BTreeSet<u32> = spokes.iter().map(|s| s[1]).collect();
	let start = next.keys().copied().find(|k| !ends.contains(k)).unwrap_or(spokes[0][0]);
	let mut at = start;
	let mut steps = 0;
	while let Some(&to) = next.get(&at) {
		steps += 1;
		at = to;
		if at == start || steps > spokes.len() {
			break;
		}
	}
	steps == spokes.len()
}

/// A mesh whose edges are all shared by exactly two consistently oriented triangles.
///
/// Self-intersections are excluded too, unless the check was turned off in the options.
#[derive(Clone, Debug, PartialEq)]
pub struct WatertightMesh {
	mesh: Mesh,
	faces: Vec<u32>,
	report: MeshReport,
}

impl WatertightMesh {
	pub(crate) fn new(mesh: Mesh, faces: Vec<u32>) -> Result<Self, Error> {
		let report = mesh.check();
		if report.is_watertight() {
			Ok(Self { mesh, faces, report })
		} else {
			Err(Error::NotWatertight(Box::new(report)))
		}
	}

	/// The mesh.
	#[must_use]
	pub fn mesh(&self) -> &Mesh {
		&self.mesh
	}

	/// Takes the mesh out.
	#[must_use]
	pub fn into_mesh(self) -> Mesh {
		self.mesh
	}

	/// For every triangle, the index of the B-rep face it belongs to. Empty if the
	/// mesh was not made from a B-rep.
	#[must_use]
	pub fn triangle_faces(&self) -> &[u32] {
		&self.faces
	}

	/// The result of the connectivity check.
	#[must_use]
	pub fn report(&self) -> &MeshReport {
		&self.report
	}

	/// Largest distance found between sample points on the triangles and the
	/// surfaces they approximate. `brep` must be the tessellated B-rep.
	///
	/// This is an independent measurement, not an upper bound.
	///
	/// # Panics
	/// Panics if `brep` has fewer faces than the tessellated one.
	#[must_use]
	pub fn measure_deviation(&self, brep: &Brep) -> f64 {
		const N: u32 = 6;
		let mut largest: f64 = 0.0;
		let mut place = None;
		for (t, &face) in self.mesh.triangles.iter().zip(&self.faces) {
			let surface = &brep.faces[face as usize].surface;
			let [a, b, c] = t.map(|v| self.mesh.positions[v as usize]);
			for i in 0..=N {
				for j in 0..=N - i {
					let weight = |k: u32| f64::from(k) / f64::from(N);
					let p = a * weight(i) + b * weight(j) + c * weight(N - i - j);
					let distance = if let Surface::Nurbs(s) = surface {
						// Anything close enough not to change the result will do, which
						// saves searching the whole surface for every point.
						let (at, distance) = s.closest(p, place, largest);
						place = Some(at);
						distance
					} else {
						surface.distance(p)
					};
					largest = largest.max(distance);
				}
			}
		}
		largest
	}
}
