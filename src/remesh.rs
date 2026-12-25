//! Rebuilding a closed surface around any set of triangles.
//!
//! Space is divided into cubes of six tetrahedra each. A corner is inside if the
//! winding number says so, and the new surface separates inner from outer corners
//! within every tetrahedron. As the tetrahedra fill space without gaps or overlaps,
//! the result is closed, manifold and free of self-intersections by construction,
//! no matter what the input looks like.

use crate::math::Vec3;
use crate::repair::oriented;
use crate::winding::Field;
use crate::{Error, Mesh, Unrepaired, WatertightMesh};
use std::collections::{BTreeMap, BTreeSet};

const MAX_CELLS: usize = 1 << 23;
/// New vertices keep this distance from the corners, as a part of the edge length.
const MARGIN: f64 = 1e-3;
/// Halvings to locate the surface across a hole.
const HALVINGS: u32 = 12;

type Node = [i32; 3];

/// Settings for [`remesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemeshOptions {
	/// Edge length of the cubes. Details, walls and gaps smaller than this get lost,
	/// and sharp edges are cut off by up to about this much.
	pub cell: f64,
	/// Whether to verify that the result does not touch itself. By construction it
	/// does not; the check is a safeguard against rounding errors. On by default.
	pub check_self_intersection: bool,
}

impl RemeshOptions {
	/// Options with the given size of the cubes.
	#[must_use]
	pub fn new(cell: f64) -> Self {
		Self {
			cell,
			check_self_intersection: true,
		}
	}
}

/// Rebuilds a watertight surface around a set of triangles.
///
/// The triangles may have holes, cross each other, overlap, or not be connected at
/// all. Parts that overlap are united. Triangles that share edges are made to agree
/// about the outside; separate patches that face the wrong way count as holes.
/// Surfaces that enclose nothing, such as single sheets, vanish.
///
/// Every new vertex lies on the input where that is possible, but the old vertices
/// are not kept. Use [`repair`](crate::repair) to keep the shape of a mesh that has
/// only small defects.
///
/// # Errors
/// Fails if the mesh or the options are unusable, if there would be too many cells,
/// or if nothing encloses a volume at this resolution.
pub fn remesh(mesh: &Mesh, options: &RemeshOptions) -> Result<WatertightMesh, Error> {
	if !(options.cell > 0.0 && options.cell.is_finite()) {
		return Err(Error::InvalidOptions("the cell size must be positive and finite"));
	}
	mesh.validate()?;
	// Patches that face different ways would cancel each other out.
	let mesh = &oriented(mesh);
	let mut lattice = Lattice::new(mesh, options.cell)?;
	let cells = lattice.crossed_cells(mesh)?;
	let mut result = Mesh::default();
	let mut vertices: BTreeMap<(Node, Node), u32> = BTreeMap::new();
	for cell in cells {
		for tetrahedron in tetrahedra(cell) {
			let inside = tetrahedron.map(|n| lattice.contains(n));
			for triangle in separate(tetrahedron, inside).into_iter().flatten() {
				let corners = triangle.map(|(a, b)| {
					let edge = (a.min(b), a.max(b));
					*vertices.entry(edge).or_insert_with(|| {
						result.positions.push(lattice.vertex(edge));
						result.positions.len() as u32 - 1
					})
				});
				result.triangles.push(corners);
			}
		}
	}
	if result.triangles.is_empty() || mesh.triangles.is_empty() {
		return Err(Unrepaired::Empty.into());
	}
	let result = WatertightMesh::new(result, Vec::new())?;
	if options.check_self_intersection
		&& let Some(pair) = result.mesh().self_intersections(1).first()
	{
		let corner = result.mesh().triangles[pair[0] as usize][0];
		return Err(Unrepaired::SelfIntersection(result.mesh().positions[corner as usize]).into());
	}
	Ok(result)
}

struct Lattice {
	origin: Vec3,
	cell: f64,
	field: Field,
	/// Whether the corners looked at so far are inside.
	known: BTreeMap<Node, bool>,
}

impl Lattice {
	fn new(mesh: &Mesh, cell: f64) -> Result<Self, Error> {
		let used = || mesh.triangles.iter().flatten().map(|&v| mesh.positions[v as usize]);
		let low = used().fold(Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY), |m, p| {
			Vec3::new(m.x.min(p.x), m.y.min(p.y), m.z.min(p.z))
		});
		let size = used().map(|p| (p.x - low.x).max(p.y - low.y).max(p.z - low.z)).fold(0.0, f64::max);
		if size / cell > 1e6 {
			return Err(Error::TooManyCells);
		}
		// Flat sides often lie on round numbers. Odd offsets keep corners away from them.
		let origin = low - Vec3::new(1.387, 1.429, 1.311) * cell;
		Ok(Self {
			origin,
			cell,
			field: Field::new(mesh, mesh.triangles.iter().copied()),
			known: BTreeMap::new(),
		})
	}

	fn position(&self, n: Node) -> Vec3 {
		self.origin + Vec3::new(f64::from(n[0]), f64::from(n[1]), f64::from(n[2])) * self.cell
	}

	fn contains(&mut self, n: Node) -> bool {
		if let Some(&known) = self.known.get(&n) {
			return known;
		}
		let inside = self.field.contains(self.position(n));
		self.known.insert(n, inside);
		inside
	}

	/// All cubes with corners on both sides of the surface.
	///
	/// A part of the surface that stays away from all triangles cannot exist, because
	/// the winding number has no extrema in empty space. So starting at the triangles
	/// and following the surface from cube to cube finds it completely, even across
	/// holes. That also makes sure that the result is closed.
	fn crossed_cells(&mut self, mesh: &Mesh) -> Result<BTreeSet<Node>, Error> {
		let mut seen: BTreeSet<Node> = BTreeSet::new();
		for t in &mesh.triangles {
			self.cover(t.map(|v| mesh.positions[v as usize]), &mut seen)?;
		}
		let mut queue: Vec<Node> = seen.iter().copied().collect();
		let mut crossed = BTreeSet::new();
		while let Some(cell) = queue.pop() {
			let corners: [bool; 8] = std::array::from_fn(|i| self.contains(corner(cell, i)));
			if corners.iter().all(|&c| c == corners[0]) {
				continue;
			}
			crossed.insert(cell);
			for axis in 0..3 {
				for side in 0..2 {
					let mut face = (0..8).filter(|i| i >> axis & 1 == side).map(|i| corners[i]);
					let first = face.next();
					if face.all(|c| Some(c) == first) {
						continue;
					}
					let mut next = cell;
					next[axis] += if side == 1 { 1 } else { -1 };
					if seen.insert(next) {
						queue.push(next);
					}
				}
			}
			if seen.len() > MAX_CELLS {
				return Err(Error::TooManyCells);
			}
		}
		Ok(crossed)
	}

	/// Adds the cubes around a triangle, by dividing it until the pieces are small.
	fn cover(&self, triangle: [Vec3; 3], cells: &mut BTreeSet<Node>) -> Result<(), Error> {
		let index = |p: Vec3| {
			let d = (p - self.origin) * (1.0 / self.cell);
			[d.x, d.y, d.z].map(|x| x.floor() as i32)
		};
		let mut stack = vec![triangle];
		while let Some(t) = stack.pop() {
			let corners = t.map(index);
			let range = [0, 1, 2].map(|k| {
				(
					corners.iter().map(|c| c[k]).min().unwrap_or(0),
					corners.iter().map(|c| c[k]).max().unwrap_or(0),
				)
			});
			if range.iter().all(|(low, high)| high - low <= 1) {
				for x in range[0].0..=range[0].1 {
					for y in range[1].0..=range[1].1 {
						cells.extend((range[2].0..=range[2].1).map(|z| [x, y, z]));
					}
				}
				if cells.len() > MAX_CELLS {
					return Err(Error::TooManyCells);
				}
				continue;
			}
			let length = |i: usize| (t[(i + 1) % 3] - t[i]).length();
			let i = (1..3).fold(0, |m, i| if length(i) > length(m) { i } else { m });
			let middle = (t[i] + t[(i + 1) % 3]) * 0.5;
			let opposite = t[(i + 2) % 3];
			stack.extend([[t[i], middle, opposite], [middle, t[(i + 1) % 3], opposite]]);
		}
		Ok(())
	}

	/// Where the surface passes between an inner and an outer corner.
	fn vertex(&mut self, (a, b): (Node, Node)) -> Vec3 {
		let (from, to) = (self.position(a), self.position(b));
		let at = |t: f64| from + (to - from) * t;
		let start = self.contains(a);
		let crossings = self.field.crossings(from, to);
		let t = match crossings.as_slice() {
			[] => {
				let (mut low, mut high) = (0.0, 1.0);
				for _ in 0..HALVINGS {
					let middle = (low + high) * 0.5;
					if self.field.contains(at(middle)) == start {
						low = middle;
					} else {
						high = middle;
					}
				}
				(low + high) * 0.5
			}
			[only] => *only,
			several => {
				// The first one behind which the other side begins.
				let changes = |w: &&[f64]| self.field.contains(at((w[0] + w[1]) * 0.5)) != start;
				several.windows(2).find(changes).map_or(several[several.len() - 1], |w| w[0])
			}
		};
		at(t.clamp(MARGIN, 1.0 - MARGIN)).canonical()
	}
}

/// The corners of a cube; the bits of the number select the upper side of each axis.
fn corner(cell: Node, i: usize) -> Node {
	std::array::from_fn(|axis| cell[axis] + (i >> axis & 1) as i32)
}

/// Divides a cube into the six tetrahedra around its diagonal. Neighbouring cubes
/// divide their common side in the same way.
fn tetrahedra(cell: Node) -> [[Node; 4]; 6] {
	[[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]].map(|[first, second]| {
		let (one, two) = (1 << first, 1 << first | 1 << second);
		[0, one, two, 7].map(|i| corner(cell, i))
	})
}

type Edge = (Node, Node);

/// Separates the inner from the outer corners of a tetrahedron by up to two
/// triangles, whose corners lie on its edges. They face the outer corners.
fn separate(corners: [Node; 4], inside: [bool; 4]) -> [Option<[Edge; 3]>; 2] {
	let pick = |wanted: bool| -> Vec<Node> { (0..4).filter(|&i| inside[i] == wanted).map(|i| corners[i]).collect() };
	let (inner, outer) = (pick(true), pick(false));
	let triangles: Vec<[Edge; 3]> = match (inner.as_slice(), outer.as_slice()) {
		([a], [b, c, d]) => vec![[(*a, *b), (*a, *c), (*a, *d)]],
		([b, c, d], [a]) => vec![[(*b, *a), (*c, *a), (*d, *a)]],
		([a, b], [c, d]) => vec![[(*a, *c), (*a, *d), (*b, *d)], [(*a, *c), (*b, *d), (*b, *c)]],
		_ => Vec::new(),
	};
	let face_outwards = |t: &[Edge; 3]| {
		// Twice the middle of every edge, in lattice units. Moving the corners along the
		// edges never turns the triangle over, so this decides for all positions.
		let [p, q, r] = t.map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
		let (u, v) = (minus(q, p), minus(r, p));
		let normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
		// From an inner to an outer corner.
		let out = minus(t[0].1, t[0].0);
		if (0..3).map(|i| normal[i] * out[i]).sum::<i32>() > 0 {
			*t
		} else {
			[t[0], t[2], t[1]]
		}
	};
	std::array::from_fn(|i| triangles.get(i).map(face_outwards))
}

fn minus(a: Node, b: Node) -> Node {
	std::array::from_fn(|i| a[i] - b[i])
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn every_sign_pattern_gives_a_closed_surface() {
		// All corners around a single cube are outside, so whatever is inside is wrapped.
		for pattern in 1..=255_usize {
			let inside = |n: Node| (0..8).any(|i| pattern >> i & 1 == 1 && corner([0; 3], i) == n);
			let mut vertices: BTreeMap<Edge, u32> = BTreeMap::new();
			let mut mesh = Mesh::default();
			for x in -1..=1 {
				for y in -1..=1 {
					for z in -1..=1 {
						for t in tetrahedra([x, y, z]) {
							for triangle in separate(t, t.map(inside)).into_iter().flatten() {
								mesh.triangles.push(triangle.map(|(a, b)| {
									let next = vertices.len() as u32;
									*vertices.entry((a.min(b), a.max(b))).or_insert_with(|| {
										let at = |n: Node| Vec3::new(f64::from(n[0]), f64::from(n[1]), f64::from(n[2]));
										// Uneven positions along the edges.
										let t = 0.1 + 0.8 * f64::from(next * 7 % 11) / 10.0;
										mesh.positions.push(at(a.min(b)) + (at(a.max(b)) - at(a.min(b))) * t);
										next
									})
								}));
							}
						}
					}
				}
			}
			let report = mesh.check();
			assert!(
				report.is_watertight() && report.non_manifold_vertices == 0 && report.volume > 0.0,
				"{pattern}: {report:?}"
			);
			assert_eq!(mesh.self_intersections(1), Vec::<[u32; 2]>::new(), "{pattern}");
		}
	}
}
