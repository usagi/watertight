//! Rebuilding a closed surface around any set of triangles.
//!
//! Space is divided into cubes of six tetrahedra each. A corner is inside if the
//! winding number says so, and the new surface separates inner from outer corners
//! within every tetrahedron. As the tetrahedra fill space without gaps or overlaps,
//! the result is closed, manifold and free of self-intersections by construction,
//! no matter what the input looks like.
//!
//! Where the input passes through an edge of a tetrahedron several times, as at thin
//! walls and at sharp edges that just reach through, the edge gets a corner in between
//! and all tetrahedra around it are divided. They still fill space.
//!
//! Sheets that enclose nothing can get a thickness. That only changes what counts as
//! inside, see `shape.rs`.
//!
//! Sharp edges come back in the same spirit. Where one passes through the side between
//! two tetrahedra, both of them bend their surface at the same point there, and a
//! corner becomes a vertex inside its tetrahedron. The outline of the surface within a
//! tetrahedron is then still a simple loop around a convex body. Connecting such a loop
//! to a single point inside, or on one of the sides, never makes triangles cross.

use crate::lookup::{Known, Lookup};
use crate::math::{Vec3, segment_distance};
use crate::repair::oriented;
use crate::shape::{Shape, Source};
use crate::{Error, Mesh, Unrepaired, WatertightMesh};
use std::collections::BTreeSet;

const MAX_CELLS: usize = 1 << 23;
/// New vertices keep this distance from the corners, as a part of the edge length.
const MARGIN: f64 = 1e-3;
/// Halvings to locate the surface across a hole.
const HALVINGS: u32 = 12;

/// Planes meet in a sharp edge if the cosine between them is below this, about ten degrees.
const SMOOTH: f64 = 0.985;
/// Three planes with a smaller volume between their normals do not define a corner.
const FLAT: f64 = 0.01;
/// Bends and corners must lie on the input up to this part of a cell. This rules out
/// those that only continuing a curved surface in a straight line would give.
const NEAR: f64 = 0.01;

/// How often edges may be divided. An edge that the input still passes through several
/// times can leave a tunnel that does not exist, so this is more than what is usually
/// needed. Where the input passes many times, dividing would hardly come to an end;
/// there, one division counts as many.
const LEVELS: u32 = 24;
/// No division may make a tetrahedron thinner than this part of a cell. Rounding errors
/// are far smaller, so they cannot turn it over.
const THINNEST: f64 = 1e-9;
/// Corners in between keep this distance from the ends, as a part of the edge length.
const APART: f64 = 0.01;
/// Walls and gaps thinner than this part of an edge are ignored.
const THIN: f64 = 0.001;

type Node = [i32; 3];
/// The numbers of two corners, in ascending order.
type Edge = (u32, u32);
/// A point and the normal of the triangle there.
type Plane = (Vec3, Vec3);

/// Settings for [`remesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemeshOptions {
	/// Edge length of the cubes. Most details smaller than this get lost. Thin walls and
	/// sharp edges are kept, but some corners are cut off by up to about half of this.
	pub cell: f64,
	/// Whether to verify that the result does not touch itself. By construction it
	/// does not; the check is a safeguard against rounding errors. On by default.
	pub check_self_intersection: bool,
	/// Thickness for parts that are only sheets, such as cloth, hair and paper. If it is
	/// zero, as by default, they vanish wherever they enclose nothing.
	///
	/// Everything within half of this distance of a sheet becomes solid, with round
	/// borders. Connected triangles are a sheet if their openings are larger than
	/// [`opening`](Self::opening), or if they are closed but much thinner than this.
	///
	/// This may be less than the size of the cubes, except for hairs and other parts that
	/// are thin in two directions. They need at least about that size to stay in one piece.
	pub thickness: f64,
	/// How large openings may be to be filled: the area that would close them, as a part of
	/// that of the connected triangles around them. It only matters if there is a
	/// [`thickness`](Self::thickness). Without one, everything that can be is filled.
	///
	/// With 0.1, as by default, a skirt or a sleeve stays hollow, while smaller holes in a
	/// body are filled. That suits clothes. With 0.5, a box that lacks one side is filled as
	/// well, and a flag still gets its thickness. That suits solids for printing.
	pub opening: f64,
}

impl RemeshOptions {
	/// Options with the given size of the cubes.
	#[must_use]
	pub fn new(cell: f64) -> Self {
		Self {
			cell,
			check_self_intersection: true,
			thickness: 0.0,
			opening: 0.1,
		}
	}
}

/// Rebuilds a watertight surface around a set of triangles.
///
/// The triangles may have holes, cross each other, overlap, or not be connected at
/// all. Parts that overlap are united. Triangles that share edges are made to agree
/// about the outside; separate patches that face the wrong way count as holes.
/// Surfaces that enclose nothing, such as single sheets, vanish unless they get a
/// [thickness](RemeshOptions::thickness).
///
/// Every new vertex lies on the input where that is possible. Sharp edges are kept,
/// including those where parts cross each other, and so are most corners. The old
/// vertices are not kept. Use [`repair`](crate::repair) to keep the shape of a mesh
/// that has only small defects.
///
/// # Errors
/// Fails if the mesh or the options are unusable, if there would be too many cells,
/// or if nothing encloses a volume at this resolution.
pub fn remesh(mesh: &Mesh, options: &RemeshOptions) -> Result<WatertightMesh, Error> {
	if !(options.cell > 0.0 && options.cell.is_finite()) {
		return Err(Error::InvalidOptions("the cell size must be positive and finite"));
	}
	if !(options.thickness >= 0.0 && options.thickness.is_finite()) {
		return Err(Error::InvalidOptions("the thickness must be non-negative and finite"));
	}
	if !(options.opening >= 0.0 && options.opening.is_finite()) {
		return Err(Error::InvalidOptions("the size of openings must be non-negative and finite"));
	}
	mesh.validate()?;
	// Patches that face different ways would cancel each other out.
	let (mesh, cancelled) = &oriented(mesh);
	let mut lattice = Lattice::new(mesh, cancelled, options)?;
	let mut triangles = Vec::new();
	let mut bends: Lookup<[u32; 3], Bends> = Lookup::default();
	let cells = lattice.active_cells(mesh)?;
	for part in lattice.divide_all(&cells) {
		lattice.surface(part, &mut bends, &mut triangles);
	}
	// Dividing tetrahedra may leave vertices on edges that are gone.
	let mut numbers = vec![None; lattice.vertices.len()];
	let mut result = Mesh::default();
	for v in triangles.iter_mut().flatten() {
		*v = *numbers[*v as usize].get_or_insert_with(|| {
			result.positions.push(lattice.vertices[*v as usize]);
			result.positions.len() as u32 - 1
		});
	}
	result.triangles = triangles;
	if result.triangles.is_empty() {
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

/// A corner of the lattice, or one added between two others.
struct Corner {
	position: Vec3,
	inside: bool,
	level: u32,
}

/// How the surface bends within the side of a tetrahedron, seen from the vertex with
/// the lower number.
#[derive(Clone, Default)]
struct Bends {
	vertices: Vec<u32>,
	/// The plane between two bends.
	between: Option<Plane>,
}

/// What happens between two corners.
#[derive(Clone, Copy)]
enum Passage {
	/// Nothing: they are on the same side.
	None,
	/// The surface passes through this vertex.
	Vertex(u32),
	/// The edge is divided at this corner.
	Divided(u32),
}

struct Lattice {
	origin: Vec3,
	cell: f64,
	shape: Shape,
	corners: Vec<Corner>,
	numbers: Lookup<Node, u32>,
	passages: Lookup<Edge, Passage>,
	/// The vertices of the result.
	vertices: Vec<Vec3>,
	/// The input at every vertex, if it lies on it.
	planes: Vec<Option<Plane>>,
}

impl Lattice {
	fn new(mesh: &Mesh, cancelled: &[[u32; 3]], options: &RemeshOptions) -> Result<Self, Error> {
		let cell = options.cell;
		let used = || {
			mesh.triangles
				.iter()
				.chain(cancelled)
				.flatten()
				.map(|&v| mesh.positions[v as usize])
		};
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
			shape: Shape::new(mesh, cancelled, options.thickness, options.opening),
			corners: Vec::new(),
			numbers: Lookup::default(),
			passages: Lookup::default(),
			vertices: Vec::new(),
			planes: Vec::new(),
		})
	}

	fn lattice_point(&self, n: Node) -> Vec3 {
		self.origin + Vec3::new(f64::from(n[0]), f64::from(n[1]), f64::from(n[2])) * self.cell
	}

	fn corner(&mut self, n: Node) -> u32 {
		if let Some(&known) = self.numbers.get(&n) {
			return known;
		}
		let number = self.add_corner(self.lattice_point(n), 0);
		self.numbers.insert(n, number);
		number
	}

	fn add_corner(&mut self, position: Vec3, level: u32) -> u32 {
		self.corners.push(Corner {
			position,
			inside: self.shape.contains(position),
			level,
		});
		self.corners.len() as u32 - 1
	}

	fn add_vertex(&mut self, position: Vec3) -> u32 {
		self.vertices.push(position.canonical());
		self.planes.push(None);
		self.vertices.len() as u32 - 1
	}

	fn position(&self, corner: u32) -> Vec3 {
		self.corners[corner as usize].position
	}

	/// All cubes with an edge through which the surface passes.
	///
	/// A part of the surface that stays away from all triangles cannot exist, because
	/// the winding number has no extrema in empty space. So starting at the triangles
	/// and following the surface from cube to cube finds it completely, even across
	/// holes. All cubes around such an edge are included, so the result is closed.
	fn active_cells(&mut self, mesh: &Mesh) -> Result<Vec<Node>, Error> {
		let mut seen: Known<Node> = Known::default();
		for t in &mesh.triangles {
			self.cover(t.map(|v| mesh.positions[v as usize]), &mut seen)?;
		}
		self.cover_sheets(&mut seen)?;
		let mut queue: Vec<Node> = seen.iter().copied().collect();
		// The table has no order of its own.
		queue.sort_unstable();
		let mut active = Vec::new();
		while let Some(cell) = queue.pop() {
			let mut is_active = false;
			// The edges of the tetrahedra lead from a corner to one with more bits.
			for (i, j) in (0..8).flat_map(|i| (i + 1..8).filter(move |j| i & j == i).map(move |j| (i, j))) {
				let (a, b) = (self.corner(corner(cell, i)), self.corner(corner(cell, j)));
				if matches!(self.passage(a, b), Passage::None) {
					continue;
				}
				is_active = true;
				// Along the axes in which the edge does not extend, it is on a side.
				for shift in (0..8).filter(|shift| shift & (i ^ j) == 0) {
					let next = std::array::from_fn(|k| match (shift >> k & 1, i >> k & 1) {
						(0, _) => cell[k],
						(_, 0) => cell[k] - 1,
						_ => cell[k] + 1,
					});
					if seen.insert(next) {
						queue.push(next);
					}
				}
			}
			if is_active {
				active.push(cell);
			}
			if seen.len() > MAX_CELLS {
				return Err(Error::TooManyCells);
			}
		}
		active.sort_unstable();
		Ok(active)
	}

	/// Adds the cubes around the surfaces of sheets, which keep a distance from them.
	fn cover_sheets(&self, cells: &mut Known<Node>) -> Result<(), Error> {
		let (sheets, radius) = self.shape.sheets();
		let reach = (radius / self.cell).ceil();
		if reach > 1e3 {
			return Err(Error::TooManyCells);
		}
		let mut middle = Known::default();
		for t in sheets {
			self.cover(*t, &mut middle)?;
		}
		let around = -(reach as i32)..=reach as i32;
		for [x, y, z] in middle {
			for (i, j) in around.clone().flat_map(|i| around.clone().map(move |j| (i, j))) {
				cells.extend(around.clone().map(|k| [x + i, y + j, z + k]));
				if cells.len() > MAX_CELLS {
					return Err(Error::TooManyCells);
				}
			}
		}
		Ok(())
	}

	/// Adds the cubes around a triangle, by dividing it until the pieces are small.
	fn cover(&self, triangle: [Vec3; 3], cells: &mut Known<Node>) -> Result<(), Error> {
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

	fn passage(&mut self, a: u32, b: u32) -> Passage {
		let edge = (a.min(b), a.max(b));
		if let Some(&known) = self.passages.get(&edge) {
			return known;
		}
		let level = self.corners[a as usize].level.max(self.corners[b as usize].level);
		let found = self.find_passage(edge, level);
		self.passages.insert(edge, found);
		found
	}

	fn find_passage(&mut self, (a, b): Edge, level: u32) -> Passage {
		let (from, to) = (self.position(a), self.position(b));
		let (start, end) = (self.corners[a as usize].inside, self.corners[b as usize].inside);
		let at = |t: f64| from + (to - from) * t;
		// Then only the first change matters, if there has to be one.
		let is_last = level >= LEVELS;
		if is_last && start == end {
			return Passage::None;
		}
		let crossings = self.shape.crossings(from, to);
		if crossings.is_empty() {
			if start == end {
				return Passage::None;
			}
			// Across a hole.
			let (mut low, mut high) = (0.0, 1.0);
			for _ in 0..HALVINGS {
				let middle = (low + high) * 0.5;
				if self.shape.contains(at(middle)) == start {
					low = middle;
				} else {
					high = middle;
				}
			}
			return Passage::Vertex(self.add_vertex(at((low + high) * 0.5)));
		}
		// The crossings at which the side really changes.
		let mut changes: Vec<(f64, Source)> = Vec::new();
		let mut side = start;
		for (i, &(t, source)) in crossings.iter().enumerate() {
			let next = match crossings.get(i + 1) {
				None => end,
				Some(&(u, _)) if u - t > THIN => self.shape.contains(at((t + u) * 0.5)),
				Some(_) => side,
			};
			if next != side {
				changes.push((t, source));
				side = next;
				if is_last {
					break;
				}
			}
		}
		if !is_last {
			let middle = |w: &[(f64, Source)]| (w[0].0 + w[1].0) * 0.5;
			let widest = changes
				.windows(2)
				.filter(|w| (APART..=1.0 - APART).contains(&middle(w)))
				.reduce(|v, w| if w[1].0 - w[0].0 > v[1].0 - v[0].0 { w } else { v });
			if let Some(w) = widest {
				let count = (changes.len() as u32 - 1).saturating_pow(3);
				return Passage::Divided(self.add_corner(at(middle(w)), level.saturating_add(count)));
			}
		}
		if start == end {
			return Passage::None;
		}
		let Some(&(t, source)) = changes.first() else {
			return Passage::None;
		};
		let vertex = self.add_vertex(at(t.clamp(MARGIN, 1.0 - MARGIN)));
		self.planes[vertex as usize] = self.shape.normal(source, at(t)).map(|normal| (at(t), normal));
		Passage::Vertex(vertex)
	}

	/// Divides the tetrahedra of all these cubes.
	///
	/// Edges whose division makes one of them too thin are not divided after all. As
	/// that holds for all tetrahedra around such an edge, they still fit together.
	fn divide_all(&mut self, cells: &[Node]) -> Vec<[u32; 4]> {
		loop {
			let mut parts = Vec::new();
			let mut refused = BTreeSet::new();
			for &cell in cells {
				for tetrahedron in tetrahedra(cell) {
					let tetrahedron = tetrahedron.map(|n| self.corner(n));
					self.divide(tetrahedron, &mut parts, &mut refused);
				}
			}
			if refused.is_empty() {
				return parts;
			}
			for edge in refused {
				let undivided = self.find_passage(edge, LEVELS);
				self.passages.insert(edge, undivided);
			}
		}
	}

	/// Divides a tetrahedron at the corners added on its edges.
	///
	/// The longest edge comes first, and numbers decide between equal ones. As that does
	/// not depend on the tetrahedron, neighbours divide their common side in the same way.
	fn divide(&mut self, tetrahedron: [u32; 4], parts: &mut Vec<[u32; 4]>, refused: &mut BTreeSet<Edge>) {
		let mut stack = vec![tetrahedron];
		while let Some(t) = stack.pop() {
			let mut first: Option<(f64, Edge, u32)> = None;
			for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
				let edge = (t[i].min(t[j]), t[i].max(t[j]));
				if let Passage::Divided(middle) = self.passage(t[i], t[j]) {
					let length = (self.position(edge.1) - self.position(edge.0)).length();
					if first.is_none_or(|(l, e, _)| length.total_cmp(&l).then(edge.cmp(&e)).is_gt()) {
						first = Some((length, edge, middle));
					}
				}
			}
			let Some((_, (a, b), middle)) = first else {
				parts.push(t);
				continue;
			};
			// Replacing one corner keeps the orientation.
			let halves = [a, b].map(|old| t.map(|v| if v == old { middle } else { v }));
			if halves.iter().any(|&t| self.height(t) < THINNEST * self.cell) {
				refused.insert((a, b));
			} else {
				stack.extend(halves);
			}
		}
	}

	/// The smallest height of a tetrahedron, which is negative if it is turned over.
	fn height(&self, tetrahedron: [u32; 4]) -> f64 {
		let [a, b, c, d] = tetrahedron.map(|c| self.position(c));
		let area = |a: Vec3, b: Vec3, c: Vec3| (b - a).cross(c - a).length();
		let largest = area(a, b, c).max(area(a, b, d)).max(area(a, c, d)).max(area(b, c, d));
		(b - a).cross(c - a).dot(d - a) / largest
	}

	/// Adds the surface within a tetrahedron.
	fn surface(&mut self, tetrahedron: [u32; 4], bends: &mut Lookup<[u32; 3], Bends>, triangles: &mut Vec<[u32; 3]>) {
		let edges = separate(tetrahedron, tetrahedron.map(|c| self.corners[c as usize].inside));
		let mut crossed = Vec::with_capacity(4);
		for &(a, b) in &edges {
			if let Passage::Vertex(v) = self.passage(a, b) {
				crossed.push(v);
			}
		}
		let mut planes: Vec<Plane> = Vec::new();
		let mut paths = Vec::with_capacity(4);
		for (i, &v) in crossed.iter().enumerate() {
			let next = (i + 1) % crossed.len();
			let w = crossed[next];
			planes.extend(self.planes[v as usize]);
			let side = side(edges[i], edges[next]);
			let found = match bends.get(&side) {
				Some(known) => known.clone(),
				None => self.find_bends(side, v.min(w), v.max(w)),
			};
			planes.extend(found.between);
			let mut path = found.vertices.clone();
			if v > w {
				path.reverse();
			}
			path.insert(0, v);
			paths.push(path);
			bends.insert(side, found);
		}
		let bent = paths.iter().any(|p| p.len() > 1);
		let tip = if bent { self.find_tip(tetrahedron, planes) } else { None };
		let tip = tip.or_else(|| {
			// Several bends on one side need a point off that side.
			let i = paths.iter().position(|p| p.len() > 2)?;
			let others = (1..paths.len()).flat_map(|k| &paths[(i + k) % paths.len()][1..]);
			let at = |v: u32| self.vertices[v as usize];
			let along = paths[i][1..]
				.iter()
				.flat_map(|&a| others.clone().map(move |&b| (at(a) + at(b)) * 0.5));
			along.into_iter().find(|&p| self.shape.is_near(p, NEAR * self.cell)).or_else(|| {
				let all: Vec<u32> = paths.iter().flatten().copied().collect();
				Some(all.iter().fold(Vec3::default(), |sum, &v| sum + at(v)) * (1.0 / all.len() as f64))
			})
		});
		let tip = tip.map(|p| self.add_vertex(p));
		triangles.extend(span(&paths, tip));
	}

	fn find_bends(&mut self, side: [u32; 3], v: u32, w: u32) -> Bends {
		let (Some(p), Some(q)) = (self.planes[v as usize], self.planes[w as usize]) else {
			return Bends::default();
		};
		if let Some(bend) = self.bend(side, p, q) {
			return Bends {
				vertices: vec![self.add_vertex(bend)],
				between: None,
			};
		}
		let corners = side.map(|c| self.position(c));
		for r in self.shape.planes_through(&corners, SMOOTH) {
			if let (Some(a), Some(b)) = (self.bend(side, p, r), self.bend(side, r, q))
				&& is_simple(
					[self.vertices[v as usize], a, b, self.vertices[w as usize]],
					NEAR * NEAR * self.cell,
				)
				&& self.shape.is_near((a + b) * 0.5, NEAR * self.cell)
			{
				return Bends {
					vertices: vec![self.add_vertex(a), self.add_vertex(b)],
					between: Some(r),
				};
			}
		}
		Bends::default()
	}

	/// Where the sharp edge between two planes passes through the side of a tetrahedron.
	fn bend(&self, side: [u32; 3], (p, m): Plane, (q, n): Plane) -> Option<Vec3> {
		if m.dot(n).abs() > SMOOTH {
			return None;
		}
		let [a, b, c] = side.map(|c| self.position(c));
		let normal = (b - a).cross(c - a);
		// The directions of both planes within the side.
		let (u, v) = (normal.cross(m), normal.cross(n));
		let point = p + u * ((q - p).cross(v).dot(normal) / u.cross(v).dot(normal));
		// This also refuses what is not a number, if the planes do not meet there.
		let inside = is_within(point, &[a, b, c], MARGIN);
		(inside && self.shape.is_near(point, NEAR * self.cell)).then_some(point)
	}

	/// The corner within a tetrahedron, also if one of its planes only passes through
	/// sides that the surface does not reach.
	fn find_tip(&self, tetrahedron: [u32; 4], mut planes: Vec<Plane>) -> Option<Vec3> {
		self.tip(tetrahedron, &planes, 0).or_else(|| {
			let sides = sides(tetrahedron).map(|side| side.map(|c| self.position(c)));
			sides
				.iter()
				.flat_map(|side| self.shape.planes_through(side, SMOOTH))
				.find_map(|plane| {
					planes.push(plane);
					let found = self.tip(tetrahedron, &planes, planes.len() - 1);
					planes.pop();
					found
				})
		})
	}

	/// The point within a tetrahedron where three of the planes meet, at least one of
	/// them from the given number on.
	fn tip(&self, tetrahedron: [u32; 4], planes: &[Plane], from: usize) -> Option<Vec3> {
		let volume = |[i, j, k]: [usize; 3]| planes[i].1.dot(planes[j].1.cross(planes[k].1));
		let n = planes.len();
		let [i, j, k] = (0..n)
			.flat_map(|i| (i + 1..n).flat_map(move |j| ((j + 1).max(from)..n).map(move |k| [i, j, k])))
			.filter(|&t| volume(t).abs() > FLAT)
			.reduce(|a, b| if volume(b).abs() > volume(a).abs() { b } else { a })?;
		let ((o, l), (p, m), (q, n)) = (planes[i], planes[j], planes[k]);
		let shift = n.cross(l) * (p - o).dot(m) + l.cross(m) * (q - o).dot(n);
		let point = o + shift * (1.0 / volume([i, j, k]));
		let corners = tetrahedron.map(|c| self.position(c));
		let inside = (0..4).all(|i| {
			let [a, b, c] = [1, 2, 3].map(|k| corners[(i + k) % 4]);
			let normal = (b - a).cross(c - a);
			(point - a).dot(normal) / (corners[i] - a).dot(normal) > MARGIN
		});
		(inside && self.shape.is_near(point, NEAR * self.cell)).then_some(point)
	}
}

/// The corners of a cube; the bits of the number select the upper side of each axis.
fn corner(cell: Node, i: usize) -> Node {
	std::array::from_fn(|axis| cell[axis] + (i >> axis & 1) as i32)
}

/// Divides a cube into the six tetrahedra around its diagonal. Neighbouring cubes
/// divide their common side in the same way. All have the same orientation.
fn tetrahedra(cell: Node) -> [[Node; 4]; 6] {
	[[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]].map(|[first, second]| {
		let (one, two) = (1 << first, 1 << first | 1 << second);
		let even = (first + 1) % 3 == second;
		let [p, q] = if even { [one, two] } else { [two, one] };
		[0, p, q, 7].map(|i| corner(cell, i))
	})
}

/// The edges of a tetrahedron between inner and outer corners, in the order in which
/// the surface between them passes. It faces the outer corners.
fn separate([a, b, c, d]: [u32; 4], inside: [bool; 4]) -> Vec<Edge> {
	// All arrangements with the corners of the smaller group first, by even swaps only.
	let one = |[a, b, c, d]: [u32; 4]| vec![(a, b), (a, c), (a, d)];
	let two = |[a, b, c, d]: [u32; 4]| vec![(a, c), (a, d), (b, d), (b, c)];
	let number = (0..4).filter(|&i| inside[i]).map(|i| 1 << i).sum::<u32>();
	let mut edges = match number.min(15 - number) {
		1 => one([a, b, c, d]),
		2 => one([b, a, d, c]),
		4 => one([c, a, b, d]),
		7 => one([d, a, c, b]),
		3 => two([a, b, c, d]),
		5 => two([a, c, d, b]),
		6 => two([b, c, a, d]),
		_ => return Vec::new(),
	};
	// With the outer corners first, it faces the wrong way.
	if number == 7 || number > 8 {
		edges.reverse();
	}
	edges
}

fn sides([a, b, c, d]: [u32; 4]) -> [[u32; 3]; 4] {
	[[a, b, c], [a, b, d], [a, c, d], [b, c, d]].map(|mut side| {
		side.sort_unstable();
		side
	})
}

/// Whether a point in the plane of a triangle is within it and stays away from its
/// sides, in parts of the height.
fn is_within(p: Vec3, &[a, b, c]: &[Vec3; 3], margin: f64) -> bool {
	let normal = (b - a).cross(c - a);
	[(a, b), (b, c), (c, a)]
		.iter()
		.all(|&(a, b)| (b - a).cross(p - a).dot(normal) > margin * normal.dot(normal))
}

/// The side of a tetrahedron that has both edges.
fn side((a, b): Edge, (c, d): Edge) -> [u32; 3] {
	let mut corners = if a == c || b == c { [a, b, d] } else { [a, b, c] };
	corners.sort_unstable();
	corners
}

/// Whether the ends of a line of three parts, all in one plane, stay apart.
fn is_simple([a, b, c, d]: [Vec3; 4], distance: f64) -> bool {
	let normal = |p: Vec3, q: Vec3, r: Vec3| (q - p).cross(r - p);
	let between = |p: Vec3, q: Vec3, r: Vec3, s: Vec3| normal(p, q, r).dot(normal(p, q, s)) < 0.0;
	let crossing = between(a, b, c, d) && between(c, d, a, b);
	let ends = [(a, c, d), (b, c, d), (c, a, b), (d, a, b)];
	!crossing && ends.iter().all(|&(p, q, r)| segment_distance(p, q, r) > distance)
}

/// Fills an outline with triangles around a point within the tetrahedron, or else
/// around a bend. The outline consists of one path for each side.
///
/// Without a point inside, no side may have several bends. Then no other point of the
/// outline is on the same side as a bend, except for its neighbours.
fn span(paths: &[Vec<u32>], tip: Option<u32>) -> Vec<[u32; 3]> {
	let outline: Vec<u32> = paths.iter().flatten().copied().collect();
	let n = outline.len();
	let at = |i: usize| outline[i % n];
	if let Some(c) = tip {
		return (0..n).map(|i| [at(i), at(i + 1), c]).collect();
	}
	let first = paths.iter().position(|p| p.len() > 1).map_or(0, |i| i + 1);
	(1..n.saturating_sub(1))
		.map(|i| [at(first), at(first + i), at(first + i + 1)])
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::collections::BTreeMap;

	#[test]
	fn every_sign_pattern_gives_a_closed_surface() {
		let mut state = 7_u64;
		let mut random = || {
			state = state
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			(state >> 11) as f64 / (1_u64 << 53) as f64
		};
		// All corners around a single cube are outside, so whatever is inside is wrapped.
		// Bends and corners are at random places, in none, some, or all of the tetrahedra.
		for (pattern, share) in (1..=255_usize).flat_map(|p| [0.0, 0.5, 1.0].map(|s| (p, s))) {
			let mut numbers: BTreeMap<Node, u32> = BTreeMap::new();
			let mut corners: Vec<(Vec3, bool)> = Vec::new();
			let mut vertices: BTreeMap<Edge, u32> = BTreeMap::new();
			let mut bends: BTreeMap<[u32; 3], Vec<u32>> = BTreeMap::new();
			let mut mesh = Mesh::default();
			for i in 0..27 {
				for t in tetrahedra([i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1]) {
					let t = t.map(|n| {
						*numbers.entry(n).or_insert_with(|| {
							let inside = (0..8).any(|i| pattern >> i & 1 == 1 && corner([0; 3], i) == n);
							corners.push((Vec3::new(f64::from(n[0]), f64::from(n[1]), f64::from(n[2])), inside));
							corners.len() as u32 - 1
						})
					});
					let mut place = |mesh: &mut Mesh, around: &[u32]| {
						let weights: Vec<f64> = around.iter().map(|_| 0.002 + random()).collect();
						let sum = around
							.iter()
							.zip(&weights)
							.fold(Vec3::default(), |sum, (&c, w)| sum + corners[c as usize].0 * *w);
						mesh.positions.push(sum * (1.0 / weights.iter().sum::<f64>()));
						(mesh.positions.len() as u32 - 1, random() < share)
					};
					let edges = separate(t, t.map(|c| corners[c as usize].1));
					let crossed: Vec<u32> = edges
						.iter()
						.map(|&(a, b)| *vertices.entry((a.min(b), a.max(b))).or_insert_with(|| place(&mut mesh, &[a, b]).0))
						.collect();
					let mut paths = Vec::new();
					for (i, &v) in crossed.iter().enumerate() {
						let next = (i + 1) % edges.len();
						let w = crossed[next];
						let side = side(edges[i], edges[next]);
						let path = bends.entry(side).or_insert_with(|| {
							let points = [place(&mut mesh, &side), place(&mut mesh, &side)];
							let mut chosen: Vec<u32> = points.iter().filter(|p| p.1).map(|p| p.0).collect();
							// Two bends in the wrong order would make the line cross itself.
							if let &[a, b] = chosen.as_slice()
								&& !is_simple([v.min(w), a, b, v.max(w)].map(|i| mesh.positions[i as usize]), 0.0)
							{
								chosen.reverse();
							}
							chosen
						});
						let mut path = path.clone();
						if v > w {
							path.reverse();
						}
						path.insert(0, v);
						paths.push(path);
					}
					let (tip, wanted) = place(&mut mesh, &t);
					let several = paths.iter().any(|p| p.len() > 2);
					let tip = (!edges.is_empty() && (wanted || several)).then_some(tip);
					mesh.triangles.extend(span(&paths, tip));
				}
			}
			let report = mesh.check();
			assert!(
				report.misoriented_edges == 0
					&& report.non_manifold_edges == 0
					&& report.boundary_edges == 0
					&& report.non_manifold_vertices == 0
					&& report.volume > 0.0,
				"{pattern}: {report:?}"
			);
			assert_eq!(mesh.self_intersections(1), Vec::<[u32; 2]>::new(), "{pattern}");
		}
	}
}
