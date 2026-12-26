//! Repairing small defects of a mesh without changing its shape.

use crate::intersect::{Bounds, Tree};
use crate::math::{Vec3, atan2, segment_distance};
use crate::winding::Field;
use crate::{Error, Mesh, Unrepaired, WatertightMesh};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

/// How often merging and splitting may be repeated.
const MAX_ROUNDS: usize = 32;

type Triangle = [u32; 3];

/// Settings for [`repair`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepairOptions {
	/// Vertices at open edges are merged if they are closer together than this, and
	/// gaps narrower than this are closed. What is closed already is only merged like
	/// that if there is no result otherwise. Zero merges only vertices at the very same position.
	pub tolerance: f64,
	/// Holes with more edges than this are not filled but reported as an error.
	pub max_hole_edges: usize,
	/// Whether to refuse results that cross or touch themselves. On by default.
	pub check_self_intersection: bool,
}

impl RepairOptions {
	/// Options with the given tolerance that fill holes of up to 100 edges.
	#[must_use]
	pub fn new(tolerance: f64) -> Self {
		Self {
			tolerance,
			max_hole_edges: 100,
			check_self_intersection: true,
		}
	}
}

/// What a repair has changed. Everything is zero if the mesh was fine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Changes {
	/// Vertices merged into others.
	pub merged_vertices: usize,
	/// Triangles removed because they had no area, or lay flat on another one.
	pub removed_triangles: usize,
	/// Triangles divided because a vertex of a neighbour lay on their edge.
	pub divided_triangles: usize,
	/// Edges of more than two triangles that were divided up between the solids that
	/// meet there. These still touch, which the check for self-intersection refuses.
	pub separated_edges: usize,
	/// Triangles turned around.
	pub flipped_triangles: usize,
	/// Holes filled.
	pub filled_holes: usize,
	/// Triangles added to fill them.
	pub added_triangles: usize,
	/// Vertices added in the middle of holes that the vertices around them cannot fill.
	pub added_vertices: usize,
}

/// A repaired mesh and what was done to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Repaired {
	/// The result.
	pub mesh: WatertightMesh,
	/// The differences to the input.
	pub changes: Changes,
}

/// Closes a mesh that has only small defects, and keeps its shape otherwise.
///
/// Merges vertices, removes triangles without area and doubled ones, closes narrow
/// gaps, turns triangles that face the wrong way and fills holes with flat patches.
/// Positions that need no repair keep their exact values.
///
/// # Errors
/// Fails if the mesh or the options are unusable, or if a defect remains, such as
/// more than two triangles at an edge or a surface that crosses itself. The error
/// tells where. No partial result is ever returned.
pub fn repair(mesh: &Mesh, options: &RepairOptions) -> Result<Repaired, Error> {
	if !(options.tolerance >= 0.0 && options.tolerance.is_finite()) {
		return Err(Error::InvalidOptions("the tolerance must be non-negative and finite"));
	}
	mesh.validate()?;
	// Merging where the surface is closed already may destroy small details, but it also
	// removes tiny folds. So this comes second, if the smaller change was not enough.
	attempt(mesh, options, false).or_else(|first| attempt(mesh, options, true).map_err(|_| first))
}

/// Repairs a mesh and uses the tolerance at open edges only, or else `everywhere`.
fn attempt(mesh: &Mesh, options: &RepairOptions, everywhere: bool) -> Result<Repaired, Error> {
	let mut work = Work::new(mesh);
	work.merge_vertices(0.0, true);
	work.remove_doubled();
	work.merge_vertices(options.tolerance, everywhere);
	for _ in 0..MAX_ROUNDS {
		let before = work.changes;
		work.remove_flat(options.tolerance, everywhere);
		work.remove_doubled();
		work.divide_at_vertices(options.tolerance);
		if work.changes == before {
			break;
		}
	}
	work.orient(true)?;
	work.separate()?;
	// Parts that were separated may be connected in other ways now.
	work.orient(true)?;
	work.fill_holes(options.max_hole_edges)?;
	work.face_outwards();
	work.finish(options)
}

/// The triangles with a common orientation, as far as they are connected, and those
/// that cancelled each other out, each of them once.
pub(crate) fn oriented(mesh: &Mesh) -> (Mesh, Vec<[u32; 3]>) {
	let mut work = Work::new(mesh);
	work.merge_vertices(0.0, true);
	let cancelled = work.remove_doubled();
	// Without the strict check this cannot fail; what remains is for the winding number.
	let _ = work.orient(false);
	let mesh = Mesh {
		positions: work.positions,
		triangles: work.triangles,
	};
	(mesh, cancelled)
}

struct Work {
	positions: Vec<Vec3>,
	triangles: Vec<Triangle>,
	changes: Changes,
}

fn directed(t: Triangle) -> [(u32, u32); 3] {
	[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
}

fn undirected((a, b): (u32, u32)) -> (u32, u32) {
	(a.min(b), a.max(b))
}

/// Cuts a rim that passes a vertex repeatedly into cycles without repetition.
fn simple_cycles(rim: &[u32]) -> Vec<Vec<u32>> {
	let mut cycles = Vec::new();
	let mut open: Vec<u32> = Vec::new();
	for &v in rim {
		if let Some(i) = open.iter().position(|&w| w == v) {
			cycles.push(open.split_off(i));
		}
		open.push(v);
	}
	cycles.push(open);
	cycles
}

impl Work {
	fn new(mesh: &Mesh) -> Self {
		Self {
			positions: mesh.positions.iter().map(|p| p.canonical()).collect(),
			triangles: mesh.triangles.clone(),
			changes: Changes::default(),
		}
	}

	fn at(&self, v: u32) -> Vec3 {
		self.positions[v as usize]
	}

	/// The triangles at every edge.
	fn edges(&self) -> BTreeMap<(u32, u32), Vec<usize>> {
		let mut edges: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
		for (i, &t) in self.triangles.iter().enumerate() {
			for e in directed(t) {
				edges.entry(undirected(e)).or_default().push(i);
			}
		}
		edges
	}

	/// Merges close vertices. The one with the lowest number stays.
	/// Merges vertices that are close together, either all or those at open edges.
	fn merge_vertices(&mut self, tolerance: f64, everywhere: bool) {
		let vertices: Vec<u32> = if everywhere {
			(0..self.positions.len() as u32).collect()
		} else {
			self.open_vertices().into_iter().collect()
		};
		let points = vertices.iter().map(|&v| (v, Bounds::of_points(&[self.at(v)]))).collect();
		let tree = Tree::new(points);
		let mut target: Vec<Option<u32>> = vec![None; self.positions.len()];
		for v in vertices {
			if target[v as usize].is_some() {
				continue;
			}
			target[v as usize] = Some(v);
			let p = self.at(v);
			tree.query(&Bounds::of_points(&[p]).grown(tolerance), |w| {
				if target[w as usize].is_none() && (self.at(w) - p).length() <= tolerance {
					target[w as usize] = Some(v);
					self.changes.merged_vertices += 1;
				}
			});
		}
		for v in self.triangles.iter_mut().flatten() {
			*v = target[*v as usize].unwrap_or(*v);
		}
		self.keep(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
	}

	/// The ends of all edges that only one triangle has.
	fn open_vertices(&self) -> BTreeSet<u32> {
		let edges = self.edges();
		edges
			.iter()
			.filter(|(_, t)| t.len() == 1)
			.flat_map(|((a, b), _)| [*a, *b])
			.collect()
	}

	fn keep(&mut self, mut wanted: impl FnMut(&Triangle) -> bool) {
		let before = self.triangles.len();
		self.triangles.retain(|t| wanted(t));
		self.changes.removed_triangles += before - self.triangles.len();
	}

	/// Removes triangles whose corners lie in a row. Their neighbours meet without
	/// them once they are divided at the corner in the middle. Unless
	/// `everywhere`, the tolerance applies at open edges only.
	fn remove_flat(&mut self, tolerance: f64, everywhere: bool) {
		let edges = self.edges();
		let positions = std::mem::take(&mut self.positions);
		self.keep(|t| {
			let p = t.map(|v| positions[v as usize]);
			let normal = (p[1] - p[0]).cross(p[2] - p[0]);
			let open = || directed(*t).into_iter().any(|e| edges[&undirected(e)].len() == 1);
			let tolerance = if everywhere || open() { tolerance } else { 0.0 };
			normal.dot(normal) > 0.0 && (0..3).all(|i| segment_distance(p[i], p[(i + 1) % 3], p[(i + 2) % 3]) > tolerance)
		});
		self.positions = positions;
	}

	/// Of several triangles with the same corners, those that face each other cancel
	/// out, and one of the rest stays. Returns the corners of those of which none stays.
	fn remove_doubled(&mut self) -> Vec<Triangle> {
		let mut balance: BTreeMap<Triangle, i32> = BTreeMap::new();
		let sorted = |t: &Triangle| {
			let mut s = *t;
			s.sort_unstable();
			// An even number of swaps keeps the orientation.
			let even = directed(*t).contains(&(s[0], s[1]));
			(s, if even { 1 } else { -1 })
		};
		for t in &self.triangles {
			let (key, sign) = sorted(t);
			*balance.entry(key).or_default() += sign;
		}
		let cancelled = balance.iter().filter(|b| *b.1 == 0).map(|b| *b.0).collect();
		self.keep(|t| {
			let (key, sign) = sorted(t);
			let left = balance.entry(key).or_default();
			let stays = left.signum() == sign;
			if stays {
				*left = 0;
			}
			stays
		});
		cancelled
	}

	/// Divides triangles at open edges where the vertex of another open edge lies.
	fn divide_at_vertices(&mut self, tolerance: f64) {
		for _ in 0..MAX_ROUNDS {
			let open: Vec<((u32, u32), usize)> = self
				.edges()
				.into_iter()
				.filter(|(_, t)| t.len() == 1)
				.map(|(e, t)| (e, t[0]))
				.collect();
			let ends = self.open_vertices();
			let tree = Tree::new(ends.iter().map(|&v| (v, Bounds::of_points(&[self.at(v)]))).collect());
			let mut divided: BTreeSet<usize> = BTreeSet::new();
			for ((a, b), t) in open {
				if divided.contains(&t) {
					continue;
				}
				let (p, q) = (self.at(a), self.at(b));
				let mut between: Vec<(f64, u32)> = Vec::new();
				tree.query(&Bounds::of_points(&[p, q]).grown(tolerance), |v| {
					let r = self.at(v);
					let along = (r - p).dot(q - p) / (q - p).dot(q - p);
					if !self.triangles[t].contains(&v) && along > 0.0 && along < 1.0 && segment_distance(r, p, q) <= tolerance {
						between.push((along, v));
					}
				});
				if between.is_empty() {
					continue;
				}
				between.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
				let old = self.triangles[t];
				let i = (0..3).find(|&i| undirected(directed(old)[i]) == (a, b)).unwrap_or(0);
				let ((from, to), opposite) = (directed(old)[i], old[(i + 2) % 3]);
				let mut chain: Vec<u32> = between.into_iter().map(|(_, v)| v).collect();
				if from != a {
					chain.reverse();
				}
				chain.insert(0, from);
				chain.push(to);
				self.triangles[t] = [chain[0], chain[1], opposite];
				self.triangles.extend(chain.windows(2).skip(1).map(|w| [w[0], w[1], opposite]));
				divided.insert(t);
			}
			self.changes.divided_triangles += divided.len();
			if divided.is_empty() {
				break;
			}
		}
	}

	/// Makes neighbours agree about the orientation. In every connected part, the
	/// side that covers more area decides. Edges of more than two triangles do not
	/// connect anything. Fails for surfaces with one side only, if `strict`.
	fn orient(&mut self, strict: bool) -> Result<(), Error> {
		let edges = self.edges();
		let mut flipped: Vec<Option<bool>> = vec![None; self.triangles.len()];
		for start in 0..self.triangles.len() {
			if flipped[start].is_some() {
				continue;
			}
			flipped[start] = Some(false);
			let mut part = vec![start];
			let mut next = 0;
			while next < part.len() {
				let t = part[next];
				next += 1;
				for e in directed(self.triangles[t]) {
					let around = &edges[&undirected(e)];
					for &n in around.iter().filter(|&&n| n != t && around.len() == 2) {
						// Neighbours that agree run along the edge in opposite directions.
						let same = directed(self.triangles[n]).contains(&e);
						let wanted = flipped[t].map(|f| f != same);
						if flipped[n].is_none() {
							flipped[n] = wanted;
							part.push(n);
						} else if strict && flipped[n] != wanted {
							return Err(Unrepaired::OneSided.into());
						}
					}
				}
			}
			let area = |t: usize| self.normal(self.triangles[t]).length();
			let balance: f64 = part
				.iter()
				.map(|&t| if flipped[t] == Some(true) { -area(t) } else { area(t) })
				.sum();
			if balance < 0.0 {
				for &t in &part {
					flipped[t] = flipped[t].map(|f| !f);
				}
			}
		}
		for (t, _) in self.triangles.iter_mut().zip(flipped).filter(|(_, f)| *f == Some(true)) {
			t.swap(1, 2);
			self.changes.flipped_triangles += 1;
		}
		Ok(())
	}

	/// Where more than two triangles share an edge, several solids touch. Gives each of
	/// them its own copy of the edge, so that every edge has two triangles at most.
	fn separate(&mut self) -> Result<(), Error> {
		for _ in 0..MAX_ROUNDS {
			let edges = self.edges();
			let mut pairs: BTreeMap<(u32, u32), Vec<[usize; 2]>> = BTreeMap::new();
			for (&edge, around) in edges.iter().filter(|(_, t)| t.len() > 2) {
				let found = self
					.pair_up(edge, around)
					.ok_or(Unrepaired::NonManifoldEdge([self.at(edge.0), self.at(edge.1)]))?;
				pairs.insert(edge, found);
			}
			if pairs.is_empty() {
				return Ok(());
			}
			self.changes.separated_edges += pairs.len();
			if !self.copy_vertices(&edges, &pairs) {
				self.copy_middles(&pairs);
			}
		}
		let left = self.edges().into_iter().find(|(_, t)| t.len() > 2);
		left.map_or(Ok(()), |((a, b), _)| {
			Err(Unrepaired::NonManifoldEdge([self.at(a), self.at(b)]).into())
		})
	}

	/// Finds the triangles around an edge that enclose the same solid between them.
	fn pair_up(&self, (a, b): (u32, u32), around: &[usize]) -> Option<Vec<[usize; 2]>> {
		let axis = self.at(b) - self.at(a);
		let mut frame: Option<(Vec3, Vec3)> = None;
		// By angle: whether the triangle faces towards growing angles, and its number.
		let mut order: Vec<(f64, bool, usize)> = Vec::with_capacity(around.len());
		for &t in around {
			let c = self.triangles[t].into_iter().find(|&v| v != a && v != b)?;
			let d = self.at(c) - self.at(a);
			let out = d * axis.dot(axis) - axis * d.dot(axis);
			let (x, y) = *frame.get_or_insert_with(|| (out, axis.cross(out) * (1.0 / axis.length())));
			let angle = atan2(d.dot(y), d.dot(x));
			order.push((angle, directed(self.triangles[t]).contains(&(a, b)), t));
		}
		order.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
		// The inside begins behind a triangle that faces backwards and ends at one that
		// faces forwards. Going around twice also finds the pairs across the start.
		let mut pairs = Vec::new();
		let mut open: Vec<usize> = Vec::new();
		let mut done: BTreeSet<usize> = BTreeSet::new();
		for &(_, forwards, t) in order.iter().chain(&order) {
			if done.contains(&t) || open.contains(&t) {
				continue;
			}
			if !forwards {
				open.push(t);
			} else if let Some(s) = open.pop() {
				done.extend([s, t]);
				pairs.push([s, t]);
			}
		}
		(done.len() == around.len()).then_some(pairs)
	}

	/// Copies vertices for triangles that are not connected around them any more.
	/// Returns whether that was the case anywhere.
	fn copy_vertices(&mut self, edges: &BTreeMap<(u32, u32), Vec<usize>>, pairs: &BTreeMap<(u32, u32), Vec<[usize; 2]>>) -> bool {
		let affected: BTreeSet<u32> = pairs.keys().flat_map(|&(a, b)| [a, b]).collect();
		let mut around: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
		for (i, t) in self.triangles.iter().enumerate() {
			for &v in t.iter().filter(|v| affected.contains(v)) {
				around.entry(v).or_default().push(i);
			}
		}
		let mut copied = false;
		let old = self.triangles.clone();
		for (v, triangles) in around {
			let mut left: BTreeSet<usize> = triangles.into_iter().collect();
			let mut first = true;
			while let Some(start) = left.pop_first() {
				let mut fan = vec![start];
				let mut next = 0;
				while next < fan.len() {
					let t = fan[next];
					next += 1;
					for e in directed(old[t]).map(undirected).into_iter().filter(|&(a, b)| a == v || b == v) {
						let neighbours: Vec<usize> = match pairs.get(&e) {
							Some(pairs) => pairs.iter().filter(|p| p.contains(&t)).flatten().copied().collect(),
							None => edges[&e].clone(),
						};
						fan.extend(neighbours.into_iter().filter(|n| left.remove(n)));
					}
				}
				if !first {
					self.positions.push(self.at(v));
					let copy = self.positions.len() as u32 - 1;
					for t in fan {
						self.triangles[t].iter_mut().filter(|w| **w == v).for_each(|w| *w = copy);
					}
					copied = true;
				}
				first = false;
			}
		}
		copied
	}

	/// Solids that touch along an edge and are connected at both of its ends need
	/// different vertices in between.
	fn copy_middles(&mut self, pairs: &BTreeMap<(u32, u32), Vec<[usize; 2]>>) {
		let mut divided: BTreeSet<usize> = BTreeSet::new();
		for (&(a, b), pairs) in pairs {
			for pair in pairs.iter().skip(1) {
				if pair.iter().any(|t| divided.contains(t)) {
					continue;
				}
				self.positions.push(((self.at(a) + self.at(b)) * 0.5).canonical());
				let middle = self.positions.len() as u32 - 1;
				for &t in pair {
					let old = self.triangles[t];
					self.triangles[t] = old.map(|v| if v == b { middle } else { v });
					self.triangles.push(old.map(|v| if v == a { middle } else { v }));
					divided.insert(t);
				}
			}
		}
		self.changes.divided_triangles += divided.len();
	}

	fn fill_holes(&mut self, max_edges: usize) -> Result<(), Error> {
		let half_edges: BTreeMap<(u32, u32), u32> = self
			.triangles
			.iter()
			.flat_map(|t| (0..3).map(|i| ((t[i], t[(i + 1) % 3]), t[(i + 2) % 3])))
			.collect();
		let mut used: BTreeSet<(u32, u32)> = half_edges.keys().map(|&e| undirected(e)).collect();
		let is_open = |a: u32, b: u32| !half_edges.contains_key(&(b, a));
		let mut seen: BTreeSet<(u32, u32)> = BTreeSet::new();
		let mut arriving: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
		for &(a, b) in half_edges.keys().filter(|&&(a, b)| is_open(a, b)) {
			arriving.entry(b).or_default().push(a);
		}
		// Where several holes meet, the average direction of the surface tells them apart.
		let mut normals: BTreeMap<u32, Vec3> = arriving
			.iter()
			.filter(|(_, from)| from.len() > 1)
			.map(|(&v, _)| (v, Vec3::default()))
			.collect();
		for &t in &self.triangles {
			for v in t {
				if let Some(sum) = normals.get_mut(&v) {
					*sum = *sum + self.normal(t);
				}
			}
		}
		let open: Vec<(u32, u32)> = half_edges.keys().copied().filter(|&(a, b)| is_open(a, b)).collect();
		for start in open {
			if seen.contains(&start) {
				continue;
			}
			// The rim runs against the triangles next to it.
			let mut rim = Vec::new();
			let mut edge = start;
			while seen.insert(edge) {
				let (a, b) = edge;
				rim.push(a);
				edge = match arriving[&a].as_slice() {
					[only] => (*only, a),
					several => {
						// As many edges arrive as leave, so without repetition the rim closes.
						let left: Vec<u32> = several
							.iter()
							.copied()
							.filter(|&v| (v, a) == start || !seen.contains(&(v, a)))
							.collect();
						(self.across_gap(a, b, &left, normals[&a]), a)
					}
				};
			}
			if edge != start {
				return Err(Unrepaired::Hole(self.at(start.0)).into());
			}
			for rim in simple_cycles(&rim) {
				if rim.len() > max_edges {
					return Err(Unrepaired::LargeHole {
						at: self.at(rim[0]),
						edges: rim.len(),
					}
					.into());
				}
				// The triangles behind the rim, one for every edge.
				let behind: Vec<Vec3> = (0..rim.len())
					.map(|i| {
						let (a, b) = (rim[i], rim[(i + 1) % rim.len()]);
						self.normal([b, a, half_edges[&(b, a)]])
					})
					.collect();
				let patch = self.fill(&rim, &behind, &used).unwrap_or_else(|| self.fan(&rim));
				used.extend(patch.iter().flat_map(|&t| directed(t)).map(undirected));
				self.changes.filled_holes += 1;
				self.changes.added_triangles += patch.len();
				self.triangles.extend(patch);
			}
		}
		Ok(())
	}

	/// Fills a rim from a new vertex in its middle, which never repeats an edge.
	fn fan(&mut self, rim: &[u32]) -> Vec<Triangle> {
		let middle = rim.iter().map(|&v| self.at(v)).fold(Vec3::default(), |s, p| s + p) * (1.0 / rim.len() as f64);
		self.positions.push(middle.canonical());
		self.changes.added_vertices += 1;
		let v = self.positions.len() as u32 - 1;
		(0..rim.len()).map(|i| [rim[i], rim[(i + 1) % rim.len()], v]).collect()
	}

	/// Several holes meet at vertex `a`. One of them lies clockwise of the edge to `b`;
	/// returns the far end of the edge on its other side.
	fn across_gap(&self, a: u32, b: u32, others: &[u32], normal: Vec3) -> u32 {
		let direction = self.at(b) - self.at(a);
		let x = direction * normal.dot(normal) - normal * direction.dot(normal);
		let y = normal.cross(x);
		let turn = |v: u32| {
			let d = self.at(v) - self.at(a);
			// `y` is longer than `x` by the length of the normal.
			let angle = atan2(-d.dot(y), d.dot(x) * normal.length());
			if angle > 0.0 { angle } else { angle + TAU }
		};
		others.iter().copied().min_by(|&v, &w| turn(v).total_cmp(&turn(w))).unwrap_or(b)
	}

	/// Normal of a triangle, as long as twice its area.
	fn normal(&self, t: Triangle) -> Vec3 {
		let [a, b, c] = t.map(|v| self.at(v));
		(b - a).cross(c - a)
	}

	/// The triangulation of a closed rim with the least area that neither repeats an
	/// existing edge nor folds back onto a triangle behind the rim.
	fn fill(&self, rim: &[u32], behind: &[Vec3], used: &BTreeSet<(u32, u32)>) -> Option<Vec<Triangle>> {
		let n = rim.len();
		let mut best = vec![f64::INFINITY; n * n];
		let mut split = vec![0; n * n];
		for i in 0..n.checked_sub(1).filter(|&m| m >= 2)? {
			best[i * n + i + 1] = 0.0;
		}
		for length in 2..n {
			for i in 0..n - length {
				let k = i + length;
				let (a, c) = (rim[i], rim[k]);
				let whole = length == n - 1;
				if !whole && (a == c || used.contains(&undirected((a, c)))) {
					continue;
				}
				for j in i + 1..k {
					let b = rim[j];
					if a == b || b == c {
						continue;
					}
					let normal = self.normal([a, b, c]);
					let folds = |edge: usize| normal.dot(behind[edge]) < -0.999 * normal.length() * behind[edge].length();
					if (j == i + 1 && folds(i)) || (k == j + 1 && folds(j)) || (whole && folds(k)) {
						continue;
					}
					let total = best[i * n + j] + best[j * n + k] + normal.length();
					if total < best[i * n + k] {
						best[i * n + k] = total;
						split[i * n + k] = j;
					}
				}
			}
		}
		if !best[n - 1].is_finite() {
			return None;
		}
		let mut patch = Vec::with_capacity(n - 2);
		let mut stack = vec![(0, n - 1)];
		while let Some((i, k)) = stack.pop() {
			if k > i + 1 {
				let j = split[i * n + k];
				patch.push([rim[i], rim[j], rim[k]]);
				stack.extend([(i, j), (j, k)]);
			}
		}
		Some(patch)
	}

	/// Turns closed parts that are inside out, together with everything in them.
	/// Parts within others keep their orientation otherwise, as they may be cavities.
	fn face_outwards(&mut self) {
		let parts = self.parts();
		let fields: Vec<Field> = parts
			.iter()
			.map(|p| Field::new(&self.as_mesh(), p.iter().map(|&t| self.triangles[t])))
			.collect();
		let boxes: Vec<Bounds> = parts
			.iter()
			.map(|p| Bounds::of_points(&p.iter().flat_map(|&t| self.triangles[t]).map(|v| self.at(v)).collect::<Vec<_>>()))
			.collect();
		let volume = |p: &[usize]| {
			let origin = self.at(self.triangles[p[0]][0]);
			let six = p.iter().map(|&t| {
				let [a, b, c] = self.triangles[t].map(|v| self.at(v) - origin);
				a.dot(b.cross(c))
			});
			six.sum::<f64>()
		};
		let volumes: Vec<f64> = parts.iter().map(|p| volume(p)).collect();
		let contains = |outer: usize, inner: usize| {
			outer != inner && boxes[outer].overlaps(&boxes[inner]) && fields[outer].contains(self.at(self.triangles[parts[inner][0]][0]))
		};
		let outermost: Vec<bool> = (0..parts.len()).map(|i| !(0..parts.len()).any(|j| contains(j, i))).collect();
		let mut turned = Vec::new();
		for (i, part) in parts.iter().enumerate() {
			let decides = |j: usize| outermost[j] && volumes[j] < 0.0 && (i == j || contains(j, i));
			if (0..parts.len()).any(decides) {
				turned.extend_from_slice(part);
			}
		}
		self.changes.flipped_triangles += turned.len();
		for t in turned {
			self.triangles[t].swap(1, 2);
		}
	}

	fn as_mesh(&self) -> Mesh {
		Mesh {
			positions: self.positions.clone(),
			triangles: Vec::new(),
		}
	}

	/// Triangles connected by edges.
	fn parts(&self) -> Vec<Vec<usize>> {
		let edges = self.edges();
		let mut seen = vec![false; self.triangles.len()];
		let mut parts = Vec::new();
		for start in 0..self.triangles.len() {
			if std::mem::replace(&mut seen[start], true) {
				continue;
			}
			let mut part = vec![start];
			let mut next = 0;
			while next < part.len() {
				for e in directed(self.triangles[part[next]]) {
					for &n in &edges[&undirected(e)] {
						if !std::mem::replace(&mut seen[n], true) {
							part.push(n);
						}
					}
				}
				next += 1;
			}
			parts.push(part);
		}
		parts
	}

	fn finish(self, options: &RepairOptions) -> Result<Repaired, Error> {
		if self.triangles.is_empty() {
			return Err(Unrepaired::Empty.into());
		}
		// Drop vertices that nothing uses any more; the others keep their order.
		let used: BTreeSet<u32> = self.triangles.iter().flatten().copied().collect();
		let number: BTreeMap<u32, u32> = used.iter().zip(0..).map(|(&v, i)| (v, i)).collect();
		let mesh = Mesh {
			positions: used.iter().map(|&v| self.at(v)).collect(),
			triangles: self.triangles.iter().map(|t| t.map(|v| number[&v])).collect(),
		};
		let mesh = WatertightMesh::new(mesh, Vec::new())?;
		if options.check_self_intersection
			&& let Some(pair) = mesh.mesh().self_intersections(1).first()
		{
			let corner = mesh.mesh().triangles[pair[0] as usize][0];
			return Err(Unrepaired::SelfIntersection(mesh.mesh().positions[corner as usize]).into());
		}
		Ok(Repaired {
			mesh,
			changes: self.changes,
		})
	}
}
