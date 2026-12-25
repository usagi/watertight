//! Triangulation of faces on spheres.
//!
//! The sphere is projected stereographically from a point away from the
//! boundary. The projection maps circles to circles, so a Delaunay triangulation
//! in the plane is one on the sphere. There are no poles and no seams; if the
//! centre of projection belongs to the face, it becomes a vertex that closes the
//! triangulation around its convex hull.

use crate::edge::max_turn;
use crate::face::{BoundaryPoint, FaceMesh, FaceVertex, Failure, constrain};
use crate::math::{Vec3, cos, segment_distance, sin};
use crate::planar::{Loop, Node, Planar, snap};
use crate::tessellate::Options;
use crate::{FaceError, Sphere};
use spade::handles::FixedVertexHandle;
use spade::{Point2, PositionInTriangulation, Triangulation};
use std::f64::consts::PI;

const MAX_REFINEMENT_ROUNDS: usize = 256;
const MAX_VERTICES: usize = 1 << 22;
const CANDIDATES: u32 = 64;

/// Projection of the unit sphere from its point `pole` to a plane, such that
/// counter-clockwise seen from outside stays counter-clockwise.
struct Projection {
	pole: Vec3,
	x: Vec3,
	y: Vec3,
}

impl Projection {
	fn new(pole: Vec3) -> Self {
		let axis = if pole.x.abs() < 0.6 {
			Vec3::new(1.0, 0.0, 0.0)
		} else {
			Vec3::new(0.0, 1.0, 0.0)
		};
		let x = unit(axis - pole * axis.dot(pole));
		Self { pole, x, y: x.cross(pole) }
	}

	fn project(&self, d: Vec3) -> [f64; 2] {
		let w = d - self.pole;
		let scale = 2.0 / w.dot(w);
		[d.dot(self.x) * scale, d.dot(self.y) * scale]
	}

	fn lift(&self, [x, y]: [f64; 2]) -> Vec3 {
		let r2 = x * x + y * y;
		unit((self.x * x + self.y * y) * 2.0 + self.pole * (r2 - 1.0))
	}
}

fn unit(v: Vec3) -> Vec3 {
	v * (1.0 / v.length())
}

/// A triangle to the left of its first two vertices. Without a third vertex it
/// ends at the pole.
type Corner = (FixedVertexHandle, FixedVertexHandle, Option<FixedVertexHandle>);

struct Patch<'a> {
	surface: &'a Sphere,
	projection: Projection,
	planar: Planar,
	/// Directions of the vertices from the centre, by vertex index.
	directions: Vec<Vec3>,
	mesh: FaceMesh,
}

pub(crate) fn triangulate(surface: &Sphere, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	let direction = |p: &BoundaryPoint| unit(p.position - surface.center);
	let boundary: Vec<Vec<Vec3>> = loops.iter().map(|l| l.iter().map(direction).collect()).collect();
	let projection = Projection::new(choose_pole(&boundary));
	let nodes = |(l, directions): (&Vec<BoundaryPoint>, &Vec<Vec3>)| -> Loop {
		let node = |(p, d): (&BoundaryPoint, &Vec3)| {
			let base = projection.project(*d);
			(
				Node {
					id: FaceVertex::Boundary(p.id),
					base,
					turn: 0,
				},
				Some(p.edge),
			)
		};
		l.iter().zip(directions).map(node).collect()
	};
	let planar = constrain(&loops.iter().zip(&boundary).map(nodes).collect::<Vec<_>>())?;
	let directions = planar.cdt.vertices().map(|v| projection.lift(v.data().position())).collect();
	let mut patch = Patch {
		surface,
		projection,
		planar,
		directions,
		mesh: FaceMesh::default(),
	};
	if loops.is_empty() {
		let Projection { pole, x, y } = patch.projection;
		for d in [-pole, x, y, -x, -y] {
			patch.insert(d, None)?;
		}
	}
	patch.refine(max_turn(surface.radius, options))?;
	patch.finish()
}

/// Picks the best of some evenly spread directions, away from the boundary.
fn choose_pole(boundary: &[Vec<Vec3>]) -> Vec3 {
	let candidate = |i: u32| {
		let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(CANDIDATES);
		let (r, angle) = ((1.0 - z * z).sqrt(), f64::from(i) * PI * (3.0 - 5.0_f64.sqrt()));
		Vec3::new(r * cos(angle), r * sin(angle), z)
	};
	let clearance = |c: Vec3| {
		let segments = boundary
			.iter()
			.flat_map(|l| (0..l.len()).map(move |i| (l[i], l[(i + 1) % l.len()])));
		segments.map(|(a, b)| segment_distance(c, a, b)).fold(f64::INFINITY, f64::min)
	};
	let mut best = (f64::NEG_INFINITY, Vec3::default());
	for c in (0..CANDIDATES).map(candidate) {
		let clearance = clearance(c);
		if clearance > best.0 {
			best = (clearance, c);
		}
	}
	best.1
}

impl Patch<'_> {
	fn insert(&mut self, d: Vec3, near: Option<FixedVertexHandle>) -> Result<(), Failure> {
		let id = self.mesh.add_interior(self.surface.center + d * self.surface.radius);
		let v = self.planar.insert(
			Node {
				id,
				base: self.projection.project(d),
				turn: 0,
			},
			near,
		)?;
		debug_assert_eq!(v.index(), self.directions.len());
		self.directions.push(d);
		Ok(())
	}

	fn direction(&self, v: Option<FixedVertexHandle>) -> Vec3 {
		v.map_or(self.projection.pole, |v| self.directions[v.index()])
	}

	/// Which regions belong to the face, the outer one included. On a sphere no
	/// region is outside by itself, but the face is always left of its loops.
	fn inside(&self) -> Result<Vec<bool>, Failure> {
		let levels = self.planar.levels();
		let low = levels.iter().copied().min().unwrap_or(0);
		match levels.iter().copied().max().unwrap_or(0) - low {
			// Only slits, such as a seam: they do not separate anything.
			0 => Ok(vec![true; levels.len()]),
			1 => Ok(levels.into_iter().map(|l| l > low).collect()),
			_ => Err(FaceError::OverlappingLoops.into()),
		}
	}

	fn corners(&self) -> Result<Vec<Corner>, Failure> {
		let cdt = &self.planar.cdt;
		if cdt.num_inner_faces() == 0 {
			return Err(FaceError::Degenerate.into());
		}
		let inside = self.inside()?;
		let inner = cdt.inner_faces().filter(|f| inside[f.fix().index()]).map(|f| {
			let [a, b, c] = f.vertices().map(|v| v.fix());
			(a, b, Some(c))
		});
		let mut corners: Vec<Corner> = inner.collect();
		if inside[cdt.outer_face().fix().index()] {
			corners.extend(cdt.convex_hull().map(|e| (e.from().fix(), e.to().fix(), None)));
		}
		Ok(corners)
	}

	/// Inserts vertices until every triangle is close enough to the sphere.
	fn refine(&mut self, turn: f64) -> Result<(), Failure> {
		// Sagitta of the largest allowed turn, 1 - cos(turn / 2).
		let limit = 2.0 * sin(turn * 0.25) * sin(turn * 0.25) * (1.0 + 1e-6);
		for _ in 0..MAX_REFINEMENT_ROUNDS {
			let mut progress = false;
			let mut clean = true;
			for corner in self.corners()? {
				if !self.exists(corner) {
					// An earlier insertion has replaced it; look again in the next round.
					clean = false;
					continue;
				}
				let Some(position) = self.improve(corner, limit)? else { continue };
				clean = false;
				if self.directions.len() >= MAX_VERTICES {
					return Err(FaceError::RefinementLimit.into());
				}
				self.insert(position, Some(corner.0))?;
				progress = true;
			}
			if clean {
				return Ok(());
			}
			if !progress {
				break;
			}
		}
		Err(FaceError::RefinementLimit.into())
	}

	fn exists(&self, (a, b, c): Corner) -> bool {
		self.planar
			.cdt
			.get_edge_from_neighbors(a, b)
			.is_some_and(|e| match (c, e.face().as_inner()) {
				(Some(c), Some(face)) => face.vertices().iter().any(|v| v.fix() == c),
				(None, None) => true,
				_ => false,
			})
	}

	/// The direction of a vertex that improves a triangle, if it needs one.
	fn improve(&self, corner: Corner, limit: f64) -> Result<Option<Vec3>, Failure> {
		let vertices = [Some(corner.0), Some(corner.1), corner.2];
		let [a, b, c] = vertices.map(|v| self.direction(v));
		let normal = (b - a).cross(c - a);
		let distance = normal.dot(a) / normal.length();
		// The point of the triangle closest to the centre is the foot of the
		// perpendicular, or the middle of the longest edge if that lies outside.
		let lengths = [(c - b).dot(c - b), (a - c).dot(a - c), (b - a).dot(b - a)];
		let longest = (0..3).fold(0, |m, i| if lengths[i] > lengths[m] { i } else { m });
		let obtuse = lengths[longest] >= lengths[(longest + 1) % 3] + lengths[(longest + 2) % 3];
		let (from, to) = (vertices[(longest + 1) % 3], vertices[(longest + 2) % 3]);
		let middle = (self.direction(from) + self.direction(to)) * 0.5;
		if obtuse && distance > 0.0 {
			let constraint = from.zip(to).is_some_and(|(f, t)| self.planar.has_constraint(f.index(), t.index()));
			if constraint || 1.0 - middle.length() <= limit {
				return Ok(None);
			}
		} else if 1.0 - distance <= limit {
			return Ok(None);
		}
		// No vertex lies within the circumscribed circle. Its centre is the best place in
		// wide open regions, where the middle of an edge would only crowd the edge.
		let centre = Some(unit(normal)).filter(|&d| self.sees(corner, d, Some(distance)));
		if distance <= 0.0 && centre.is_none() {
			// The circle is larger than a hemisphere but not empty: the triangle is inside out.
			return Err(self.request_samples(&Self::sides(corner)));
		}
		let middle = Some(unit(middle)).filter(|&d| obtuse && self.sees(corner, d, None));
		let candidates = if distance > 0.5 { [middle, centre] } else { [centre, middle] };
		let candidates = || candidates.into_iter().flatten();
		let clear = candidates().find(|&d| !self.encroaches(d, corner));
		let target = clear
			.or_else(|| candidates().next())
			.unwrap_or_else(|| self.projection.lift(self.fallback(corner)));
		self.check_sides(target, corner)?;
		Ok(Some(target))
	}

	/// Whether no boundary lies between a triangle and a direction. With the
	/// distance of its plane from the centre, also checks that the circumscribed
	/// circle around the direction is empty there.
	fn sees(&self, corner: Corner, d: Vec3, distance: Option<f64>) -> bool {
		let cdt = &self.planar.cdt;
		if !(d.x.is_finite() && (d - self.projection.pole).length() > 1e-9) {
			return false;
		}
		let point = |[x, y]: [f64; 2]| Point2::new(snap(x), snap(y));
		let target = point(self.projection.project(d));
		let face = match cdt.locate_with_hint(target, corner.0) {
			PositionInTriangulation::OnFace(f) => Some(f),
			PositionInTriangulation::OutsideOfConvexHull(_) => None,
			PositionInTriangulation::OnEdge(e) if !cdt.is_constraint_edge(e.as_undirected()) => {
				cdt.directed_edge(e).face().as_inner().map(|f| f.fix())
			}
			_ => return false,
		};
		if let (Some(face), Some(distance)) = (face, distance) {
			let inside = |v: FixedVertexHandle| self.directions[v.index()].dot(d) > distance + 1e-9;
			if cdt.face(face).vertices().iter().any(|v| inside(v.fix())) {
				return false;
			}
		}
		cdt.get_conflicting_edges_between_points(point(self.fallback(corner)), target)
			.next()
			.is_none()
	}

	/// The edges of a triangle that do not end at the pole.
	fn sides((a, b, c): Corner) -> Vec<(FixedVertexHandle, FixedVertexHandle)> {
		match c {
			Some(c) => vec![(a, b), (b, c), (c, a)],
			None => vec![(a, b)],
		}
	}

	/// A chord of the boundary and its image in the plane follow slightly
	/// different arcs. A vertex between both would turn a triangle inside out.
	fn check_sides(&self, d: Vec3, corner: Corner) -> Result<(), Failure> {
		let crossed: Vec<_> = Self::sides(corner)
			.into_iter()
			.filter(|(f, t)| self.planar.has_constraint(f.index(), t.index()))
			.filter(|(f, t)| self.direction(Some(*f)).cross(self.direction(Some(*t))).dot(d) <= 0.0)
			.collect();
		if crossed.is_empty() {
			Ok(())
		} else {
			Err(self.request_samples(&crossed))
		}
	}

	/// Whether a vertex would lie too close to a boundary side of the triangle,
	/// that is, inside the smallest ball around it.
	fn encroaches(&self, d: Vec3, corner: Corner) -> bool {
		Self::sides(corner)
			.into_iter()
			.filter(|(f, t)| self.planar.has_constraint(f.index(), t.index()))
			.any(|(f, t)| (self.direction(Some(f)) - d).dot(self.direction(Some(t)) - d) < 0.0)
	}

	/// Finer samples bring both arcs together.
	fn request_samples(&self, sides: &[(FixedVertexHandle, FixedVertexHandle)]) -> Failure {
		let edges = sides.iter().filter_map(|(f, t)| self.planar.edges_at(f.index(), t.index()));
		Failure::Refine(edges.flatten().copied().collect(), FaceError::RefinementLimit)
	}

	/// A position that certainly lies inside the triangle.
	fn fallback(&self, (a, b, c): Corner) -> [f64; 2] {
		let at = |v: FixedVertexHandle| self.planar.cdt.vertex(v).data().position();
		let (a, b) = (at(a), at(b));
		match c.map(at) {
			Some(c) => [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0],
			// Left of the hull edge, as far away as the edge is long.
			None => [(a[0] + b[0]) * 0.5 - (b[1] - a[1]), (a[1] + b[1]) * 0.5 + (b[0] - a[0])],
		}
	}

	fn finish(mut self) -> Result<FaceMesh, Failure> {
		let corners = self.corners()?;
		let mut pole = None;
		for (a, b, c) in corners {
			let c = match c {
				Some(c) => self.planar.cdt.vertex(c).data().id,
				None => *pole.get_or_insert_with(|| {
					self.mesh
						.add_interior(self.surface.center + self.projection.pole * self.surface.radius)
				}),
			};
			let [a, b] = [a, b].map(|v| self.planar.cdt.vertex(v).data().id);
			self.mesh.triangles.push([a, b, c]);
		}
		Ok(self.mesh)
	}
}
