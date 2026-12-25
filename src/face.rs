//! Triangulation of one face from fixed boundary samples.
//!
//! A pure function of its input: it never moves, adds or removes a boundary
//! vertex, so faces can be processed in any order, or concurrently.

use crate::math::Vec3;
use crate::planar::{Loop, Node, Planar};
use crate::revolved::Revolved;
use crate::surface::{Plane, Surface};
use crate::tessellate::Options;
use crate::{FaceError, freeform, revolved, sphere, torus};
use robust::{Coord, orient2d};
use spade::Triangulation;
use std::collections::BTreeSet;
use std::f64::consts::TAU;

/// A vertex of the triangulated face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FaceVertex {
	/// Global index of a boundary vertex.
	Boundary(u32),
	/// Index into [`FaceMesh::interior`].
	Interior(u32),
}

/// A boundary sample and the edge that leads to the next one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundaryPoint {
	pub id: u32,
	pub position: Vec3,
	pub edge: usize,
}

#[derive(Debug, Default)]
pub(crate) struct FaceMesh {
	pub interior: Vec<Vec3>,
	pub triangles: Vec<[FaceVertex; 3]>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Failure {
	/// Finer sampling of these edges may resolve the problem.
	Refine(Vec<usize>, FaceError),
	Fatal(FaceError),
}

impl From<FaceError> for Failure {
	fn from(e: FaceError) -> Self {
		Self::Fatal(e)
	}
}

pub(crate) fn triangulate(surface: &Surface, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	// Finding the closest point of a free-form surface is part of unrolling it.
	let points = if matches!(surface, Surface::Nurbs(_)) { &[] } else { loops };
	for p in points.iter().flatten() {
		let distance = surface.distance(p.position);
		if distance.is_nan() || distance > options.input_tolerance {
			return Err(FaceError::BoundaryOffSurface { edge: p.edge, distance }.into());
		}
	}
	let mesh = match surface {
		Surface::Plane(s) => {
			let mut mesh = FaceMesh::default();
			let planar = constrain(&with_holes(split_by_area(flatten(s, loops)?)?)?)?;
			mesh.collect(&planar)?;
			mesh
		}
		Surface::Cylinder(s) => revolved::triangulate(Revolved::cylinder(s), loops, options)?,
		Surface::Cone(s) => revolved::triangulate(Revolved::cone(s), loops, options)?,
		Surface::Sphere(s) => sphere::triangulate(s, loops, options)?,
		Surface::Torus(s) => torus::triangulate(s, loops, options)?,
		Surface::Nurbs(s) => freeform::triangulate(s, loops, options)?,
	};
	if mesh.triangles.is_empty() {
		Err(FaceError::Degenerate.into())
	} else {
		Ok(mesh)
	}
}

impl FaceMesh {
	pub fn add_interior(&mut self, position: Vec3) -> FaceVertex {
		self.interior.push(position.canonical());
		FaceVertex::Interior(self.interior.len() as u32 - 1)
	}

	/// Adds the enclosed triangles.
	pub fn collect(&mut self, planar: &Planar) -> Result<(), Failure> {
		let inside = planar.inside()?;
		let inner = planar.cdt.inner_faces().filter(|f| inside[f.fix().index()]);
		self.triangles.extend(inner.map(|f| f.vertices().map(|v| v.data().id)));
		Ok(())
	}
}

pub(crate) fn constrain(loops: &[Loop]) -> Result<Planar, Failure> {
	let mut planar = Planar::default();
	for l in loops {
		planar.insert_loop(l)?;
	}
	for l in loops {
		planar.constrain_loop(l)?;
	}
	Ok(planar)
}

/// Smallest and largest value.
pub(crate) fn bounds(values: impl Iterator<Item = f64>) -> (f64, f64) {
	values.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)))
}

/// Moves the boundary of a planar face into its plane.
fn flatten(plane: &Plane, loops: &[Vec<BoundaryPoint>]) -> Result<Vec<Loop>, Failure> {
	let local = |p: &BoundaryPoint| plane.frame.to_local(p.position);
	let (x_min, x_max) = bounds(loops.iter().flatten().map(|p| local(p).x));
	let (y_min, y_max) = bounds(loops.iter().flatten().map(|p| local(p).y));
	let size = (x_max - x_min).max(y_max - y_min);
	if size <= 0.0 {
		return Err(FaceError::Degenerate.into());
	}
	let node = |p: &BoundaryPoint| {
		let q = local(p);
		let base = [(q.x - x_min) / size, (q.y - y_min) / size];
		(Node::new(FaceVertex::Boundary(p.id), base), Some(p.edge))
	};
	Ok(loops.iter().map(|l| l.iter().map(node).collect()).collect())
}

/// Moves the only counter-clockwise loop to the front.
pub(crate) fn split_by_area(loops: Vec<Loop>) -> Result<Vec<Loop>, Failure> {
	let (mut outer, holes): (Vec<Loop>, Vec<Loop>) = loops.into_iter().partition(|l| signed_area(l) > 0.0);
	if outer.len() != 1 {
		return Err(FaceError::OuterLoopCount(outer.len()).into());
	}
	outer.extend(holes);
	Ok(outer)
}

/// Shifts the inner loops by whole turns so that they lie inside the first loop.
pub(crate) fn with_holes(mut loops: Vec<Loop>) -> Result<Vec<Loop>, Failure> {
	let holes = loops.split_off(1);
	let range = |l: &Loop, i: usize| bounds(l.iter().map(|(n, _)| n.position()[i]));
	for hole in holes {
		// Only shifts that make the bounding boxes overlap can work.
		let [x, y] = [(0, TAU), (1, hole[0].0.rise)].map(|(i, period)| {
			let ((low, high), (from, to)) = (range(&loops[0], i), range(&hole, i));
			if period > 0.0 {
				((low - to) / period).ceil() as i32..=((high - from) / period).floor() as i32
			} else {
				0..=0
			}
		});
		let placed = x
			.flat_map(|i| y.clone().map(move |j| [i, j]))
			.map(|turns| hole.iter().map(|&(n, e)| (n.shifted(turns), e)).collect::<Loop>())
			.find(|hole| hole.iter().any(|(n, _)| strictly_inside(n.position(), &loops[0])));
		let Some(placed) = placed else {
			// Coarse chords of a narrow gap can put the hole outside its boundary.
			let edges: BTreeSet<usize> = hole.iter().chain(&loops[0]).filter_map(|(_, edge)| *edge).collect();
			return Err(Failure::Refine(edges.into_iter().collect(), FaceError::LoopOutside));
		};
		loops.push(placed);
	}
	Ok(loops)
}

/// Whether a loop runs back along every one of its segments, like a seam.
fn is_slit(l: &Loop) -> bool {
	let segments: BTreeSet<_> = (0..l.len()).map(|i| (l[i].0.key(), l[(i + 1) % l.len()].0.key())).collect();
	segments.iter().all(|&(a, b)| segments.contains(&(b, a)))
}

/// Twice the enclosed area; exactly zero for a slit.
pub(crate) fn signed_area(l: &Loop) -> f64 {
	let [ox, oy] = l[0].0.position();
	let area: f64 = (1..l.len().saturating_sub(1))
		.map(|i| {
			let ([ax, ay], [bx, by]) = (Node::position(&l[i].0), Node::position(&l[i + 1].0));
			(ax - ox) * (by - oy) - (ay - oy) * (bx - ox)
		})
		.sum();
	if area > 0.0 && is_slit(l) { 0.0 } else { area }
}

/// Exact point-in-polygon test. Points on the boundary count as outside.
fn strictly_inside(p: [f64; 2], polygon: &Loop) -> bool {
	let mut turns = 0;
	for (i, (a, _)) in polygon.iter().enumerate() {
		let (a, b) = (Node::position(a), Node::position(&polygon[(i + 1) % polygon.len()].0));
		let side = orient2d(Coord { x: a[0], y: a[1] }, Coord { x: b[0], y: b[1] }, Coord { x: p[0], y: p[1] });
		let within = |k: usize| p[k] >= a[k].min(b[k]) && p[k] <= a[k].max(b[k]);
		if side == 0.0 && within(0) && within(1) {
			return false;
		}
		if a[1] <= p[1] && b[1] > p[1] && side > 0.0 {
			turns += 1;
		} else if a[1] > p[1] && b[1] <= p[1] && side < 0.0 {
			turns -= 1;
		}
	}
	turns != 0
}
