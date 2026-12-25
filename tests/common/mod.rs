//! Solids with known geometry, shared by the tests and the example.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use watertight::{Arc, Brep, Coedge, Curve, Cylinder, Edge, Face, Frame, NurbsCurve, Plane, Surface, Vec3};

pub const X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
pub const Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
pub const Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);
pub const O: Vec3 = Vec3::new(0.0, 0.0, 0.0);

#[derive(Default)]
pub struct Builder {
	pub brep: Brep,
	lines: BTreeMap<(usize, usize), usize>,
}

pub fn fwd(edge: usize) -> Coedge {
	Coedge { edge, reversed: false }
}

pub fn rev(edge: usize) -> Coedge {
	Coedge { edge, reversed: true }
}

pub fn plane(origin: Vec3, normal: Vec3) -> Surface {
	let hint = if normal.x.abs() > 0.5 * normal.length() { Y } else { X };
	Surface::Plane(Plane::new(Frame::new(origin, normal, hint).unwrap()))
}

pub fn cylinder(axis: Frame, radius: f64) -> Surface {
	Surface::Cylinder(Cylinder::new(axis, radius).unwrap())
}

impl Builder {
	pub fn vertex(&mut self, p: Vec3) -> usize {
		self.brep.vertices.push(p);
		self.brep.vertices.len() - 1
	}

	pub fn edge(&mut self, start: usize, end: usize, curve: Curve) -> usize {
		self.brep.edges.push(Edge { start, end, curve });
		self.brep.edges.len() - 1
	}

	/// The straight edge between two vertices, created on first use.
	pub fn line(&mut self, a: usize, b: usize) -> Coedge {
		if let Some(&e) = self.lines.get(&(b, a)) {
			return rev(e);
		}
		if let Some(&e) = self.lines.get(&(a, b)) {
			return fwd(e);
		}
		let e = self.edge(a, b, Curve::Line);
		self.lines.insert((a, b), e);
		fwd(e)
	}

	pub fn arc(&mut self, frame: Frame, radius: f64, start: f64, sweep: f64, ends: [usize; 2]) -> usize {
		self.edge(ends[0], ends[1], Curve::Arc(Arc::new(frame, radius, start, sweep).unwrap()))
	}

	/// A full circle with its own vertex at the angle `start`.
	pub fn circle(&mut self, frame: Frame, radius: f64, start: f64) -> usize {
		let y = frame.z().cross(frame_x(&frame));
		let v = self.vertex(frame.origin() + frame_x(&frame) * (radius * start.cos_()) + y * (radius * start.sin_()));
		self.arc(frame, radius, start, TAU, [v, v])
	}

	pub fn face(&mut self, surface: Surface, reversed: bool, loops: Vec<Vec<Coedge>>) {
		self.brep.faces.push(Face { surface, reversed, loops });
	}

	pub fn polygon(&mut self, vertices: &[usize], holes: Vec<Vec<Coedge>>) {
		let p: Vec<Vec3> = vertices.iter().map(|&v| self.brep.vertices[v]).collect();
		let normal = (1..p.len() - 1).fold(O, |n, i| n + (p[i] - p[0]).cross(p[i + 1] - p[0]));
		let outer = (0..vertices.len())
			.map(|i| self.line(vertices[i], vertices[(i + 1) % vertices.len()]))
			.collect();
		let mut loops = vec![outer];
		loops.extend(holes);
		self.face(plane(p[0], normal), false, loops);
	}
}

/// Test inputs must be reproducible too.
pub trait Trig {
	fn cos_(self) -> f64;
	fn sin_(self) -> f64;
}
impl Trig for f64 {
	fn cos_(self) -> f64 {
		libm::cos(self)
	}
	fn sin_(self) -> f64 {
		libm::sin(self)
	}
}

fn frame_x(f: &Frame) -> Vec3 {
	// Every frame in these tests is built with one of these two hints.
	let hint = if f.z().x.abs() > 0.5 { Y } else { X };
	let x = hint - f.z() * hint.dot(f.z());
	x * (1.0 / x.length())
}

pub fn frame(origin: Vec3, z: Vec3) -> Frame {
	Frame::new(origin, z, if z.x.abs() > 0.5 * z.length() { Y } else { X }).unwrap()
}

/// The eight corners and six sides of a box; returns the indices of the corners.
fn box_vertices(b: &mut Builder, s: Vec3) -> [usize; 8] {
	std::array::from_fn(|i| {
		let pick = |bit: usize, v: f64| if i >> bit & 1 == 1 { v } else { 0.0 };
		b.vertex(Vec3::new(pick(0, s.x), pick(1, s.y), pick(2, s.z)))
	})
}

pub fn cuboid(s: Vec3) -> Brep {
	let mut b = Builder::default();
	let v = box_vertices(&mut b, s);
	for q in [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] {
		b.polygon(&q.map(|i| v[i]), vec![]);
	}
	b.brep
}

/// A cylinder without a seam edge: its side has two separate circular loops.
pub fn seamless_cylinder(axis: Frame, radius: f64, height: f64, starts: [f64; 2]) -> Brep {
	let mut b = Builder::default();
	let top = frame(axis.origin() + axis.z() * height, axis.z());
	let c0 = b.circle(axis, radius, starts[0]);
	let c1 = b.circle(top, radius, starts[1]);
	b.face(cylinder(axis, radius), false, vec![vec![fwd(c0)], vec![rev(c1)]]);
	b.face(plane(axis.origin(), -axis.z()), false, vec![vec![rev(c0)]]);
	b.face(plane(top.origin(), axis.z()), false, vec![vec![fwd(c1)]]);
	b.brep
}

/// A cylinder as most CAD systems export it: the side has a seam used twice.
pub fn seamed_cylinder(radius: f64, height: f64) -> Brep {
	let mut b = Builder::default();
	let (f0, f1) = (frame(O, Z), frame(Z * height, Z));
	let c0 = b.circle(f0, radius, 0.0);
	let c1 = b.circle(f1, radius, 0.0);
	let seam = b.line(0, 1).edge;
	b.face(cylinder(f0, radius), false, vec![vec![fwd(c0), fwd(seam), rev(c1), rev(seam)]]);
	b.face(plane(O, -Z), false, vec![vec![rev(c0)]]);
	b.face(plane(Z * height, Z), false, vec![vec![fwd(c1)]]);
	b.brep
}

/// A box with a round hole from bottom to top.
pub fn drilled_box(s: Vec3, radius: f64) -> Brep {
	let mut b = Builder::default();
	let v = box_vertices(&mut b, s);
	let axis = frame(Vec3::new(s.x * 0.5, s.y * 0.5, 0.0), Z);
	let top = frame(Vec3::new(s.x * 0.5, s.y * 0.5, s.z), Z);
	let c0 = b.circle(axis, radius, 0.3);
	let c1 = b.circle(top, radius, 2.0);
	b.polygon(&[0, 2, 3, 1].map(|i: usize| v[i]), vec![vec![fwd(c0)]]);
	b.polygon(&[4, 5, 7, 6].map(|i: usize| v[i]), vec![vec![rev(c1)]]);
	for q in [[0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] {
		b.polygon(&q.map(|i| v[i]), vec![]);
	}
	b.face(cylinder(axis, radius), true, vec![vec![rev(c0)], vec![fwd(c1)]]);
	b.brep
}

/// A cylinder whose top is cut at an angle; the ellipse is an exact NURBS curve.
pub fn oblique_cylinder(radius: f64, height: f64, slope: f64) -> Brep {
	let mut b = Builder::default();
	let axis = frame(O, Z);
	let c0 = b.circle(axis, radius, 0.0);
	let r = radius;
	let corners = [
		(r, 0.0),
		(r, r),
		(0.0, r),
		(-r, r),
		(-r, 0.0),
		(-r, -r),
		(0.0, -r),
		(r, -r),
		(r, 0.0),
	];
	let points: Vec<Vec3> = corners.iter().map(|&(x, y)| Vec3::new(x, y, height + slope * x)).collect();
	let w = 0.5_f64.sqrt();
	let weights = [1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0];
	let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0];
	let v = b.vertex(points[0]);
	let ellipse = b.edge(
		v,
		v,
		Curve::Nurbs(NurbsCurve::new(2, knots, &points, &weights, [0.0, 4.0]).unwrap()),
	);
	b.face(cylinder(axis, r), false, vec![vec![fwd(c0)], vec![rev(ellipse)]]);
	b.face(plane(O, -Z), false, vec![vec![rev(c0)]]);
	b.face(plane(Z * height, Vec3::new(-slope, 0.0, 1.0)), false, vec![vec![fwd(ellipse)]]);
	b.brep
}

/// A half cylinder: the side is a patch, and the arcs share their ends with a line.
pub fn half_cylinder(radius: f64, height: f64, sweep: f64) -> Brep {
	let mut b = Builder::default();
	let (f0, f1) = (frame(O, Z), frame(Z * height, Z));
	let at = |a: f64, z: f64| Vec3::new(radius * a.cos_(), radius * a.sin_(), z);
	let v = [at(0.0, 0.0), at(sweep, 0.0), at(0.0, height), at(sweep, height)].map(|p| b.vertex(p));
	let a0 = b.arc(f0, radius, 0.0, sweep, [v[0], v[1]]);
	let a1 = b.arc(f1, radius, 0.0, sweep, [v[2], v[3]]);
	let (c0, c1, up0, up1) = (b.line(v[0], v[1]), b.line(v[2], v[3]), b.line(v[0], v[2]), b.line(v[1], v[3]));
	b.face(cylinder(f0, radius), false, vec![vec![fwd(a0), up1, rev(a1), rev(up0.edge)]]);
	b.face(plane(O, -Z), false, vec![vec![c0, rev(a0)]]);
	b.face(plane(Z * height, Z), false, vec![vec![fwd(a1), rev(c1.edge)]]);
	let normal = Vec3::new(-sweep.sin_(), sweep.cos_() - 1.0, 0.0);
	b.face(
		plane(b.brep.vertices[v[0]], normal),
		false,
		vec![vec![up0, c1, rev(up1.edge), rev(c0.edge)]],
	);
	b.brep
}

/// A pocket: centre angle, half width in radians, bottom and top.
pub type Pocket = [f64; 4];

/// A cylinder with pockets down to the radius `inner`, bounded by planes
/// through the axis and planes across it. The volume is known exactly.
pub fn pocketed_cylinder(radius: f64, inner: f64, height: f64, pockets: &[Pocket]) -> (Brep, f64) {
	placed_pocketed_cylinder([O, X, Y, Z], radius, inner, height, pockets)
}

/// The same with an origin and three orthonormal axes.
pub fn placed_pocketed_cylinder(place: [Vec3; 4], radius: f64, inner: f64, height: f64, pockets: &[Pocket]) -> (Brep, f64) {
	let mut b = Builder::default();
	let dir = |v: Vec3| place[1] * v.x + place[2] * v.y + place[3] * v.z;
	let at = |v: Vec3| place[0] + dir(v);
	let frame = |o: Vec3, z: Vec3| Frame::new(at(o), dir(z), dir(X)).unwrap();
	let plane = |o: Vec3, n: Vec3| {
		let hint = if n.x.abs() > 0.5 { Y } else { X };
		Surface::Plane(Plane::new(Frame::new(at(o), dir(n), dir(hint)).unwrap()))
	};
	let circle = |b: &mut Builder, z: f64, start: f64| {
		let v = b.vertex(at(Vec3::new(radius * start.cos_(), radius * start.sin_(), z)));
		b.arc(frame(Z * z, Z), radius, start, TAU, [v, v])
	};
	let axis = frame(O, Z);
	let c0 = circle(&mut b, 0.0, 0.1);
	let c1 = circle(&mut b, height, 1.0);
	let mut side = vec![vec![fwd(c0)], vec![rev(c1)]];
	let mut volume = PI * radius * radius * height;
	for &[centre, half, z0, z1] in pockets {
		volume -= half * (radius * radius - inner * inner) * (z1 - z0);
		let (a, e) = (centre - half, centre + half);
		let mut corner = |r: f64, t: f64, z: f64| b.vertex(at(Vec3::new(r * t.cos_(), r * t.sin_(), z)));
		let [oa0, oe0, oa1, oe1] = [(a, z0), (e, z0), (a, z1), (e, z1)].map(|(t, z)| corner(radius, t, z));
		let [ia0, ie0, ia1, ie1] = [(a, z0), (e, z0), (a, z1), (e, z1)].map(|(t, z)| corner(inner, t, z));
		let (f0, f1) = (frame(Z * z0, Z), frame(Z * z1, Z));
		let o0 = b.arc(f0, radius, a, 2.0 * half, [oa0, oe0]);
		let o1 = b.arc(f1, radius, a, 2.0 * half, [oa1, oe1]);
		let i0 = b.arc(f0, inner, a, 2.0 * half, [ia0, ie0]);
		let i1 = b.arc(f1, inner, a, 2.0 * half, [ia1, ie1]);
		let (oa, oe, ia, ie) = (b.line(oa0, oa1), b.line(oe0, oe1), b.line(ia0, ia1), b.line(ie0, ie1));
		let (ra0, ra1, re0, re1) = (b.line(ia0, oa0), b.line(ia1, oa1), b.line(ie0, oe0), b.line(ie1, oe1));
		let back = |c: Coedge| rev(c.edge);
		side.push(vec![oa, fwd(o1), back(oe), rev(o0)]);
		b.face(cylinder(axis, inner), false, vec![vec![fwd(i0), ie, rev(i1), back(ia)]]);
		b.face(plane(Z * z0, Z), false, vec![vec![ra0, fwd(o0), back(re0), rev(i0)]]);
		b.face(plane(Z * z1, -Z), false, vec![vec![fwd(i1), re1, rev(o1), back(ra1)]]);
		let tangent = |t: f64| Vec3::new(-t.sin_(), t.cos_(), 0.0);
		b.face(plane(O, tangent(a)), false, vec![vec![ia, ra1, back(oa), back(ra0)]]);
		b.face(plane(O, -tangent(e)), false, vec![vec![re0, oe, back(re1), back(ie)]]);
	}
	b.face(cylinder(axis, radius), false, side);
	b.face(plane(O, -Z), false, vec![vec![rev(c0)]]);
	b.face(plane(Z * height, Z), false, vec![vec![fwd(c1)]]);
	(b.brep, volume)
}

/// Every solid of the reference set, with its exact volume.
pub fn reference_solids() -> Vec<(&'static str, Brep, f64)> {
	let tilted = Frame::new(Vec3::new(5.0, -3.0, 2.0), Vec3::new(0.2, 0.3, 1.0), X).unwrap();
	let (pockets, pockets_volume) = pocketed_cylinder(
		1.0,
		0.7,
		3.0,
		&[
			[0.0, 0.4, 0.5, 1.2],
			[PI, 0.3, 1.0, 2.5],
			[1.6, 0.2, 0.2, 2.8],
			[-1.5, 0.6, 1.9, 2.1],
		],
	);
	let (tall, tall_volume) = pocketed_cylinder(1.0, 0.5, 200.0, &[[2.0, 0.3, 99.0, 101.0]]);
	vec![
		("cuboid", cuboid(Vec3::new(1.0, 2.0, 3.0)), 6.0),
		("seamless", seamless_cylinder(tilted, 1.0, 2.0, [0.0, 0.7]), 2.0 * PI),
		("seamed", seamed_cylinder(1.0, 2.0), 2.0 * PI),
		("drilled", drilled_box(Vec3::new(4.0, 3.0, 2.0), 1.0), 24.0 - 2.0 * PI),
		("oblique", oblique_cylinder(1.0, 2.0, 0.5), 2.0 * PI),
		("half", half_cylinder(1.0, 2.0, PI), PI),
		("pockets", pockets, pockets_volume),
		("tall", tall, tall_volume),
	]
}
