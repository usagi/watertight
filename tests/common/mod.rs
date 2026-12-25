//! Solids with known geometry, shared by the tests and the example.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use watertight::{
	Arc, Brep, Coedge, Cone, Curve, Cylinder, Edge, Face, Frame, NurbsCurve, NurbsSurface, Plane, Sphere, Surface, Torus, Vec3,
};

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

/// Puts two solids into one B-rep. The second one is a cavity if it is inside out.
pub fn join(mut a: Brep, b: &Brep, inside_out: bool) -> Brep {
	let (vertices, edges) = (a.vertices.len(), a.edges.len());
	a.vertices.extend(&b.vertices);
	a.edges.extend(b.edges.iter().map(|e| Edge {
		start: e.start + vertices,
		end: e.end + vertices,
		curve: e.curve.clone(),
	}));
	for face in &b.faces {
		let mut face = face.clone();
		for l in &mut face.loops {
			for c in l.iter_mut() {
				c.edge += edges;
				c.reversed ^= inside_out;
			}
			if inside_out {
				l.reverse();
			}
		}
		face.reversed ^= inside_out;
		a.faces.push(face);
	}
	a
}

/// An origin and three orthonormal axes.
pub type Place = [Vec3; 4];
pub const HOME: Place = [O, X, Y, Z];

/// Builds solids of revolution and their pieces at any place.
struct Placed {
	b: Builder,
	place: Place,
}

impl Placed {
	fn new(place: Place) -> Self {
		Self {
			b: Builder::default(),
			place,
		}
	}

	fn dir(&self, v: Vec3) -> Vec3 {
		self.place[1] * v.x + self.place[2] * v.y + self.place[3] * v.z
	}

	fn at(&self, v: Vec3) -> Vec3 {
		self.place[0] + self.dir(v)
	}

	fn frame(&self, origin: Vec3, z: Vec3) -> Frame {
		let hint = if z.x.abs() > 0.5 * z.length() { Y } else { X };
		Frame::new(self.at(origin), self.dir(z), self.dir(hint)).unwrap()
	}

	fn vertex(&mut self, p: Vec3) -> usize {
		let p = self.at(p);
		self.b.vertex(p)
	}

	fn polar(&mut self, r: f64, angle: f64, z: f64) -> usize {
		self.vertex(Vec3::new(r * angle.cos_(), r * angle.sin_(), z))
	}

	/// A circle around the Z axis that starts at the angle `start`.
	fn circle(&mut self, r: f64, z: f64, start: f64) -> usize {
		let v = self.polar(r, start, z);
		let frame = self.frame(Z * z, Z);
		self.b.arc(frame, r, start, TAU, [v, v])
	}

	/// An arc in the plane with the given normal and X axis.
	fn arc(&mut self, z: Vec3, x: Vec3, r: f64, start: f64, sweep: f64, ends: [usize; 2]) -> usize {
		let frame = Frame::new(self.place[0], self.dir(z), self.dir(x)).unwrap();
		self.b.arc(frame, r, start, sweep, ends)
	}

	fn plane(&self, origin: Vec3, normal: Vec3) -> Surface {
		Surface::Plane(Plane::new(self.frame(origin, normal)))
	}

	fn sphere(&self, center: Vec3, r: f64) -> Surface {
		Surface::Sphere(Sphere::new(self.at(center), r).unwrap())
	}

	fn torus(&self, origin: Vec3, major: f64, minor: f64) -> Surface {
		Surface::Torus(Torus::new(self.frame(origin, Z), major, minor).unwrap())
	}

	/// A circle around the tube of a torus at the origin; it runs from the outside to the top.
	fn tube_circle(&mut self, major: f64, minor: f64, u: f64, v: f64) -> usize {
		let (at, out, side) = tube(major, u);
		let start = self.vertex(at + (out * v.cos_() + Z * v.sin_()) * minor);
		let frame = Frame::new(self.at(at), self.dir(-side), self.dir(out)).unwrap();
		self.b.arc(frame, minor, v, TAU, [start, start])
	}

	/// An arc like that between two given vertices.
	fn tube_arc(&mut self, origin: Vec3, major: f64, minor: f64, u: f64, [v0, v1]: [f64; 2], ends: [usize; 2]) -> usize {
		let (at, out, side) = tube(major, u);
		let frame = Frame::new(self.at(origin + at), self.dir(-side), self.dir(out)).unwrap();
		self.b.arc(frame, minor, v0, v1 - v0, ends)
	}

	/// An arc around the Z axis between two given vertices.
	fn level_arc(&mut self, r: f64, z: f64, [u0, u1]: [f64; 2], ends: [usize; 2]) -> usize {
		let frame = self.frame(Z * z, Z);
		self.b.arc(frame, r, u0, u1 - u0, ends)
	}

	/// The cone through two circles around the Z axis; it widens towards `z`.
	fn cone(&self, origin: Vec3, z: Vec3, r: f64, half_angle: f64) -> Surface {
		Surface::Cone(Cone::new(self.frame(origin, z), r, half_angle).unwrap())
	}
}

/// Centre of the tube at an angle, and the directions away from the axis and along the tube.
fn tube(major: f64, u: f64) -> (Vec3, Vec3, Vec3) {
	let out = Vec3::new(u.cos_(), u.sin_(), 0.0);
	(out * major, out, Vec3::new(-u.sin_(), u.cos_(), 0.0))
}

fn atan(x: f64) -> f64 {
	libm::atan(x)
}

/// A cone standing on its base, with the tip up. The tip is not a vertex.
pub fn tipped_cone(place: Place, r: f64, h: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let c = p.circle(r, 0.0, 0.4);
	let side = p.cone(O, -Z, r, atan(r / h));
	p.b.face(side, false, vec![vec![fwd(c)]]);
	let base = p.plane(O, -Z);
	p.b.face(base, false, vec![vec![rev(c)]]);
	(p.b.brep, PI * r * r * h / 3.0)
}

/// The same with a seam from the base to a vertex at the tip.
pub fn seamed_cone(place: Place, r: f64, h: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let c = p.circle(r, 0.0, 0.4);
	let tip = p.vertex(Z * h);
	let seam = p.b.line(0, tip);
	let side = p.cone(Z * h, -Z, 0.0, atan(r / h));
	p.b.face(side, false, vec![vec![fwd(c), seam, rev(seam.edge)]]);
	let base = p.plane(O, -Z);
	p.b.face(base, false, vec![vec![rev(c)]]);
	(p.b.brep, PI * r * r * h / 3.0)
}

/// A frustum; both radii may be close, as for a draft angle.
pub fn frustum(place: Place, r0: f64, r1: f64, h: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (c0, c1) = (p.circle(r0, 0.0, 0.0), p.circle(r1, h, 1.3));
	let half_angle = atan((r1 - r0).abs() / h);
	let side = if r1 > r0 {
		p.cone(O, Z, r0, half_angle)
	} else {
		p.cone(O, -Z, r0, half_angle)
	};
	p.b.face(side, false, vec![vec![fwd(c0)], vec![rev(c1)]]);
	let (low, high) = (p.plane(O, -Z), p.plane(Z * h, Z));
	p.b.face(low, false, vec![vec![rev(c0)]]);
	p.b.face(high, false, vec![vec![fwd(c1)]]);
	(p.b.brep, PI * h * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0)
}

/// A slice of a cone between two planes through its axis; the tip is a corner.
pub fn cone_slice(place: Place, r: f64, h: f64, sweep: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (a, e, center, tip) = (p.polar(r, 0.0, 0.0), p.polar(r, sweep, 0.0), p.vertex(O), p.vertex(Z * h));
	let rim = p.arc(Z, X, r, 0.0, sweep, [a, e]);
	let [up_a, up_e, axis, spoke_a, spoke_e] =
		[(a, tip), (e, tip), (center, tip), (center, a), (center, e)].map(|(f, t)| p.b.line(f, t).edge);
	let side = p.cone(O, -Z, r, atan(r / h));
	p.b.face(side, false, vec![vec![fwd(rim), fwd(up_e), rev(up_a)]]);
	let base = p.plane(O, -Z);
	p.b.face(base, false, vec![vec![fwd(spoke_e), rev(rim), rev(spoke_a)]]);
	let first = p.plane(O, -Y);
	p.b.face(first, false, vec![vec![fwd(spoke_a), fwd(up_a), rev(axis)]]);
	let last = p.plane(O, Vec3::new(-sweep.sin_(), sweep.cos_(), 0.0));
	p.b.face(last, false, vec![vec![fwd(axis), rev(up_e), rev(spoke_e)]]);
	(p.b.brep, sweep * r * r * h / 6.0)
}

/// A sphere without any edge.
pub fn ball(place: Place, r: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let surface = p.sphere(O, r);
	p.b.face(surface, false, vec![]);
	(p.b.brep, 4.0 / 3.0 * PI * r * r * r)
}

/// A sphere with a seam between two vertices at its poles.
pub fn seamed_ball(place: Place, r: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (south, north) = (p.vertex(Z * -r), p.vertex(Z * r));
	let seam = p.arc(-Y, X, r, -PI / 2.0, PI, [south, north]);
	let surface = p.sphere(O, r);
	p.b.face(surface, false, vec![vec![fwd(seam), rev(seam)]]);
	(p.b.brep, 4.0 / 3.0 * PI * r * r * r)
}

/// The part of a unit sphere between two heights, closed by discs. A height of
/// one or more leaves that side round.
pub fn sphere_slab(place: Place, z0: f64, z1: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let mut loops = Vec::new();
	let mut volume = 4.0 / 3.0 * PI;
	for (z, up) in [(z0, false), (z1, true)] {
		if z.abs() >= 1.0 {
			continue;
		}
		let c = p.circle((1.0 - z * z).sqrt(), z, 0.2);
		let disc = p.plane(Z * z, if up { Z } else { -Z });
		p.b.face(disc, false, vec![vec![if up { fwd(c) } else { rev(c) }]]);
		loops.push(vec![if up { rev(c) } else { fwd(c) }]);
		let cap = 1.0 - if up { z } else { -z };
		volume -= PI * cap * cap * (3.0 - cap) / 3.0;
	}
	let surface = p.sphere(O, 1.0);
	p.b.face(surface, false, loops);
	(p.b.brep, volume)
}

/// A sphere with a cylindrical hole through its centre; only its height matters.
pub fn napkin_ring(place: Place, r: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let h = (1.0 - r * r).sqrt();
	let (low, high) = (p.circle(r, -h, 0.0), p.circle(r, h, 2.5));
	let surface = p.sphere(O, 1.0);
	p.b.face(surface, false, vec![vec![fwd(low)], vec![rev(high)]]);
	let hole = cylinder(p.frame(O, Z), r);
	p.b.face(hole, true, vec![vec![rev(low)], vec![fwd(high)]]);
	(p.b.brep, 4.0 / 3.0 * PI * h * h * h)
}

/// One eighth of a ball; its round face has three arcs and touches all axes.
pub fn octant(place: Place, r: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let center = p.vertex(O);
	let tips = [X, Y, Z].map(|d| p.vertex(d * r));
	let quarter = PI / 2.0;
	let arcs = [(Z, X, 0, 1), (X, Y, 1, 2), (Y, Z, 2, 0)].map(|(z, x, f, t)| p.arc(z, x, r, 0.0, quarter, [tips[f], tips[t]]));
	let spokes = tips.map(|t| p.b.line(center, t).edge);
	let surface = p.sphere(O, r);
	p.b.face(surface, false, vec![arcs.map(fwd).to_vec()]);
	for (i, normal) in [-Z, -X, -Y].into_iter().enumerate() {
		let side = p.plane(O, normal);
		p.b.face(side, false, vec![vec![fwd(spokes[(i + 1) % 3]), rev(arcs[i]), rev(spokes[i])]]);
	}
	(p.b.brep, PI * r * r * r / 6.0)
}

/// A cylinder with round ends that meet it smoothly.
pub fn capsule(place: Place, r: f64, h: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (c0, c1) = (p.circle(r, 0.0, 0.0), p.circle(r, h, 0.9));
	let side = cylinder(p.frame(O, Z), r);
	p.b.face(side, false, vec![vec![fwd(c0)], vec![rev(c1)]]);
	let (low, high) = (p.sphere(O, r), p.sphere(Z * h, r));
	p.b.face(low, false, vec![vec![rev(c0)]]);
	p.b.face(high, false, vec![vec![fwd(c1)]]);
	(p.b.brep, PI * r * r * h + 4.0 / 3.0 * PI * r * r * r)
}

/// A cone from the centre of a unit sphere, closed by the sphere.
pub fn ice_cream(place: Place, half_angle: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let c = p.circle(half_angle.sin_(), half_angle.cos_(), 0.0);
	let (cone, scoop) = (p.cone(O, Z, 0.0, half_angle), p.sphere(O, 1.0));
	p.b.face(cone, false, vec![vec![rev(c)]]);
	p.b.face(scoop, false, vec![vec![fwd(c)]]);
	(p.b.brep, 2.0 / 3.0 * PI * (1.0 - half_angle.cos_()))
}

/// A ring without any edge.
pub fn donut(place: Place, major: f64, minor: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let surface = p.torus(O, major, minor);
	p.b.face(surface, false, vec![]);
	(p.b.brep, 2.0 * PI * PI * major * minor * minor)
}

/// A ring with one seam in each direction, both through one vertex.
pub fn seamed_donut(place: Place, major: f64, minor: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let around = p.circle(major + minor, 0.0, 0.0);
	let tube = p.tube_arc(O, major, minor, 0.0, [0.0, TAU], [0, 0]);
	let surface = p.torus(O, major, minor);
	p.b.face(surface, false, vec![vec![fwd(around), fwd(tube), rev(around), rev(tube)]]);
	(p.b.brep, 2.0 * PI * PI * major * minor * minor)
}

/// A ring whose face is split into two bands by circles that wind around both
/// the axis and the tube.
pub fn twisted_donut(place: Place, major: f64, minor: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let tilt = minor / major;
	let circles = [0.0_f64, 2.0].map(|turn| {
		let rotate = |v: Vec3| Vec3::new(v.x * turn.cos_() - v.y * turn.sin_(), v.x * turn.sin_() + v.y * turn.cos_(), v.z);
		let x = rotate(Vec3::new((1.0 - tilt * tilt).sqrt(), 0.0, tilt));
		let centre = rotate(Y * minor);
		let start = p.vertex(centre + x * major);
		let frame = Frame::new(p.at(centre), p.dir(x.cross(rotate(Y))), p.dir(x)).unwrap();
		p.b.arc(frame, major, 0.0, TAU, [start, start])
	});
	for [a, b] in [[0, 1], [1, 0]] {
		let surface = p.torus(O, major, minor);
		p.b.face(surface, false, vec![vec![fwd(circles[a])], vec![rev(circles[b])]]);
	}
	(p.b.brep, 2.0 * PI * PI * major * minor * minor)
}

/// A bent round bar with flat ends.
pub fn elbow(place: Place, major: f64, minor: f64, sweep: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (first, last) = (p.tube_circle(major, minor, 0.0, 0.3), p.tube_circle(major, minor, sweep, 2.0));
	let surface = p.torus(O, major, minor);
	p.b.face(surface, false, vec![vec![rev(first)], vec![fwd(last)]]);
	let start = p.plane(O, -Y);
	p.b.face(start, false, vec![vec![fwd(first)]]);
	let end = p.plane(O, tube(major, sweep).2);
	p.b.face(end, false, vec![vec![rev(last)]]);
	(p.b.brep, PI * minor * minor * major * sweep)
}

/// The upper half of a ring.
pub fn half_donut(place: Place, major: f64, minor: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (outer, inner) = (p.circle(major + minor, 0.0, 0.0), p.circle(major - minor, 0.0, 1.0));
	let surface = p.torus(O, major, minor);
	p.b.face(surface, false, vec![vec![fwd(outer)], vec![rev(inner)]]);
	let base = p.plane(O, -Z);
	p.b.face(base, false, vec![vec![rev(outer)], vec![fwd(inner)]]);
	(p.b.brep, PI * PI * major * minor * minor)
}

/// Volume of a disc whose rim is rounded on one side, from the rounding up.
fn rounded_disc(r: f64, round: f64) -> f64 {
	let flat = r - round;
	PI * (flat * flat * round + flat * PI * round * round * 0.5 + round * round * round * 2.0 / 3.0)
}

/// A cylinder with a rounded upper edge.
pub fn rounded_cylinder(place: Place, r: f64, h: f64, round: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (low, rim, top) = (p.circle(r, 0.0, 0.0), p.circle(r, h - round, 1.0), p.circle(r - round, h, 2.0));
	let side = cylinder(p.frame(O, Z), r);
	p.b.face(side, false, vec![vec![fwd(low)], vec![rev(rim)]]);
	let edge = p.torus(Z * (h - round), r - round, round);
	p.b.face(edge, false, vec![vec![fwd(rim)], vec![rev(top)]]);
	let (base, lid) = (p.plane(O, -Z), p.plane(Z * h, Z));
	p.b.face(base, false, vec![vec![rev(low)]]);
	p.b.face(lid, false, vec![vec![fwd(top)]]);
	(p.b.brep, PI * r * r * (h - round) + rounded_disc(r, round))
}

/// A slice of it between two planes through the axis, so the rounding is a patch.
pub fn rounded_slice(place: Place, r: f64, h: f64, round: f64, sweep: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let (center, middle) = (p.vertex(O), p.vertex(Z * h));
	let mut corners = |radius: f64, z: f64| [0.0, sweep].map(|u| p.polar(radius, u, z));
	let (low, rim, top) = (corners(r, 0.0), corners(r, h - round), corners(r - round, h));
	let span = [0.0, sweep];
	let (low_arc, rim_arc, top_arc) = (
		p.level_arc(r, 0.0, span, low),
		p.level_arc(r, h - round, span, rim),
		p.level_arc(r - round, h, span, top),
	);
	let bends = [0, 1].map(|i| p.tube_arc(Z * (h - round), r - round, round, span[i], [0.0, PI / 2.0], [rim[i], top[i]]));
	let ups = [0, 1].map(|i| p.b.line(low[i], rim[i]).edge);
	let spokes = [0, 1].map(|i| p.b.line(center, low[i]).edge);
	let lids = [0, 1].map(|i| p.b.line(middle, top[i]).edge);
	let axis = p.b.line(center, middle).edge;
	let side = cylinder(p.frame(O, Z), r);
	p.b.face(side, false, vec![vec![fwd(low_arc), fwd(ups[1]), rev(rim_arc), rev(ups[0])]]);
	let edge = p.torus(Z * (h - round), r - round, round);
	p.b.face(edge, false, vec![vec![fwd(rim_arc), fwd(bends[1]), rev(top_arc), rev(bends[0])]]);
	let (base, lid) = (p.plane(O, -Z), p.plane(Z * h, Z));
	p.b.face(base, false, vec![vec![fwd(spokes[1]), rev(low_arc), rev(spokes[0])]]);
	p.b.face(lid, false, vec![vec![fwd(lids[0]), fwd(top_arc), rev(lids[1])]]);
	let first = p.plane(O, -Y);
	p.b.face(
		first,
		false,
		vec![vec![fwd(spokes[0]), fwd(ups[0]), fwd(bends[0]), rev(lids[0]), rev(axis)]],
	);
	let last = p.plane(O, tube(r, sweep).2);
	p.b.face(
		last,
		false,
		vec![vec![fwd(axis), fwd(lids[1]), rev(bends[1]), rev(ups[1]), rev(spokes[1])]],
	);
	(p.b.brep, (PI * r * r * (h - round) + rounded_disc(r, round)) * sweep / TAU)
}

/// A cylinder with a half-round groove around it, the hollow side of a torus.
pub fn pulley(place: Place, r: f64, h: f64, groove: f64) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let heights = [0.0, h * 0.5 - groove, h * 0.5 + groove, h];
	let c: Vec<usize> = heights
		.iter()
		.zip([0.0, 1.0, 2.0, 3.0])
		.map(|(&z, start)| p.circle(r, z, start))
		.collect();
	for (a, b) in [(0, 1), (2, 3)] {
		let side = cylinder(p.frame(O, Z), r);
		p.b.face(side, false, vec![vec![fwd(c[a])], vec![rev(c[b])]]);
	}
	let hollow = p.torus(Z * (h * 0.5), r, groove);
	p.b.face(hollow, true, vec![vec![fwd(c[1])], vec![rev(c[2])]]);
	let (base, lid) = (p.plane(O, -Z), p.plane(Z * h, Z));
	p.b.face(base, false, vec![vec![rev(c[0])]]);
	p.b.face(lid, false, vec![vec![fwd(c[3])]]);
	let removed = PI * groove * groove * PI * (r - 4.0 * groove / (3.0 * PI));
	(p.b.brep, PI * r * r * h - removed)
}

/// A ring with pockets, each given by its angles around the axis and around the
/// tube, the latter between 0 and π/2. The ring itself has no other edges.
pub fn pocketed_donut(place: Place, major: f64, minor: f64, inner: f64, pockets: &[[f64; 4]]) -> (Brep, f64) {
	let mut p = Placed::new(place);
	let mut side = Vec::new();
	let mut volume = 2.0 * PI * PI * major * minor * minor;
	for &[u0, u1, v0, v1] in pockets {
		let (us, vs) = ([u0, u1], [v0, v1]);
		let (cube, square) = (
			(minor * minor * minor - inner * inner * inner) / 3.0,
			(minor * minor - inner * inner) * 0.5,
		);
		volume -= (u1 - u0) * (major * square * (v1 - v0) + cube * (v1.sin_() - v0.sin_()));
		// Corners by depth, then v, then u.
		let corners = [minor, inner].map(|r| vs.map(|v| us.map(|u| p.polar(major + r * v.cos_(), u, r * v.sin_()))));
		let level: [[usize; 2]; 2] = [0, 1].map(|d| {
			let r = [minor, inner][d];
			[0, 1].map(|j| p.level_arc(major + r * vs[j].cos_(), r * vs[j].sin_(), us, corners[d][j]))
		});
		let bend: [[usize; 2]; 2] =
			[0, 1].map(|d| [0, 1].map(|i| p.tube_arc(O, major, [minor, inner][d], us[i], vs, [corners[d][0][i], corners[d][1][i]])));
		let spoke = [0, 1].map(|j| [0, 1].map(|i| p.b.line(corners[1][j][i], corners[0][j][i]).edge));
		side.push(vec![fwd(bend[0][0]), fwd(level[0][1]), rev(bend[0][1]), rev(level[0][0])]);
		let floor = p.torus(O, major, inner);
		p.b.face(
			floor,
			false,
			vec![vec![fwd(level[1][0]), fwd(bend[1][1]), rev(level[1][1]), rev(bend[1][0])]],
		);
		// The walls across the tube are cones; the material is below the first and above the second.
		let cones = vs.map(|v| p.cone(Z * (-major * (v.sin_() / v.cos_())), Z, 0.0, PI / 2.0 - v));
		p.b.face(
			cones[0].clone(),
			true,
			vec![vec![fwd(spoke[0][0]), fwd(level[0][0]), rev(spoke[0][1]), rev(level[1][0])]],
		);
		p.b.face(
			cones[1].clone(),
			false,
			vec![vec![fwd(level[1][1]), fwd(spoke[1][1]), rev(level[0][1]), rev(spoke[1][0])]],
		);
		let planes = [p.plane(O, tube(1.0, u0).2), p.plane(O, -tube(1.0, u1).2)];
		p.b.face(
			planes[0].clone(),
			false,
			vec![vec![fwd(bend[1][0]), fwd(spoke[1][0]), rev(bend[0][0]), rev(spoke[0][0])]],
		);
		p.b.face(
			planes[1].clone(),
			false,
			vec![vec![fwd(spoke[0][1]), fwd(bend[0][1]), rev(spoke[1][1]), rev(bend[1][1])]],
		);
	}
	let surface = p.torus(O, major, minor);
	p.b.face(surface, false, side);
	(p.b.brep, volume)
}

/// Solids with tori.
pub fn torus_solids(place: Place) -> Vec<(&'static str, Brep, f64)> {
	let named = |name, (brep, volume)| (name, brep, volume);
	vec![
		named("donut", donut(place, 1.0, 0.4)),
		named("fat-donut", donut(place, 1.0, 0.95)),
		named("thin-donut", donut(place, 1.0, 0.03)),
		named("seamed-donut", seamed_donut(place, 1.0, 0.4)),
		named("twisted-donut", twisted_donut(place, 1.0, 0.4)),
		named("half-donut", half_donut(place, 1.0, 0.5)),
		named(
			"pocketed-donut",
			pocketed_donut(place, 1.0, 0.5, 0.3, &[[0.2, 1.4, 0.3, 1.2], [2.0, 5.5, 0.6, 1.0]]),
		),
		named("elbow", elbow(place, 1.0, 0.4, 1.5)),
		named("long-elbow", elbow(place, 1.0, 0.2, 5.0)),
		named("rounded", rounded_cylinder(place, 1.0, 1.0, 0.2)),
		named("rounded-slice", rounded_slice(place, 1.0, 1.0, 0.3, 2.0)),
		named("pulley", pulley(place, 1.0, 1.0, 0.3)),
	]
}

/// The full circle as nine rational control points: position along X and Y, and weight.
fn circle_points() -> [(f64, f64, f64); 9] {
	let w = 0.5_f64.sqrt();
	let corners = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)];
	std::array::from_fn(|i| (f64::from(corners[i].0), f64::from(corners[i].1), if i % 2 == 0 { 1.0 } else { w }))
}

const CIRCLE_KNOTS: [f64; 12] = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0];

/// A profile of rational points (radius, height, weight), turned around the Z axis.
fn turned(frame: &Frame, degree: usize, knots: &[f64], profile: &[(f64, f64, f64)]) -> Surface {
	let (x, z) = (frame.x(), frame.z());
	let y = z.cross(x);
	let (mut points, mut weights) = (Vec::new(), Vec::new());
	for (cx, cy, cw) in circle_points() {
		for &(r, h, w) in profile {
			points.push(frame.origin() + x * (cx * r) + y * (cy * r) + z * h);
			weights.push(cw * w);
		}
	}
	Surface::Nurbs(NurbsSurface::new([2, degree], [&CIRCLE_KNOTS, knots], &points, &weights).unwrap())
}

/// The same solid with every surface replaced by an exact rational B-spline.
pub fn as_nurbs(brep: &Brep) -> Brep {
	let mut brep = brep.clone();
	let mut reach = brep.vertices.iter().map(|v| (*v - brep.vertices[0]).length()).fold(0.0, f64::max);
	for face in &brep.faces {
		reach += match &face.surface {
			Surface::Cylinder(s) => s.radius() * 2.0,
			Surface::Cone(s) => s.radius() * 2.0,
			Surface::Sphere(s) => s.radius() * 2.0,
			Surface::Torus(s) => (s.major_radius() + s.minor_radius()) * 2.0,
			_ => 0.0,
		};
	}
	let reach = reach.max(1.0) * 1.5;
	let near = brep.vertices.first().copied().unwrap_or(O);
	let line = [0.0, 0.0, 1.0, 1.0];
	for face in &mut brep.faces {
		let along = |f: &Frame| (near - f.origin()).dot(f.z());
		face.surface = match &face.surface {
			Surface::Plane(s) => {
				let f = s.frame();
				let y = f.z().cross(f.x());
				let d = near - f.origin();
				let middle = f.origin() + f.x() * d.dot(f.x()) + y * d.dot(y);
				let points =
					[(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(a, b)| middle + f.x() * (a * reach) + y * (b * reach));
				Surface::Nurbs(NurbsSurface::new([1, 1], [&line, &line], &points, &[]).unwrap())
			}
			Surface::Cylinder(s) => {
				let z = along(s.frame());
				turned(s.frame(), 1, &line, &[(s.radius(), z - reach, 1.0), (s.radius(), z + reach, 1.0)])
			}
			Surface::Cone(s) => {
				let slope = s.half_angle().sin_() / s.half_angle().cos_();
				let apex = -s.radius() / slope;
				let top = along(s.frame()).max(apex) + reach;
				turned(s.frame(), 1, &line, &[(0.0, apex, 1.0), (s.radius() + top * slope, top, 1.0)])
			}
			Surface::Sphere(s) => {
				let (r, w) = (s.radius(), 0.5_f64.sqrt());
				let frame = Frame::new(s.center(), Vec3::new(0.3, -0.5, 0.8), X).unwrap();
				let half = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0];
				turned(
					&frame,
					2,
					&half,
					&[(0.0, -r, 1.0), (r, -r, w), (r, 0.0, 1.0), (r, r, w), (0.0, r, 1.0)],
				)
			}
			Surface::Torus(s) => {
				let (major, minor) = (s.major_radius(), s.minor_radius());
				let profile = circle_points().map(|(x, y, w)| (major + minor * x, minor * y, w));
				turned(s.frame(), 2, &CIRCLE_KNOTS, &profile)
			}
			other => other.clone(),
		};
	}
	brep
}

/// A block over the unit square times `size` whose top is a B-spline of heights over a
/// regular grid. All sides are flat, so the top edges are B-splines too.
pub fn landscape(size: f64, degrees: [usize; 2], knots: [&[f64]; 2], heights: &[f64]) -> Brep {
	let counts = [knots[0].len() - degrees[0] - 1, knots[1].len() - degrees[1] - 1];
	// With these abscissas, x and y are linear in the parameters.
	let places = [0, 1].map(|i| -> Vec<f64> {
		let p = degrees[i];
		(0..counts[i])
			.map(|j| knots[i][j + 1..=j + p].iter().sum::<f64>() / p as f64 * size)
			.collect()
	});
	let point = |i: usize, j: usize| Vec3::new(places[0][i], places[1][j], heights[i * counts[1] + j]);
	let all: Vec<Vec3> = (0..counts[0])
		.flat_map(|i| (0..counts[1]).map(move |j| (i, j)))
		.map(|(i, j)| point(i, j))
		.collect();
	let last = [counts[0] - 1, counts[1] - 1];
	let mut b = Builder::default();
	let low = [(0.0, 0.0), (size, 0.0), (size, size), (0.0, size)].map(|(x, y)| b.vertex(Vec3::new(x, y, 0.0)));
	let high = [(0, 0), (last[0], 0), (last[0], last[1]), (0, last[1])].map(|(i, j)| b.vertex(point(i, j)));
	let rim = [0, 1, 2, 3].map(|side| {
		let axis = side % 2;
		let along = (0..counts[axis]).map(|k| match side {
			0 => point(k, 0),
			1 => point(last[0], k),
			2 => point(k, last[1]),
			_ => point(0, k),
		});
		let curve = NurbsCurve::new(degrees[axis], knots[axis].to_vec(), &along.collect::<Vec<_>>(), &[], [0.0, 1.0]).unwrap();
		// Sides 2 and 3 run in the direction of the parameters too.
		let ends = [[0, 1], [1, 2], [3, 2], [0, 3]][side];
		b.edge(high[ends[0]], high[ends[1]], Curve::Nurbs(curve))
	});
	let around = [fwd(rim[0]), fwd(rim[1]), rev(rim[2]), rev(rim[3])];
	b.polygon(&[low[3], low[2], low[1], low[0]], vec![]);
	for i in 0..4 {
		let j = (i + 1) % 4;
		let (bottom, up, down) = (b.line(low[i], low[j]), b.line(low[j], high[j]), b.line(high[i], low[i]));
		let normal = (b.brep.vertices[low[j]] - b.brep.vertices[low[i]]).cross(Z);
		let back = Coedge {
			reversed: !around[i].reversed,
			..around[i]
		};
		b.face(plane(b.brep.vertices[low[i]], normal), false, vec![vec![bottom, up, back, down]]);
	}
	let surface = NurbsSurface::new(degrees, knots, &all, &[]).unwrap();
	b.face(Surface::Nurbs(surface), false, vec![around.to_vec()]);
	b.brep
}

/// The volume below such a surface: every control point counts with the width of its basis function.
pub fn landscape_volume(size: f64, degrees: [usize; 2], knots: [&[f64]; 2], heights: &[f64]) -> f64 {
	let widths = [0, 1].map(|i| -> Vec<f64> {
		knots[i]
			.windows(degrees[i] + 2)
			.map(|w| (w[degrees[i] + 1] - w[0]) / (degrees[i] + 1) as f64)
			.collect()
	});
	let columns = widths[1].len();
	heights
		.iter()
		.enumerate()
		.map(|(k, h)| h * widths[0][k / columns] * widths[1][k % columns])
		.sum::<f64>()
		* size
		* size
}

/// Solids with cones and spheres.
pub fn round_solids(place: Place) -> Vec<(&'static str, Brep, f64)> {
	let named = |name, (brep, volume)| (name, brep, volume);
	vec![
		named("tipped", tipped_cone(place, 1.0, 2.0)),
		named("seamed-cone", seamed_cone(place, 1.0, 1.5)),
		named("flat-cone", tipped_cone(place, 1.0, 0.05)),
		named("needle", tipped_cone(place, 1.0, 100.0)),
		named("frustum", frustum(place, 0.2, 1.0, 1.0)),
		named("draft", frustum(place, 1.0, 0.99, 3.0)),
		named("slice", cone_slice(place, 1.0, 1.0, 2.0)),
		named("wide-slice", cone_slice(place, 1.0, 1.0, 5.0)),
		named("ball", ball(place, 1.0)),
		named("seamed-ball", seamed_ball(place, 1.0)),
		named("dome", sphere_slab(place, 0.0, 1.0)),
		named("cut-ball", sphere_slab(place, -2.0, 0.95)),
		named("slab", sphere_slab(place, -0.3, 0.6)),
		named("ring", napkin_ring(place, 0.5)),
		named("octant", octant(place, 1.0)),
		named("capsule", capsule(place, 0.5, 1.0)),
		named("ice-cream", ice_cream(place, 0.5)),
	]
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
	let mut solids = vec![
		("cuboid", cuboid(Vec3::new(1.0, 2.0, 3.0)), 6.0),
		("seamless", seamless_cylinder(tilted, 1.0, 2.0, [0.0, 0.7]), 2.0 * PI),
		("seamed", seamed_cylinder(1.0, 2.0), 2.0 * PI),
		("drilled", drilled_box(Vec3::new(4.0, 3.0, 2.0), 1.0), 24.0 - 2.0 * PI),
		("oblique", oblique_cylinder(1.0, 2.0, 0.5), 2.0 * PI),
		("half", half_cylinder(1.0, 2.0, PI), PI),
		("pockets", pockets, pockets_volume),
		("tall", tall, tall_volume),
	];
	solids.extend(round_solids(HOME));
	solids.extend(torus_solids(HOME));
	// The same surfaces as free-form ones, and a landscape with creases.
	for (name, new) in [
		("ice-cream", "nurbs-cone"),
		("seamed-ball", "nurbs-ball"),
		("pocketed-donut", "nurbs-donut"),
		("pockets", "nurbs-pockets"),
	] {
		let (_, brep, volume) = solids.iter().find(|s| s.0 == name).unwrap();
		let solid = (new, as_nurbs(brep), *volume);
		solids.push(solid);
	}
	let (creased, quadratic) = (
		[0.0, 0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0, 1.0],
		[0.0, 0.0, 0.0, 0.4, 0.7, 1.0, 1.0, 1.0],
	);
	let heights: Vec<f64> = (0..35_u32).map(|i| 1.0 + f64::from(i * 17 % 11) * 0.1).collect();
	let knots: [&[f64]; 2] = [&creased, &quadratic];
	solids.push((
		"landscape",
		landscape(3.0, [3, 2], knots, &heights),
		landscape_volume(3.0, [3, 2], knots, &heights),
	));
	solids
}
