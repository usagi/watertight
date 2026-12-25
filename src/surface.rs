use crate::math::{Frame, MAX_COORDINATE, Vec3, atan2, cos, sin};
use crate::{GeometryError, NurbsSurface};
use std::f64::consts::FRAC_PI_2;

/// The surface that carries a face.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Surface {
	/// An unbounded plane.
	Plane(Plane),
	/// An unbounded circular cylinder.
	Cylinder(Cylinder),
	/// One half of an unbounded circular cone.
	Cone(Cone),
	/// A sphere.
	Sphere(Sphere),
	/// A torus without self-intersection.
	Torus(Torus),
	/// A rational B-spline surface.
	Nurbs(NurbsSurface),
}

/// A plane through the origin of its frame; the normal is the Z axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
	pub(crate) frame: Frame,
}

impl Plane {
	/// The frame of the surface.
	#[must_use]
	pub fn frame(&self) -> &Frame {
		&self.frame
	}

	/// Creates a plane.
	#[must_use]
	pub const fn new(frame: Frame) -> Self {
		Self { frame }
	}
}

/// A cylinder around the Z axis of its frame; the normal points away from the axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cylinder {
	pub(crate) frame: Frame,
	pub(crate) radius: f64,
}

impl Cylinder {
	/// The radius.
	#[must_use]
	pub fn radius(&self) -> f64 {
		self.radius
	}

	/// The frame of the surface.
	#[must_use]
	pub fn frame(&self) -> &Frame {
		&self.frame
	}

	/// Creates a cylinder.
	///
	/// # Errors
	/// Fails if the radius is not positive and finite.
	pub fn new(frame: Frame, radius: f64) -> Result<Self, GeometryError> {
		check_radius(radius)?;
		Ok(Self { frame, radius })
	}
}

/// A cone around the Z axis of its frame that widens towards +Z; the normal
/// points away from the axis.
///
/// Only the half that contains the origin of the frame belongs to the surface.
/// If the loops of a face do not separate the face from the apex, the apex is
/// part of the face. It needs no vertex or loop of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cone {
	pub(crate) frame: Frame,
	pub(crate) radius: f64,
	/// Sine and cosine of the half angle.
	pub(crate) ruling: [f64; 2],
}

impl Cone {
	/// The radius at the origin of the frame.
	#[must_use]
	pub fn radius(&self) -> f64 {
		self.radius
	}

	/// The angle between the axis and the surface.
	#[must_use]
	pub fn half_angle(&self) -> f64 {
		atan2(self.ruling[0], self.ruling[1])
	}

	/// The frame of the surface.
	#[must_use]
	pub fn frame(&self) -> &Frame {
		&self.frame
	}

	/// Creates a cone from its radius at the origin of the frame, which may be
	/// zero, and the angle between the axis and the surface.
	///
	/// # Errors
	/// Fails if the radius is negative or too large, or if the angle does not
	/// lie strictly between 0 and π/2.
	pub fn new(frame: Frame, radius: f64, half_angle: f64) -> Result<Self, GeometryError> {
		if radius != 0.0 {
			check_radius(radius)?;
		}
		let ruling = [sin(half_angle), cos(half_angle)];
		if !(half_angle > 0.0 && half_angle < FRAC_PI_2 && radius <= MAX_COORDINATE * ruling[0]) {
			return Err(GeometryError::InvalidAngle);
		}
		Ok(Self { frame, radius, ruling })
	}
}

/// A sphere; the normal points away from the centre.
///
/// A face without loops covers the whole sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
	pub(crate) center: Vec3,
	pub(crate) radius: f64,
}

impl Sphere {
	/// The centre.
	#[must_use]
	pub fn center(&self) -> Vec3 {
		self.center
	}

	/// Creates a sphere.
	///
	/// # Errors
	/// Fails if the centre is not finite or the radius is not positive and finite.
	pub fn new(center: Vec3, radius: f64) -> Result<Self, GeometryError> {
		check_radius(radius)?;
		if center.is_valid() {
			Ok(Self { center, radius })
		} else {
			Err(GeometryError::InvalidCenter)
		}
	}

	/// The radius.
	#[must_use]
	pub fn radius(&self) -> f64 {
		self.radius
	}
}

/// A torus around the Z axis of its frame; the normal points out of the tube.
///
/// A face without loops covers the whole torus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Torus {
	pub(crate) frame: Frame,
	pub(crate) major: f64,
	pub(crate) minor: f64,
}

impl Torus {
	/// The frame of the surface.
	#[must_use]
	pub fn frame(&self) -> &Frame {
		&self.frame
	}

	/// Creates a torus from the radius of the circle in the middle of the tube
	/// and the radius of the tube.
	///
	/// # Errors
	/// Fails if a radius is not positive and finite, or if the tube would reach
	/// the axis, that is, unless `minor < major`.
	pub fn new(frame: Frame, major: f64, minor: f64) -> Result<Self, GeometryError> {
		check_radius(major)?;
		check_radius(minor)?;
		if minor < major {
			Ok(Self { frame, major, minor })
		} else {
			Err(GeometryError::InvalidRadius)
		}
	}
	/// The radius of the circle in the middle of the tube.
	#[must_use]
	pub fn major_radius(&self) -> f64 {
		self.major
	}

	/// The radius of the tube.
	#[must_use]
	pub fn minor_radius(&self) -> f64 {
		self.minor
	}
}

pub(crate) fn check_radius(radius: f64) -> Result<(), GeometryError> {
	if radius > 0.0 && radius <= MAX_COORDINATE {
		Ok(())
	} else {
		Err(GeometryError::InvalidRadius)
	}
}

impl Surface {
	/// Distance from a point to the surface.
	#[must_use]
	pub fn distance(&self, p: Vec3) -> f64 {
		match self {
			Self::Plane(s) => s.frame.to_local(p).z.abs(),
			Self::Cylinder(s) => {
				let l = s.frame.to_local(p);
				((l.x * l.x + l.y * l.y).sqrt() - s.radius).abs()
			}
			Self::Cone(s) => {
				let l = s.frame.to_local(p);
				let r = (l.x * l.x + l.y * l.y).sqrt() - s.radius;
				let [sine, cosine] = s.ruling;
				let along = r * sine + l.z * cosine;
				let across = r * cosine - l.z * sine;
				// Behind the apex the apex itself is closest.
				let behind = (-s.radius / sine - along).max(0.0);
				(across * across + behind * behind).sqrt()
			}
			Self::Nurbs(s) => s.closest(p, None, 0.0).1,
			Self::Torus(s) => {
				let l = s.frame.to_local(p);
				let r = (l.x * l.x + l.y * l.y).sqrt() - s.major;
				((r * r + l.z * l.z).sqrt() - s.minor).abs()
			}
			Self::Sphere(s) => ((p - s.center).length() - s.radius).abs(),
		}
	}
}
