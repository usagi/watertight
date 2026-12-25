use crate::GeometryError;
use crate::math::{Frame, MAX_COORDINATE, Vec3};

/// The surface that carries a face.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Surface {
	/// An unbounded plane.
	Plane(Plane),
	/// An unbounded circular cylinder.
	Cylinder(Cylinder),
}

/// A plane through the origin of its frame; the normal is the Z axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
	pub(crate) frame: Frame,
}

impl Plane {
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
	/// Creates a cylinder.
	///
	/// # Errors
	/// Fails if the radius is not positive and finite.
	pub fn new(frame: Frame, radius: f64) -> Result<Self, GeometryError> {
		check_radius(radius)?;
		Ok(Self { frame, radius })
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
		}
	}
}
