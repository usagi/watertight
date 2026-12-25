//! Vectors, frames and bit-reproducible elementary functions.

use crate::GeometryError;
use std::ops::{Add, Mul, Neg, Sub};

/// Largest accepted coordinate magnitude; keeps every product far from overflow.
pub(crate) const MAX_COORDINATE: f64 = 1e30;

pub(crate) fn sin(x: f64) -> f64 {
	libm::sin(x)
}

pub(crate) fn cos(x: f64) -> f64 {
	libm::cos(x)
}

pub(crate) fn asin(x: f64) -> f64 {
	libm::asin(x)
}

pub(crate) fn atan2(y: f64, x: f64) -> f64 {
	libm::atan2(y, x)
}

/// A point or a vector in 3D space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
	/// X component.
	pub x: f64,
	/// Y component.
	pub y: f64,
	/// Z component.
	pub z: f64,
}

impl Vec3 {
	/// Creates a vector from its components.
	#[must_use]
	pub const fn new(x: f64, y: f64, z: f64) -> Self {
		Self { x, y, z }
	}

	/// Dot product.
	#[must_use]
	pub fn dot(self, o: Self) -> f64 {
		self.x * o.x + self.y * o.y + self.z * o.z
	}

	/// Cross product.
	#[must_use]
	pub fn cross(self, o: Self) -> Self {
		Self::new(
			self.y * o.z - self.z * o.y,
			self.z * o.x - self.x * o.z,
			self.x * o.y - self.y * o.x,
		)
	}

	/// Euclidean length.
	#[must_use]
	pub fn length(self) -> f64 {
		self.dot(self).sqrt()
	}

	pub(crate) fn is_valid(self) -> bool {
		[self.x, self.y, self.z].iter().all(|c| c.is_finite() && c.abs() <= MAX_COORDINATE)
	}

	/// Replaces `-0.0` by `+0.0` so that equal points have equal bits.
	pub(crate) fn canonical(self) -> Self {
		Self::new(self.x + 0.0, self.y + 0.0, self.z + 0.0)
	}

	fn unit(self) -> Option<Self> {
		let largest = self.x.abs().max(self.y.abs()).max(self.z.abs());
		if !self.is_valid() || largest == 0.0 {
			return None;
		}
		let scaled = Self::new(self.x / largest, self.y / largest, self.z / largest);
		Some(scaled * (1.0 / scaled.length()))
	}
}

impl Add for Vec3 {
	type Output = Self;
	fn add(self, o: Self) -> Self {
		Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
	}
}

impl Sub for Vec3 {
	type Output = Self;
	fn sub(self, o: Self) -> Self {
		Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
	}
}

impl Mul<f64> for Vec3 {
	type Output = Self;
	fn mul(self, s: f64) -> Self {
		Self::new(self.x * s, self.y * s, self.z * s)
	}
}

impl Neg for Vec3 {
	type Output = Self;
	fn neg(self) -> Self {
		Self::new(-self.x, -self.y, -self.z)
	}
}

/// Distance from `p` to the segment `a`–`b`.
pub(crate) fn segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
	let ab = b - a;
	let len2 = ab.dot(ab);
	let t = if len2 > 0.0 {
		((p - a).dot(ab) / len2).clamp(0.0, 1.0)
	} else {
		0.0
	};
	(p - (a + ab * t)).length()
}

/// A right-handed orthonormal coordinate frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
	origin: Vec3,
	x: Vec3,
	y: Vec3,
	z: Vec3,
}

impl Frame {
	/// Builds a frame from its origin, its Z axis and a direction whose
	/// component perpendicular to Z becomes the X axis.
	///
	/// # Errors
	/// Fails if an input is not finite, too large, zero, or if the two
	/// directions are parallel.
	pub fn new(origin: Vec3, z: Vec3, x_hint: Vec3) -> Result<Self, GeometryError> {
		let (Some(z), Some(hint)) = (z.unit(), x_hint.unit()) else {
			return Err(GeometryError::InvalidFrame);
		};
		let perpendicular = hint - z * hint.dot(z);
		if !origin.is_valid() || perpendicular.length() < 1e-9 {
			return Err(GeometryError::InvalidFrame);
		}
		let x = perpendicular.unit().ok_or(GeometryError::InvalidFrame)?;
		Ok(Self {
			origin,
			x,
			y: z.cross(x),
			z,
		})
	}

	/// Origin of the frame.
	#[must_use]
	pub fn origin(&self) -> Vec3 {
		self.origin
	}

	/// Unit X axis.
	#[must_use]
	pub fn x(&self) -> Vec3 {
		self.x
	}

	/// Unit Z axis.
	#[must_use]
	pub fn z(&self) -> Vec3 {
		self.z
	}

	pub(crate) fn to_local(self, p: Vec3) -> Vec3 {
		let d = p - self.origin;
		Vec3::new(d.dot(self.x), d.dot(self.y), d.dot(self.z))
	}

	pub(crate) fn to_world(self, l: Vec3) -> Vec3 {
		self.origin + self.x * l.x + self.y * l.y + self.z * l.z
	}
}
