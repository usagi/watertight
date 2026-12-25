//! Triangulation of faces on tori.
//!
//! A torus is unrolled into its two angles, the first around the axis and the
//! second around the tube. The second one is scaled so that the same distance in
//! both directions costs about the same accuracy.

use crate::Torus;
use crate::edge::max_turn;
use crate::face::{BoundaryPoint, FaceMesh, Failure, bounds};
use crate::math::{Vec3, atan2, cos, sin};
use crate::periodic::{self, Fit, Place, unroll};
use crate::tessellate::Options;
use std::f64::consts::{FRAC_PI_2, TAU};

struct TorusChart<'a> {
	surface: &'a Torus,
	/// Chart units per radian around the tube.
	scale: f64,
	/// Longest tolerated chart distance.
	reach: f64,
	angular_tolerance: f64,
	chord_tolerance: f64,
}

impl TorusChart<'_> {
	/// Whether a flat triangle is close enough to the surface.
	///
	/// Linear interpolation over a triangle is off by at most an eighth of the
	/// second derivatives times the extents of the triangle: the error at a point
	/// is half the mean of the second order terms towards the corners, and a value
	/// between two bounds has a variance of at most a quarter of their distance squared.
	fn is_fine(&self, corners: [[f64; 2]; 3]) -> bool {
		let (x0, x1) = bounds(corners.iter().map(|c| c[0]));
		let (y0, y1) = bounds(corners.iter().map(|c| c[1] / self.scale));
		let (du, dv) = (x1 - x0, y1 - y0);
		let s = self.surface;
		let uu = s.major + s.minor * largest_cosine(y0, y1);
		let uv = s.minor * largest_cosine(y0 - FRAC_PI_2, y1 - FRAC_PI_2).max(largest_cosine(y0 + FRAC_PI_2, y1 + FRAC_PI_2));
		let error = (uu * du * du + 2.0 * uv * du * dv + s.minor * dv * dv) / 8.0;
		error <= self.chord_tolerance && du.max(dv) <= self.angular_tolerance
	}
}

impl periodic::Chart for TorusChart<'_> {
	type Vertex = ();

	fn closed(&self) -> [bool; 2] {
		[true; 2]
	}

	fn rise(&self) -> f64 {
		TAU * self.scale
	}

	fn scale(&self) -> f64 {
		self.scale
	}

	fn reach(&self) -> f64 {
		self.reach
	}

	fn point(&self, [x, y]: [f64; 2]) -> Vec3 {
		let (v, s) = (y / self.scale, self.surface);
		let radius = s.major + s.minor * cos(v);
		s.frame.to_world(Vec3::new(radius * cos(x), radius * sin(x), s.minor * sin(v)))
	}

	fn vertex(&self, _: [f64; 2]) {}

	fn assess(&self, corners: [[f64; 2]; 3], _: [&(); 3]) -> Fit {
		if self.is_fine(corners) { Fit::Fine } else { Fit::Coarse }
	}
}

/// Largest cosine between two angles, at most two turns away from zero.
fn largest_cosine(low: f64, high: f64) -> f64 {
	let peak = (low / TAU).ceil() * TAU;
	if peak <= high { 1.0 } else { cos(low).max(cos(high)) }
}

/// The chord tolerance that keeps triangles on a thin tube from folding over.
///
/// Where the tube runs around the axis like a flat ring, chords along it are
/// displaced sideways. That has to stay well below the width of one step around
/// the tube, or neighbouring rows of triangles cross each other.
pub(crate) fn chord_tolerance(surface: &Torus, options: &Options) -> f64 {
	options.chord_tolerance.min(0.25 * surface.minor * max_turn(surface.minor, options))
}

pub(crate) fn triangulate(surface: &Torus, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	let options = &Options {
		chord_tolerance: chord_tolerance(surface, options),
		..*options
	};
	// The step that uses up the tolerance in one direction alone.
	let steps = [surface.major + surface.minor, surface.minor].map(|r| max_turn(r, options));
	let chart = TorusChart {
		surface,
		scale: steps[0] / steps[1],
		reach: steps[0],
		angular_tolerance: options.angular_tolerance,
		chord_tolerance: options.chord_tolerance,
	};
	let place = |p: &BoundaryPoint| {
		let q = surface.frame.to_local(p.position);
		let radius = (q.x * q.x + q.y * q.y).sqrt();
		Place::At([atan2(q.y + 0.0, q.x + 0.0), atan2(q.z + 0.0, radius - surface.major) * chart.scale])
	};
	let unrolled = loops.iter().map(|l| unroll(&chart, l, &l.iter().map(place).collect::<Vec<_>>()));
	periodic::triangulate(&chart, unrolled.collect::<Result<_, _>>()?)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Frame;
	use crate::periodic::Chart;

	#[test]
	fn the_error_bound_holds() {
		let frame = Frame::new(Vec3::default(), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
		let mut state = 5_u64;
		let mut random = |low: f64, high: f64| {
			state = state
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			low + (high - low) * ((state >> 11) as f64 / (1_u64 << 53) as f64)
		};
		let mut tightest: f64 = 0.0;
		for _ in 0..3000 {
			let torus = Torus::new(frame, 1.0, random(0.05, 0.95)).unwrap();
			let mut chart = TorusChart {
				surface: &torus,
				scale: 1.0,
				reach: 1.0,
				angular_tolerance: 1.0,
				chord_tolerance: 1.0,
			};
			let (x, y) = (random(-3.0, 3.0), random(-6.0, 6.0));
			let corners: [[f64; 2]; 3] = std::array::from_fn(|_| [x + random(0.0, 0.6), y + random(0.0, 0.6)]);
			let [a, b, c] = corners.map(|p| chart.point(p));
			let mut largest: f64 = 0.0;
			for i in 0..=12 {
				for j in 0..=12 - i {
					let [s, t] = [i, j].map(|k| f64::from(k) / 12.0);
					largest = largest.max(crate::Surface::Torus(torus).distance(a * s + b * t + c * (1.0 - s - t)));
				}
			}
			// Must not accept anything that is farther away than the tolerance.
			chart.chord_tolerance = largest * 0.999;
			assert!(largest < 1e-9 || !chart.is_fine(corners));
			let (mut low, mut high) = (0.0, 1.0);
			for _ in 0..40 {
				chart.chord_tolerance = (low + high) * 0.5;
				if chart.is_fine(corners) {
					high = chart.chord_tolerance;
				} else {
					low = chart.chord_tolerance;
				}
			}
			tightest = tightest.max(largest / high);
		}
		// The bound is not needlessly loose either.
		assert!(tightest > 0.5, "{tightest}");
	}
}
