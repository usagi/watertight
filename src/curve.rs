use crate::GeometryError;
use crate::math::{Frame, Vec3, cos, sin};
use crate::surface::check_radius;
use std::f64::consts::TAU;

/// The curve that carries an edge, directed from its start to its end vertex.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Curve {
	/// The straight segment between the two vertices.
	Line,
	/// A circular arc or a full circle.
	Arc(Arc),
	/// A rational B-spline curve.
	Nurbs(NurbsCurve),
}

/// A counter-clockwise circular arc in the XY plane of its frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arc {
	frame: Frame,
	pub(crate) radius: f64,
	start: f64,
	pub(crate) sweep: f64,
}

impl Arc {
	/// Creates an arc that starts at the angle `start` and turns by `sweep`
	/// radians, `0 < sweep <= 2π`.
	///
	/// # Errors
	/// Fails if the radius or the angles are out of range.
	pub fn new(frame: Frame, radius: f64, start: f64, sweep: f64) -> Result<Self, GeometryError> {
		check_radius(radius)?;
		if start.is_finite() && start.abs() <= 2.0 * TAU && sweep > 0.0 && sweep <= TAU {
			Ok(Self {
				frame,
				radius,
				start,
				sweep,
			})
		} else {
			Err(GeometryError::InvalidRange)
		}
	}

	/// The point at `fraction` of the sweep.
	pub(crate) fn point(&self, fraction: f64) -> Vec3 {
		let angle = self.start + self.sweep * fraction;
		self.frame
			.to_world(Vec3::new(self.radius * cos(angle), self.radius * sin(angle), 0.0))
	}
}

/// A trimmed rational B-spline curve with positive weights.
#[derive(Clone, Debug, PartialEq)]
pub struct NurbsCurve {
	degree: usize,
	knots: Vec<f64>,
	/// Homogeneous control points `(w x, w y, w z, w)`.
	points: Vec<[f64; 4]>,
	range: [f64; 2],
}

const MAX_DEGREE: usize = 32;

impl NurbsCurve {
	/// Creates a curve restricted to the parameters `range`.
	///
	/// `knots` holds every knot with its multiplicity, so its length is
	/// `points.len() + degree + 1`. An empty `weights` means a non-rational curve.
	///
	/// # Errors
	/// Fails if the sizes, knots, control points, weights or range are invalid.
	pub fn new(degree: usize, knots: Vec<f64>, points: &[Vec3], weights: &[f64], range: [f64; 2]) -> Result<Self, GeometryError> {
		let domain = check_knots(degree, &knots, points.len())?;
		if !(range[0] >= domain[0] && range[1] <= domain[1] && range[0] < range[1]) {
			return Err(GeometryError::InvalidRange);
		}
		let points = homogeneous(points, weights)?;
		Ok(Self {
			degree,
			knots,
			points,
			range,
		})
	}

	/// Splits the trimmed curve into Bézier segments, in order.
	pub(crate) fn bezier_segments(&self) -> Vec<Vec<[f64; 4]>> {
		bezier_pieces(self.degree, &self.knots, &self.points, self.range).1
	}
}

/// Splits a B-spline into Bézier pieces between two parameters. Also returns
/// the parameters where they meet, including both ends.
pub(crate) fn bezier_pieces(p: usize, knots: &[f64], points: &[[f64; 4]], [lo, hi]: [f64; 2]) -> (Vec<f64>, Vec<Vec<[f64; 4]>>) {
	let mut breaks = vec![lo];
	for &k in knots {
		if k > breaks[breaks.len() - 1] && k < hi {
			breaks.push(k);
		}
	}
	breaks.push(hi);
	let (mut knots, mut points) = (knots.to_vec(), points.to_vec());
	for &t in &breaks {
		loop {
			let below = knots.partition_point(|&k| k < t);
			let after = knots.partition_point(|&k| k <= t);
			if after - below >= p {
				break;
			}
			insert_knot(&mut knots, &mut points, p, t, after - below);
		}
	}
	let pieces = breaks[..breaks.len() - 1].iter().map(|&t| {
		let k = knots.partition_point(|&k| k <= t) - 1;
		points[k - p..=k].to_vec()
	});
	let pieces = pieces.collect();
	(breaks, pieces)
}

/// Checks the size and order of a knot vector for `n` control points, and
/// returns the domain.
pub(crate) fn check_knots(degree: usize, knots: &[f64], n: usize) -> Result<[f64; 2], GeometryError> {
	if degree == 0 || degree > MAX_DEGREE || n <= degree || knots.len() != n + degree + 1 {
		return Err(GeometryError::InvalidNurbsSize);
	}
	if knots.iter().any(|k| !k.is_finite()) || knots.windows(2).any(|w| w[0] > w[1]) {
		return Err(GeometryError::InvalidKnots);
	}
	let domain = [knots[degree], knots[n]];
	if knots
		.windows(degree + 1)
		.any(|w| w[0].to_bits() == w[degree].to_bits() && w[0] > domain[0] && w[0] < domain[1])
	{
		return Err(GeometryError::InvalidKnots);
	}
	Ok(domain)
}

/// Homogeneous control points; without weights all of them are one.
pub(crate) fn homogeneous(points: &[Vec3], weights: &[f64]) -> Result<Vec<[f64; 4]>, GeometryError> {
	if !(weights.is_empty() || weights.len() == points.len()) {
		return Err(GeometryError::InvalidNurbsSize);
	}
	if points.iter().any(|p| !p.is_valid()) || weights.iter().any(|w| !(1e-30..=1e30).contains(w)) {
		return Err(GeometryError::InvalidControlPoint);
	}
	let point = |(i, p): (usize, &Vec3)| {
		let w = weights.get(i).copied().unwrap_or(1.0);
		[p.x * w, p.y * w, p.z * w, w]
	};
	Ok(points.iter().enumerate().map(point).collect())
}

/// Boehm's algorithm for a knot that already occurs `multiplicity` times.
fn insert_knot(knots: &mut Vec<f64>, points: &mut Vec<[f64; 4]>, p: usize, t: f64, multiplicity: usize) {
	let k = knots.partition_point(|&k| k <= t) - 1;
	let mut result = Vec::with_capacity(points.len() + 1);
	result.extend_from_slice(&points[..=k - p]);
	for i in k - p + 1..=k - multiplicity {
		let a = (t - knots[i]) / (knots[i + p] - knots[i]);
		result.push(lerp(points[i - 1], points[i], a));
	}
	result.extend_from_slice(&points[k - multiplicity..]);
	*points = result;
	knots.insert(k + 1, t);
}

pub(crate) fn lerp(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
	std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t)
}

/// Halves a Bézier segment.
pub(crate) fn split_bezier(points: &[[f64; 4]]) -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
	split_bezier_at(points, 0.5)
}

/// Splits a Bézier segment with de Casteljau's algorithm.
pub(crate) fn split_bezier_at(points: &[[f64; 4]], t: f64) -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
	let n = points.len();
	let mut row = points.to_vec();
	let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
	while let (Some(&first), Some(&last)) = (row.first(), row.last()) {
		left.push(first);
		right.push(last);
		for i in 1..row.len() {
			row[i - 1] = lerp(row[i - 1], row[i], t);
		}
		row.pop();
	}
	right.reverse();
	(left, right)
}

pub(crate) fn project(h: [f64; 4]) -> Vec3 {
	Vec3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3])
}
