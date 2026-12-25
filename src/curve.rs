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
		let n = points.len();
		if degree == 0 || degree > MAX_DEGREE || n <= degree || knots.len() != n + degree + 1 || !(weights.is_empty() || weights.len() == n)
		{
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
		if !(range[0] >= domain[0] && range[1] <= domain[1] && range[0] < range[1]) {
			return Err(GeometryError::InvalidRange);
		}
		if points.iter().any(|p| !p.is_valid()) || weights.iter().any(|w| !(1e-30..=1e30).contains(w)) {
			return Err(GeometryError::InvalidControlPoint);
		}
		let points = points
			.iter()
			.enumerate()
			.map(|(i, p)| {
				let w = weights.get(i).copied().unwrap_or(1.0);
				[p.x * w, p.y * w, p.z * w, w]
			})
			.collect();
		Ok(Self {
			degree,
			knots,
			points,
			range,
		})
	}

	/// Splits the trimmed curve into Bézier segments, in order.
	pub(crate) fn bezier_segments(&self) -> Vec<Vec<[f64; 4]>> {
		let p = self.degree;
		let [lo, hi] = self.range;
		let mut breaks = vec![lo];
		for &k in &self.knots {
			if k > breaks[breaks.len() - 1] && k < hi {
				breaks.push(k);
			}
		}
		breaks.push(hi);
		let (mut knots, mut points) = (self.knots.clone(), self.points.clone());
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
		breaks[..breaks.len() - 1]
			.iter()
			.map(|&t| {
				let k = knots.partition_point(|&k| k <= t) - 1;
				points[k - p..=k].to_vec()
			})
			.collect()
	}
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

fn lerp(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
	std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t)
}

/// Halves a Bézier segment with de Casteljau's algorithm.
pub(crate) fn split_bezier(points: &[[f64; 4]]) -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
	let n = points.len();
	let mut row = points.to_vec();
	let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
	while let (Some(&first), Some(&last)) = (row.first(), row.last()) {
		left.push(first);
		right.push(last);
		row = row.windows(2).map(|w| lerp(w[0], w[1], 0.5)).collect();
	}
	right.reverse();
	(left, right)
}

pub(crate) fn project(h: [f64; 4]) -> Vec3 {
	Vec3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3])
}
