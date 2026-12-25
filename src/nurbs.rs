//! Rational B-spline surfaces: evaluation and closest points.

use crate::curve::{bezier_pieces, check_knots, homogeneous, project, split_bezier_at};
use crate::math::Vec3;
use crate::{GeometryError, curve};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// A rational B-spline surface with positive weights.
///
/// The normal is the cross product of the derivatives in the first and in the
/// second direction. The surface may be closed in one or both directions, and a
/// side may shrink to a single point; both are recognized by position.
#[derive(Clone, Debug, PartialEq)]
pub struct NurbsSurface {
	/// Where the patches meet in both directions, scaled to 0..=1.
	pub(crate) breaks: [Vec<f64>; 2],
	/// The Bézier patches, the second direction running fastest.
	pub(crate) patches: Vec<Net>,
	/// Largest extent of the control points.
	pub(crate) size: f64,
}

/// Homogeneous control points of a Bézier patch.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Net {
	/// Points in the second direction, which runs fastest.
	pub columns: usize,
	pub points: Vec<[f64; 4]>,
}

/// A point of a surface with its derivatives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jet {
	pub point: Vec3,
	pub derivatives: [Vec3; 2],
}

impl NurbsSurface {
	/// Creates a surface from its degrees and knots in both directions.
	///
	/// `points` holds the control points row by row: the index in the second
	/// direction runs fastest. An empty `weights` means a non-rational surface.
	///
	/// # Errors
	/// Fails if the sizes, knots, control points or weights are invalid.
	pub fn new(degrees: [usize; 2], knots: [&[f64]; 2], points: &[Vec3], weights: &[f64]) -> Result<Self, GeometryError> {
		let mut counts = [0; 2];
		for i in 0..2 {
			counts[i] = knots[i]
				.len()
				.checked_sub(degrees[i].saturating_add(1))
				.ok_or(GeometryError::InvalidNurbsSize)?;
		}
		let domains = [
			check_knots(degrees[0], knots[0], counts[0])?,
			check_knots(degrees[1], knots[1], counts[1])?,
		];
		if counts[0].checked_mul(counts[1]) != Some(points.len()) {
			return Err(GeometryError::InvalidNurbsSize);
		}
		if domains.iter().any(|d| d[0] >= d[1]) {
			return Err(GeometryError::InvalidRange);
		}
		let points = homogeneous(points, weights)?;
		let extent = |f: &dyn Fn(Vec3) -> f64| {
			let values = points.iter().map(|&h| f(project(h)));
			values.clone().fold(f64::NEG_INFINITY, f64::max) - values.fold(f64::INFINITY, f64::min)
		};
		let size = extent(&|p| p.x).max(extent(&|p| p.y)).max(extent(&|p| p.z));

		// First along the second direction, row by row, then across the rows.
		let rows: Vec<_> = points
			.chunks(counts[1])
			.map(|row| bezier_pieces(degrees[1], knots[1], row, domains[1]))
			.collect();
		let across = &rows[0].0;
		let mut along = Vec::new();
		let mut patches: Vec<Net> = Vec::new();
		let columns = degrees[1] + 1;
		for piece in 0..across.len() - 1 {
			for column in 0..columns {
				let line: Vec<[f64; 4]> = rows.iter().map(|(_, pieces)| pieces[piece][column]).collect();
				let (breaks, pieces) = bezier_pieces(degrees[0], knots[0], &line, domains[0]);
				if patches.is_empty() {
					let empty = Net {
						columns,
						points: vec![[0.0; 4]; (degrees[0] + 1) * columns],
					};
					patches = vec![empty; (breaks.len() - 1) * (across.len() - 1)];
					along = breaks;
				}
				for (i, points) in pieces.iter().enumerate() {
					for (row, &p) in points.iter().enumerate() {
						patches[i * (across.len() - 1) + piece].points[row * columns + column] = p;
					}
				}
			}
		}
		let scale = |breaks: &[f64]| -> Vec<f64> {
			let (low, high) = (breaks[0], breaks[breaks.len() - 1]);
			breaks
				.iter()
				.map(|b| if *b >= high { 1.0 } else { (b - low) / (high - low) })
				.collect()
		};
		let mut breaks = [scale(&along), scale(across)];
		// Knots that differ by rounding errors often enclose patches without any extent,
		// whose derivatives are meaningless. Their neighbours take their place.
		for axis in 0..2 {
			let mut i = 0;
			while breaks[axis].len() > 2 && i + 1 < breaks[axis].len() {
				let stride = breaks[1].len() - 1;
				let index = |k: usize| if axis == 0 { k / stride } else { k % stride };
				let narrow = breaks[axis][i + 1] - breaks[axis][i] <= 1e-7;
				if !narrow
					|| patches
						.iter()
						.enumerate()
						.any(|(k, p)| index(k) == i && p.reach(axis) > 1e-6 * size)
				{
					i += 1;
					continue;
				}
				let mut k = 0;
				patches.retain(|_| {
					k += 1;
					index(k - 1) != i
				});
				// Keep both ends of the domain where they are.
				let last = i + 2 == breaks[axis].len();
				breaks[axis].remove(if last { i } else { i + 1 });
			}
		}
		if breaks.iter().any(|b| b.windows(2).any(|w| w[0] >= w[1])) {
			return Err(GeometryError::InvalidKnots);
		}
		Ok(Self { breaks, patches, size })
	}

	/// Number of patches in the second direction.
	fn stride(&self) -> usize {
		self.breaks[1].len() - 1
	}

	/// The patch between two pairs of neighbouring breaks.
	pub(crate) fn patch(&self, i: usize, j: usize) -> &Net {
		&self.patches[i * self.stride() + j]
	}

	/// Evaluates the surface at parameters between zero and one.
	pub(crate) fn jet(&self, parameters: [f64; 2]) -> Jet {
		let mut index = [0; 2];
		let mut local = [0.0; 2];
		let mut width = [0.0; 2];
		for i in 0..2 {
			let b = &self.breaks[i];
			index[i] = b.partition_point(|&b| b <= parameters[i]).clamp(1, b.len() - 1) - 1;
			width[i] = b[index[i] + 1] - b[index[i]];
			local[i] = ((parameters[i] - b[index[i]]) / width[i]).clamp(0.0, 1.0);
		}
		let mut jet = self.patch(index[0], index[1]).jet(local);
		for (d, w) in jet.derivatives.iter_mut().zip(width) {
			*d = *d * (1.0 / w);
		}
		jet
	}

	/// The closest point of the surface: its parameters and its distance.
	///
	/// Tries `hint` first. Any point no farther away than `enough` is accepted;
	/// otherwise the whole surface is searched.
	pub(crate) fn closest(&self, p: Vec3, hint: Option<[f64; 2]>, enough: f64) -> ([f64; 2], f64) {
		let mut best = ([0.0; 2], f64::INFINITY);
		if let Some(hint) = hint {
			best = self.approach(p, hint);
			if best.1 <= enough {
				return best;
			}
		}
		// Distances smaller than this are rounding errors.
		let noise = 1e-13 * (self.size + p.x.abs().max(p.y.abs()).max(p.z.abs()));
		let mut queue = BinaryHeap::new();
		let mut serial = 0;
		for i in 0..self.breaks[0].len() - 1 {
			for j in 0..self.stride() {
				let net = self.patch(i, j).clone();
				let [low, high] = [
					[self.breaks[0][i], self.breaks[1][j]],
					[self.breaks[0][i + 1], self.breaks[1][j + 1]],
				];
				queue.push(Candidate {
					bound: net.box_distance(p),
					serial,
					net,
					low,
					high,
				});
				serial += 1;
			}
		}
		while let Some(c) = queue.pop() {
			if c.bound >= best.1 * 0.999 - noise {
				break;
			}
			let middle = [0, 1].map(|i| (c.low[i] + c.high[i]) * 0.5);
			let found = self.approach(p, middle);
			if found.1 < best.1 {
				best = found;
			}
			if best.1 <= enough {
				break;
			}
			if (0..2).any(|i| middle[i] <= c.low[i] || middle[i] >= c.high[i]) {
				continue;
			}
			for (k, net) in c.net.quarters().into_iter().enumerate() {
				let bound = net.box_distance(p).max(c.bound);
				if bound >= best.1 * 0.999 - noise {
					continue;
				}
				let pick = |i: usize, upper: bool| if upper { (middle[i], c.high[i]) } else { (c.low[i], middle[i]) };
				let (u, v) = (pick(0, k >= 2), pick(1, k % 2 == 1));
				queue.push(Candidate {
					bound,
					serial,
					net,
					low: [u.0, v.0],
					high: [u.1, v.1],
				});
				serial += 1;
			}
		}
		best
	}

	/// Follows the surface downhill towards a point.
	fn approach(&self, p: Vec3, start: [f64; 2]) -> ([f64; 2], f64) {
		let mut at = start;
		let mut jet = self.jet(at);
		let mut distance = (p - jet.point).length();
		let mut damping = 0.0;
		for _ in 0..40 {
			let r = p - jet.point;
			let [du, dv] = jet.derivatives;
			let (a, b, c) = (du.dot(du), du.dot(dv), dv.dot(dv));
			let (e, f) = (du.dot(r), dv.dot(r));
			let extra = (damping + 1e-14) * (a + c);
			let (a, c) = (a + extra, c + extra);
			let det = a * c - b * b;
			if det.is_nan() || det <= 0.0 {
				break;
			}
			let mut step = [(e * c - b * f) / det, (a * f - b * e) / det];
			// Slide along a side of the domain instead of leaving it.
			let leaves = |i: usize, s: f64| (at[i] <= 0.0 && s < 0.0) || (at[i] >= 1.0 && s > 0.0);
			if leaves(0, step[0]) {
				step = [0.0, f / c];
			}
			if leaves(1, step[1]) {
				step = [if step[0] == 0.0 || leaves(0, e / a) { 0.0 } else { e / a }, 0.0];
			}
			let next = [0, 1].map(|i| (at[i] + step[i]).clamp(0.0, 1.0));
			if next[0].to_bits() == at[0].to_bits() && next[1].to_bits() == at[1].to_bits() {
				break;
			}
			let there = self.jet(next);
			let new = (p - there.point).length();
			if new < distance {
				let small = (0..2).all(|i| (next[i] - at[i]).abs() <= 1e-15);
				(at, jet, distance) = (next, there, new);
				damping *= 0.1;
				if small {
					break;
				}
			} else {
				if (0..2).all(|i| step[i].abs() < 1e-14) || damping > 1e8 {
					break;
				}
				damping = (damping * 10.0).max(1e-3);
			}
		}
		(at, distance)
	}
}

impl Net {
	pub fn rows(&self) -> usize {
		self.points.len() / self.columns
	}

	fn jet(&self, [u, v]: [f64; 2]) -> Jet {
		let (mut values, mut slopes) = (Vec::with_capacity(self.rows()), Vec::with_capacity(self.rows()));
		for row in self.points.chunks(self.columns) {
			let (value, slope) = casteljau(row.to_vec(), v);
			values.push(value);
			slopes.push(slope);
		}
		let (h, hu) = casteljau(values, u);
		let (hv, _) = casteljau(slopes, u);
		let point = project(h);
		let euclidean = |d: [f64; 4]| (Vec3::new(d[0], d[1], d[2]) - point * d[3]) * (1.0 / h[3]);
		Jet {
			point,
			derivatives: [euclidean(hu), euclidean(hv)],
		}
	}

	/// The four halves in both directions, the second direction running fastest.
	pub fn quarters(&self) -> [Net; 4] {
		let [low, high] = self.halves(0);
		let ([a, b], [c, d]) = (low.halves(1), high.halves(1));
		[a, b, c, d]
	}

	/// How far the control points move in one direction.
	fn reach(&self, direction: usize) -> f64 {
		let start = |k: usize| {
			if direction == 0 {
				k % self.columns
			} else {
				k / self.columns * self.columns
			}
		};
		let distance = |(k, &p): (usize, &[f64; 4])| (project(p) - project(self.points[start(k)])).length();
		self.points.iter().enumerate().map(distance).fold(0.0, f64::max)
	}

	/// Both halves in one direction.
	fn halves(&self, direction: usize) -> [Net; 2] {
		self.split(direction, 0.5)
	}

	fn split(&self, direction: usize, t: f64) -> [Net; 2] {
		let columns = self.columns;
		let mut parts = [self.clone(), self.clone()];
		let (lines, count, step, stride) = if direction == 0 {
			(columns, self.rows(), columns, 1)
		} else {
			(self.rows(), columns, 1, columns)
		};
		for k in 0..lines {
			let line: Vec<_> = (0..count).map(|i| self.points[k * stride + i * step]).collect();
			let (a, b) = split_bezier_at(&line, t);
			for (part, points) in parts.iter_mut().zip([a, b]) {
				for (i, p) in points.into_iter().enumerate() {
					part.points[k * stride + i * step] = p;
				}
			}
		}
		parts
	}

	/// The part between two parameters in one direction, which lie between zero and one.
	pub fn restrict(self, direction: usize, [low, high]: [f64; 2]) -> Net {
		if (direction == 0 && self.rows() == 1) || (direction == 1 && self.columns == 1) {
			return self;
		}
		let mut net = self;
		if high < 1.0 {
			[net, _] = net.split(direction, high);
		}
		if low > 0.0 {
			[_, net] = net.split(direction, low / high);
		}
		net
	}

	/// Distance from a point to the bounding box, which contains the patch.
	fn box_distance(&self, p: Vec3) -> f64 {
		let mut low = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
		let mut high = -low;
		for &h in &self.points {
			let q = project(h);
			low = Vec3::new(low.x.min(q.x), low.y.min(q.y), low.z.min(q.z));
			high = Vec3::new(high.x.max(q.x), high.y.max(q.y), high.z.max(q.z));
		}
		let gap = |p: f64, low: f64, high: f64| (low - p).max(p - high).max(0.0);
		Vec3::new(gap(p.x, low.x, high.x), gap(p.y, low.y, high.y), gap(p.z, low.z, high.z)).length()
	}
}

/// De Casteljau's algorithm: the value and the derivative.
fn casteljau(mut points: Vec<[f64; 4]>, t: f64) -> ([f64; 4], [f64; 4]) {
	let degree = points.len() - 1;
	for n in (2..=degree).rev() {
		for i in 0..n {
			points[i] = curve::lerp(points[i], points[i + 1], t);
		}
	}
	let (a, b) = (points[0], points[1]);
	(curve::lerp(a, b, t), std::array::from_fn(|i| (b[i] - a[i]) * degree as f64))
}

/// A part of the surface that may contain the closest point.
struct Candidate {
	bound: f64,
	serial: usize,
	net: Net,
	low: [f64; 2],
	high: [f64; 2],
}

/// The nearest box first; the serial number breaks ties.
impl Ord for Candidate {
	fn cmp(&self, o: &Self) -> Ordering {
		o.bound.total_cmp(&self.bound).then(o.serial.cmp(&self.serial))
	}
}
impl PartialOrd for Candidate {
	fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
		Some(self.cmp(o))
	}
}
impl PartialEq for Candidate {
	fn eq(&self, o: &Self) -> bool {
		self.cmp(o).is_eq()
	}
}
impl Eq for Candidate {}

#[cfg(test)]
mod tests {
	use super::*;

	/// A wavy rational surface with inner knots.
	fn wavy() -> NurbsSurface {
		let knots = [0.0, 0.0, 0.0, 0.0, 1.0, 2.5, 3.0, 3.0, 3.0, 3.0];
		let quadratic = [-1.0, -1.0, -1.0, 0.0, 2.0, 2.0, 2.0];
		let (mut points, mut weights) = (Vec::new(), Vec::new());
		for i in 0..6_u32 {
			for j in 0..4_u32 {
				points.push(Vec3::new(f64::from(i), f64::from(j) * 1.5, f64::from((i * 7 + j * 5) % 4) * 0.8));
				weights.push(1.0 + f64::from((i + 2 * j) % 3) * 0.7);
			}
		}
		NurbsSurface::new([3, 2], [&knots, &quadratic], &points, &weights).unwrap()
	}

	#[test]
	fn derivatives_match_differences() {
		let s = wavy();
		for i in 1..20 {
			for j in 1..20 {
				let at = [f64::from(i) / 20.0 + 0.003, f64::from(j) / 20.0 + 0.004];
				let jet = s.jet(at);
				let h = 1e-6;
				for axis in 0..2 {
					let (mut a, mut b) = (at, at);
					a[axis] -= h;
					b[axis] += h;
					let slope = (s.jet(b).point - s.jet(a).point) * (0.5 / h);
					assert!((slope - jet.derivatives[axis]).length() < 1e-5, "{at:?} {axis}");
				}
			}
		}
	}

	#[test]
	fn closest_points_beat_a_dense_grid() {
		let s = wavy();
		let grid: Vec<Vec3> = (0..=150)
			.flat_map(|i| (0..=150).map(move |j| [i, j]))
			.map(|p| s.jet(p.map(|x| f64::from(x) / 150.0)).point)
			.collect();
		let mut state = 1_u64;
		let mut random = || {
			state = state
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			(state >> 11) as f64 / (1_u64 << 53) as f64
		};
		for _ in 0..300 {
			let p = Vec3::new(random() * 7.0 - 1.0, random() * 6.0 - 1.0, random() * 4.0 - 1.0);
			let (at, distance) = s.closest(p, None, 0.0);
			assert!(((s.jet(at).point - p).length() - distance).abs() < 1e-12);
			let best = grid.iter().map(|&q| (q - p).length()).fold(f64::INFINITY, f64::min);
			assert!(distance <= best * 1.002, "{p:?}: {distance} instead of {best}");
		}
	}

	#[test]
	fn points_on_the_surface_are_found_exactly() {
		let s = wavy();
		for i in 0..=30 {
			for j in 0..=30 {
				let at = [f64::from(i) / 30.0, f64::from(j) / 30.0];
				let p = s.jet(at).point;
				let (found, distance) = s.closest(p, None, 1e-9);
				assert!(
					distance <= 1e-9 && (0..2).all(|k| (found[k] - at[k]).abs() < 1e-7),
					"{at:?}: {found:?} {distance}"
				);
			}
		}
	}

	#[test]
	fn patches_without_extent_are_merged() {
		let line = [0.0, 0.0, 1.0, 1.0];
		let knots = [0.0, 0.0, 0.0, 1e-9, 0.5, 1.0, 1.0, 1.0];
		let surface = |x: [f64; 5]| {
			let points: Vec<Vec3> = x.iter().flat_map(|&x| [0.0, 1.0].map(|y| Vec3::new(x, y, x * x))).collect();
			(NurbsSurface::new([2, 1], [&knots, &line], &points, &[]).unwrap(), points)
		};
		let ends = |(s, points): &(NurbsSurface, Vec<Vec3>)| {
			(s.jet([0.0, 0.0]).point - points[0]).length() + (s.jet([1.0, 1.0]).point - points[9]).length()
		};
		// The first patch is a mere rounding error.
		let still = surface([0.0, 1e-9, 1.0, 2.0, 3.0]);
		assert_eq!((&still.0.breaks[0], still.0.patches.len()), (&vec![0.0, 0.5, 1.0], 2));
		assert!(ends(&still) < 1e-6);
		// As narrow, but the surface crosses a real distance there.
		let moving = surface([0.0, 1.0, 2.0, 3.0, 4.0]);
		assert_eq!((moving.0.breaks[0].len(), moving.0.patches.len()), (4, 3));
		assert!(ends(&moving) < 1e-12);
	}

	#[test]
	fn invalid_surfaces_are_refused() {
		let points = [Vec3::default(); 4];
		let line: &[f64] = &[0.0, 0.0, 1.0, 1.0];
		assert!(NurbsSurface::new([1, 1], [line, line], &points, &[]).is_ok());
		assert_eq!(
			NurbsSurface::new([1, 1], [line, line], &points[..3], &[]),
			Err(GeometryError::InvalidNurbsSize)
		);
		assert_eq!(
			NurbsSurface::new([2, 1], [line, line], &points, &[]),
			Err(GeometryError::InvalidNurbsSize)
		);
		assert_eq!(
			NurbsSurface::new([1, 1], [&[0.0, 1.0, 0.0, 1.0], line], &points, &[]),
			Err(GeometryError::InvalidKnots)
		);
		assert_eq!(
			NurbsSurface::new([1, 1], [line, line], &points, &[1.0, 1.0, 0.0, 1.0]),
			Err(GeometryError::InvalidControlPoint)
		);
		assert_eq!(
			NurbsSurface::new([usize::MAX, 1], [line, line], &points, &[]),
			Err(GeometryError::InvalidNurbsSize)
		);
	}
}
