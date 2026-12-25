//! Edge sampling. Runs before, and independently of, any face.

use crate::brep::Edge;
use crate::curve::{Curve, project, split_bezier};
use crate::math::{Vec3, asin, cos, segment_distance};
use crate::tessellate::Options;

const MAX_SEGMENTS: usize = 1 << 20;
const MAX_DEPTH: u32 = 48;

/// Largest turn of one chord on a circle that respects both tolerances.
pub(crate) fn max_turn(radius: f64, options: &Options) -> f64 {
	// Sagitta: tolerance = 2 r sin²(turn / 4). This form stays accurate for tiny ratios.
	let ratio = (options.chord_tolerance / (2.0 * radius)).sqrt();
	let turn = if ratio < 1.0 { 4.0 * asin(ratio) } else { f64::INFINITY };
	turn.min(options.angular_tolerance)
}

/// Inner sample points from start to end; the end vertices are not included.
///
/// Each `level` halves every segment once more. Returns
/// `None` if the limits are exceeded.
pub(crate) fn sample(edge: &Edge, [start, end]: [Vec3; 2], options: &Options, level: u32) -> Option<Vec<Vec3>> {
	match &edge.curve {
		Curve::Line => {
			let count = 1_u32 << level;
			Some(
				(1..count)
					.map(|i| (start + (end - start) * (f64::from(i) / f64::from(count))).canonical())
					.collect(),
			)
		}
		Curve::Arc(arc) => {
			let count = (arc.sweep / max_turn(arc.radius, options)).ceil().max(1.0);
			if count > MAX_SEGMENTS as f64 {
				return None;
			}
			let count = (count as usize)
				.checked_mul(1_usize.checked_shl(level)?)
				.filter(|&n| n <= MAX_SEGMENTS)?;
			Some((1..count).map(|i| arc.point(i as f64 / count as f64).canonical()).collect())
		}
		Curve::Nurbs(curve) => {
			let segments = curve.bezier_segments();
			let mut extra = level;
			loop {
				let mut points = Vec::new();
				for segment in &segments {
					flatten(segment, options, extra, 0, &mut points)?;
				}
				// The last point belongs to the end vertex.
				points.pop();
				// A knot next to an end or to another knot makes a sample that only
				// differs by rounding errors.
				let near = |a: Vec3, b: Vec3| (a - b).length() <= options.chord_tolerance * 1e-4;
				let mut last = start;
				points.retain(|&p| {
					let keep = !near(p, last) && !near(p, end);
					if keep {
						last = p;
					}
					keep
				});
				// A closed curve needs at least a triangle.
				if edge.start != edge.end || points.len() >= 2 {
					return Some(points);
				}
				extra += 1;
			}
		}
	}
}

/// Appends the end point of every flat piece of a Bézier segment.
fn flatten(points: &[[f64; 4]], options: &Options, extra: u32, depth: u32, out: &mut Vec<Vec3>) -> Option<()> {
	let flat = is_flat(points, options);
	if flat && extra == 0 {
		out.push(project(points[points.len() - 1]).canonical());
		return (out.len() <= MAX_SEGMENTS).then_some(());
	}
	if depth == MAX_DEPTH {
		return None;
	}
	let (left, right) = split_bezier(points);
	let extra = if flat { extra - 1 } else { extra };
	flatten(&left, options, extra, depth + 1, out)?;
	flatten(&right, options, extra, depth + 1, out)
}

/// With positive weights the curve lies in the convex hull of its control
/// points, so their distance to the chord bounds the error of the chord.
fn is_flat(points: &[[f64; 4]], options: &Options) -> bool {
	let points: Vec<Vec3> = points.iter().map(|&h| project(h)).collect();
	let (a, b) = (points[0], points[points.len() - 1]);
	if points.iter().any(|&p| segment_distance(p, a, b) > options.chord_tolerance) {
		return false;
	}
	// Turns within a feature smaller than the tolerance are not worth resolving.
	let chord = b - a;
	let extent = points.iter().map(|&p| (p - a).length()).fold(0.0, f64::max);
	if extent <= options.chord_tolerance {
		return true;
	}
	let limit = cos(options.angular_tolerance * 0.5) * chord.length();
	points.windows(2).all(|w| {
		let leg = w[1] - w[0];
		leg.dot(chord) >= limit * leg.length() * (1.0 - 1e-12)
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::NurbsCurve;

	/// De Boor evaluation, independent of the Bézier conversion under test.
	fn evaluate(degree: usize, knots: &[f64], points: &[Vec3], weights: &[f64], t: f64) -> Vec3 {
		let basis = |i: usize| -> f64 {
			fn n(k: &[f64], i: usize, p: usize, t: f64) -> f64 {
				if p == 0 {
					return f64::from(u8::from(k[i] <= t && t < k[i + 1]));
				}
				let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
				ratio(t - k[i], k[i + p] - k[i]) * n(k, i, p - 1, t)
					+ ratio(k[i + p + 1] - t, k[i + p + 1] - k[i + 1]) * n(k, i + 1, p - 1, t)
			}
			n(knots, i, degree, t)
		};
		let (mut sum, mut weight) = (Vec3::default(), 0.0);
		for (i, &p) in points.iter().enumerate() {
			let w = basis(i) * weights[i];
			sum = sum + p * w;
			weight += w;
		}
		sum * (1.0 / weight)
	}

	#[test]
	fn nurbs_chords_stay_within_the_tolerance() {
		let points = [
			(0.0, 0.0, 0.0),
			(1.0, 2.0, 0.5),
			(2.0, -2.0, 1.0),
			(3.0, 1.0, -1.0),
			(4.0, 0.0, 0.0),
			(5.0, 3.0, 2.0),
		]
		.map(|(x, y, z)| Vec3::new(x, y, z));
		let weights = [1.0, 0.5, 2.0, 1.0, 3.0, 1.0];
		// Clamped and unclamped, with a double inner knot, whole and trimmed.
		let clamped = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
		let unclamped = [0.0, 1.0, 2.0, 3.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0];
		for (knots, range) in [
			(clamped, [0.0, 2.0]),
			(clamped, [0.25, 1.5]),
			(unclamped, [3.0, 6.0]),
			(unclamped, [3.1, 4.5]),
		] {
			let curve = NurbsCurve::new(3, knots.to_vec(), &points, &weights, range).unwrap();
			let at = |t: f64| evaluate(3, &knots, &points, &weights, t);
			let ends = [at(range[0]), at(range[1] - 1e-12)];
			for tolerance in [0.1, 1e-3, 1e-5] {
				let edge = Edge {
					start: 0,
					end: 1,
					curve: Curve::Nurbs(curve.clone()),
				};
				let mut line = vec![ends[0]];
				line.extend(sample(&edge, ends, &Options::new(tolerance), 0).unwrap());
				line.push(ends[1]);
				// Walk along the curve and the polyline together.
				let mut segment = 0;
				for i in 0..=5000 {
					let p = at(range[0] + (range[1] - 1e-12 - range[0]) * f64::from(i) / 5000.0);
					let distance = |s: usize| segment_distance(p, line[s], line[s + 1]);
					while segment + 2 < line.len() && distance(segment + 1) < distance(segment) {
						segment += 1;
					}
					assert!(
						distance(segment) <= tolerance + 1e-9,
						"{range:?} {tolerance}: {}",
						distance(segment)
					);
				}
				assert_eq!(segment + 2, line.len());
			}
		}
	}

	#[test]
	fn arcs_respect_both_tolerances() {
		let mut options = Options::new(1e-3);
		for radius in [1e-4, 1.0, 1e4] {
			let turn = max_turn(radius, &options);
			assert!(turn <= options.angular_tolerance);
			assert!(radius * (1.0 - cos(turn * 0.5)) <= options.chord_tolerance * (1.0 + 1e-6));
		}
		options.chord_tolerance = 1e-30;
		assert!(max_turn(1.0, &options) > 0.0);
	}
}
