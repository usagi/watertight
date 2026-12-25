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
			// Samples closer than this are dropped below, which adds as much to the error.
			let spacing = options.chord_tolerance * 0.1;
			let options = &Options {
				chord_tolerance: options.chord_tolerance - spacing,
				..*options
			};
			let mut extra = level;
			loop {
				let mut points = Vec::new();
				for segment in &segments {
					flatten(segment, options, extra, 0, &mut points)?;
				}
				// The last point belongs to the end vertex.
				points.pop();
				// Where the vertices are uncertain, the curve may run past them and come
				// back. But a closed curve may be that small as a whole.
				let near = |p: &Vec3, v: Vec3| (*p - v).length() <= options.input_tolerance;
				let first = points.iter().position(|p| !near(p, start)).unwrap_or(points.len());
				let last = points.iter().rposition(|p| !near(p, end)).map_or(0, |i| i + 1);
				if last >= first + 2 || (edge.start != edge.end && last >= first) {
					points = points[first..last].to_vec();
				}
				points = drop_crowded(start, &points, end, spacing);
				// A closed curve needs at least a triangle.
				if edge.start != edge.end || points.len() >= 2 {
					return Some(points);
				}
				extra += 1;
			}
		}
	}
}

/// Drops samples that coincide with the one before but for rounding errors, or are
/// both closer than `spacing` to it and much closer than to the one behind. Knots that almost coincide, or almost coincide
/// with an end, make such samples; all they do is force tiny triangles on the faces.
fn drop_crowded(start: Vec3, points: &[Vec3], end: Vec3, spacing: f64) -> Vec<Vec3> {
	let crowded = |distance: f64, other: f64| distance <= spacing * 1e-3 || (distance <= spacing && distance <= other * 0.1);
	let mut kept: Vec<Vec3> = Vec::with_capacity(points.len());
	for (i, &p) in points.iter().enumerate() {
		let last = kept.last().copied().unwrap_or(start);
		let next = points.get(i + 1).copied().unwrap_or(end);
		if !crowded((p - last).length(), (next - p).length()) {
			kept.push(p);
		}
	}
	while let Some(&p) = kept.last() {
		let before = kept.len().checked_sub(2).map_or(start, |i| kept[i]);
		if !crowded((end - p).length(), (p - before).length()) {
			break;
		}
		kept.pop();
	}
	kept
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
	// Cusps and tiny hooks at the ends turn within any distance. Other small bends do
	// count: circular arcs of any size are divided by their angle, and both may bound
	// the same face.
	let chord = b - a;
	let extent = points.iter().map(|&p| (p - a).length()).fold(0.0, f64::max);
	if extent <= options.chord_tolerance * 0.05 {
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
	fn useless_samples_are_dropped() {
		let at = |x: f64| Vec3::new(x, 0.0, 0.0);
		let kept = |points: &[f64]| -> Vec<f64> {
			drop_crowded(at(0.0), &points.iter().map(|&x| at(x)).collect::<Vec<_>>(), at(10.0), 0.1)
				.iter()
				.map(|p| p.x)
				.collect()
		};
		// Next to an end, next to each other, and coinciding.
		assert_eq!(kept(&[0.05, 5.0, 9.95]), [5.0]);
		assert_eq!(kept(&[3.0, 3.05, 6.0]), [3.0, 6.0]);
		assert_eq!(kept(&[3.0, 3.0, 3.00001, 3.0001]), [3.0]);
		// Evenly small steps are meant.
		assert_eq!(kept(&[9.8, 9.85, 9.9, 9.95]), [9.8, 9.85, 9.9, 9.95]);
	}

	#[test]
	fn a_hook_behind_the_vertex_is_ignored() {
		// The curve runs past its end by less than the input tolerance and comes back.
		let points = [(0.0, 0.0), (5.0, 1.0), (10.004, 0.0), (10.0, 0.0)].map(|(x, y)| Vec3::new(x, y, 0.0));
		let knots = vec![0.0, 0.0, 1.0, 2.0, 3.0, 3.0];
		let edge = Edge {
			start: 0,
			end: 1,
			curve: Curve::Nurbs(NurbsCurve::new(1, knots, &points, &[], [0.0, 3.0]).unwrap()),
		};
		let options = Options {
			input_tolerance: 0.01,
			..Options::new(0.02)
		};
		assert_eq!(sample(&edge, [points[0], points[3]], &options, 0).unwrap(), [points[1]]);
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
