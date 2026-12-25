//! Triangulation of faces on rational B-spline surfaces.

use crate::FaceError;
use crate::face::{BoundaryPoint, FaceMesh, Failure, bounds};
use crate::math::{Vec3, atan2, cos};
use crate::nurbs::{Jet, Net, NurbsSurface};
use crate::periodic::{self, Fit, Place, Pole, unroll};
use crate::tessellate::Options;
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Triangles much smaller than the tolerance asks for are not turned any further.
const SKEW_LIMIT: f64 = 1.0 / 32.0;
/// Points along the side of a pole to look at.
const SAMPLES: u32 = 64;
/// Largest ratio between the sides of the triangles that the scaling aims at.
const MAX_ASPECT: f64 = 20.0;

type Homogeneous = [f64; 4];

/// A quarter of a Bézier patch with what bounds the error of triangles on it.
struct Cell {
	/// Control points of the second derivatives of the homogeneous surface with
	/// respect to the scaled parameters: twice the first, both, twice the second.
	second: [Net; 3],
	/// Smallest weight.
	weight: f64,
}

impl Cell {
	fn new(net: &Net, widths: [f64; 2]) -> Self {
		let (u, v) = (derive(net, 0, widths[0]), derive(net, 1, widths[1]));
		let twice = |net: &Net, direction: usize| {
			let enough = if direction == 0 { net.rows() > 1 } else { net.columns > 1 };
			if enough {
				derive(net, direction, widths[direction])
			} else {
				Net {
					columns: 1,
					points: vec![[0.0; 4]],
				}
			}
		};
		Self {
			// The mixed derivative exists for every degree, as neither is zero.
			second: [twice(&u, 0), derive(&u, 1, widths[1]), twice(&v, 1)],
			weight: net.points.iter().map(|p| p[3]).fold(f64::INFINITY, f64::min),
		}
	}
}

/// A line of the parameter plane across which the first derivative may jump.
struct Crease {
	at: f64,
	/// For every patch along the line, control points of the jump in space times
	/// the squared weight, the largest jump of the weight, and the smallest weight.
	jumps: Vec<(Vec<Vec3>, f64, f64)>,
}

struct FreeformChart<'a> {
	surface: &'a NurbsSurface,
	closed: [bool; 2],
	/// Chart units for the whole range of each parameter.
	extent: [f64; 2],
	reach: f64,
	poles: Vec<Pole>,
	/// Borders of the cells in both directions.
	borders: [Vec<f64>; 2],
	cells: Vec<Cell>,
	creases: [Vec<Crease>; 2],
	chord_tolerance: f64,
	/// Cosine of the angular tolerance.
	alignment: f64,
}

/// A vertex in space with the direction of the surface there, unless it has none.
pub(crate) struct Vertex {
	point: Vec3,
	normal: Option<Vec3>,
}

pub(crate) fn triangulate(surface: &NurbsSurface, loops: &[Vec<BoundaryPoint>], options: &Options) -> Result<FaceMesh, Failure> {
	let chart = FreeformChart::new(surface, options);
	let mut unrolled = Vec::with_capacity(loops.len());
	// A vertex that occurs twice, as on a seam, must get the same place both times.
	let mut known: BTreeMap<u32, [f64; 2]> = BTreeMap::new();
	for l in loops {
		let mut places = Vec::with_capacity(l.len());
		let mut hint = None;
		for (k, p) in l.iter().enumerate() {
			// Samples next to a pole may be within the tolerance too, but only the
			// closest one is the vertex there.
			let at_pole = |q: &Pole| {
				let distance = |k: usize| (q.position - l[k % l.len()].position).length();
				let here = distance(k);
				here <= options.input_tolerance && here <= distance(k + l.len() - 1) && here < distance(k + 1)
			};
			if let Some(i) = chart.poles.iter().position(at_pole) {
				places.push(Place::Pole(i));
				continue;
			}
			let at = if let Some(&at) = known.get(&p.id) {
				at
			} else {
				// Following the boundary keeps the place on the right sheet of the surface.
				let (at, distance) = surface.closest(p.position, hint, options.input_tolerance);
				if distance.is_nan() || distance > options.input_tolerance {
					return Err(FaceError::BoundaryOffSurface { edge: p.edge, distance }.into());
				}
				// Rounding errors must not bend the sides of the domain, and both ends of
				// a period are the same place.
				let end = chart.closed.map(|closed| if closed { 0.0 } else { 1.0 });
				let at = [0, 1].map(|i| {
					if at[i] < 1e-10 {
						0.0
					} else if at[i] > 1.0 - 1e-10 {
						end[i]
					} else {
						at[i]
					}
				});
				known.insert(p.id, at);
				at
			};
			hint = Some(at);
			places.push(Place::At([at[0] * chart.extent[0], at[1] * chart.extent[1]]));
		}
		unrolled.push(unroll(&chart, l, &places)?);
	}
	periodic::triangulate(&chart, unrolled)
}

fn dot(n: Homogeneous, p: Homogeneous) -> f64 {
	n[0] * p[0] + n[1] * p[1] + n[2] * p[2] + n[3] * p[3]
}

/// The plane through a point with a normal; multiplying it by a homogeneous
/// point gives the height above the plane times the weight.
fn plane(normal: Vec3, point: Vec3) -> Homogeneous {
	[normal.x, normal.y, normal.z, -normal.dot(point)]
}

fn largest(plane: Homogeneous, points: &[Homogeneous]) -> f64 {
	points.iter().map(|&p| dot(plane, p).abs()).fold(0.0, f64::max)
}

fn difference(a: Homogeneous, b: Homogeneous, scale: f64) -> Homogeneous {
	std::array::from_fn(|i| (b[i] - a[i]) * scale)
}

/// Control points of the derivative in one direction.
fn derive(net: &Net, direction: usize, width: f64) -> Net {
	let (rows, columns) = (net.rows(), net.columns);
	let at = |i: usize, j: usize| net.points[i * columns + j];
	let mut points = Vec::new();
	if direction == 0 {
		let scale = (rows - 1) as f64 / width;
		for i in 1..rows {
			points.extend((0..columns).map(|j| difference(at(i - 1, j), at(i, j), scale)));
		}
		Net { columns, points }
	} else {
		let scale = (columns - 1) as f64 / width;
		for i in 0..rows {
			points.extend((1..columns).map(|j| difference(at(i, j - 1), at(i, j), scale)));
		}
		Net {
			columns: (columns - 1).max(1),
			points,
		}
	}
}

/// Where to split a triangle that has its corner `k` on a pole across `axis`, given
/// how much the extents in both directions matter: across the opposite edge, or
/// on the way to the pole.
fn split_at_pole(corners: &[[f64; 2]; 3], (axis, k): (usize, usize), parts: [f64; 2]) -> ([f64; 2], usize, usize) {
	let (i, j) = ((k + 1) % 3, (k + 2) % 3);
	let far = |i: usize| (corners[i][axis] - corners[k][axis]).abs();
	let (from, to) = if parts[1 - axis] > parts[axis] {
		(i, j)
	} else {
		(k, if far(i) > far(j) { i } else { j })
	};
	([0, 1].map(|m| (corners[from][m] + corners[to][m]) * 0.5), from, to)
}

/// The control points on one side of a net.
fn side_line(net: &Net, axis: usize, far: bool) -> Vec<Homogeneous> {
	if axis == 0 {
		let row = if far { net.rows() - 1 } else { 0 };
		net.points[row * net.columns..][..net.columns].to_vec()
	} else {
		net.points
			.iter()
			.skip(if far { net.columns - 1 } else { 0 })
			.step_by(net.columns)
			.copied()
			.collect()
	}
}

/// The jump of the derivative in space along a line, times the squared weight:
/// `w A' - A w'` for the homogeneous line `(A, w)` and its jump `(A', w')`. This
/// product has twice the degree. Also returns the size of its terms.
fn euclidean_jump(line: &[Homogeneous], jump: &[Homogeneous]) -> (Vec<Vec3>, f64) {
	let n = line.len() - 1;
	let choose = |n: usize, k: usize| (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64);
	let space = |p: &Homogeneous| Vec3::new(p[0], p[1], p[2]);
	let mut scale: f64 = 0.0;
	let product = (0..=2 * n).map(|k| {
		let mut sum = Vec3::default();
		for i in k.saturating_sub(n)..=k.min(n) {
			let factor = choose(n, i) * choose(n, k - i) / choose(2 * n, k);
			let (p, j) = (&line[i], &jump[k - i]);
			let (gain, loss) = (space(j) * p[3], space(p) * j[3]);
			scale = scale.max(gain.length()).max(loss.length());
			sum = sum + (gain - loss) * factor;
		}
		sum
	});
	let product = product.collect();
	(product, scale)
}

/// The part of a cell that a range covers, scaled to 0..=1. On a closed surface
/// the range may lie some turns away, or cover both ends of the cell.
fn overlap((from, to): (f64, f64), [low, high]: [f64; 2], closed: bool) -> [f64; 2] {
	let turns = if closed { [from.floor(), from.floor() + 1.0] } else { [0.0; 2] };
	let scaled = |x: f64| ((x - low) / (high - low)).clamp(0.0, 1.0);
	let parts = turns.map(|t| [scaled(from - t), scaled(to - t)]);
	match parts.map(|[a, b]| a < b) {
		[true, false] => parts[0],
		[false, true] => parts[1],
		[true, true] => [parts[0][0].min(parts[1][0]), parts[0][1].max(parts[1][1])],
		// Touches the cell at a border at most; be careful and take all of it.
		[false, false] => [0.0, 1.0],
	}
}

/// The direction of the surface, unless it is a mere rounding error, as at a pole.
fn unit_normal(jet: &Jet, size: f64) -> Option<Vec3> {
	let [u, v] = jet.derivatives;
	let (normal, smallest) = (u.cross(v), u.length().min(v.length()));
	let length = normal.length();
	(smallest > 1e-10 * size && length > 1e-10 * u.length() * v.length()).then(|| normal * (1.0 / length))
}

fn angle(a: Vec3, b: Vec3) -> f64 {
	atan2(a.cross(b).length(), a.dot(b))
}

impl<'a> FreeformChart<'a> {
	fn new(surface: &'a NurbsSurface, options: &Options) -> Self {
		let mut chart = Self {
			surface,
			closed: [false; 2],
			extent: [1.0; 2],
			reach: 1.0,
			poles: Vec::new(),
			borders: [Vec::new(), Vec::new()],
			cells: Vec::new(),
			creases: [Vec::new(), Vec::new()],
			chord_tolerance: options.chord_tolerance,
			alignment: cos(options.angular_tolerance),
		};
		chart.recognize(options.input_tolerance.max(1e-10 * surface.size));
		chart.divide_patches();
		chart.creases = [chart.find_creases(0), chart.find_creases(1)];
		chart.rescale(options);
		chart
	}

	/// Divides every patch into four cells.
	fn divide_patches(&mut self) {
		let s = self.surface;
		for axis in 0..2 {
			self.borders[axis] = s.breaks[axis].windows(2).flat_map(|w| [w[0], (w[0] + w[1]) * 0.5]).collect();
			self.borders[axis].push(1.0);
		}
		let width = |axis: usize, i: usize| self.borders[axis][i + 1] - self.borders[axis][i];
		for i in 0..s.breaks[0].len() - 1 {
			let row: Vec<[Net; 4]> = (0..s.breaks[1].len() - 1).map(|j| s.patch(i, j).quarters()).collect();
			for half in 0..2 {
				for (j, quarters) in row.iter().enumerate() {
					for other in 0..2 {
						let widths = [width(0, 2 * i + half), width(1, 2 * j + other)];
						self.cells.push(Cell::new(&quarters[2 * half + other], widths));
					}
				}
			}
		}
	}

	/// The control points on a side of the domain.
	fn side(&self, axis: usize, far: bool) -> Vec<Vec3> {
		let s = self.surface;
		let last = [s.breaks[0].len() - 2, s.breaks[1].len() - 2];
		let mut points = Vec::new();
		for k in 0..=last[1 - axis] {
			let index = if far { last[axis] } else { 0 };
			let net = if axis == 0 { s.patch(index, k) } else { s.patch(k, index) };
			let line = side_line(net, axis, far);
			points.extend(line.into_iter().map(crate::curve::project));
		}
		points
	}

	/// Finds closed directions and sides that are single points.
	fn recognize(&mut self, tolerance: f64) {
		let mut poles = Vec::new();
		for axis in 0..2 {
			let sides = [self.side(axis, false), self.side(axis, true)];
			let single = sides.each_ref().map(|s| s.iter().all(|p| (*p - s[0]).length() <= tolerance));
			let same = sides[0].iter().zip(&sides[1]).all(|(a, b)| (*a - *b).length() <= tolerance);
			self.closed[axis] = same && !single[0];
			for (far, side) in [false, true].into_iter().zip(&sides) {
				if single[usize::from(far)] {
					poles.push(Pole {
						axis,
						far,
						at: if far { 1.0 } else { 0.0 },
						length: 1.0,
						step: 1.0,
						position: side[0],
					});
				}
			}
		}
		self.poles = poles;
	}

	/// Lines where the first derivative jumps. Inside of a patch there are none,
	/// and most surfaces are smooth between patches too.
	fn find_creases(&self, axis: usize) -> Vec<Crease> {
		let s = self.surface;
		let breaks = &s.breaks[axis];
		let patches = breaks.len() - 1;
		let others = s.breaks[1 - axis].len() - 1;
		let patch = |i: usize, k: usize| if axis == 0 { s.patch(i, k) } else { s.patch(k, i) };
		let mut creases = Vec::new();
		for i in 0..patches {
			if i == 0 && !self.closed[axis] {
				continue;
			}
			let before = if i == 0 { patches - 1 } else { i - 1 };
			let mut jumps = Vec::new();
			let mut sharp = false;
			for k in 0..others {
				let [left, right] = [(before, true), (i, false)]
					.map(|(p, far)| side_line(&derive(patch(p, k), axis, breaks[p + 1] - breaks[p]), axis, far));
				let line = side_line(patch(i, k), axis, false);
				let jump: Vec<Homogeneous> = left.iter().zip(&right).map(|(a, b)| difference(*a, *b, 1.0)).collect();
				let (in_space, scale) = euclidean_jump(&line, &jump);
				sharp |= in_space.iter().any(|j| j.length() > 1e-9 * scale);
				let weight = line.iter().map(|p| p[3]).fold(f64::INFINITY, f64::min);
				jumps.push((in_space, jump.iter().map(|j| j[3].abs()).fold(0.0, f64::max), weight));
			}
			if !sharp {
				// What is left are rounding errors, but the weight may still jump.
				for (jump, ..) in &mut jumps {
					jump.clear();
				}
			}
			creases.push(Crease { at: breaks[i], jumps });
		}
		creases
	}

	/// Scales both parameters so that the same distance costs about the same accuracy.
	fn rescale(&mut self, options: &Options) {
		// Tolerable steps per whole range, from the curvature and from the turning.
		// Single sharp bends must not distort the whole chart, so the average counts;
		// they are left to the refinement.
		let (mut average, mut densest) = ([0.0_f64; 2], [0.0_f64; 2]);
		let mut lengths = [0.0_f64; 2];
		let counts = [self.borders[0].len() - 1, self.borders[1].len() - 1];
		for i in 0..counts[0] {
			for j in 0..counts[1] {
				let (b, cell) = (&self.borders, &self.cells[i * counts[1] + j]);
				let ([u0, u1], [v0, v1]) = ([b[0][i], b[0][i + 1]], [b[1][j], b[1][j + 1]]);
				let middle = [(u0 + u1) * 0.5, (v0 + v1) * 0.5];
				let jet = self.surface.jet(middle);
				for axis in 0..2 {
					lengths[axis] += jet.derivatives[axis].length() * (u1 - u0) * (v1 - v0);
				}
				let Some(normal) = unit_normal(&jet, self.surface.size) else {
					continue;
				};
				let plane = plane(normal, jet.point);
				for (axis, second, ends, width) in [
					(0, &cell.second[0], [[u0, middle[1]], [u1, middle[1]]], u1 - u0),
					(1, &cell.second[2], [[middle[0], v0], [middle[0], v1]], v1 - v0),
				] {
					let curvature = largest(plane, &second.points) / cell.weight;
					let bend = (curvature / (8.0 * options.chord_tolerance)).sqrt();
					let turn = ends
						.iter()
						.filter_map(|&e| unit_normal(&self.surface.jet(e), self.surface.size))
						.map(|n| angle(n, normal))
						.sum::<f64>();
					let step = bend.max(turn / width / options.angular_tolerance);
					average[axis] += step * (u1 - u0) * (v1 - v0);
					densest[axis] = densest[axis].max(step);
				}
			}
		}
		let [a, b] = average;
		let ratio = if lengths[1] > 0.0 && lengths[0] > 0.0 {
			lengths[0] / lengths[1]
		} else {
			1.0
		};
		let mut steps = [a.max(b * ratio / MAX_ASPECT), b.max(a / ratio / MAX_ASPECT)];
		if steps[0] <= 0.0 || steps[1] <= 0.0 {
			// Flat: any triangle will do.
			steps = [ratio, 1.0];
			self.reach = f64::INFINITY;
		}
		// The first period is fixed. Without one, no copy must come close either.
		self.extent[0] = if self.closed[0] { TAU } else { PI };
		self.extent[1] = self.extent[0] * steps[1] / steps[0];
		if self.reach.is_finite() {
			// Lines made up here cannot be refined later.
			self.reach = (0..2)
				.map(|i| self.extent[i] / steps[i].max(densest[i]))
				.fold(f64::INFINITY, f64::min);
		} else {
			self.reach = self.extent[0].max(self.extent[1]);
		}
		for pole in &mut self.poles {
			pole.at *= self.extent[pole.axis];
			pole.length *= self.extent[1 - pole.axis];
			// How far the directions away from the pole turn along its side.
			let away = |i: u32| {
				let mut at = [f64::from(i) / f64::from(SAMPLES); 2];
				at[pole.axis] = if pole.far { 1.0 } else { 0.0 };
				self.surface.jet(at).derivatives[pole.axis]
			};
			let turn: f64 = (1..=SAMPLES).map(|i| angle(away(i - 1), away(i))).sum();
			pole.step = pole.length / (turn / options.angular_tolerance).ceil().max(1.0);
		}
	}

	/// Parameters between zero and one.
	fn parameters(&self, base: [f64; 2]) -> [f64; 2] {
		[0, 1].map(|i| {
			let x = base[i] / self.extent[i];
			if self.closed[i] { x - x.floor() } else { x.clamp(0.0, 1.0) }
		})
	}

	/// The cells between two parameters, which may lie some turns away.
	fn covered(&self, axis: usize, low: f64, high: f64) -> Vec<usize> {
		let borders = &self.borders[axis];
		let count = borders.len() - 1;
		if high - low >= 1.0 {
			return (0..count).collect();
		}
		let find = |x: f64| borders.partition_point(|&b| b <= x).clamp(1, count) - 1;
		let turns = if self.closed[axis] { low.floor() } else { 0.0 };
		let (first, last) = (find(low - turns), high - turns);
		if last > 1.0 && self.closed[axis] {
			let last = find(last - 1.0);
			return if last >= first {
				(0..count).collect()
			} else {
				(first..count).chain(0..=last).collect()
			};
		}
		(first..=find(last)).collect()
	}

	/// How much the jumps of the first derivative add to the error, the axis and the
	/// position of the crease that adds most, and how much jumps of the weight alone
	/// magnify the height that is there anyway.
	fn kinks(&self, span: &Span, normal: Vec3) -> (f64, (usize, f64), f64) {
		let (mut kinks, mut magnified) = (0.0, 0.0);
		let mut sharpest = (0.0, 0, 0.0);
		for axis in 0..2 {
			let (low, high) = span.ranges[axis];
			for crease in &self.creases[axis] {
				let mut at = if self.closed[axis] {
					crease.at + (low - crease.at).ceil()
				} else {
					crease.at
				};
				while at < high {
					let (before, after) = (at - low, high - at);
					if before > 0.0 {
						let lever = before * after / (before + after);
						let mut kink: f64 = 0.0;
						for k in &span.covered[1 - axis] {
							let (jump, of_weight, smallest) = &crease.jumps[k / 2];
							kink = kink.max(jump.iter().map(|&j| normal.dot(j).abs()).fold(0.0, f64::max) / smallest * lever);
							magnified = f64::max(magnified, of_weight * lever / smallest);
						}
						kinks += kink;
						if kink > sharpest.0 {
							sharpest = (kink, axis, at * self.extent[axis]);
						}
					}
					if !self.closed[axis] {
						break;
					}
					at += 1.0;
				}
			}
		}
		(kinks, (sharpest.1, sharpest.2), magnified)
	}

	/// Bounds for the second derivatives of the height above a plane, times the
	/// weight. Looks closer where they would allow more than the given error.
	fn second_derivatives(&self, span: &Span, plane: Homogeneous, allowed: f64) -> [f64; 3] {
		let [du, dv] = span.ranges.map(|(low, high)| high - low);
		let stride = self.borders[1].len() - 1;
		let mut second = [0.0_f64; 3];
		for &i in &span.covered[0] {
			for &j in &span.covered[1] {
				let cell = &self.cells[i * stride + j];
				let mut bounds = [0, 1, 2].map(|k| largest(plane, &cell.second[k].points));
				let worst = |b: [f64; 3]| (b[0] * du * du + 2.0 * b[1] * du * dv + b[2] * dv * dv) / 8.0;
				if worst(bounds) > allowed {
					// Look at the part of the cell that the triangle really covers.
					let part = [(0, i), (1, j)].map(|(axis, k)| {
						let (low, high) = (self.borders[axis][k], self.borders[axis][k + 1]);
						overlap(span.ranges[axis], [low, high], self.closed[axis])
					});
					bounds = [0, 1, 2].map(|k| {
						let net = cell.second[k].clone().restrict(0, part[0]).restrict(1, part[1]);
						largest(plane, &net.points)
					});
				}
				for (m, b) in second.iter_mut().zip(bounds) {
					*m = m.max(b);
				}
			}
		}
		second
	}
}

/// Splits a triangle where its longest edge crosses a crease, so that edges can
/// follow the crease.
fn split_on_crease(original: &[[f64; 2]; 3], corners: &[[f64; 2]; 3], (axis, at): (usize, f64)) -> Option<Fit> {
	let crossing = [(0, 1), (1, 2), (2, 0)]
		.into_iter()
		.filter(|&(i, j)| (corners[i][axis] - at) * (corners[j][axis] - at) < 0.0);
	let along = |(i, j): (usize, usize)| (corners[i][axis] - corners[j][axis]).abs();
	let (i, j) = crossing.max_by(|&p, &q| along(p).total_cmp(&along(q)))?;
	let (p, q) = (original[i], original[j]);
	let t = (at - p[axis]) / (q[axis] - p[axis]);
	let mut base = [0, 1].map(|k| p[k] + (q[k] - p[k]) * t);
	base[axis] = at;
	Some(Fit::Split(base, i, j))
}

/// The parameters and the cells that a triangle covers.
struct Span {
	ranges: [(f64, f64); 2],
	covered: [Vec<usize>; 2],
}

impl periodic::Chart for FreeformChart<'_> {
	type Vertex = Vertex;

	fn closed(&self) -> [bool; 2] {
		self.closed
	}

	fn rise(&self) -> f64 {
		if self.closed[1] { self.extent[1] } else { 0.0 }
	}

	fn reach(&self) -> f64 {
		self.reach
	}

	fn segment(&self) -> f64 {
		self.reach * 0.25
	}

	fn point(&self, base: [f64; 2]) -> Vec3 {
		self.surface.jet(self.parameters(base)).point
	}

	fn poles(&self) -> &[Pole] {
		&self.poles
	}

	fn vertex(&self, position: [f64; 2]) -> Vertex {
		let at = self.parameters(position);
		let jet = self.surface.jet(at);
		// On a crease there is one direction for each side.
		let on = |axis: usize, c: &Crease| (at[axis] - c.at).abs() < 1e-12 && c.jumps.iter().any(|(j, ..)| !j.is_empty());
		if (0..2).any(|axis| self.creases[axis].iter().any(|c| on(axis, c))) {
			return Vertex {
				point: jet.point,
				normal: None,
			};
		}
		Vertex {
			point: jet.point,
			normal: unit_normal(&jet, self.surface.size),
		}
	}

	/// Bounds the height of the surface above the plane of the triangle.
	///
	/// Times the weight, the height is a polynomial `g` of the parameters that
	/// vanishes at the corners. So it differs from zero by no more than linear
	/// interpolation is off: an eighth of its second derivatives times the extents
	/// of the triangle, and where the first derivative jumps by `j`, another
	/// `j a b / (a + b)` for the extents `a` and `b` on both sides.
	///
	/// A pole is the same point everywhere along its side, so only the other two
	/// corners count there. The height vanishes along that whole side, and going
	/// from there to the opposite edge adds the error across the side once more.
	fn assess(&self, original: [[f64; 2]; 3], vertices: [&Vertex; 3]) -> Fit {
		let mut corners = original;
		let mut towards_pole = None;
		for pole in &self.poles {
			if let Some(k) = (0..3).find(|&k| corners[k][pole.axis].to_bits() == pole.at.to_bits()) {
				let along = 1 - pole.axis;
				let (p, q) = (corners[(k + 1) % 3][along], corners[(k + 2) % 3][along]);
				corners[k][along] = corners[k][along].clamp(p.min(q), p.max(q));
				towards_pole = Some((pole.axis, k));
			}
		}
		let [a, b, c] = vertices.map(|v| v.point);
		let normal = (b - a).cross(c - a);
		let length = normal.length();
		let normals = || vertices.iter().filter_map(|v| v.normal);
		let normal = if length > 0.0 {
			normal * (1.0 / length)
		} else if let Some(n) = normals().next() {
			n
		} else {
			return Fit::Fine;
		};
		let plane = plane(normal, a);
		let ranges = [0, 1].map(|i| bounds(corners.iter().map(|c| c[i] / self.extent[i])));
		let [du, dv] = ranges.map(|(low, high)| high - low);
		let covered = [0, 1].map(|i| self.covered(i, ranges[i].0, ranges[i].1));
		let stride = self.borders[1].len() - 1;

		let cells = covered[0]
			.iter()
			.flat_map(|i| covered[1].iter().map(move |j| &self.cells[i * stride + j]));
		let weight = cells.map(|c| c.weight).fold(f64::INFINITY, f64::min);
		let span = Span { ranges, covered };
		let (kinks, sharpest, magnified) = self.kinks(&span, normal);
		// Weights cancel out, so the tolerance is scaled instead of the error.
		let allowed = self.chord_tolerance * weight * (1.0 - magnified).max(0.25);
		if kinks > allowed * 0.5
			&& let Some(split) = split_on_crease(&original, &corners, sharpest)
		{
			return split;
		}
		let second = self.second_derivatives(&span, plane, allowed - kinks);
		let error = (second[0] * du * du + 2.0 * second[1] * du * dv + second[2] * dv * dv) / 8.0 + kinks;
		let error = match towards_pole {
			Some((0, _)) => error + second[0] * du * du / 8.0,
			Some(_) => error + second[2] * dv * dv / 8.0,
			None => error,
		};
		if error > allowed {
			let parts = [second[0] * du * du, second[2] * dv * dv];
			return towards_pole.map_or(Fit::Coarse, |pole| {
				let (base, i, j) = split_at_pole(&original, pole, parts);
				Fit::Split(base, i, j)
			});
		}

		// The direction matters for shading, and keeps triangles from folding over.
		let extent = [du * self.extent[0], dv * self.extent[1]];
		// Bends smaller than the tolerance are noise in many files.
		let size = (b - a).length().max((c - b).length()).max((a - c).length());
		if extent[0].max(extent[1]) > self.reach * SKEW_LIMIT && size > self.chord_tolerance * 0.1 {
			let turned = |n: Vec3| n.dot(normal) < self.alignment.min(0.9);
			let pairs = [(0, 1), (1, 2), (2, 0)]
				.into_iter()
				.filter_map(|(i, j)| vertices[i].normal.zip(vertices[j].normal));
			if normals().any(turned) || pairs.into_iter().any(|(m, n)| m.dot(n) < self.alignment - 1e-9) {
				return towards_pole.map_or(Fit::Skewed, |pole| {
					let (base, i, j) = split_at_pole(&original, pole, extent);
					Fit::SkewedAt(base, i, j)
				});
			}
		}
		Fit::Fine
	}
}
