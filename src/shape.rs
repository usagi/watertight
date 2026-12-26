//! What `remesh` considers to be inside: whatever triangles enclose, and optionally
//! everything close to those that enclose nothing.
//!
//! Points within a distance of a triangle form a convex body with round edges. The
//! union of these bodies has no gaps at folds, and does not depend on which way the
//! triangles face.

use crate::Mesh;
use crate::intersect::Bounds;
use crate::math::{Vec3, segment_distance};
use crate::winding::{Field, Triangle, lids};
use std::collections::BTreeMap;

/// Closed patches are sheets as well if their volume is below this part of what a sheet
/// of their size gets. That holds for tubes that are thinner than sheets become, and for
/// plates of half that thickness.
const FLAT: f64 = 0.5;

/// The triangle that forms the surface at some place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Source {
	/// The surface is the triangle itself.
	Solid(u32),
	/// The surface keeps its distance from the triangle.
	Sheet(u32),
}

pub(crate) struct Shape {
	solids: Field,
	sheets: Option<Sheets>,
}

struct Sheets {
	field: Field,
	triangles: Vec<Triangle>,
	radius: f64,
}

impl Shape {
	/// Sheets vanish if the thickness is zero. Those that cancelled each other out were
	/// two layers at the same place, or a wall between two solids. A patch is a sheet if
	/// closing it takes more than `opening` times its own area.
	pub fn new(mesh: &Mesh, cancelled: &[[u32; 3]], thickness: f64, opening: f64) -> Self {
		if thickness == 0.0 {
			return Self {
				solids: Field::for_many_points(mesh.triangles.iter().map(|t| corners(mesh, *t)).collect()),
				sheets: None,
			};
		}
		let (mut solids, mut sheets) = (Vec::new(), Vec::new());
		for patch in patches(mesh) {
			if is_sheet(&patch, thickness, opening) {
				sheets.extend(patch);
			} else {
				solids.extend(patch);
			}
		}
		let solids = Field::for_many_points(solids);
		let layers = cancelled.iter().map(|t| corners(mesh, *t));
		sheets.extend(layers.filter(|[a, b, c]| !solids.contains((*a + *b + *c) * (1.0 / 3.0))));
		Self {
			solids,
			sheets: (!sheets.is_empty()).then(|| Sheets {
				field: Field::of(sheets.clone()),
				triangles: sheets,
				radius: thickness * 0.5,
			}),
		}
	}

	/// The triangles that get a thickness, and how far the surface is from them.
	pub fn sheets(&self) -> (&[Triangle], f64) {
		self.sheets.as_ref().map_or((&[], 0.0), |s| (&s.triangles, s.radius))
	}

	pub fn contains(&self, q: Vec3) -> bool {
		self.sheets.as_ref().is_some_and(|s| s.field.is_near(q, s.radius)) || self.solids.contains(q)
	}

	/// Where a segment passes through the surfaces of the parts, as sorted fractions of
	/// its length. Within other parts, these are not the surface of the whole.
	pub fn crossings(&self, a: Vec3, b: Vec3) -> Vec<(f64, Source)> {
		let mut found: Vec<(f64, Source)> = self
			.solids
			.crossings(a, b)
			.into_iter()
			.map(|(t, i)| (t, Source::Solid(i)))
			.collect();
		if let Some(sheets) = &self.sheets {
			sheets.crossings(a, b, &mut found);
		}
		found
	}

	/// The direction in which the surface faces at a point, or the opposite one.
	pub fn normal(&self, source: Source, p: Vec3) -> Option<Vec3> {
		match (source, &self.sheets) {
			(Source::Solid(i), _) => self.solids.normal(i),
			(Source::Sheet(i), Some(s)) => {
				let away = p - closest(p, &s.triangles[i as usize]);
				let length = away.length();
				(length > 0.0).then(|| away * (1.0 / length))
			}
			(Source::Sheet(_), None) => None,
		}
	}

	/// The planes of the triangles around solids that pass through a flat side.
	pub fn planes_through(&self, side: &Triangle, smooth: f64) -> Vec<(Vec3, Vec3)> {
		self.solids.planes_through(side, smooth)
	}

	/// Whether the surface of any part is within a distance of a point.
	pub fn is_near(&self, p: Vec3, distance: f64) -> bool {
		self.solids.is_near(p, distance)
			|| self
				.sheets
				.as_ref()
				.is_some_and(|s| s.field.is_near(p, s.radius + distance) && !s.field.is_near(p, s.radius - distance))
	}
}

impl Sheets {
	fn crossings(&self, a: Vec3, b: Vec3, found: &mut Vec<(f64, Source)>) {
		let mut ranges: Vec<(f64, f64, u32)> = Vec::new();
		self.field.visit(&Bounds::of_points(&[a, b]).grown(self.radius), |i| {
			if let Some((low, high)) = thick(&self.triangles[i as usize], self.radius, a, b - a) {
				ranges.push((low, high, i));
			}
		});
		ranges.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.total_cmp(&q.1)).then(p.2.cmp(&q.2)));
		let count = found.len();
		// Neighbours overlap, and only the ends of what they cover together matter.
		let mut ranges = ranges.into_iter();
		if let Some((mut low, mut high, mut last)) = ranges.next() {
			let mut first = last;
			for (l, h, i) in ranges
				.map(Some)
				.chain([None])
				.map(|r| r.unwrap_or((f64::INFINITY, f64::INFINITY, 0)))
			{
				if l > high {
					found.extend([(low, Source::Sheet(first)), (high, Source::Sheet(last))]);
					(low, high, first, last) = (l, h, i, i);
				} else if h > high {
					(high, last) = (h, i);
				}
			}
		}
		if found.len() > count {
			found.retain(|f| (0.0..=1.0).contains(&f.0));
			found.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
		}
	}
}

fn corners(mesh: &Mesh, t: [u32; 3]) -> Triangle {
	t.map(|v| mesh.positions[v as usize])
}

/// Groups of triangles connected by edges that belong to two of them. Where more meet,
/// parts are only attached to each other.
fn patches(mesh: &Mesh) -> Vec<Vec<Triangle>> {
	let mut edges: Vec<(u32, u32, usize)> = Vec::with_capacity(3 * mesh.triangles.len());
	for (i, t) in mesh.triangles.iter().enumerate() {
		edges.extend([(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| (a.min(b), a.max(b), i)));
	}
	edges.sort_unstable();
	let mut groups: Vec<usize> = (0..mesh.triangles.len()).collect();
	let find = |groups: &mut Vec<usize>, mut i: usize| {
		while groups[i] != i {
			groups[i] = groups[groups[i]];
			i = groups[i];
		}
		i
	};
	for same in edges.chunk_by(|e, f| (e.0, e.1) == (f.0, f.1)) {
		if let [e, f] = same {
			let (i, j) = (find(&mut groups, e.2), find(&mut groups, f.2));
			groups[i.max(j)] = i.min(j);
		}
	}
	let mut patches: BTreeMap<usize, Vec<Triangle>> = BTreeMap::new();
	for (i, t) in mesh.triangles.iter().enumerate() {
		patches.entry(find(&mut groups, i)).or_default().push(corners(mesh, *t));
	}
	patches.into_values().collect()
}

fn is_sheet(patch: &[Triangle], thickness: f64, opening: f64) -> bool {
	let lids = lids(patch);
	let doubled = |[a, b, c]: &Triangle| (*b - *a).cross(*c - *a);
	let area = |triangles: &[Triangle]| triangles.iter().map(|t| doubled(t).length()).sum::<f64>() * 0.5;
	let own = area(patch);
	let origin = patch[0][0];
	let all = patch.iter().chain(&lids);
	let volume = all.map(|t| (t[0] - origin).dot(doubled(t))).sum::<f64>().abs() / 6.0;
	area(&lids) > opening * own || 2.0 * volume < FLAT * thickness * own
}

/// The point of a triangle that is closest to another one.
fn closest(p: Vec3, t: &Triangle) -> Vec3 {
	let [a, b, c] = *t;
	let normal = (b - a).cross(c - a);
	let sides = [(a, b), (b, c), (c, a)];
	let size = normal.dot(normal);
	if size > 0.0 && sides.iter().all(|&(a, b)| (b - a).cross(p - a).dot(normal) >= 0.0) {
		return p - normal * ((p - a).dot(normal) / size);
	}
	let (a, b) = sides
		.into_iter()
		.min_by(|s, t| segment_distance(p, s.0, s.1).total_cmp(&segment_distance(p, t.0, t.1)))
		.unwrap_or((a, b));
	let along = b - a;
	let length = along.dot(along);
	let t = if length > 0.0 {
		((p - a).dot(along) / length).clamp(0.0, 1.0)
	} else {
		0.0
	};
	a + along * t
}

/// The part of a line `from + t · along` within a distance of a triangle.
///
/// That body is convex, and consists of a ball around each corner, a cylinder around
/// each edge, and a prism. So the outermost ends of their parts are its own.
fn thick(t: &Triangle, radius: f64, from: Vec3, along: Vec3) -> Option<(f64, f64)> {
	let mut whole: Option<(f64, f64)> = None;
	let mut add = |(low, high): (f64, f64)| {
		if low <= high {
			whole = Some(whole.map_or((low, high), |(l, h)| (l.min(low), h.max(high))));
		}
	};
	for i in 0..3 {
		let (p, q) = (t[i], t[(i + 1) % 3]);
		add(within(from - p, along, radius));
		let axis = q - p;
		let length = axis.dot(axis);
		if length > 0.0 {
			let across = |v: Vec3| v - axis * (v.dot(axis) / length);
			let round = within(across(from - p), across(along), radius);
			let (start, speed) = ((from - p).dot(axis), along.dot(axis));
			add(clip(clip(round, start, speed), length - start, -speed));
		}
	}
	let normal = (t[1] - t[0]).cross(t[2] - t[0]);
	let size = normal.length();
	if size > 0.0 {
		let (height, speed) = ((from - t[0]).dot(normal) / size, along.dot(normal) / size);
		let mut range = (f64::NEG_INFINITY, f64::INFINITY);
		range = clip(clip(range, radius + height, speed), radius - height, -speed);
		for i in 0..3 {
			let inwards = normal.cross(t[(i + 1) % 3] - t[i]);
			range = clip(range, (from - t[i]).dot(inwards), along.dot(inwards));
		}
		add(range);
	}
	whole
}

const NOTHING: (f64, f64) = (f64::INFINITY, f64::NEG_INFINITY);

/// Where `|from + t · along|` is at most the radius.
fn within(from: Vec3, along: Vec3, radius: f64) -> (f64, f64) {
	let (a, b, c) = (along.dot(along), from.dot(along), from.dot(from) - radius * radius);
	if a == 0.0 {
		return if c <= 0.0 { (f64::NEG_INFINITY, f64::INFINITY) } else { NOTHING };
	}
	let root = b * b - a * c;
	if root < 0.0 {
		return NOTHING;
	}
	let root = root.sqrt();
	((-b - root) / a, (-b + root) / a)
}

/// The part of a range where `start + t · speed` is not negative.
fn clip((low, high): (f64, f64), start: f64, speed: f64) -> (f64, f64) {
	if speed > 0.0 {
		(low.max(-start / speed), high)
	} else if speed < 0.0 {
		(low, high.min(-start / speed))
	} else if start >= 0.0 {
		(low, high)
	} else {
		NOTHING
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Random points in a cube around the origin.
	fn points() -> impl Iterator<Item = Vec3> {
		let mut state = 5_u64;
		let mut next = move || {
			state = state
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			(state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
		};
		std::iter::from_fn(move || Some(Vec3::new(next(), next(), next())))
	}

	#[test]
	fn lines_enter_and_leave_where_the_distance_is_right() {
		let mut points = points();
		let mut point = || points.next().unwrap();
		let mut hits = 0;
		for i in 0..20_000 {
			let mut t = [point(), point(), point()];
			if i % 10 == 0 {
				// Without an area.
				t[2] = (t[0] + t[1]) * 0.5;
			}
			let (from, to) = (point() * 2.0, point() * 2.0);
			let along = to - from;
			let away = |s: f64| {
				let p = from + along * s;
				(p - closest(p, &t)).length()
			};
			let range = thick(&t, 0.2, from, along);
			if let Some((low, high)) = range {
				hits += 1;
				assert!((away(low) - 0.2).abs() < 1e-6 && (away(high) - 0.2).abs() < 1e-6, "{t:?}");
			}
			for k in 0..20 {
				let s = f64::from(k) / 19.0;
				let is_within = range.is_some_and(|(low, high)| (low..=high).contains(&s));
				assert!(is_within == (away(s) <= 0.2) || (away(s) - 0.2).abs() < 1e-6, "{t:?} at {s}");
			}
		}
		assert!(hits > 2000, "{hits}");
	}

	#[test]
	fn openings_decide_what_is_a_sheet() {
		// A tube around the z axis with eight sides, and a lid on some of its ends.
		let tube = |height: f64, lids: usize| {
			let mut mesh = Mesh::default();
			let ring = [(2, 0), (1, 1), (0, 2), (-1, 1), (-2, 0), (-1, -1), (0, -2), (1, -1)];
			for z in [0.0, height] {
				mesh.positions.extend(ring.map(|(x, y)| Vec3::new(f64::from(x), f64::from(y), z)));
			}
			for i in 0..8 {
				let j = (i + 1) % 8;
				mesh.triangles.extend([[i, j, j + 8], [i, j + 8, i + 8]]);
			}
			for i in 1..7 {
				let both = [[8, 8 + i, 9 + i], [0, i + 1, i]];
				mesh.triangles.extend(&both[..lids]);
			}
			mesh
		};
		let is_sheet = |mesh: &Mesh| {
			let patches = patches(mesh);
			assert_eq!(patches.len(), 1);
			is_sheet(&patches[0], 0.1, 0.1)
		};
		assert!(is_sheet(&tube(5.0, 0)));
		assert!(is_sheet(&tube(2.0, 1)));
		assert!(!is_sheet(&tube(20.0, 1)));
		assert!(!is_sheet(&tube(2.0, 2)));
		assert!(!is_sheet(&tube(0.06, 2)));
		assert!(is_sheet(&tube(0.04, 2)));
		assert!(is_sheet(&tube(0.0, 2)));
		// Flat parts are sheets, however large openings may be.
		let flat = [[Vec3::default(), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)]];
		assert!([0.1, 0.5, 9.0].iter().all(|&opening| super::is_sheet(&flat, 0.1, opening)));
	}
}
