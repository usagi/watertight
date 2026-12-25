//! Turns the solids of a STEP file into B-reps.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{FRAC_PI_2, TAU};
use step_p21::ast::{EntityInstance, Name, Parameter, Record};
use watertight::{
	Arc, Brep, Coedge, Cone, Curve, Cylinder, Edge, Face, Frame, NurbsCurve, NurbsSurface, Plane, Sphere, Surface, Torus, Vec3,
};

type Result<T> = std::result::Result<T, String>;

struct File {
	/// The records of every entity; simple entities have one.
	entities: HashMap<u64, Vec<Record>>,
	/// Radians per unit of plane angle.
	angle: f64,
}

/// One entity type of an instance, with its parameters.
struct View<'a> {
	name: &'a str,
	parameters: &'a [Parameter],
}

/// A B-rep, and the uncertainty its file states.
pub type Solid = (Brep, f64);

/// All solids by entity number.
pub fn solids(text: &str) -> Result<Vec<(u64, Result<Solid>)>> {
	let exchange = step_p21::parser::parse(text).map_err(|e| format!("{e}").chars().take(200).collect::<String>())?;
	let mut entities = HashMap::new();
	for e in exchange.data.into_iter().flat_map(|d| d.entities) {
		match e {
			EntityInstance::Simple { id, record } => entities.insert(id, vec![record]),
			EntityInstance::Complex { id, subsuper } => entities.insert(id, subsuper.0),
		};
	}
	let mut file = File { entities, angle: 1.0 };
	file.angle = file.angle_unit();
	let uncertainty = file.uncertainty();
	let mut ids: Vec<u64> = file.entities.keys().copied().collect();
	ids.sort_unstable();
	let is_solid = |id: &u64| {
		file.entities[id]
			.iter()
			.any(|r| r.name == "MANIFOLD_SOLID_BREP" || r.name == "BREP_WITH_VOIDS")
	};
	Ok(ids
		.into_iter()
		.filter(is_solid)
		.map(|id| (id, file.solid(id).map(|b| (b, uncertainty))))
		.collect())
}

fn list(p: &Parameter) -> Result<&[Parameter]> {
	if let Parameter::List(l) = p {
		Ok(l)
	} else {
		Err(format!("expected a list, found {p:?}"))
	}
}

fn number(p: &Parameter) -> Result<f64> {
	match p {
		Parameter::Real(x) => Ok(*x),
		Parameter::Integer(x) => Ok(*x as f64),
		Parameter::Typed { parameter, .. } => number(parameter),
		_ => Err(format!("expected a number, found {p:?}")),
	}
}

fn count(p: &Parameter) -> Result<usize> {
	number(p).map(|x| x as usize)
}

fn reference(p: &Parameter) -> Result<u64> {
	if let Parameter::Ref(Name::Entity(id)) = p {
		Ok(*id)
	} else {
		Err(format!("expected a reference, found {p:?}"))
	}
}

/// `.T.`, or not.
fn flag(p: &Parameter) -> Result<bool> {
	if let Parameter::Enumeration(e) = p {
		Ok(e == "T")
	} else {
		Err(format!("expected a flag, found {p:?}"))
	}
}

impl File {
	fn views(&self, id: u64) -> Result<Vec<View<'_>>> {
		let records = self.entities.get(&id).ok_or_else(|| format!("missing entity #{id}"))?;
		Ok(records
			.iter()
			.map(|r| View {
				name: &r.name,
				parameters: if let Parameter::List(l) = &r.parameter {
					l
				} else {
					std::slice::from_ref(&r.parameter)
				},
			})
			.collect())
	}

	fn simple(&self, id: u64) -> Result<View<'_>> {
		self.views(id)?.into_iter().next().ok_or_else(|| "empty entity".into())
	}

	/// The part of an entity with the given type.
	fn part(&self, id: u64, name: &str) -> Result<View<'_>> {
		self.views(id)?
			.into_iter()
			.find(|v| v.name == name)
			.ok_or_else(|| format!("#{id} is not a {name}"))
	}

	fn follow(&self, p: &Parameter, name: &str) -> Result<View<'_>> {
		self.part(reference(p)?, name)
	}

	fn angle_unit(&self) -> f64 {
		// The only common alternative to radians is a conversion based unit for degrees.
		let context = self.entities.values().flatten().find(|r| r.name == "GLOBAL_UNIT_ASSIGNED_CONTEXT");
		let units = context
			.and_then(|r| list(&r.parameter).ok())
			.and_then(|p| p.first())
			.and_then(|p| list(p).ok())
			.unwrap_or_default();
		for unit in units {
			let Ok(views) = reference(unit).and_then(|id| self.views(id)) else {
				continue;
			};
			if !views.iter().any(|v| v.name == "PLANE_ANGLE_UNIT") {
				continue;
			}
			if let Some(v) = views.iter().find(|v| v.name == "CONVERSION_BASED_UNIT") {
				let factor = v
					.parameters
					.get(1)
					.ok_or(String::new())
					.and_then(|p| self.simple(reference(p)?))
					.and_then(|m| number(&m.parameters[0]));
				return factor.unwrap_or(1.0);
			}
		}
		1.0
	}

	fn uncertainty(&self) -> f64 {
		let all = self
			.entities
			.values()
			.flatten()
			.filter(|r| r.name == "UNCERTAINTY_MEASURE_WITH_UNIT");
		all.filter_map(|r| list(&r.parameter).ok()?.first().and_then(|p| number(p).ok()))
			.fold(0.0, f64::max)
	}

	fn point(&self, p: &Parameter) -> Result<Vec3> {
		self.triple(self.follow(p, "CARTESIAN_POINT")?)
	}

	fn triple(&self, v: View) -> Result<Vec3> {
		let c = list(&v.parameters[1])?;
		if c.len() != 3 {
			return Err(format!("{} with {} coordinates", v.name, c.len()));
		}
		Ok(Vec3::new(number(&c[0])?, number(&c[1])?, number(&c[2])?))
	}

	fn frame(&self, p: &Parameter) -> Result<Frame> {
		let v = self.follow(p, "AXIS2_PLACEMENT_3D")?;
		let direction = |p: &Parameter| {
			if *p == Parameter::NotProvided {
				Ok(None)
			} else {
				self.triple(self.follow(p, "DIRECTION")?).map(Some)
			}
		};
		let z = direction(&v.parameters[2])?.unwrap_or(Vec3::new(0.0, 0.0, 1.0));
		let fallback = if z.x.abs() < 0.9 * z.length() {
			Vec3::new(1.0, 0.0, 0.0)
		} else {
			Vec3::new(0.0, 1.0, 0.0)
		};
		let x = direction(&v.parameters[3])?.unwrap_or(fallback);
		Frame::new(self.point(&v.parameters[1])?, z, x).map_err(|e| e.to_string())
	}

	fn solid(&self, id: u64) -> Result<Brep> {
		let mut builder = Builder {
			file: self,
			brep: Brep::default(),
			vertices: BTreeMap::new(),
			edges: BTreeMap::new(),
		};
		let views = self.views(id)?;
		let find = |name: &str| views.iter().find(|v| v.name == name);
		if let Some(v) = find("MANIFOLD_SOLID_BREP") {
			let shell = if v.parameters.len() > 1 {
				&v.parameters[1]
			} else {
				&v.parameters[0]
			};
			builder.shell(reference(shell)?, false)?;
		} else if let Some(v) = find("BREP_WITH_VOIDS") {
			// The parameters of a simple record include the inherited ones.
			let (outer, voids) = (&v.parameters[1], &v.parameters[2]);
			builder.shell(reference(outer)?, false)?;
			for void in list(voids)? {
				builder.shell(reference(void)?, false)?;
			}
		}
		let mut brep = builder.brep;
		merge_vertices(&mut brep, self.size() * 1e-10);
		Ok(brep)
	}

	fn surface(&self, id: u64) -> Result<Surface> {
		let v = self.views(id)?;
		if v.iter().any(|v| v.name.starts_with("B_SPLINE_SURFACE")) {
			return self.spline_surface(&v);
		}
		let v = v.into_iter().next().ok_or("empty surface")?;
		let (p, text) = (v.parameters, |e: watertight::GeometryError| format!("{}: {e}", v.name));
		Ok(match v.name {
			"PLANE" => Surface::Plane(Plane::new(self.frame(&p[1])?)),
			"CYLINDRICAL_SURFACE" => Surface::Cylinder(Cylinder::new(self.frame(&p[1])?, number(&p[2])?).map_err(text)?),
			"CONICAL_SURFACE" => Surface::Cone(Cone::new(self.frame(&p[1])?, number(&p[2])?, number(&p[3])? * self.angle).map_err(text)?),
			"SPHERICAL_SURFACE" => Surface::Sphere(Sphere::new(self.frame(&p[1])?.origin(), number(&p[2])?).map_err(text)?),
			// A torus that crosses its axis; faces only use a part of it away from there.
			"TOROIDAL_SURFACE" | "DEGENERATE_TOROIDAL_SURFACE" if number(&p[3])? >= number(&p[2])? => {
				let (frame, major, minor) = (self.frame(&p[1])?, number(&p[2])?, number(&p[3])?);
				let (knots, circle) = circle();
				let points = circle.map(|(x, y, _)| frame.origin() + frame.x() * (major + minor * x) + frame.z() * (minor * y));
				let profile = Spline {
					degree: 2,
					knots: knots.to_vec(),
					points: points.to_vec(),
					weights: circle.map(|c| c.2).to_vec(),
				};
				revolve(frame.origin(), frame.z(), &profile)?
			}
			"SURFACE_OF_REVOLUTION" => {
				let axis = self.follow(&p[2], "AXIS1_PLACEMENT")?.parameters;
				let direction = self.triple(self.follow(&axis[2], "DIRECTION")?)?;
				revolve(self.point(&axis[1])?, direction, &self.profile(reference(&p[1])?)?)?
			}
			"SURFACE_OF_LINEAR_EXTRUSION" => {
				let curve = self.profile(reference(&p[1])?)?;
				let direction = self.triple(self.follow(&self.follow(&p[2], "VECTOR")?.parameters[1], "DIRECTION")?)?;
				// Long enough for every face.
				let reach = direction * (self.size() / direction.length());
				let points: Vec<Vec3> = curve.points.iter().flat_map(|&p| [p - reach, p + reach]).collect();
				let weights: Vec<f64> = curve.weights.iter().flat_map(|&w| [w, w]).collect();
				let surface = NurbsSurface::new([curve.degree, 1], [&curve.knots, &[0.0, 0.0, 1.0, 1.0]], &points, &weights);
				Surface::Nurbs(surface.map_err(text)?)
			}
			"TOROIDAL_SURFACE" => Surface::Torus(Torus::new(self.frame(&p[1])?, number(&p[2])?, number(&p[3])?).map_err(text)?),
			name => return Err(name.into()),
		})
	}

	/// A length that spans everything in the file.
	fn size(&self) -> f64 {
		let points = self.entities.values().flatten().filter(|r| r.name == "CARTESIAN_POINT");
		let largest = points
			.filter_map(|r| list(list(&r.parameter).ok()?.get(1)?).ok())
			.flatten()
			.filter_map(|c| number(c).ok());
		largest.fold(0.0, |m, c| c.abs().max(m)) * 4.0
	}

	fn spline_surface(&self, views: &[View]) -> Result<Surface> {
		let find = |name: &str| views.iter().find(|v| v.name == name).map(|v| v.parameters);
		let (head, knots) = if let Some(p) = find("B_SPLINE_SURFACE") {
			(p, find("B_SPLINE_SURFACE_WITH_KNOTS").ok_or("B_SPLINE_SURFACE without knots")?)
		} else {
			let p = find("B_SPLINE_SURFACE_WITH_KNOTS").ok_or("unknown B_SPLINE_SURFACE")?;
			(&p[1..], &p[8..])
		};
		let mut points = Vec::new();
		for row in list(&head[2])? {
			for p in list(row)? {
				points.push(self.point(p)?);
			}
		}
		let mut weights = Vec::new();
		if let Some(w) = find("RATIONAL_B_SPLINE_SURFACE") {
			for row in list(&w[0])? {
				weights.extend(list(row)?.iter().map(number).collect::<Result<Vec<_>>>()?);
			}
		}
		let (u, v) = (expand([&knots[0], &knots[2]])?, expand([&knots[1], &knots[3]])?);
		let surface = NurbsSurface::new([count(&head[0])?, count(&head[1])?], [&u, &v], &points, &weights);
		surface.map(Surface::Nurbs).map_err(|e| format!("B_SPLINE_SURFACE: {e}"))
	}

	/// The curve from `start` to `end`; `forward` tells whether it has the direction of the entity.
	fn curve(&self, id: u64, start: Vec3, end: Vec3, closed: bool, forward: bool) -> Result<Curve> {
		let views = self.views(id)?;
		let v = &views[0];
		let p = v.parameters;
		let (from, to) = if forward { (start, end) } else { (end, start) };
		match v.name {
			"SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE" | "TRIMMED_CURVE" => {
				self.curve(reference(&p[1])?, start, end, closed, forward)
			}
			"LINE" => Ok(Curve::Line),
			"CIRCLE" => {
				let (frame, radius) = (self.frame(&p[1])?, number(&p[2])?);
				let (from, to) = (local(&frame, from), local(&frame, to));
				let first = from.y.atan2(from.x);
				let sweep = if closed { TAU } else { turn(to.y.atan2(to.x) - first) };
				let arc = if forward {
					Arc::new(frame, radius, first, sweep)
				} else {
					// Seen from below, the same circle runs the other way.
					let x = direction(&frame, first + sweep);
					Frame::new(frame.origin(), -frame.z(), x).and_then(|f| Arc::new(f, radius, 0.0, sweep))
				};
				arc.map(Curve::Arc).map_err(|e| format!("CIRCLE: {e}"))
			}
			"ELLIPSE" => {
				let (frame, a, b) = (self.frame(&p[1])?, number(&p[2])?, number(&p[3])?);
				let angle = |p: Vec3| (p.y / b).atan2(p.x / a);
				let first = angle(local(&frame, from));
				let sweep = if closed { TAU } else { turn(angle(local(&frame, to)) - first) };
				let pieces = (sweep / FRAC_PI_2 * (1.0 - 1e-9)).ceil().max(1.0);
				let step = sweep / pieces;
				let (mut points, mut weights) = (Vec::new(), Vec::new());
				let at = |t: f64, scale: f64| world(&frame, a * t.cos() * scale, b * t.sin() * scale);
				for i in 0..pieces as usize {
					let t = first + step * i as f64;
					points.extend([at(t, 1.0), at(t + step * 0.5, 1.0 / (step * 0.5).cos())]);
					weights.extend([1.0, (step * 0.5).cos()]);
				}
				points.push(at(first + sweep, 1.0));
				weights.push(1.0);
				conic(points, weights, forward)
			}
			"HYPERBOLA" => {
				let (frame, a, b) = (self.frame(&p[1])?, number(&p[2])?, number(&p[3])?);
				let parameter = |p: Vec3| (p.y / b).asinh();
				let (t0, t1) = (parameter(local(&frame, from)), parameter(local(&frame, to)));
				let (middle, half) = ((t0 + t1) * 0.5, ((t1 - t0) * 0.5).cosh());
				let at = |t: f64, scale: f64| world(&frame, a * t.cosh() * scale, b * t.sinh() * scale);
				conic(
					vec![at(t0, 1.0), at(middle, 1.0 / half), at(t1, 1.0)],
					vec![1.0, half, 1.0],
					forward,
				)
			}
			"PARABOLA" => {
				let (frame, f) = (self.frame(&p[1])?, number(&p[2])?);
				let parameter = |p: Vec3| p.y / (2.0 * f);
				let (t0, t1) = (parameter(local(&frame, from)), parameter(local(&frame, to)));
				let points = [(t0 * t0, t0 + t0), (t0 * t1, t0 + t1), (t1 * t1, t1 + t1)].map(|(x, y)| world(&frame, f * x, f * y));
				conic(points.to_vec(), vec![1.0; 3], forward)
			}
			_ => self.spline(&views, from, to, closed, forward),
		}
	}

	/// The whole curve of a swept surface.
	fn profile(&self, id: u64) -> Result<Spline> {
		let views = self.views(id)?;
		let (name, p) = (views[0].name, views[0].parameters);
		let (frame, a, b) = match name {
			"SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE" | "TRIMMED_CURVE" => return self.profile(reference(&p[1])?),
			"CIRCLE" => (self.frame(&p[1])?, number(&p[2])?, number(&p[2])?),
			"ELLIPSE" => (self.frame(&p[1])?, number(&p[2])?, number(&p[3])?),
			_ => return self.spline_data(&views),
		};
		let (knots, circle) = circle();
		let points = circle.map(|(x, y, _)| world(&frame, a * x, b * y));
		Ok(Spline {
			degree: 2,
			knots: knots.to_vec(),
			points: points.to_vec(),
			weights: circle.map(|c| c.2).to_vec(),
		})
	}

	/// Degree, knots, control points and weights of a B-spline curve.
	fn spline_data(&self, views: &[View]) -> Result<Spline> {
		let find = |name: &str| views.iter().find(|v| v.name == name).map(|v| v.parameters);
		let (degree, points, knots, weights) = if let Some(p) = find("B_SPLINE_CURVE") {
			// A complex entity: every part has only its own parameters.
			let k = find("B_SPLINE_CURVE_WITH_KNOTS").ok_or("B_SPLINE_CURVE without knots")?;
			(&p[0], &p[1], [&k[0], &k[1]], find("RATIONAL_B_SPLINE_CURVE").map(|w| &w[0]))
		} else if let Some(p) = find("B_SPLINE_CURVE_WITH_KNOTS") {
			(&p[1], &p[2], [&p[6], &p[7]], None)
		} else {
			return Err(views.iter().map(|v| v.name).collect::<Vec<_>>().join("+"));
		};
		let degree = count(degree)?;
		let points = list(points)?.iter().map(|p| self.point(p)).collect::<Result<Vec<_>>>()?;
		let weights = weights.map_or(Ok(Vec::new()), |w| list(w)?.iter().map(number).collect())?;
		let knots = expand(knots)?;
		if points.len() <= degree || knots.len() != points.len() + degree + 1 {
			return Err("malformed B-spline curve".into());
		}
		Ok(Spline {
			degree,
			knots,
			points,
			weights,
		})
	}

	fn spline(&self, views: &[View], from: Vec3, to: Vec3, closed: bool, forward: bool) -> Result<Curve> {
		let Spline {
			degree,
			knots: mut all,
			mut points,
			mut weights,
		} = self.spline_data(views)?;
		let domain = [all[degree], all[points.len()]];
		let mut range = domain;
		if !closed {
			let evaluate = |t: f64| evaluate(degree, &all, &points, &weights, t);
			for (i, target) in [from, to].into_iter().enumerate() {
				range[i] = closest(&evaluate, domain, target, i);
			}
		}
		if !forward {
			let sum = domain[0] + domain[1];
			points.reverse();
			weights.reverse();
			all = all.iter().rev().map(|k| sum - k).collect();
			range = [sum - range[1], sum - range[0]];
			let end = [all[degree], all[points.len()]];
			range = [range[0].max(end[0]), range[1].min(end[1])];
		}
		NurbsCurve::new(degree, all, &points, &weights, range)
			.map(Curve::Nurbs)
			.map_err(|e| format!("B_SPLINE_CURVE: {e}"))
	}
}

struct Spline {
	degree: usize,
	knots: Vec<f64>,
	points: Vec<Vec3>,
	weights: Vec<f64>,
}

/// Repeats every knot by its multiplicity.
fn expand([counts, values]: [&Parameter; 2]) -> Result<Vec<f64>> {
	let mut knots = Vec::new();
	for (n, k) in list(counts)?.iter().zip(list(values)?) {
		knots.extend(std::iter::repeat_n(number(k)?, count(n)?));
	}
	Ok(knots)
}

/// The full circle: positions along two radii, and weights.
fn circle() -> ([f64; 12], [(f64, f64, f64); 9]) {
	let corners = [
		(1.0, 0.0),
		(1.0, 1.0),
		(0.0, 1.0),
		(-1.0, 1.0),
		(-1.0, 0.0),
		(-1.0, -1.0),
		(0.0, -1.0),
		(1.0, -1.0),
		(1.0, 0.0),
	];
	let weight = |i: usize| if i.is_multiple_of(2) { 1.0 } else { 0.5_f64.sqrt() };
	let points = std::array::from_fn(|i| (corners[i].0, corners[i].1, weight(i)));
	([0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0], points)
}

/// Turns a curve around an axis.
fn revolve(origin: Vec3, axis: Vec3, profile: &Spline) -> Result<Surface> {
	let axis = axis * (1.0 / axis.length());
	let (knots, circle) = circle();
	let (mut points, mut weights) = (Vec::new(), Vec::new());
	for (x, y, w) in circle {
		for (i, &p) in profile.points.iter().enumerate() {
			let foot = origin + axis * (p - origin).dot(axis);
			let out = p - foot;
			points.push(foot + out * x + axis.cross(out) * y);
			weights.push(w * profile.weights.get(i).copied().unwrap_or(1.0));
		}
	}
	let surface = NurbsSurface::new([2, profile.degree], [&knots, &profile.knots], &points, &weights);
	surface.map(Surface::Nurbs).map_err(|e| format!("revolved surface: {e}"))
}

/// A conic arc from the control points of quadratic pieces.
fn conic(mut points: Vec<Vec3>, mut weights: Vec<f64>, forward: bool) -> Result<Curve> {
	if !forward {
		points.reverse();
		weights.reverse();
	}
	let pieces = points.len() / 2;
	let mut knots = vec![0.0];
	knots.extend((0..=pieces).flat_map(|i| [i as f64; 2]));
	knots.push(pieces as f64);
	NurbsCurve::new(2, knots, &points, &weights, [0.0, pieces as f64])
		.map(Curve::Nurbs)
		.map_err(|e| format!("conic: {e}"))
}

/// An angle between 0 and 2π; a hair below zero is an empty turn, not a full one.
fn turn(angle: f64) -> f64 {
	let angle = angle.rem_euclid(TAU);
	if angle == 0.0 { TAU } else { angle }
}

fn axes(f: &Frame) -> [Vec3; 3] {
	[f.x(), f.z().cross(f.x()), f.z()]
}

fn local(f: &Frame, p: Vec3) -> Vec3 {
	let [x, y, z] = axes(f);
	let d = p - f.origin();
	Vec3::new(d.dot(x), d.dot(y), d.dot(z))
}

fn world(f: &Frame, x: f64, y: f64) -> Vec3 {
	let [ex, ey, _] = axes(f);
	f.origin() + ex * x + ey * y
}

fn direction(f: &Frame, angle: f64) -> Vec3 {
	let [x, y, _] = axes(f);
	x * angle.cos() + y * angle.sin()
}

/// De Boor's algorithm.
fn evaluate(degree: usize, knots: &[f64], points: &[Vec3], weights: &[f64], t: f64) -> Vec3 {
	let k = (degree..points.len() - 1)
		.rev()
		.find(|&k| knots[k] <= t && knots[k] < knots[k + 1])
		.unwrap_or(degree);
	let k = if t >= knots[points.len()] {
		(degree..points.len()).rev().find(|&k| knots[k] < knots[k + 1]).unwrap_or(degree)
	} else if knots[points.len() - 1] <= t {
		points.len() - 1
	} else {
		k
	};
	let mut d: Vec<(Vec3, f64)> = (0..=degree)
		.map(|j| (k - degree + j, weights.get(k - degree + j).copied().unwrap_or(1.0)))
		.map(|(i, w)| (points[i] * w, w))
		.collect();
	for r in 1..=degree {
		for j in (r..=degree).rev() {
			let i = k - degree + j;
			let a = (t - knots[i]) / (knots[i + degree - r + 1] - knots[i]);
			d[j] = (d[j - 1].0 * (1.0 - a) + d[j].0 * a, d[j - 1].1 * (1.0 - a) + d[j].1 * a);
		}
	}
	d[degree].0 * (1.0 / d[degree].1)
}

/// The parameter of the closest point; prefers the end `side` of the domain if that is as good.
fn closest(evaluate: &dyn Fn(f64) -> Vec3, domain: [f64; 2], target: Vec3, side: usize) -> f64 {
	const N: usize = 400;
	let distance = |t: f64| (evaluate(t) - target).length();
	let at = |i: usize| domain[0] + (domain[1] - domain[0]) * i as f64 / N as f64;
	let best = (0..=N).min_by(|&a, &b| distance(at(a)).total_cmp(&distance(at(b)))).unwrap_or(0);
	// Golden section search between the neighbours.
	let (mut low, mut high) = (at(best.saturating_sub(1)), at((best + 1).min(N)));
	let ratio = (5.0_f64.sqrt() - 1.0) * 0.5;
	for _ in 0..80 {
		let (a, b) = (high - (high - low) * ratio, low + (high - low) * ratio);
		if distance(a) < distance(b) { high = b } else { low = a }
	}
	let inner = (low + high) * 0.5;
	if distance(domain[side]) <= distance(inner) + 1e-7 {
		domain[side]
	} else {
		inner
	}
}

/// STEP cones have two halves. If a face lies on the one behind the apex, turns the cone around.
fn right_half(surface: Surface, corners: &[Vec3]) -> Result<Surface> {
	let Surface::Cone(cone) = &surface else { return Ok(surface) };
	let (frame, slope) = (cone.frame(), cone.half_angle().tan());
	let radius = |p: &Vec3| cone.radius() + (*p - frame.origin()).dot(frame.z()) * slope;
	// Corners at the apex say nothing, so the one farthest away decides.
	let widest = corners.iter().map(radius).max_by(|a, b| a.abs().total_cmp(&b.abs()));
	if widest.is_none_or(|r| r >= 0.0) {
		return Ok(surface);
	}
	let apex = frame.origin() - frame.z() * (cone.radius() / slope);
	let turned = Frame::new(apex, -frame.z(), frame.x()).and_then(|f| Cone::new(f, 0.0, cone.half_angle()));
	turned.map(Surface::Cone).map_err(|e| e.to_string())
}

/// Some files repeat a vertex for every edge that ends there, or contain edges
/// without length. Merges vertices that are closer than the tolerance.
fn merge_vertices(brep: &mut Brep, tolerance: f64) {
	let mut kept: Vec<Vec3> = Vec::new();
	// Sorted along one axis, only close neighbours need a look.
	let mut order: Vec<usize> = (0..brep.vertices.len()).collect();
	order.sort_by(|&a, &b| brep.vertices[a].x.total_cmp(&brep.vertices[b].x));
	let mut target = vec![0; brep.vertices.len()];
	for v in order {
		let p = brep.vertices[v];
		let near = (0..kept.len())
			.rev()
			.take_while(|&k| p.x - kept[k].x <= tolerance)
			.find(|&k| (p - kept[k]).length() <= tolerance);
		target[v] = near.unwrap_or_else(|| {
			kept.push(p);
			kept.len() - 1
		});
	}
	if kept.len() == brep.vertices.len() {
		return;
	}
	brep.vertices = kept;
	for e in &mut brep.edges {
		(e.start, e.end) = (target[e.start], target[e.end]);
	}
	let empty = |e: &Edge| e.start == e.end && e.curve == Curve::Line;
	let mut renumbered = Vec::new();
	let mut count = 0;
	for e in &brep.edges {
		renumbered.push(count);
		count += usize::from(!empty(e));
	}
	for l in brep.faces.iter_mut().flat_map(|f| &mut f.loops) {
		l.retain(|c| !empty(&brep.edges[c.edge]));
		l.iter_mut().for_each(|c| c.edge = renumbered[c.edge]);
	}
	brep.edges.retain(|e| !empty(e));
}

struct Builder<'a> {
	file: &'a File,
	brep: Brep,
	vertices: BTreeMap<u64, usize>,
	edges: BTreeMap<u64, usize>,
}

impl Builder<'_> {
	fn vertex(&mut self, p: &Parameter) -> Result<usize> {
		let id = reference(p)?;
		if let Some(&v) = self.vertices.get(&id) {
			return Ok(v);
		}
		let point = self.file.point(&self.file.part(id, "VERTEX_POINT")?.parameters[1])?;
		self.brep.vertices.push(point);
		self.vertices.insert(id, self.brep.vertices.len() - 1);
		Ok(self.brep.vertices.len() - 1)
	}

	fn edge(&mut self, id: u64) -> Result<usize> {
		if let Some(&e) = self.edges.get(&id) {
			return Ok(e);
		}
		let p = self.file.part(id, "EDGE_CURVE")?.parameters;
		let (start, end) = (self.vertex(&p[1])?, self.vertex(&p[2])?);
		let at = |v: usize| self.brep.vertices[v];
		let curve = self.file.curve(reference(&p[3])?, at(start), at(end), start == end, flag(&p[4])?)?;
		self.brep.edges.push(Edge { start, end, curve });
		self.edges.insert(id, self.brep.edges.len() - 1);
		Ok(self.brep.edges.len() - 1)
	}

	fn shell(&mut self, id: u64, reversed: bool) -> Result<()> {
		let v = self.file.simple(id)?;
		if v.name == "ORIENTED_CLOSED_SHELL" {
			return self.shell(reference(&v.parameters[2])?, reversed != !flag(&v.parameters[3])?);
		}
		if v.name != "CLOSED_SHELL" {
			return Err(v.name.into());
		}
		for face in list(&v.parameters[1])? {
			self.face(reference(face)?, reversed)?;
		}
		Ok(())
	}

	fn face(&mut self, id: u64, reversed: bool) -> Result<()> {
		let v = self.file.simple(id)?;
		if v.name != "ADVANCED_FACE" && v.name != "FACE_SURFACE" {
			return Err(v.name.into());
		}
		let surface = self.file.surface(reference(&v.parameters[2])?)?;
		let mut loops = Vec::new();
		for bound in list(&v.parameters[1])? {
			let bound = self.file.simple(reference(bound)?)?;
			let edges = self.file.simple(reference(&bound.parameters[1])?)?;
			if edges.name == "VERTEX_LOOP" {
				// The apex of a cone or a mark on a closed surface.
				continue;
			}
			if edges.name != "EDGE_LOOP" {
				return Err(edges.name.into());
			}
			let mut coedges = Vec::new();
			for oriented in list(&edges.parameters[1])? {
				let p = self.file.follow(oriented, "ORIENTED_EDGE")?.parameters;
				coedges.push(Coedge {
					edge: self.edge(reference(&p[3])?)?,
					reversed: !flag(&p[4])?,
				});
			}
			// The loop of a bound runs around the face as seen against the face normal.
			if flag(&bound.parameters[2])? == reversed {
				coedges.reverse();
				coedges.iter_mut().for_each(|c| c.reversed = !c.reversed);
			}
			loops.push(coedges);
		}
		let corners: Vec<Vec3> = loops
			.iter()
			.flatten()
			.map(|c| self.brep.vertices[self.brep.edges[c.edge].start])
			.collect();
		let surface = right_half(surface, &corners)?;
		self.brep.faces.push(Face {
			surface,
			reversed: flag(&v.parameters[3])? == reversed,
			loops,
		});
		Ok(())
	}
}
