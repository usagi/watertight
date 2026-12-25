use crate::curve::Curve;
use crate::edge::sample;
use crate::face::{BoundaryPoint, FaceMesh, FaceVertex, Failure, triangulate};
use crate::{Brep, Coedge, Error, Face, Mesh, Surface, TopologyError, Vec3, WatertightMesh, torus};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

/// How often a problematic edge may be sampled more finely. Every level cuts the
/// chord error to about a quarter; what still intersects then is a defect of the input.
const MAX_LEVEL: u32 = 6;
/// The same for straight edges, which start with a single segment.
const MAX_LINE_LEVEL: u32 = 12;

/// Accuracy of the tessellation. All lengths are in the units of the B-rep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
	/// Largest distance between a chord and the curve or surface it replaces.
	pub chord_tolerance: f64,
	/// Largest turn between neighbouring segments in radians, at most π/2.
	pub angular_tolerance: f64,
	/// Largest accepted gap between vertices, curves and surfaces in the input.
	/// It adds to the chord tolerance where the input is inexact.
	pub input_tolerance: f64,
	/// Whether to refuse results that cross or touch themselves. On by default;
	/// turning it off saves time if the caller checks the mesh later or not at all.
	pub check_self_intersection: bool,
}

impl Options {
	/// Options with the given chord tolerance, a 20° angular tolerance and an
	/// input tolerance of a thousandth of the chord tolerance.
	#[must_use]
	pub fn new(chord_tolerance: f64) -> Self {
		Self {
			chord_tolerance,
			angular_tolerance: std::f64::consts::PI / 9.0,
			input_tolerance: chord_tolerance * 1e-3,
			check_self_intersection: true,
		}
	}

	fn validate(&self) -> Result<(), Error> {
		if !(self.chord_tolerance > 0.0 && self.chord_tolerance.is_finite()) {
			return Err(Error::InvalidOptions("the chord tolerance must be positive and finite"));
		}
		if !(self.angular_tolerance >= 1e-4 && self.angular_tolerance <= FRAC_PI_2) {
			return Err(Error::InvalidOptions("the angular tolerance must lie between 1e-4 and π/2"));
		}
		if !(self.input_tolerance >= 0.0 && self.input_tolerance.is_finite()) {
			return Err(Error::InvalidOptions("the input tolerance must be non-negative and finite"));
		}
		Ok(())
	}
}

/// Tessellates a closed B-rep into a watertight triangle mesh.
///
/// Positions start with the vertices of the B-rep, in order, followed by the
/// inner samples of every edge and then the inner vertices of every face.
///
/// # Errors
/// Fails if the options or the B-rep are invalid, if a face cannot be
/// triangulated, or if the result is not watertight or intersects itself. No partial or silently
/// repaired result is ever returned.
pub fn tessellate(brep: &Brep, options: &Options) -> Result<WatertightMesh, Error> {
	options.validate()?;
	brep.validate(options.input_tolerance)?;

	let accuracy = edge_options(brep, options);
	// Straight edges need samples only where a free-form surface twists along them.
	let mut limits: Vec<u32> = brep
		.edges
		.iter()
		.map(|e| if e.curve == Curve::Line { 0 } else { MAX_LEVEL })
		.collect();
	for face in brep.faces.iter().filter(|f| matches!(f.surface, Surface::Nurbs(_))) {
		for c in face.loops.iter().flatten().filter(|c| brep.edges[c.edge].curve == Curve::Line) {
			limits[c.edge] = MAX_LINE_LEVEL;
		}
	}
	let mut levels = vec![0; brep.edges.len()];
	let mut samples = Vec::with_capacity(brep.edges.len());
	for edge in 0..brep.edges.len() {
		samples.push(resample(brep, &accuracy, edge, 0)?);
	}
	separate_parallel_edges(brep, &accuracy, &mut levels, &mut samples)?;

	loop {
		let ids = SampleIds::new(brep, &samples)?;
		let mut refine = BTreeSet::new();
		let mut meshes = Vec::with_capacity(brep.faces.len());
		for (index, face) in brep.faces.iter().enumerate() {
			match triangulate(&face.surface, &boundary(brep, face, &samples, &ids), options) {
				Ok(mesh) => meshes.push(mesh),
				Err(Failure::Fatal(error)) => return Err(Error::Face { face: index, error }),
				Err(Failure::Refine(edges, error)) => {
					let before = refine.len();
					refine.extend(edges.into_iter().filter(|&e| levels[e] < limits[e]));
					if refine.len() == before && !face.loops.iter().flatten().any(|c| refine.contains(&c.edge)) {
						return Err(Error::Face { face: index, error });
					}
				}
			}
		}
		if refine.is_empty() {
			return assemble(brep, options, &samples, &ids, &meshes);
		}
		for &edge in &refine {
			levels[edge] += 1;
			samples[edge] = resample(brep, &accuracy, edge, levels[edge])?;
		}
	}
}

/// The accuracy to sample every edge with.
///
/// Triangles on doubly curved surfaces need vertices inside the face. If the
/// boundary used up the whole tolerance, some of them would have to lie right
/// next to it, which bends the rim. Shorter segments leave enough room.
fn edge_options(brep: &Brep, options: &Options) -> Vec<Options> {
	let mut accuracy = vec![*options; brep.edges.len()];
	for face in &brep.faces {
		// The factor for the length, and the tolerance times its square.
		let (length, chord) = match &face.surface {
			Surface::Sphere(_) => (FRAC_1_SQRT_2, options.chord_tolerance * 0.5),
			Surface::Torus(s) => (0.5, torus::chord_tolerance(s, options) * 0.25),
			Surface::Nurbs(_) => (0.5, options.chord_tolerance * 0.25),
			Surface::Plane(_) | Surface::Cylinder(_) | Surface::Cone(_) => continue,
		};
		for c in face.loops.iter().flatten() {
			let edge = &mut accuracy[c.edge];
			edge.chord_tolerance = edge.chord_tolerance.min(chord);
			edge.angular_tolerance = edge.angular_tolerance.min(options.angular_tolerance * length);
		}
	}
	accuracy
}

fn resample(brep: &Brep, accuracy: &[Options], edge: usize, level: u32) -> Result<Vec<Vec3>, Error> {
	let ends = [brep.edges[edge].start, brep.edges[edge].end].map(|v| brep.vertices[v]);
	sample(&brep.edges[edge], ends, &accuracy[edge], level).ok_or(Error::EdgeTooFine { edge })
}

/// Edges between the same vertices must not collapse onto one chord.
fn separate_parallel_edges(brep: &Brep, accuracy: &[Options], levels: &mut [u32], samples: &mut [Vec<Vec3>]) -> Result<(), Error> {
	let mut chords: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
	for (index, edge) in brep.edges.iter().enumerate() {
		if samples[index].is_empty() {
			chords
				.entry((edge.start.min(edge.end), edge.start.max(edge.end)))
				.or_default()
				.push(index);
		}
	}
	for group in chords.into_values().filter(|g| g.len() > 1) {
		let mut line = None;
		for edge in group {
			if brep.edges[edge].curve == Curve::Line {
				if let Some(first) = line.replace(edge) {
					return Err(TopologyError::DuplicateLine { first, second: edge }.into());
				}
			} else {
				levels[edge] = 1;
				samples[edge] = resample(brep, accuracy, edge, 1)?;
			}
		}
	}
	Ok(())
}

/// Global index of the first inner sample of every edge.
struct SampleIds {
	first: Vec<u32>,
	end: u32,
}

impl SampleIds {
	fn new(brep: &Brep, samples: &[Vec<Vec3>]) -> Result<Self, Error> {
		let mut end = brep.vertices.len() as u32;
		let mut first = Vec::with_capacity(samples.len());
		for s in samples {
			first.push(end);
			end = end.checked_add(s.len() as u32).ok_or(TopologyError::TooLarge)?;
		}
		Ok(Self { first, end })
	}
}

/// The samples along the loops of a face, seen against the surface normal.
fn boundary(brep: &Brep, face: &Face, samples: &[Vec<Vec3>], ids: &SampleIds) -> Vec<Vec<BoundaryPoint>> {
	let walk = |loop_: &Vec<Coedge>| {
		let mut coedges = loop_.clone();
		if face.reversed {
			coedges.reverse();
			for c in &mut coedges {
				c.reversed = !c.reversed;
			}
		}
		let mut points = Vec::new();
		for c in coedges {
			let edge = &brep.edges[c.edge];
			let start = if c.reversed { edge.end } else { edge.start };
			points.push(BoundaryPoint {
				id: start as u32,
				position: brep.vertices[start].canonical(),
				edge: c.edge,
			});
			let inner = &samples[c.edge];
			points.extend((0..inner.len()).map(|i| {
				let i = if c.reversed { inner.len() - 1 - i } else { i };
				BoundaryPoint {
					id: ids.first[c.edge] + i as u32,
					position: inner[i],
					edge: c.edge,
				}
			}));
		}
		points
	};
	face.loops.iter().map(walk).collect()
}

fn assemble(brep: &Brep, options: &Options, samples: &[Vec<Vec3>], ids: &SampleIds, meshes: &[FaceMesh]) -> Result<WatertightMesh, Error> {
	let mut positions: Vec<_> = brep.vertices.iter().map(|v| v.canonical()).collect();
	positions.extend(samples.iter().flatten());
	debug_assert_eq!(positions.len(), ids.end as usize);
	let mut triangles = Vec::new();
	let mut faces = Vec::new();
	for (index, mesh) in meshes.iter().enumerate() {
		let offset = u32::try_from(positions.len()).map_err(|_| TopologyError::TooLarge)?;
		if u32::try_from(positions.len() + mesh.interior.len()).is_err() {
			return Err(TopologyError::TooLarge.into());
		}
		positions.extend(&mesh.interior);
		for t in &mesh.triangles {
			let mut t = t.map(|v| match v {
				FaceVertex::Boundary(i) => i,
				FaceVertex::Interior(i) => offset + i,
			});
			if brep.faces[index].reversed {
				t.swap(1, 2);
			}
			triangles.push(t);
			faces.push(index as u32);
		}
	}
	let result = WatertightMesh::new(Mesh { positions, triangles }, faces)?;
	if options.check_self_intersection
		&& let Some(pair) = result.mesh().self_intersections(1).first()
	{
		return Err(Error::SelfIntersection {
			faces: pair.map(|t| result.triangle_faces()[t as usize] as usize),
		});
	}
	Ok(result)
}
