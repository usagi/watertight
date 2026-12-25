use crate::curve::project;
use crate::{Curve, Surface, TopologyError, Vec3};

/// A closed solid, bounded by faces that share edges and vertices by index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Brep {
	/// Vertex positions.
	pub vertices: Vec<Vec3>,
	/// Edges between vertices.
	pub edges: Vec<Edge>,
	/// Faces bounded by loops of edges.
	pub faces: Vec<Face>,
}

/// A curve between two vertices. Both may be the same vertex for closed curves.
#[derive(Clone, Debug, PartialEq)]
pub struct Edge {
	/// Index of the start vertex.
	pub start: usize,
	/// Index of the end vertex.
	pub end: usize,
	/// Geometry from start to end.
	pub curve: Curve,
}

/// A trimmed region of a surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
	/// The surface that carries the face.
	pub surface: Surface,
	/// Whether the outward normal of the solid is opposite to the surface normal.
	pub reversed: bool,
	/// Boundary loops. Seen against the outward normal, the face lies to the left.
	/// A whole closed surface needs no loops.
	pub loops: Vec<Vec<Coedge>>,
}

/// One directed use of an edge in a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coedge {
	/// Index of the edge.
	pub edge: usize,
	/// Whether the loop runs against the direction of the edge.
	pub reversed: bool,
}

impl Brep {
	pub(crate) fn validate(&self, tolerance: f64) -> Result<(), TopologyError> {
		if self.faces.is_empty() {
			return Err(TopologyError::Empty);
		}
		if [self.vertices.len(), self.edges.len(), self.faces.len()]
			.iter()
			.any(|&n| n >= u32::MAX as usize)
		{
			return Err(TopologyError::TooLarge);
		}
		if let Some(v) = self.vertices.iter().position(|v| !v.is_valid()) {
			return Err(TopologyError::InvalidVertex(v));
		}
		self.validate_edges(tolerance)?;
		self.validate_loops()
	}

	fn validate_edges(&self, tolerance: f64) -> Result<(), TopologyError> {
		let mut used = vec![false; self.vertices.len()];
		for (index, edge) in self.edges.iter().enumerate() {
			let (Some(&start), Some(&end)) = (self.vertices.get(edge.start), self.vertices.get(edge.end)) else {
				return Err(TopologyError::MissingVertex { edge: index });
			};
			used[edge.start] = true;
			used[edge.end] = true;
			let ends = match &edge.curve {
				Curve::Line if start == end => return Err(TopologyError::DegenerateLine(index)),
				Curve::Line => continue,
				Curve::Arc(arc) => [arc.point(0.0), arc.point(1.0)],
				Curve::Nurbs(curve) => {
					let segments = curve.bezier_segments();
					let (first, last) = (&segments[0], &segments[segments.len() - 1]);
					[project(first[0]), project(last[last.len() - 1])]
				}
			};
			let distance = (ends[0] - start).length().max((ends[1] - end).length());
			if distance.is_nan() || distance > tolerance {
				return Err(TopologyError::CurveEndMismatch { edge: index, distance });
			}
		}
		used.iter().position(|u| !u).map_or(Ok(()), |v| Err(TopologyError::UnusedVertex(v)))
	}

	fn validate_loops(&self) -> Result<(), TopologyError> {
		let mut uses = vec![[0_usize; 2]; self.edges.len()];
		for (face, f) in self.faces.iter().enumerate() {
			if (f.loops.is_empty() && !matches!(f.surface, Surface::Sphere(_) | Surface::Torus(_) | Surface::Nurbs(_)))
				|| f.loops.iter().any(Vec::is_empty)
			{
				return Err(TopologyError::EmptyLoop { face });
			}
			for l in &f.loops {
				if l.iter().any(|c| c.edge >= self.edges.len()) {
					return Err(TopologyError::MissingEdge { face });
				}
				for (i, c) in l.iter().enumerate() {
					uses[c.edge][usize::from(c.reversed)] += 1;
					if self.ends(*c).1 != self.ends(l[(i + 1) % l.len()]).0 {
						return Err(TopologyError::DisconnectedLoop { face });
					}
				}
			}
		}
		match uses.iter().position(|u| *u != [1, 1]) {
			Some(edge) => Err(TopologyError::OpenEdge {
				edge,
				forward: uses[edge][0],
				backward: uses[edge][1],
			}),
			None => Ok(()),
		}
	}

	fn ends(&self, c: Coedge) -> (usize, usize) {
		let e = &self.edges[c.edge];
		if c.reversed { (e.end, e.start) } else { (e.start, e.end) }
	}
}
