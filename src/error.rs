use crate::{MeshReport, Vec3};
use std::fmt;

/// Why a tessellation was refused.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
	/// An option is out of range.
	InvalidOptions(&'static str),
	/// The topology of the B-rep is not a closed, oriented shell.
	Topology(TopologyError),
	/// An edge needs more segments than supported at this tolerance.
	EdgeTooFine {
		/// Edge index.
		edge: usize,
	},
	/// A face could not be triangulated.
	Face {
		/// Face index.
		face: usize,
		/// The reason.
		error: FaceError,
	},
	/// The mesh failed the final connectivity check.
	NotWatertight(Box<MeshReport>),
	/// The surface crosses or touches itself. Either the B-rep does so too, or
	/// parts of it are closer together than the tolerance can resolve.
	SelfIntersection {
		/// Faces of the first pair of triangles found.
		faces: [usize; 2],
	},
	/// A mesh to be repaired is unusable.
	InvalidMesh(&'static str),
	/// A mesh could not be repaired without changing its shape.
	/// [`remesh`](crate::remesh) can still rebuild it.
	Unrepaired(Unrepaired),
	/// The cells are so small that there would be too many.
	TooManyCells,
}

/// What stopped a repair.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Unrepaired {
	/// More than two triangles share an edge between these positions.
	NonManifoldEdge([Vec3; 2]),
	/// The surface has only one side, like a Möbius strip.
	OneSided,
	/// A hole starting at this position has more edges than allowed.
	LargeHole {
		/// A position on the rim.
		at: Vec3,
		/// Number of edges of the rim.
		edges: usize,
	},
	/// A hole starting at this position cannot be filled with its own vertices.
	Hole(Vec3),
	/// The surface crosses or touches itself near this position.
	SelfIntersection(Vec3),
	/// Nothing is left that encloses a volume.
	Empty,
}

/// An inconsistency in the topology of a B-rep.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum TopologyError {
	/// The B-rep has no faces.
	Empty,
	/// More than `u32::MAX` elements.
	TooLarge,
	/// A vertex is not finite or too large.
	InvalidVertex(usize),
	/// A vertex is not used by any edge.
	UnusedVertex(usize),
	/// An edge refers to a missing vertex.
	MissingVertex {
		/// Edge index.
		edge: usize,
	},
	/// A straight edge starts and ends at the same position.
	DegenerateLine(usize),
	/// The end of a curve is farther from its vertex than the input tolerance.
	CurveEndMismatch {
		/// Edge index.
		edge: usize,
		/// Measured distance.
		distance: f64,
	},
	/// An edge is not used exactly once in each direction.
	OpenEdge {
		/// Edge index.
		edge: usize,
		/// Uses along the edge.
		forward: usize,
		/// Uses against the edge.
		backward: usize,
	},
	/// A loop is empty, or a face on a surface that is not closed has no loops.
	EmptyLoop {
		/// Face index.
		face: usize,
	},
	/// A loop refers to a missing edge.
	MissingEdge {
		/// Face index.
		face: usize,
	},
	/// Consecutive edges of a loop do not meet.
	DisconnectedLoop {
		/// Face index.
		face: usize,
	},
	/// Two different straight edges connect the same two vertices.
	DuplicateLine {
		/// First edge index.
		first: usize,
		/// Second edge index.
		second: usize,
	},
}

/// Why a single face could not be triangulated.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum FaceError {
	/// A boundary point is farther from the surface than the input tolerance.
	BoundaryOffSurface {
		/// Edge index.
		edge: usize,
		/// Measured distance.
		distance: f64,
	},
	/// The boundary encloses no area in parameter space.
	Degenerate,
	/// Different boundary vertices coincide in parameter space.
	CoincidentVertices,
	/// Boundary loops cross or touch each other between vertices, and sampling
	/// the edges more finely did not help.
	IntersectingBoundary,
	/// The loops do not wind around a periodic surface consistently.
	InconsistentWinding,
	/// The face needs exactly one counter-clockwise outer loop.
	OuterLoopCount(usize),
	/// An inner loop does not lie inside the outer boundary.
	LoopOutside,
	/// Loops overlap, so some region is covered more or less than once.
	OverlappingLoops,
	/// No cut from one end of a periodic face to the other was found.
	NoCut,
	/// The interior could not be refined to the requested tolerance.
	RefinementLimit,
}

/// An invalid curve, surface or frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeometryError {
	/// Axes are zero, parallel or not finite.
	InvalidFrame,
	/// A radius is not a positive finite number, or the tube of a torus reaches its axis.
	InvalidRadius,
	/// The half angle of a cone does not lie strictly between 0 and π/2.
	InvalidAngle,
	/// The centre is not finite or too large.
	InvalidCenter,
	/// The parameter range is empty, not finite or outside the domain.
	InvalidRange,
	/// The number of knots, control points or weights does not match.
	InvalidNurbsSize,
	/// Knots are not finite and non-decreasing, or an inner knot disconnects the curve.
	InvalidKnots,
	/// A control point is not finite, or a weight is not positive.
	InvalidControlPoint,
}

impl fmt::Display for Error {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::InvalidOptions(what) => write!(f, "invalid options: {what}"),
			Self::Topology(e) => write!(f, "invalid topology: {e}"),
			Self::EdgeTooFine { edge } => write!(f, "edge {edge} needs too many segments at this tolerance"),
			Self::Face { face, error } => write!(f, "face {face}: {error}"),
			Self::NotWatertight(report) => write!(f, "the mesh is not watertight: {report:?}"),
			Self::InvalidMesh(what) => write!(f, "invalid mesh: {what}"),
			Self::Unrepaired(e) => write!(f, "the mesh could not be repaired: {e}"),
			Self::TooManyCells => write!(f, "the cells are too small for the size of the mesh"),
			Self::SelfIntersection { faces: [a, b] } => write!(f, "the mesh intersects itself between faces {a} and {b}"),
		}
	}
}

impl fmt::Display for Unrepaired {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let at = |f: &mut fmt::Formatter<'_>, what: &str, p: &Vec3| write!(f, "{what} near ({}, {}, {})", p.x, p.y, p.z);
		match self {
			Self::NonManifoldEdge([p, _]) => at(f, "more than two triangles share an edge", p),
			Self::OneSided => write!(f, "the surface has only one side"),
			Self::LargeHole { at: p, edges } => at(f, &format!("there is a hole with {edges} edges"), p),
			Self::Hole(p) => at(f, "there is a hole that cannot be filled", p),
			Self::SelfIntersection(p) => at(f, "the surface crosses or touches itself", p),
			Self::Empty => write!(f, "nothing encloses a volume"),
		}
	}
}

impl fmt::Display for TopologyError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Empty => write!(f, "there are no faces"),
			Self::TooLarge => write!(f, "there are too many elements"),
			Self::InvalidVertex(v) => write!(f, "vertex {v} is not finite or too large"),
			Self::UnusedVertex(v) => write!(f, "vertex {v} is not used"),
			Self::MissingVertex { edge } => write!(f, "edge {edge} refers to a missing vertex"),
			Self::DegenerateLine(edge) => write!(f, "straight edge {edge} has no length"),
			Self::CurveEndMismatch { edge, distance } => write!(f, "the curve of edge {edge} ends {distance:e} away from its vertex"),
			Self::OpenEdge { edge, forward, backward } => {
				write!(
					f,
					"edge {edge} is used {forward} times forward and {backward} times backward instead of once each"
				)
			}
			Self::EmptyLoop { face } => write!(f, "face {face} has an empty boundary"),
			Self::MissingEdge { face } => write!(f, "face {face} refers to a missing edge"),
			Self::DisconnectedLoop { face } => write!(f, "a loop of face {face} is not connected"),
			Self::DuplicateLine { first, second } => write!(f, "straight edges {first} and {second} connect the same vertices"),
		}
	}
}

impl fmt::Display for FaceError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::BoundaryOffSurface { edge, distance } => write!(f, "edge {edge} is {distance:e} away from the surface"),
			Self::Degenerate => write!(f, "the boundary encloses no area"),
			Self::CoincidentVertices => write!(f, "different boundary vertices coincide"),
			Self::IntersectingBoundary => write!(f, "the boundary intersects itself"),
			Self::InconsistentWinding => write!(f, "the loops wind around the surface inconsistently"),
			Self::OuterLoopCount(n) => write!(f, "there are {n} outer loops instead of one"),
			Self::LoopOutside => write!(f, "an inner loop lies outside the outer boundary"),
			Self::OverlappingLoops => write!(f, "loops overlap"),
			Self::NoCut => write!(f, "the periodic face could not be cut open"),
			Self::RefinementLimit => write!(f, "the interior could not be refined to the tolerance"),
		}
	}
}

impl fmt::Display for GeometryError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(match self {
			Self::InvalidFrame => "invalid frame axes",
			Self::InvalidRadius => "radii must be positive and finite, and a torus must not reach its axis",
			Self::InvalidAngle => "the half angle must lie between 0 and π/2",
			Self::InvalidCenter => "invalid centre",
			Self::InvalidRange => "invalid parameter range",
			Self::InvalidNurbsSize => "mismatched numbers of knots, control points or weights",
			Self::InvalidKnots => "invalid knot vector",
			Self::InvalidControlPoint => "invalid control point or weight",
		})
	}
}

impl std::error::Error for Error {}
impl std::error::Error for TopologyError {}
impl std::error::Error for Unrepaired {}
impl std::error::Error for FaceError {}
impl std::error::Error for GeometryError {}

impl From<Unrepaired> for Error {
	fn from(e: Unrepaired) -> Self {
		Self::Unrepaired(e)
	}
}

impl From<TopologyError> for Error {
	fn from(e: TopologyError) -> Self {
		Self::Topology(e)
	}
}
