//! Deterministic watertight tessellation of boundary representations.
//!
//! Every edge is sampled exactly once, before any face is triangulated. Faces
//! then use those samples as fixed constraints and refer to them by index, so
//! neighbouring faces share the very same vertices and no welding is needed.
//!
//! The same crate version, input and options give bit-identical output on every
//! supported platform. 32-bit x86 without SSE2 is not supported.
//!
//! A [`WatertightMesh`] is only ever constructed after its connectivity has been
//! checked: every edge is used by exactly two triangles, in opposite directions.
//! Unless [`Options::check_self_intersection`] is turned off, no two triangles touch
//! outside their shared vertices and edges either. That test is exact.

mod brep;
mod curve;
mod edge;
mod error;
mod face;
mod freeform;
mod intersect;
mod math;
mod mesh;
mod nurbs;
mod periodic;
mod planar;
mod revolved;
mod sphere;
mod surface;
mod tessellate;
mod torus;
mod unroll;

pub use brep::{Brep, Coedge, Edge, Face};
pub use curve::{Arc, Curve, NurbsCurve};
pub use error::{Error, FaceError, GeometryError, TopologyError};
pub use math::{Frame, Vec3};
pub use mesh::{Mesh, MeshReport, WatertightMesh};
pub use nurbs::NurbsSurface;
pub use surface::{Cone, Cylinder, Plane, Sphere, Surface, Torus};
pub use tessellate::{Options, tessellate};
