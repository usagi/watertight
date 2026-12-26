//! Deterministic watertight tessellation of boundary representations.
//!
//! Every edge is sampled exactly once, before any face is triangulated. Faces
//! then use those samples as fixed constraints and refer to them by index, so
//! neighbouring faces share the very same vertices and no welding is needed.
//!
//! [`tessellate`] starts from a B-rep. [`repair`] and [`remesh`] start from triangles.
//! [`simplify`] reduces the number of triangles of any result, and [`simplify_open`] that
//! of open surfaces such as clothes. [`simplify_skinned`] is for those that bones move. [`locate`] carries texture
//! coordinates, weights of bones and the like over to it.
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
mod locate;
mod lookup;
mod math;
mod mesh;
mod nurbs;
mod parallel;
mod periodic;
mod planar;
mod remesh;
mod repair;
mod revolved;
mod shape;
mod simplify;
mod sphere;
mod surface;
mod tessellate;
mod torus;
mod unroll;
mod winding;

pub use brep::{Brep, Coedge, Edge, Face};
pub use curve::{Arc, Curve, NurbsCurve};
pub use error::{Error, FaceError, GeometryError, TopologyError, Unrepaired};
pub use locate::{Place, Places, locate};
pub use math::{Frame, Vec3};
pub use mesh::{Mesh, MeshReport, WatertightMesh};
pub use nurbs::NurbsSurface;
pub use remesh::{RemeshOptions, remesh};
pub use repair::{Changes, RepairOptions, Repaired, repair};
pub use simplify::{Bones, Reduced, SimplifyOptions, simplify, simplify_open, simplify_skinned};
pub use surface::{Cone, Cylinder, Plane, Sphere, Surface, Torus};
pub use tessellate::{Options, tessellate};
