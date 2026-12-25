# watertight

Deterministic, watertight tessellation of boundary representations (B-rep) in pure Rust.

> **Status:** early release. It favours correctness over speed, and the API may change between 0.x versions.

`watertight` turns a solid made of faces, edges and vertices into a closed triangle mesh. It does not read files: STEP, IFC, DWG and other importers build a `Brep` in memory and pass it in.

## Install

```sh
cargo add watertight
```

## How it works

1. Every edge is sampled once, before any face is touched.
2. Every face is triangulated with those samples as fixed constraints, referred to by index. Neighbouring faces share the same vertices, so nothing has to be welded.
3. The connectivity of the result is checked. A `WatertightMesh` cannot be constructed any other way.

```rust,ignore
let mesh = watertight::tessellate(&brep, &watertight::Options::new(0.01))?;
assert!(mesh.report().is_watertight());
```

## What is guaranteed

- **Closed topology:** every mesh edge is used by exactly two triangles, in opposite directions. Otherwise you get an error, never a partial or silently repaired mesh.
- **No self-intersection:** no two triangles touch outside their shared vertices and edges. The test uses exact arithmetic. It is on by default and can be turned off with `Options::check_self_intersection`.
- **Reproducible bits:** the same crate version, input and options give the same output on every supported platform. CI compares fingerprints. 32-bit x86 without SSE2 is not supported.

## What is not

- Walls and gaps thinner than the tolerance can collapse or cross. Such results are refused, not repaired; use a finer tolerance.
- The self-intersection check is fast for compact triangles, but takes quadratic time for thousands of long, tilted slivers, as on a slender cylinder at an extreme tolerance.
- Open shells, non-manifold solids and inconsistent input are refused, not repaired.

## Supported geometry

| Curves | Surfaces |
| --- | --- |
| Line, circular arc, NURBS | Plane, circular cylinder, circular cone, sphere, torus, NURBS |

The tip of a cone, the poles of a sphere and the periods of a torus need no vertices, loops or seams, but may have them. A face without loops covers a whole closed surface.

A torus must not reach its own axis. A torus face without a seam or a boundary around it is refused if its holes leave no straight line free in either direction.

NURBS surfaces may be closed in one or both directions, may shrink to a point along a side, and may have creases.

## Example

```sh
cargo run --release --example export_obj -- pockets 0.01 > pockets.obj
```

## Checked against real files

[`lab/step-check`](https://github.com/usagi/watertight/tree/main/lab/step-check) tessellates the solids of STEP files and reports the result for each. It is a test tool, not part of the crate.

## License

[MIT](LICENSE)
