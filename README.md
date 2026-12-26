# watertight

Deterministic, watertight triangle meshes in pure Rust: tessellation of boundary representations (B-rep), and repair of broken meshes.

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

## Repairing meshes

Triangle meshes from other sources can be made watertight in two ways:

| | `repair` | `remesh` |
| --- | --- | --- |
| Shape | Kept, except where something is wrong | Rebuilt from small cells |
| Handles | Unshared vertices, narrow gaps, holes, flipped, doubled and empty triangles | Anything, including crossing parts and large holes |
| Can fail | Yes, with the kind and the place of the defect | Only if nothing encloses a volume, or the cells are too small |
| Loses | Details smaller than the tolerance | Some corners, by up to about half a cell, and most details smaller than a cell |

```rust,ignore
let fixed = watertight::repair(&mesh, &watertight::RepairOptions::new(1e-6))?;
println!("{:?}", fixed.changes); // everything that was changed
let rebuilt = watertight::remesh(&mesh, &watertight::RemeshOptions::new(0.05))?;
```

Triangles that share edges are made to agree about which side is the outside. For `remesh`, separate patches that face the wrong way count as holes.

Cloth, ribbons and paper are often modelled as sheets that enclose nothing. `remesh` drops them, unless they get a thickness. Sleeves and skirts then stay hollow, unless a larger `opening` lets them be filled:

```rust,ignore
let options = watertight::RemeshOptions { thickness: 0.01, ..watertight::RemeshOptions::new(0.05) };
let clothed = watertight::remesh(&mesh, &options)?;
```

Repairs are never silent: `repair` returns a list of its changes, and an unchanged mesh keeps its exact values.

## Fewer triangles

`simplify` removes triangles that the shape does not need. That is most useful after `remesh`, which covers even flat sides with small triangles:

```rust,ignore
let simpler = watertight::simplify(&rebuilt, &watertight::SimplifyOptions::new(0.001))?;
```

No point of either surface is farther from the other one than the tolerance. The result stays closed, keeps its topology, and does not start to touch itself, even where walls are thinner than the tolerance. The remaining vertices keep their exact positions.

### Clothes and avatars

`simplify_open` does the same for surfaces that need not be closed, without rebuilding them first:

```rust,ignore
// A difference of 1 is as much as may be tolerated: here, 4 pixels of a texture with 2048.
let uvs: Vec<[f64; 2]> = uvs.iter().map(|uv| uv.map(|x| x * 2048.0 / 4.0)).collect();
let reduced = watertight::simplify_open(&mesh, &materials, &uvs, &watertight::SimplifyOptions::new(0.002))?;
```

The remaining triangles refer to the original vertices, so their texture coordinates, normals, bones and blend shapes stay valid. Borders, seams and the borders between materials are kept within the tolerance, and seams do not open. Layers of cloth do not start to cross each other, but the check only knows the pose of the mesh.

If bones move the mesh, use `simplify_skinned`. Otherwise, elbows and knees can lose the vertices they need for bending:

```rust,ignore
// For each vertex, the numbers of its bones and their weights.
let bones = watertight::Bones { weights: &weights, tolerance: 0.2 };
let reduced = watertight::simplify_skinned(&mesh, &materials, &uvs, &bones, &watertight::SimplifyOptions::new(0.002))?;
```

Corners where several seams meet stay, so textures in many small pieces limit how much can go.

## Texture coordinates, bones and blend shapes

`repair`, `remesh` and `simplify` only know about positions. `locate` finds where a new mesh lies on the original, so that everything else can be carried over:

```rust,ignore
let places = watertight::locate(simpler.mesh(), &original)?;
// Three corners for each triangle, always on the same side of a seam.
let place = places.corners[triangle][corner];
let uv = place.blend(original.triangles[place.triangle as usize].map(|v| uvs[v as usize]));
// One place for each vertex, for what has no seams.
let place = places.vertices[vertex];
let bones = place.blend_bones(original.triangles[place.triangle as usize].map(|v| &bones[v as usize][..]), 4);
```

Seams are where triangles of the original meet without sharing vertices, as in glTF files. Triangles of the new mesh that lie across a seam stretch the rim of one side, so that is best kept to small ones. Where `remesh` closed a hole, there is no original, and the values are those of the rim.

## What is guaranteed

- **Closed topology:** every mesh edge is used by exactly two triangles, in opposite directions. Otherwise you get an error, never a partial or silently repaired mesh.
- **No self-intersection:** no two triangles touch outside their shared vertices and edges. The test uses exact arithmetic. It is on by default and can be turned off with `Options::check_self_intersection`.
- **Reproducible bits:** the same crate version, input and options give the same output on every supported platform. CI compares fingerprints. Large meshes are processed on several threads where available, which does not change the output either. 32-bit x86 without SSE2 is not supported.

## What is not

- Walls and gaps thinner than the tolerance can collapse or cross. Such results are refused, not repaired; use a finer tolerance.
- The self-intersection check is fast for compact triangles, but takes quadratic time for thousands of long, tilted slivers, as on a slender cylinder at an extreme tolerance.
- `tessellate` refuses open shells, non-manifold solids and inconsistent input; it does not repair them.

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
