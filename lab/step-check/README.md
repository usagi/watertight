# step-check

Runs `watertight` on real STEP files. This is a test tool, not part of the published crate, and not a general STEP importer.

```sh
sh run.sh DIRECTORY > results.tsv
```

Every line names the file, the solid, the result and some details. `RELATIVE_TOLERANCE` (default `0.001`, times the size of the solid) and `DEGREES` (default 20) set the accuracy; `LIMIT` is the time limit per file in seconds. Call the program itself with `--obj DIRECTORY FILE...` to look at the meshes.

It reads `MANIFOLD_SOLID_BREP` and `BREP_WITH_VOIDS`. Lengths stay in the units of the file, and assemblies are not placed. Swept surfaces and tori that cross their axis are converted to NURBS. Anything else that cannot be converted is reported as `unsupported`.

Edges may be off their surfaces by a ten-thousandth of the size of the solid, or by the uncertainty the file states if that is more.

STEP files are not kept in this repository. Put them into `.local/`, which Git ignores.
