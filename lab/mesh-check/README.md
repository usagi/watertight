# mesh-check

Repairs and rebuilds real triangle meshes (STL) and prints one line for each file.
This is a development tool and not part of the published crate.

```sh
sh run.sh DIRECTORY > results.tsv
```

The columns are the file, its number of triangles, and the results of `repair`,
of `remesh`, and of `simplify` after `remesh`. "closed but crossing" means that `repair` closes the mesh, but that the
result still crosses or touches itself.

| Variable | Meaning | Default |
|---|---|---|
| `TOLERANCE` | tolerance of `repair` as a part of the size of the mesh | 0.000001 |
| `CELL` | cell size of `remesh` as a part of the size of the mesh | 0.01 |
| `SIMPLIFY` | tolerance of `simplify` as a part of the size of the mesh | 0.0001 |
| `OUT` | directory for the results as OBJ files | none |
| `JOBS`, `LIMIT` | parallel processes, seconds for each file | 12, 60 |
