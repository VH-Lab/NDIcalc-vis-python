# Symmetry tests

A symmetry test shows that each language reads what the other wrote, and gets
the same numbers from it. The framework is NDI's; read it in NDI-python,
`docs/developer_notes/symmetry_tests.md`. Only what is local is written here.

## Layout

| | Python (this repository) | MATLAB (NDIcalc-vis-matlab) |
|---|---|---|
| make | `tests/symmetry/make_artifacts/<namespace>/test_<name>.py` | `tests/+vis/+symmetry/+makeArtifacts/+<namespace>/<name>.m` |
| read | `tests/symmetry/read_artifacts/<namespace>/test_<name>.py` | `tests/+vis/+symmetry/+readArtifacts/+<namespace>/<name>.m` |
| shared case | `tests/symmetry/<namespace>/cases.py` | `tests/+vis/+symmetry/+<namespace>/` |

Artifacts go to
`<tempdir>/NDI/symmetryTest/{pythonArtifacts,matlabArtifacts}/<namespace>/<className>/<testName>/`.

**The shared case exists twice, once per language, and the two must describe
the same thing.** Change them together, in pull requests on branches of the
same name; the workflow pairs the branches.

## The cellmap case

Namespace `cellmap`, class `fieldTables`. Both languages build the same small
session: a two-photon movie ingested in blosc-zstd segments (the raw files
are then deleted, so frames can only come from the ingested documents, as in
a dataset downloaded from NDI Cloud), four cells with positions, and fits for
a recording before and after artificial visual stimulation. The maker writes
the session and `expected.json`: the tables its own `vis.oridir.cellmap`
functions read from it. The reader opens the session, computes the tables
with its own functions and compares.

Compared: `fitTable`, `epochConditions`, `fieldChoices`, `fieldData` in each
coordinate system, which cells `plotSymbols` draws and gives arrows,
`ndi.fun.data.meanImage`, a frame read through the probe, and `angleColors`.

Rows are ordered by epoch and cell name, and cells are identified by name, so
nothing depends on document ids, on database order, or on counting from 0 or
1.

## Running

```bash
pytest tests/symmetry/make_artifacts/
pytest tests/symmetry/read_artifacts/      # skips a language that made nothing
```

They are left out of the plain `pytest` run (`--ignore=tests/symmetry` in
`pyproject.toml`): they write to the temp directory, and half of them need
MATLAB to have run first.

The whole cycle runs in `.github/workflows/test-symmetry.yml`, where a read
test that finds no artifact fails (`NDICALC_VIS_SYMMETRY_STRICT`). That
workflow needs a MATLAB license; see the note at its top.
