# Instructions for AI agents

## What this repository is

NDIcalc-vis-python is the Python port of
[NDIcalc-vis-matlab](https://github.com/VH-Lab/NDIcalc-vis-matlab). MATLAB is
the source of truth: it defines the logic, the package layout and the names.
When Python style and MATLAB symmetry disagree, symmetry wins.

It sits on top of [NDI-python](https://github.com/Waltham-Data-Science/NDI-python)
and follows that repository's porting rules
(`docs/developer_notes/PYTHON_PORTING_GUIDE.md` and
`ndi_xlang_principles.md` there). Read them before porting. In short:

- **Names match MATLAB exactly.** `fitTable`, not `fit_table`. The MATLAB
  package `+vis/+oridir/+cellmap` is the Python package `vis.oridir.cellmap`.
- **`src/vis/` has no `__init__.py`, and must not get one.** `vis` is a
  namespace package, so that other repositories can add to it, as in MATLAB.
  Every package below it (`vis/oridir/`, ...) has an `__init__.py` as usual.
- **Name/value options keep their MATLAB names** as keyword-only arguments
  (`Epoch=`, `PThreshold=`).
- **Tables are pandas DataFrames** with MATLAB's variable names as columns.
- **Counting:** things a scientist counts (epochs, channels) count from 1 in
  both languages. An index into a Python list or array counts from 0
  (`probeIndex`). Say which in the docstring.
- **Angles** are read as stored and never converted silently.
- **Use NDI-python; do not reimplement it.** Documents, queries, sessions and
  the `ndi.fun` helpers come from `ndi`. If something is missing or wrong
  there, fix it there.
- **Viewers are not calculators.** A plotting or table function reads
  documents and draws. It does not compute a result that should be stored, and
  it does not write to the database.

## The bridge file

Each package has an `ndicalc_vis_matlab_python_bridge.yaml` with one entry per
MATLAB function of that package:

- `matlab_path` and `matlab_last_sync_hash`: the file and the **commit** of
  NDIcalc-vis-matlab it was examined against
  (`git log -1 --format=%h -- <file>`).
- `python_path` for a ported function, or `status: porting_deferred` /
  `matlab_only` with a `decision_log` saying why.
- `decision_log`: every deliberate difference from MATLAB.

When you port or change a function, update its entry in the same commit and
tell the user what changed in the contract.

`tests/test_bridge.py` checks that every entry that names a `python_path`
resolves to a real function. It does not compare against a MATLAB checkout
yet.

## Before pushing

```bash
black src tests && ruff check src tests && pytest
```

Tests build their own small NDI session (`tests/conftest.py`). They do not
download data.
