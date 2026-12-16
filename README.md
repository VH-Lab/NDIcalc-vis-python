# NDIcalc-vis-python

Python port of [NDIcalc-vis-matlab](https://github.com/VH-Lab/NDIcalc-vis-matlab):
NDI calculators and viewers for vision research, for use with
[NDI-python](https://github.com/Waltham-Data-Science/NDI-python).

MATLAB is the source of truth; this repository follows it. The Python package
is named `vis`, like the MATLAB package `+vis`, so `vis.oridir.cellmap.fitTable`
is the same call in both languages.

`vis` is a namespace package: `src/vis/` has no `__init__.py`, on purpose.
Python then merges every installed `vis/` folder, so another repository can
add its own `vis.something` beside this one, as MATLAB packages allow. Import
the subpackage you want (`import vis.oridir.cellmap`).

## What is here

So far, one package: **`vis.oridir.cellmap`**, the viewers and table readers for
orientation / direction selectivity in a two-photon imaging field.

| Function | What it does |
|---|---|
| `fitTable(S)` | every orientation / direction fit of a session, one row per fit |
| `tuningCurveEpochs(S)` | the recording each tuning curve comes from |
| `epochConditions(S)` | which recordings were made before / after artificial visual stimulation |
| `fieldChoices(S)` | the imaging fields (probe and recording) that have fits |
| `fieldData(S, Epoch=...)` | the fits of one field, with the position of each cell |
| `plotField(S, Epoch=...)` | the field image with a bar at each cell's preferred orientation and an arrow for direction-selective cells |
| `plotSymbols`, `drawBarsAndArrows`, `angleColors` | the drawing underneath `plotField` |
| `cumulativeHistogram(ax, values, names)` | cumulative histograms of groups of values |

These read documents and draw. None of them computes or stores a result: the
fits are computed elsewhere (by the NDI calculators, or imported with a
dataset) and are read here as stored. Angles are as stored; for the dataset of
Li et al. (2008) they are compass degrees relative to the animal (0 is up).

The calculators themselves (`ndi.calc.vis.*`) are not ported yet.

## Install

```bash
pip install "ndicalc-vis @ https://github.com/VH-Lab/NDIcalc-vis-python/archive/refs/heads/main.zip"
```

This installs NDI-python as well.

## Example

```python
import ndi.fun.dataset
import vis.oridir.cellmap as cellmap

sessions = ndi.fun.dataset.sessions(D)      # D is an ndi dataset
S = sessions[0]

conditions = cellmap.epochConditions(S)     # before / after training, per recording
fields, probes = cellmap.fieldChoices(S)    # recordings that have fits

fig, cells, image = cellmap.plotField(S, Epoch="t00004")
```

## Differences from MATLAB

- MATLAB tables are pandas DataFrames with the same column names.
- MATLAB name/value options are keyword arguments with the same names
  (`Epoch=`, `PThreshold=`, ...).
- `probeIndex` counts from 0, because it indexes a Python list of probes.
- `chooseField` (and so `fieldData` and `plotField`) raises an error that lists
  the fields when the options do not single one out. MATLAB shows a dialog.
- Figures are matplotlib figures. The depth color map is `viridis`
  (MATLAB: `parula`).

Each function's entry in
`src/vis/oridir/cellmap/ndicalc_vis_matlab_python_bridge.yaml` records the MATLAB
commit it was ported from and any difference.

## Development

```bash
pip install -e ".[dev]"
black src tests && ruff check src tests && pytest
```

See [AGENTS.md](AGENTS.md).
