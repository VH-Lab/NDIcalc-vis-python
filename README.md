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

### Calculators

They run on an NDI session and add their results to its database.

| Calculator | What it does |
|---|---|
| `ndi.calc.vis.oridir_tuning(S)` | orientation and direction tuning: vector index values and a double Gaussian fit |
| `ndi.calc.vis.contrast_tuning(S)` | fits Naka-Rushton functions to responses to contrast |
| `ndi.calc.vis.contrast_sensitivity(S)` | contrast sensitivity at each spatial frequency, from the contrast tuning there |
| `ndi.calc.vis.spatial_frequency_tuning(S)` | fits spatial frequency tuning, and its preferred value and half-height points |
| `ndi.calc.vis.temporal_frequency_tuning(S)` | the same for temporal frequency |
| `ndi.calc.vis.speed_tuning(S)` | fits the speed tuning model of Priebe et al. (2006) to responses to spatial and temporal frequency |
| `ndi.calc.vis.speed_tuning_bootstrap(S)` | bootstraps that fit, and classifies cells as separable or speed tuned |
| `ndi.calc.vis.hartley(S, pixels_per_cm=...)` | receptive fields by reverse correlation with Hartley stimuli |

```python
from ndi.app.appdoc import DocExistsAction
from ndi.calc.vis import speed_tuning

calc = speed_tuning(S)
docs = calc.run(DocExistsAction.REPLACE)
calc.plot(docs[0])
```

`hartley` needs the scale of the stimulus monitor, which is not stored with the
stimulus. It warns if it finds Hartley stimuli but cannot match any of them in
time to the cell.

The functions under these calculators are in `vis.oridir`, `vis.contrast`,
`vis.frequency`, `vis.speed` and `vis.revcorr`. Most of them come from
vhlab-toolbox-python (`vlt`).

### Viewers and helpers

| Package | What it has |
|---|---|
| `ndi.viz` | tables and plots of tuning curves and fits across the cells of a session |
| `ndi.calc.paperFigures` | the tables and diagrams of a published dataset |
| `ndi.calc.vis.test` | compares two documents of a calculator, for its self-tests |
| `ndi.fun.spiketrains`, `ndi.fun.labelPlottedLine`, `ndi.test` | small helpers |

These are added to the packages of NDI-python, as MATLAB merges `+ndi` folders.
That needs an NDI-python of January 2027 or later.

### `vis.oridir.cellmap`

The viewers and table readers for orientation / direction selectivity in a
two-photon imaging field.

| Function | What it does |
|---|---|
| `fitTable(S)` | every orientation / direction fit of a session, one row per fit |
| `tuningCurveEpochs(S)` | the recording each tuning curve comes from |
| `epochConditions(S)` | which recordings were made before / after artificial visual stimulation |
| `fieldChoices(S)` | the imaging fields (probe and recording) that have fits |
| `fieldData(S, Epoch=...)` | the fits of one field, with the position of each cell |
| `plotField(S, Epoch=...)` | the field image with a bar at each cell's preferred orientation and an arrow for direction-selective cells |
| `plotSymbols`, `drawBarsAndArrows`, `angleColors` | the drawing underneath `plotField` |
| `bootstrapTable(S)` | the bootstrapped orientation / direction fits of a session, one row per cell and recording |
| `cumulativeHistogram(ax, values, names)` | cumulative histograms of groups of values |

These read documents and draw. None of them computes or stores a result: the
fits are computed elsewhere (by the NDI calculators, or imported with a
dataset) and are read here as stored. Angles are as stored; for the dataset of
Li et al. (2008) they are compass degrees relative to the animal (0 is up).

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

Each package has a file `ndicalc_vis_matlab_python_bridge.yaml` beside its code. It
records the MATLAB commit each function was ported from and any difference.

## Development

```bash
pip install -e ".[dev]"
black src tests && ruff check src tests && pytest
```

See [AGENTS.md](AGENTS.md).
