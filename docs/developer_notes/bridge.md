# The MATLAB / Python bridge in this repository

NDIcalc-vis-python mirrors NDIcalc-vis-matlab. The bridge is the written
record of that correspondence, and CI checks it against a checkout of the
MATLAB repository.

## Where the rules are

**The rules are NDI-python's, and they are not repeated here.** Read them in
NDI-python, in `docs/developer_notes/ndi_matlab_python_bridge.yaml`:

- the section on **field rules**: what an entry holds;
- the section on the **status vocabulary**: the only legal values of `status`
  and what each claims;
- the section on **drift**: when an entry is out of date and what clears it.
  That section says it is one rule for NDI-python, NDR-python and DID-python;
  this repository follows it too;
- the section on **MATLAB on a branch**: `matlab_branch`, for a port of
  something that has not reached MATLAB's main branch.

They are cited by name, not by number, because the numbering is NDI-python's
to change. If a rule there and a sentence here disagree, the rule there wins
and this file has a bug.

## What is local to this repository

Only what NDI-python's text cannot say for us:

| | Here |
|---|---|
| Bridge file name | `ndicalc_vis_matlab_python_bridge.yaml`, one per Python package directory |
| MATLAB tree | two roots at the top of NDIcalc-vis-matlab: `+vis` and `+ndi`. A `matlab_path` is written from the repository root, e.g. `+vis/+oridir/+cellmap/fitTable.m` |
| Python tree | `src/`, mirroring the MATLAB packages without the `+`: `src/vis/oridir/cellmap/` |
| A ported entry | has a `python_path` and no `status`, as in NDI-python |
| An unported entry | has a `status` from NDI-python's vocabulary and a `decision_log` |
| Packages nobody has started | have a bridge file too, in the mirrored directory (`src/vis/speed/`, `src/ndi/calc/vis/`, ...), with every function recorded as not ported. Such a directory holds only that file until the first port; `src/ndi/` in particular is not a Python package here and is not installed |
| Environment variables | `NDICALC_VIS_MATLAB_PATH`: the NDIcalc-vis-matlab checkout (default: a sibling directory `NDIcalc-vis-matlab`). `NDICALC_VIS_BRIDGE_CHECK_STRICT`: set by CI; a check that cannot run then fails instead of skipping |

## What CI checks

`tests/test_matlab_bridge_completeness.py`, against a full-history checkout of
NDIcalc-vis-matlab:

1. **Every MATLAB package has a bridge file**, and every bridge file has a
   MATLAB package.
2. **Every function of a bridged package has an entry**, and no entry names a
   MATLAB file that is not there.
3. **Every recorded hash is a commit** of NDIcalc-vis-matlab (not a blob, not
   a typo).
4. **Nothing has drifted**: MATLAB has no commit touching an entry's file
   after the commit the entry records.

`tests/test_bridge.py` needs no MATLAB checkout: every `python_path` resolves
to an exported function, and every exported function has an entry.

Run them locally with:

```bash
git clone https://github.com/VH-Lab/NDIcalc-vis-matlab ../NDIcalc-vis-matlab
NDICALC_VIS_BRIDGE_CHECK_STRICT=1 pytest tests/test_matlab_bridge_completeness.py tests/test_bridge.py
```

A shallow clone will not do: the drift check walks history.

## Functions that vhlab-toolbox already has

Many functions of `+vis` are copies of functions of vhlab-toolbox-matlab
(`vlt.neuro.vision.oridir.*`, `vlt.neuro.vision.contrast.*`, ...). Their
entries say so, and say whether vhlab-toolbox-python has the function yet.
**Do not write such a function a second time here.** Port it in
vhlab-toolbox-python, where it belongs, and re-export it from this package.
Where the `+vis` copy has since been changed, the entry says that too, and the
difference has to be ported.

## When the drift check fails

MATLAB changed a file after the commit its entry records. Read the diff:

```bash
git -C ../NDIcalc-vis-matlab diff <matlab_last_sync_hash>..HEAD -- <matlab_path>
```

Then port the change and record the new commit; or, if nothing on the Python
side has to follow, record the new commit and say so in the `decision_log`.
Do not bump a hash without reading the diff: the hash is a claim that someone
did.

## Not here yet

Symmetry tests (each language reads what the other wrote), as described in
NDI-python's `docs/developer_notes/symmetry_tests.md`. They need a MATLAB half
in NDIcalc-vis-matlab.
