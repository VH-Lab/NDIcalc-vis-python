"""The bridge file and the code agree.

Every entry of an ``ndicalc_vis_matlab_python_bridge.yaml`` either names a
``python_path`` that holds a function of that name, exported from its package,
or carries a ``status`` and a ``decision_log`` saying why it is not ported.
This does not compare against a checkout of NDIcalc-vis-matlab.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

SRC = Path(__file__).resolve().parent.parent / "src"
BRIDGES = sorted(SRC.rglob("ndicalc_vis_matlab_python_bridge.yaml"))
NOT_PORTED = {"porting_deferred", "matlab_only", "retired"}


def _entries():
    for bridge in BRIDGES:
        package = ".".join(bridge.parent.relative_to(SRC).parts)
        for entry in yaml.safe_load(bridge.read_text())["functions"]:
            yield pytest.param(package, entry, id=f"{package}.{entry['name']}")


def test_there_is_a_bridge_file():
    assert BRIDGES, "no ndicalc_vis_matlab_python_bridge.yaml found under src/"


@pytest.mark.parametrize(("package", "entry"), list(_entries()))
def test_entry(package, entry):
    assert entry.get("matlab_path"), "every entry names its MATLAB file"
    assert entry.get("matlab_last_sync_hash"), "every entry records a MATLAB commit"
    if "python_path" in entry:
        assert (SRC / entry["python_path"]).is_file(), entry["python_path"]
        module = importlib.import_module(package)
        assert entry["name"] in module.__all__, f"{entry['name']} is not exported by {package}"
        assert callable(getattr(module, entry["name"]))
    else:
        assert entry.get("status") in NOT_PORTED, "an unported entry needs a status"
        assert entry.get("decision_log", "").strip(), "an unported entry says why"


def test_every_exported_function_has_an_entry():
    for bridge in BRIDGES:
        package = ".".join(bridge.parent.relative_to(SRC).parts)
        recorded = {e["name"] for e in yaml.safe_load(bridge.read_text())["functions"]}
        exported = set(importlib.import_module(package).__all__)
        assert exported <= recorded, f"not in the bridge file: {sorted(exported - recorded)}"
