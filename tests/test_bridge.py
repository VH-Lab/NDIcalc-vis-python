"""The bridge file and the code agree.

Every entry of an ``ndicalc_vis_matlab_python_bridge.yaml`` either names a
``python_path`` that holds a function of that name, exported from its package,
or carries a ``status`` and a ``decision_log`` saying why it is not ported.
This does not compare against a checkout of NDIcalc-vis-matlab.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

SRC = Path(__file__).resolve().parent.parent / "src"
BRIDGES = sorted(SRC.rglob("ndicalc_vis_matlab_python_bridge.yaml"))
SHARED = {"ndi.fun", "ndi.test"}  # NDI-python has the __init__.py
NOT_PORTED = {"porting_deferred", "matlab_only", "retired", "ported_differently"}


def _package(bridge: Path) -> str:
    return ".".join(bridge.parent.relative_to(SRC).parts)


def _started(bridge: Path) -> bool:
    """Has anything of this package been ported? (Is there Python code beside the file?)"""
    return (bridge.parent / "__init__.py").is_file()


def _entries():
    for bridge in BRIDGES:
        data = yaml.safe_load(bridge.read_text())
        for entry in (data.get("functions") or []) + (data.get("classes") or []):
            yield pytest.param(bridge, entry, id=f"{_package(bridge)}.{entry['name']}")


def test_there_is_a_bridge_file():
    assert BRIDGES, "no ndicalc_vis_matlab_python_bridge.yaml found under src/"


@pytest.mark.parametrize(("bridge", "entry"), list(_entries()))
def test_entry(bridge, entry):
    assert entry.get("matlab_path"), "every entry names its MATLAB file"
    assert entry.get("matlab_last_sync_hash"), "every entry records a MATLAB commit"
    if "python_path" in entry:
        assert (SRC / entry["python_path"]).is_file(), entry["python_path"]
        package = _package(bridge)
        if package in SHARED:  # NDI-python's own package: the function is in a module of its name
            package = f"{package}.{entry['name']}"
        module = importlib.import_module(package)
        assert entry["name"] in module.__all__, f"{entry['name']} is not exported"
        assert callable(getattr(module, entry["name"]))
    else:
        assert entry.get("status") in NOT_PORTED, "an unported entry needs a status"
        assert str(entry.get("decision_log", "")).strip(), "an unported entry says why"


def test_every_exported_function_has_an_entry():
    for bridge in BRIDGES:
        if not _started(bridge):
            continue
        data = yaml.safe_load(bridge.read_text())
        recorded = {e["name"] for e in (data.get("functions") or []) + (data.get("classes") or [])}
        module = importlib.import_module(_package(bridge))
        # a subpackage (vis.oridir exports cellmap) has a bridge file of its own
        exported = {n for n in module.__all__ if not inspect.ismodule(getattr(module, n))}
        assert exported <= recorded, f"not in the bridge file: {sorted(exported - recorded)}"


def test_a_package_with_no_python_code_claims_no_port():
    for bridge in BRIDGES:
        if _started(bridge) or _package(bridge) in SHARED:
            continue
        data = yaml.safe_load(bridge.read_text())
        claimed = [e["name"] for e in (data.get("functions") or []) if "python_path" in e]
        assert not claimed, f"{bridge}: entries name a python_path, but the package has no code"
