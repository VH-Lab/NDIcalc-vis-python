"""Shared paths for the cross-language symmetry tests.

The layout is NDI's (NDI-python, docs/developer_notes/symmetry_tests.md):

    <tempdir>/NDI/symmetryTest/{pythonArtifacts,matlabArtifacts}/<namespace>/<className>/<testName>/

``NDICALC_VIS_SYMMETRY_STRICT``: set by the symmetry workflow, where both
languages have made their artifacts. A read test that finds no artifact then
fails instead of skipping -- a test that verified nothing must not look like
one that passed.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

SYMMETRY_BASE = Path(tempfile.gettempdir()) / "NDI" / "symmetryTest"
PYTHON_ARTIFACTS = SYMMETRY_BASE / "pythonArtifacts"
MATLAB_ARTIFACTS = SYMMETRY_BASE / "matlabArtifacts"
SOURCE_TYPES = ["matlabArtifacts", "pythonArtifacts"]

STRICT_ENV_VAR = "NDICALC_VIS_SYMMETRY_STRICT"


def no_artifact(message: str):
    """Skip, or fail under strict mode."""
    if os.environ.get(STRICT_ENV_VAR, "").strip():
        pytest.fail(message)
    pytest.skip(message)
