"""readArtifacts for vis.oridir.cellmap: read a session either language made.

Opens the artifact session, computes the cellmap tables with THIS language's
functions, and compares them with the ``expected.json`` its maker wrote.

MATLAB counterpart:
tests/+vis/+symmetry/+readArtifacts/+cellmap/fieldTables.m (NDIcalc-vis-matlab)
"""

from __future__ import annotations

import json

import pytest

from tests.symmetry.cellmap import cases
from tests.symmetry.conftest import SOURCE_TYPES, SYMMETRY_BASE, no_artifact


@pytest.fixture(params=SOURCE_TYPES)
def source_type(request):
    return request.param


class TestFieldTables:
    def test_field_tables_artifacts(self, source_type):
        from ndi.session.dir import ndi_session_dir

        artifact_dir = (
            SYMMETRY_BASE / source_type / "cellmap" / "fieldTables" / "testFieldTablesArtifacts"
        )
        if not (artifact_dir / "expected.json").is_file():
            no_artifact(f"No cellmap artifact from {source_type} at {artifact_dir}.")

        expected = json.loads((artifact_dir / "expected.json").read_text())
        session = ndi_session_dir(cases.SESSION_REFERENCE, artifact_dir)
        actual = cases.compute_tables(session, expected["afterEpoch"])

        problems = cases.compare_tables(actual, expected)
        assert (
            not problems
        ), f"Python does not reproduce what {source_type} wrote:\n  " + "\n  ".join(problems)
