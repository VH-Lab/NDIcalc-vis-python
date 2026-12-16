"""makeArtifacts for vis.oridir.cellmap: a session and the tables Python reads from it.

MATLAB counterpart:
tests/+vis/+symmetry/+makeArtifacts/+cellmap/fieldTables.m (NDIcalc-vis-matlab)
"""

from __future__ import annotations

import json
import shutil

from tests.symmetry.cellmap import cases
from tests.symmetry.conftest import PYTHON_ARTIFACTS

ARTIFACT_DIR = PYTHON_ARTIFACTS / "cellmap" / "fieldTables" / "testFieldTablesArtifacts"


class TestFieldTables:
    def test_field_tables_artifacts(self, tmp_path):
        session, after_epoch = cases.build_session(tmp_path / cases.SESSION_REFERENCE)
        expected = cases.compute_tables(session, after_epoch)

        if ARTIFACT_DIR.exists():
            shutil.rmtree(ARTIFACT_DIR)
        ARTIFACT_DIR.parent.mkdir(parents=True, exist_ok=True)
        # the whole session folder, hidden database folder included
        shutil.copytree(tmp_path / cases.SESSION_REFERENCE, ARTIFACT_DIR)
        (ARTIFACT_DIR / "expected.json").write_text(json.dumps(expected, indent=1))

        # a maker that wrote nonsense would make every reader fail for the
        # wrong reason, so check a few values here against the constants
        assert expected["numFrames"] == cases.T
        assert expected["fitTable"]["elementName"] == sorted(cases.CELLS) * 2
        assert expected["symbols"]["hasArrow"] == [True, True, False, False]
        assert expected["lastFrame"] == cases.movie()[:, :, 0, 0, -1].astype(float).tolist()
