"""vis.oridir.cellmap: the tables read from a session."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import vis.oridir.cellmap as cellmap
from tests.conftest import CELLS


def test_tuning_curve_epochs(li2008_like):
    m = cellmap.tuningCurveEpochs(li2008_like["session"])
    assert len(m) == 8  # four cells, two recordings
    assert sorted(set(m.values())) == sorted(
        [li2008_like["beforeEpoch"], li2008_like["afterEpoch"]]
    )


def test_fit_table(li2008_like):
    t = cellmap.fitTable(li2008_like["session"])
    assert list(t.columns) == [
        "documentId",
        "elementId",
        "epochid",
        "directionPreference",
        "directionIndex",
        "orientationIndex",
        "visualResponseP",
        "acrossStimuliP",
    ]
    assert len(t) == 8
    after = t[t.epochid == li2008_like["afterEpoch"]].set_index("elementId")
    for name, (_, _, fits) in CELLS.items():
        pref, di, oi, p = fits[1]
        row = after.loc[li2008_like["cells"][name]]
        assert (row.directionPreference, row.directionIndex) == (pref, di)
        assert (row.orientationIndex, row.visualResponseP, row.acrossStimuliP) == (oi, p, p)


def test_fit_table_of_a_session_without_fits_is_empty(tmp_path):
    from ndi.session.dir import ndi_session_dir

    t = cellmap.fitTable(ndi_session_dir("empty", tmp_path))
    assert len(t) == 0 and "directionIndex" in t.columns


def test_epoch_conditions(li2008_like):
    t = cellmap.epochConditions(li2008_like["session"]).set_index("epochid")
    before, after = li2008_like["beforeEpoch"], li2008_like["afterEpoch"]
    assert sorted(t.index) == sorted([before, after, "t00009"])
    assert t.loc[before, "isBefore"] and not t.loc[before, "isAfter"]
    assert t.loc[after, "isAfter"] and not t.loc[after, "isBefore"]
    assert t.loc[before, "isDirection"] and t.loc[after, "isDirection"]
    assert not t.loc["t00009", "isDirection"]
    # the names are joined in the order the database returns the documents
    assert sorted(t.loc[before, "approach"].split(",")) == [
        "Assessing direction of motion tuning",
        "Recording before artificial visual stimulation",
    ]
    assert t.isBefore.dtype == bool


def test_epoch_conditions_of_a_session_without_approaches_is_empty(tmp_path):
    from ndi.session.dir import ndi_session_dir

    t = cellmap.epochConditions(ndi_session_dir("empty", tmp_path))
    assert len(t) == 0
    assert list(t.columns) == ["epochid", "approach", "isBefore", "isAfter", "isDirection"]


def test_field_choices(li2008_like):
    choices, probes = cellmap.fieldChoices(li2008_like["session"])
    assert [p.id for p in probes] == [li2008_like["probe"].id]
    assert len(choices) == 2
    assert set(choices.probeIndex) == {0}  # 0-based
    assert set(choices.probeName) == {"tp"} and set(choices.probeReference) == {1}
    assert sorted(choices.epochid) == sorted(
        [li2008_like["beforeEpoch"], li2008_like["afterEpoch"]]
    )
    assert list(choices.numFits) == [4, 4]


def test_the_tutorials_way_of_finding_the_two_recordings(li2008_like):
    S = li2008_like["session"]  # noqa: N806
    conditions = cellmap.epochConditions(S)
    fields, _ = cellmap.fieldChoices(S)
    direction = conditions[conditions.isDirection]
    before = set(fields.epochid) & set(direction.epochid[direction.isBefore])
    after = set(fields.epochid) & set(direction.epochid[direction.isAfter])
    assert before == {li2008_like["beforeEpoch"]}
    assert after == {li2008_like["afterEpoch"]}


class TestChooseField:
    choices = pd.DataFrame(
        {
            "probeIndex": [0, 0, 1],
            "probeName": ["tp", "tp", "tp"],
            "probeReference": [1, 1, 2],
            "epochid": ["t00001", "t00004", "t00004"],
            "numFits": [10, 12, 7],
        }
    )

    def test_options_single_out_a_field(self):
        assert cellmap.chooseField(self.choices, Epoch="t00001") == 0
        assert cellmap.chooseField(self.choices, Epoch="t00004", ProbeReference=2) == 2

    def test_no_match(self):
        with pytest.raises(ValueError, match="No imaging field matches"):
            cellmap.chooseField(self.choices, Epoch="t00002")

    def test_more_than_one_match_lists_them_instead_of_a_dialog(self):
        with pytest.raises(ValueError, match="More than one imaging field") as err:
            cellmap.chooseField(self.choices, Epoch="t00004")
        assert "tp | 1, t00004 (12 fits)" in str(err.value)
        assert "tp | 2, t00004 (7 fits)" in str(err.value)


class TestFieldData:
    def test_image_coordinates_subtract_the_drift(self, li2008_like):
        T, probe, epoch = cellmap.fieldData(  # noqa: N806
            li2008_like["session"], Epoch=li2008_like["afterEpoch"]
        )
        assert probe.id == li2008_like["probe"].id and epoch == li2008_like["afterEpoch"]
        assert len(T) == 4
        t = T.set_index("elementName")
        for name, (cx, cy, _) in CELLS.items():
            assert (t.loc[name, "x"], t.loc[name, "y"]) == (cx - 1, cy - 0.5)
        np.testing.assert_allclose(t.loc["cell_1", "verticesX"], np.array([7, 9, 9, 7]) - 1)
        assert set(T.depth) == {150}
        assert T.attrs["registered"] is True and T.attrs["drift"] == [1.0, 0.5]

    def test_stack_and_stored_coordinates(self, li2008_like):
        S, epoch = li2008_like["session"], li2008_like["afterEpoch"]  # noqa: N806
        stored = cellmap.fieldData(S, Epoch=epoch, Coordinates="stored")[0].set_index("elementName")
        stack = cellmap.fieldData(S, Epoch=epoch, Coordinates="stack")[0].set_index("elementName")
        cx, cy, _ = CELLS["cell_2"]
        assert (stored.loc["cell_2", "x"], stored.loc["cell_2", "y"]) == (cx, cy)
        # minus the drift (1, 0.5) and the offset (3, 2)
        assert (stack.loc["cell_2", "x"], stack.loc["cell_2", "y"]) == (cx - 4, cy - 2.5)

    def test_a_recording_without_registration_warns(self, li2008_like):
        # the "before" recording has fits but no registration and no positions
        # of its own: the cells keep the positions drawn in the other recording
        with pytest.warns(UserWarning, match="no imageFieldRegistration document"):
            T, _, epoch = cellmap.fieldData(  # noqa: N806
                li2008_like["session"], Epoch=li2008_like["beforeEpoch"]
            )
        assert epoch == li2008_like["beforeEpoch"]
        assert T.attrs["registered"] is False
        t = T.set_index("elementName")
        assert (t.loc["cell_1", "x"], t.loc["cell_1", "y"]) == CELLS["cell_1"][:2]
        assert np.isnan(T.depth).all()

    def test_two_fields_and_no_option_is_an_error(self, li2008_like):
        with pytest.raises(ValueError, match="More than one imaging field"):
            cellmap.fieldData(li2008_like["session"])

    def test_no_fits(self, tmp_path):
        from ndi.session.dir import ndi_session_dir

        with pytest.raises(ValueError, match="no orientation / direction fits"):
            cellmap.fieldData(ndi_session_dir("empty", tmp_path))
