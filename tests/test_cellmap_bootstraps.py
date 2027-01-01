"""vis.oridir.cellmap: the readers of orientation / direction bootstrap documents."""

# ruff: noqa: N803, N806

from __future__ import annotations

import numpy as np
import pytest
from ndi.fun.data import writengrid

from vis.oridir import cellmap


def test_fit_params_to_indexes():
    # Rsp Rp Op sigma Rn; the second has the larger peak at Op+180
    params = [[0, 10, 90, 20, 5], [0, 5, 90, 20, 10], [np.nan, 10, 90, 20, 5]]
    di, preference, signed = cellmap.fitParams2indexes(params, 80)
    np.testing.assert_allclose(di, [0.5, 0.5, np.nan], atol=0.02)
    np.testing.assert_array_equal(preference, [90, 270, np.nan])
    np.testing.assert_array_equal(signed, [di[0], -di[1], np.nan])
    assert np.all(np.isnan(cellmap.fitParams2indexes(params)[2]))


def test_bootstrap_table(li2008_like, tmp_path):
    from ndi.query import ndi_query

    S = li2008_like["session"]  # noqa: N806
    assert list(cellmap.bootstrapTable(S).columns)[:4] == [
        "bootstrapDocumentId",
        "elementId",
        "epochid",
        "numBootstrap",
    ]
    fits = np.array([[0, 10, 90, 20, 5], [0, 5, 90, 20, 10], [1, 10, 45, 20, 0.0]])
    for k, tuning in enumerate(S.database_search(ndi_query("").isa("stimulus_tuningcurve"))):
        doc = S.newdocument(
            "orientation_direction_tuning_bootstrap",
            **{
                "ngrid.data_size": 8,
                "ngrid.data_type": "double",
                "ngrid.data_dim": [3, 5],
                "orientation_direction_tuning_bootstrap.point_estimate.direction_angle_preference": 80,  # noqa: E501
            },
        )
        doc.set_dependency_value("element_id", tuning.dependency_value("element_id"))
        doc.set_dependency_value("stimulus_tuningcurve_id", tuning.id)
        file = tmp_path / f"fits{k}.ngrid"
        writengrid(fits, file, "double")
        doc.add_file("oridir_tuning_bootstrap_fits.ngrid", str(file))
        S.database_add(doc)

    table = cellmap.bootstrapTable(S)
    assert len(table) == 8
    assert set(table["epochid"]) == {li2008_like["afterEpoch"], li2008_like["beforeEpoch"]}
    row = table.iloc[0]
    assert row["numBootstrap"] == 3
    np.testing.assert_array_equal(row["bootstrapDirectionPreference"], [90, 270, 45])
    np.testing.assert_array_equal(np.sign(row["bootstrapSignedDirectionIndex"]), [1, -1, 1])
    cell = li2008_like["cells"]["cell_2"]
    table = cellmap.bootstrapTable(S, Epochs=["t00001"], ElementIds=[cell])
    assert table["elementId"].tolist() == [cell]
    with pytest.raises(ValueError, match="5 columns"):
        cellmap.fitParams2indexes(np.zeros((2, 4)))
