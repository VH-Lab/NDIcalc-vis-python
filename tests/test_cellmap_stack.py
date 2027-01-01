"""vis.oridir.cellmap: the cells of a stack of imaging fields, and their export.

Ports NDIcalc-vis-matlab's test_exportCellTable; the rest is on sessions.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from ndi.element_timeseries import ndi_element_timeseries  # noqa: E402
from ndi.fun.data import writengrid  # noqa: E402
from ndi.query import ndi_query  # noqa: E402
from ndi.session.dir import ndi_session_dir  # noqa: E402

import vis.oridir.cellmap as cellmap  # noqa: E402
from tests.conftest import TUNING_CURVE, X, Y  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def stack(li2008_like, tmp_path):
    """The li2008_like session with the age of its animal, a second imaging field
    without a registration, and the bootstrap of one cell of the second recording."""
    S, probe = li2008_like["session"], li2008_like["probe"]  # noqa: N806

    def add(doc_type, dependencies, file=None, **properties):
        doc = S.newdocument(doc_type, **properties)
        for name, value in dependencies.items():
            doc.set_dependency_value(name, value)
        if file:
            doc.add_file(*file)
        S.database_add(doc)
        return doc.id

    subject = {"subject_id": probe.subject_id}
    for kind, name, value in (
        ("measurement", "Date of birth", "2007-05-01"),
        ("treatment", "Non-survival experiment time", "2007-06-02"),
        ("treatment", "Natural eye opening", "2007-05-31"),
    ):
        add(kind, subject, **{f"{kind}.name": name, f"{kind}.string_value": value})

    probe2 = type(probe)(
        session=S, name="tp", reference=2, type="two-photon-imaging", subject_id=probe.subject_id
    )
    S.database_add(probe2.newdocument())
    cell = ndi_element_timeseries(
        session=S,
        name="cell_far",
        reference=1,
        type="roi",
        underlying_element=probe2,
        direct=False,
        subject_id=probe.subject_id,
    )
    S.database_add(cell.newdocument())
    add(
        "data/imageROI",
        {"element_id": cell.id, "image_element_id": probe2.id},
        **{
            "epochid.epochid": "t00002",
            "imageROI.centroid_x": 600,
            "imageROI.centroid_y": -5,
            "imageROI.n_vertices": 3,
            "imageROI.vertices_x": [599, 601, 600],
            "imageROI.vertices_y": [-6, -6, -4],
            "imageROI.image_size": [Y, X],
        },
    )
    scalar = add(
        "stimulus/stimulus_response_scalar",
        {
            "element_id": cell.id,
            "stimulator_id": probe.id,
            "stimulus_presentation_id": probe.id,
            "stimulus_control_id": probe.id,
            "stimulus_response_scalar_parameters_id": probe.id,
        },
        **{
            "stimulus_response.element_epochid": "t00002",
            "stimulus_response.stimulator_epochid": "t00002",
            "stimulus_response_scalar.response_type": "mean",
        },
    )
    tuning = add(
        "stimulus/stimulus_tuningcurve",
        {"element_id": cell.id, "stimulus_response_scalar_id": scalar},
        **{f"stimulus_tuningcurve.{k}": v for k, v in TUNING_CURVE.items()},
    )
    add(
        "calc/oridirtuning_calc",
        {"element_id": cell.id, "stimulus_tuningcurve_id": tuning},
        **{
            "orientation_direction_tuning.fit.direction_angle_preference": 10,
            "orientation_direction_tuning.fit.direction_preferred_null_ratio": 0.9,
            "orientation_direction_tuning.fit.orientation_preferred_orthogonal_ratio": 0.9,
            "orientation_direction_tuning.significance.visual_response_anova_p": 0.01,
            "orientation_direction_tuning.significance.across_stimuli_anova_p": 0.01,
        },
    )

    epochs = cellmap.tuningCurveEpochs(S)
    cell_2 = li2008_like["cells"]["cell_2"]
    (tuning,) = (
        doc.id
        for doc in S.database_search(ndi_query("").isa("stimulus_tuningcurve"))
        if doc.dependency_value("element_id") == cell_2
        and epochs[doc.id] == li2008_like["afterEpoch"]
    )
    fits = np.array([[0, 10, 90, 20, 5], [0, 5, 90, 20, 10], [1, 10, 45, 20, 0.0]])
    file = tmp_path / "fits.ngrid"
    writengrid(fits, file, "double")
    add(
        "orientation_direction_tuning_bootstrap",
        {"element_id": cell_2, "stimulus_tuningcurve_id": tuning},
        file=("oridir_tuning_bootstrap_fits.ngrid", str(file)),
        **{
            "ngrid.data_size": 8,
            "ngrid.data_type": "double",
            "ngrid.data_dim": [3, 5],
            "orientation_direction_tuning_bootstrap.point_estimate.direction_angle_preference": 80,
        },
    )
    return li2008_like


def test_stack_data(stack):
    S, after = stack["session"], stack["afterEpoch"]  # noqa: N806
    with pytest.warns(UserWarning, match="2 of 2 fields have no imageFieldRegistration"):
        T, fields, probes = cellmap.stackData(S, Epochs=["t00001", "t00002"])  # noqa: N806
    assert sorted(fields["epochid"]) == ["t00001", "t00002"]
    assert not fields["registered"].any() and fields["depth"].isna().all()
    assert len(T) == 5
    for field in fields.itertuples():
        assert probes[field.probeIndex].reference == field.probeReference
    assert (T["subjectName"] == "f576@nosuchlab.org").all() and (T["ageDays"] == 32).all()
    assert (T["numBootstrap"] == 0).all()  # the bootstrap is of the other recording

    T, fields, _ = cellmap.stackData(S, Epochs=after)  # noqa: N806
    (field,) = fields.itertuples()
    assert (field.registered, field.depth, field.offsetX, field.offsetY) == (True, 150, 3, 2)
    assert (T["depth"] == 150).all() and (T["fieldEpochid"] == after).all()
    T = T.set_index("elementName")  # noqa: N806
    # stored position minus drift (1, 0.5) and offset (3, 2)
    assert tuple(T.loc["cell_2", ["x", "y"]]) == (20 - 4, 10 - 2.5)
    assert T.loc["cell_2", "numBootstrap"] == 3
    np.testing.assert_array_equal(T.loc["cell_2", "bootstrapDirectionPreference"], [90, 270, 45])
    np.testing.assert_array_equal(
        np.sign(T.loc["cell_2", "bootstrapSignedDirectionIndex"]), [1, -1, 1]
    )
    assert T.loc["cell_1", "numBootstrap"] == 0
    assert len(T.loc["cell_1", "bootstrapDirectionIndex"]) == 0
    T, _, _ = cellmap.stackData(S, Epochs=[after], IncludeBootstrap=False)  # noqa: N806
    assert (T["numBootstrap"] == 0).all()

    # by default, the first recording of each probe in alphabetical order
    with pytest.warns(UserWarning):
        _, fields, _ = cellmap.stackData(S)
    assert set(fields["epochid"]) == {min(after, "t00001"), "t00002"}


@pytest.mark.filterwarnings("ignore:.*imageFieldRegistration")
def test_stack_data_choices(stack, tmp_path):
    S, after = stack["session"], stack["afterEpoch"]  # noqa: N806
    both = [after, "t00002"]
    assert len(cellmap.stackData(S, Epochs=both)[1]) == 2
    assert list(cellmap.stackData(S, ProbeReferences=2)[0]["elementName"]) == ["cell_far"]
    # a field of unknown depth is left out if a range is asked for
    T, fields, _ = cellmap.stackData(S, Epochs=both, DepthRange=(150, 200))  # noqa: N806
    assert list(fields["epochid"]) == [after] and len(T) == 4
    for options in ({"DepthRange": (0, 149)}, {"Epochs": "t00077"}, {"ProbeReferences": [7]}):
        with pytest.raises(ValueError, match="No imaging field"):
            cellmap.stackData(S, **options)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no orientation / direction fits"):
        cellmap.stackData(ndi_session_dir("empty", empty))


@pytest.mark.filterwarnings("ignore:.*imageFieldRegistration")
def test_plot_stack(stack):
    S, after = stack["session"], stack["afterEpoch"]  # noqa: N806
    fig, T, fields = cellmap.plotStack(S, Epochs=[after, "t00002"])  # noqa: N806
    ax = fig.axes[0]
    assert ax.get_title() == (
        "f576, 2 fields, depths 150 to 150: 4 of 5 cells (p <= 0.05), 3 with arrows (DI >= 0.5)"
    )
    assert (int(T["plotted"].sum()), int(T["hasArrow"].sum()), len(fields)) == (4, 3, 2)
    assert np.all(ax.images[0].get_array()[..., :3] == 0) and ax.get_facecolor() == (0, 0, 0, 1)
    # the canvas is 512 x 512; the cell outside it, at (600, -5), is in view
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    assert left <= 1 and right == 600 + 24 and top == -5 - 24 and bottom >= 512
    fig.canvas.draw()

    # on the image of the registered recording, drawn in its place
    fig, *_ = cellmap.plotStack(
        S, Epochs=after, BackgroundEpoch=after, ShowOutlines=True, ColorBy="depth"
    )
    image = fig.axes[0].images[0]
    assert image.get_array().shape[:2] == (Y, X)
    left, right, bottom, top = image.get_extent()
    assert ((left + right) / 2, (bottom + top) / 2) == ((1 + X) / 2 - 3, (1 + Y) / 2 - 2)
    fig.canvas.draw()
    with pytest.raises(ValueError, match="cannot be placed"):
        cellmap.plotStack(S, BackgroundEpoch="t00001")


def test_plot_stack_by_subject(stack, tmp_path, capsys):
    S, after = stack["session"], stack["afterEpoch"]  # noqa: N806
    folder = tmp_path / "empty"
    folder.mkdir()
    empty = ndi_session_dir("empty", folder)
    from ndi.subject import ndi_subject

    empty.database_add(ndi_subject("none@nosuchlab.org", "").newdocument())

    options = {"Epochs": after, "ColorBy": "depth"}
    with pytest.warns(UserWarning, match="^empty: .*no orientation / direction fits"):
        T, subjects, figs = cellmap.plotStackBySubject(  # noqa: N806
            [empty, S], PlotArguments=options
        )
    assert "f576@nosuchlab.org" in capsys.readouterr().out
    assert list(subjects["selected"]) == [True, True]
    assert [fig.get_label() for fig in figs] == ["f576"]
    assert list(T.columns[:6]) == [
        "sessionName",
        "subjectName",
        "subjectId",
        "ageDays",
        "elementName",
        "elementId",
    ]
    assert len(T) == 4 and set(T["sessionId"]) == {S.id()} and "plotted" in T

    # 32 days old, and its eyes have been open for 2 days; the other has no dates
    for criteria, n in (
        ({"MinAge": 32, "MaxAge": 32, "MinDaysEyesOpen": 2}, 1),
        ({"MinAge": 33}, 0),
        ({"MaxAge": 31}, 0),
        ({"MinDaysEyesOpen": 3}, 0),
    ):
        T, subjects, figs = cellmap.plotStackBySubject(  # noqa: N806
            [empty, S], **criteria, PlotArguments=options
        )
        assert subjects["selected"].sum() == n == len(figs)
        assert len(T) == 4 * n

    with pytest.warns(UserWarning, match="have no imageFieldRegistration"):
        T, _, figs = cellmap.plotStackBySubject(  # noqa: N806
            [S], MakePlots=False, PlotArguments=options
        )
    assert figs == [] and len(T) == 5 and "plotted" not in T  # the default options


CELL_TABLE = pd.DataFrame(
    {
        "sessionId": ["s1", "s1"],
        "elementId": ["e1", "e2"],
        "fieldEpochid": ["t1", "t1"],
        "directionIndex": [0.3, np.nan],
        "plotted": [True, False],
        "bootstrapDirectionIndex": [np.array([0.1, 0.2, 0.3]), np.array([0.5, 0.6])],
        "bootstrapDirectionPreference": [np.array([10, 20, 30]), np.array([40, 50])],
        "bootstrapSignedDirectionIndex": [np.array([0.1, -0.2, 0.3]), np.array([0.5, 0.6])],
        "verticesX": [np.array([1, 2]), np.array([3, 4])],
    }
)


def _check_export(cells, boot):
    assert list(cells.columns) == list(CELL_TABLE.columns[:5]) and len(cells) == 2
    np.testing.assert_array_equal(cells["directionIndex"], [0.3, np.nan])
    assert len(boot) == 5
    assert list(boot["simulation"]) == [1, 2, 3, 1, 2]
    assert boot["bootstrapSignedDirectionIndex"][1] == pytest.approx(-0.2, abs=1e-12)
    assert boot["elementId"][3] == "e2"


def test_export_csv(tmp_path):
    base = str(tmp_path / "out")
    files = cellmap.exportCellTable(CELL_TABLE, base, Format="csv")
    assert files == [f"{base}_cells.csv", f"{base}_bootstrap.csv"]
    _check_export(*map(pd.read_csv, files))
    # no second file without simulations
    empty = CELL_TABLE.assign(**{c: [np.zeros(0)] * 2 for c in CELL_TABLE.columns[5:8]})
    assert len(cellmap.exportCellTable(empty, base, Format="csv")) == 1
    with pytest.raises(ValueError, match="Format"):
        cellmap.exportCellTable(CELL_TABLE, base, Format="xlsx")


def test_export_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    files = cellmap.exportCellTable(CELL_TABLE, str(tmp_path / "out"))
    cells, boot = map(pd.read_parquet, files)
    _check_export(cells, boot)
    assert cells["plotted"].dtype == bool
