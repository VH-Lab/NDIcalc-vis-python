"""The figures of the calculators paper, on a small dataset in place of the real one."""

# ruff: noqa: N803, N806

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from ndi.app.appdoc import DocExistsAction  # noqa: E402
from ndi.dataset import ndi_dataset_dir  # noqa: E402
from ndi.query import ndi_query  # noqa: E402
from vhlab_newstim.stimuli import hartleystim  # noqa: E402

from ndi.calc.paperFigures import (  # noqa: E402
    exampleCells,
    findElements,
    lastHartley,
    openDataset,
    plotGrid,
    plotResults,
    recomputeResults,
    results,
    triangleNode,
    trianglePipeline,
)
from ndi.calc.vis import oridir_tuning  # noqa: E402
from tests.test_calc_hartley import P_SMALL  # noqa: E402
from tests.test_calc_hartley import make_session as hartley_session  # noqa: E402
from tests.test_viz import ORIDIR, Cells  # noqa: E402

ALL = (
    "doOridir",
    "doContrast",
    "doContrastSensitivity",
    "doSpatialFrequency",
    "doTemporalFrequency",
    "doSpeed",
    "doHartley",
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def only(*names):
    return {name: name in names for name in ALL}


def dataset(path, *sessions):
    D = ndi_dataset_dir("paper", path)
    for S in sessions:
        D.add_linked_session(S)
    return D


def test_example_cells():
    cells = exampleCells("griswold")
    assert len(cells) == 15
    assert cells[0] == ("LeftHemisphere_1", 1) and cells[6] == ("LeftHemisphere_20", 1)
    assert exampleCells("suarezCasanova") == [(f"leftcortex_{i}", 1) for i in (11, 22, 26, 31)]
    with pytest.raises(ValueError, match="study must be one of"):
        exampleCells("other")


@pytest.fixture
def two_sessions(tmp_path):
    for name in ("a", "b", "paper"):
        (tmp_path / name).mkdir()
    a, b = Cells(tmp_path / "a"), Cells(tmp_path / "b")
    return a, b, tmp_path / "paper"


def test_find_elements(two_sessions):
    a, b, path = two_sessions
    cells = [a.element("ctx_1", 1), a.element("ctx_2", 1)]
    a.element("ctx_1", 2)
    b.element("ctx_3", 1)
    made = [
        a.results(c, "oridirtuning_calc", "orientation_direction_tuning", ORIDIR)["mean"]
        for c in cells
    ]
    D = dataset(path, a.S, b.S)
    S, ids, q = findElements(D, [("ctx_2", 1), ("ctx_1", 1)])
    assert S.id() == a.S.id()
    assert ids == [cells[1].id, cells[0].id]
    found = S.database_search(ndi_query("").isa("oridirtuning_calc") & q)
    assert {d.id for d in made} < {d.id for d in found} and len(found) == 4
    with pytest.raises(ValueError, match=r"one element named ctx_4 \| 1, found 0"):
        findElements(D, [("ctx_4", 1)])
    with pytest.raises(ValueError, match="come from 2 sessions"):
        findElements(D, [("ctx_1", 1), ("ctx_3", 1)])


def test_open_dataset(tmp_path, monkeypatch, capsys):
    calls = []

    def download(*args, **options):
        calls.append((args, options))
        return "downloaded"

    monkeypatch.setattr("ndi.cloud.orchestration.downloadDataset", download)
    target = tmp_path / "new" / "folder"
    assert openDataset(target, Verbose=False) == "downloaded"
    assert target.is_dir()
    assert calls == [
        (
            ("6acfaec58756f8d8d66f67a9", str(target)),
            {"sync_files": False, "verbose": False},
        )
    ]
    folder = target / "mydata"
    folder.mkdir()
    stored = ndi_dataset_dir("mine", folder)
    D = openDataset(target, cloudDatasetId="mydata")
    assert D.id() == stored.id()
    assert len(calls) == 1
    assert capsys.readouterr().out.startswith("Opening existing dataset at ")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    openDataset()
    assert calls[1][0][1] == str(tmp_path / "Documents" / "NDI")


class Calculator:
    """Draws the name of a document."""

    def plot(self, doc):
        plt.gca().set_title(doc)


def test_plot_grid():
    assert plotGrid(Calculator(), [], 2, 2) == []
    assert plt.get_fignums() == []
    figures = plotGrid(Calculator(), list("abcde"), 2, 2, "a name")
    assert [[ax.get_title() for ax in f.axes] for f in figures] == [list("abcd"), ["e"]]
    assert [f.get_label() for f in figures] == ["a name"] * 2


@pytest.fixture
def paper(two_sessions, monkeypatch):
    """A dataset with two example cells, with stored results, and one that is not."""
    a, _, path = two_sessions
    for i in range(1, 4):
        cell = a.element(f"ctx_{i}", 1)
        a.results(cell, "oridirtuning_calc", "orientation_direction_tuning", ORIDIR)
    monkeypatch.setattr(results, "exampleCells", lambda study: [("ctx_1", 1), ("ctx_2", 1)])
    return dataset(path, a.S), a.S


def test_plot_results(paper, monkeypatch):
    D, _ = paper
    figures = plotResults(D, **only("doOridir"))
    (fig,) = figures
    assert len(fig.axes) == 4  # the mean and F1 of the two example cells
    titles = {ax.get_title() for ax in fig.axes}
    assert {t[:5] for t in titles} == {"ctx_1", "ctx_2"}
    assert len(plt.get_fignums()) == 1
    # there are no other results in this dataset; each calculator is asked for
    asked = []
    original = results._calculator
    monkeypatch.setattr(
        results, "_calculator", lambda name, S, **o: asked.append(name) or original(name, S, **o)
    )
    assert plotResults(D, doOridir=False) == []
    assert asked == [
        "contrast_tuning",
        "contrast_sensitivity",
        "spatial_frequency_tuning",
        "temporal_frequency_tuning",
        "speed_tuning",
        "hartley",
    ]
    monkeypatch.setattr(results, "openDataset", lambda: D)
    assert len(plotResults(**only("doOridir"))) == 1


def test_recompute_results(two_sessions, monkeypatch):
    a, _, path = two_sessions
    for i in range(1, 4):
        cell = a.element(f"ctx_{i}", 1)
        a.results(cell, "oridirtuning_calc", "orientation_direction_tuning", ORIDIR)
    for doc in a.S.database_search(ndi_query("").isa("oridirtuning_calc")):
        a.S.database_rm(doc)
    stored = oridir_tuning(a.S).run(DocExistsAction.REPLACE)
    assert len(stored) == 6
    monkeypatch.setattr(results, "exampleCells", lambda study: [("ctx_1", 1), ("ctx_2", 1)])
    D = dataset(path, a.S)
    assert recomputeResults(D) == ([], [])

    figures, docs = recomputeResults(D, doOridir=True)
    S, ids, q = findElements(D, [("ctx_1", 1), ("ctx_2", 1)])
    assert sorted(d.dependency_value("element_id") for d in docs) == sorted(ids * 2)
    now = S.database_search(ndi_query("").isa("oridirtuning_calc"))
    assert {d.id for d in now} == {d.id for d in stored}  # the new ones are not saved
    assert not {d.id for d in docs} & {d.id for d in stored}
    (fig,) = figures
    assert fig.get_label() == "Recomputed: ndi.calc.vis.oridir_tuning"
    assert len(fig.axes) == 4
    # the inputs with no stored result are left out
    gone = next(d for d in now if d.dependency_value("element_id") == ids[0])
    S.database_rm(gone)
    figures, docs = recomputeResults(D, doOridir=True)
    assert len(docs) == 3


def test_hartley_results(tmp_path, monkeypatch):
    (tmp_path / "s").mkdir()
    n = hartleystim(P_SMALL).numframes(pixels_per_cm=20)
    frame_times = np.arange(n) / 10
    spikes = np.sort(np.random.default_rng(0).uniform(1, frame_times[-1] - 1, 60))
    S, cell, stim = hartley_session(tmp_path / "s", P_SMALL, frame_times, spikes)
    from ndi.calc.vis import hartley

    (stored,) = hartley(S, pixels_per_cm=20).run(DocExistsAction.REPLACE)
    D = dataset(tmp_path / "paper", S)
    element = cell.newdocument().document_properties["element"]
    monkeypatch.setattr(
        results, "exampleCells", lambda study: [(element["name"], element["reference"])]
    )
    (fig,) = plotResults(D, **only("doHartley"))
    assert fig.get_suptitle() == f"{cell.elementstring()} mockepoch"

    figures, docs = recomputeResults(D, doHartley=True, pixels_per_cm=20)
    (doc,), (fig,) = docs, figures
    assert fig.get_label() == "Recomputed: ndi.calc.vis.hartley"
    assert len(fig.axes) == 4
    assert doc.dependency_value("stimulus_presentation_id") == stim.id
    p, q = (d.document_properties["hartley_reverse_correlation"] for d in (doc, stored))
    assert p["reconstruction_properties"] == q["reconstruction_properties"]
    found = S.database_search(ndi_query("").isa("hartley_calc"))
    assert [d.id for d in found] == [stored.id]
    with pytest.raises(ValueError, match="scale of the stimulus monitor"):
        recomputeResults(D, doHartley=True)


def test_last_hartley():
    class Doc:
        def __init__(self, name, element="", presentation=""):
            self.name = name
            self.values = {"element_id": element, "stimulus_presentation_id": presentation}
            self.document_properties = {"epochid": {"epochid": name}}

        def dependency_value(self, name):
            return self.values[name]

    class Session:
        def database_search(self, query):
            wanted = query.to_search_structure()
            wanted = wanted[0] if isinstance(wanted, list) else wanted
            return [Doc(wanted["param1"])] if wanted["param1"] else []

    docs = [
        Doc("1", "a", "t3"),
        Doc("2", "b", ""),
        Doc("3", "a", "t10"),  # comes before t3, as text
        Doc("4", "b", "t1"),
        Doc("5", "a", "t2"),
        Doc("6", "b", "t1"),
    ]
    assert [d.name for d in lastHartley(Session(), docs)] == ["1", "6"]
    assert lastHartley(Session(), []) == []


def test_triangle_node():
    ax = plt.figure().add_subplot()
    node = triangleNode(position=(1, 2), width=2, height=4, name=["Select", "epoch"])
    np.testing.assert_allclose(node.inputPorts, [[0, 4 / 3], [0, 8 / 3]])
    np.testing.assert_allclose(node.outputPort, [2, 2])
    np.testing.assert_allclose(node.shapeHandle.get_xy()[:3], [[0, 0], [0, 4], [2, 2]])
    assert node.shapeHandle.get_facecolor() == (1, 1, 0.9, 1)
    np.testing.assert_allclose(node.inputLines[0].get_xdata(), [0, -0.25])
    assert node.titleHandle.get_text() == "Select\nepoch"
    np.testing.assert_allclose(node.titleHandle.get_position(), [1 - 1 / 3, 2])
    assert node.titleHandle.get_fontsize() == pytest.approx(0.5 / 2.54 * 72)
    assert (len(ax.lines), len(ax.patches), len(ax.texts)) == (3, 1, 1)

    # setting a property draws it again, in place of the old one
    node.numberOfInputs = 1
    node.titleLocation = "above"
    node.fillColor = (1, 0, 0)
    node.position = (0, 0)
    assert (len(ax.lines), len(ax.patches), len(ax.texts)) == (2, 1, 1)
    np.testing.assert_allclose(node.inputPorts, [[-1, 0]])
    np.testing.assert_allclose(node.titleHandle.get_position(), [0, 2.8])
    assert node.shapeHandle.get_facecolor() == (1, 0, 0, 1)
    node.show = False
    assert (len(ax.lines), len(ax.patches), len(ax.texts)) == (0, 0, 0)
    with pytest.raises(ValueError, match="shape must be one of"):
        triangleNode(shape="circle")


@pytest.mark.parametrize(
    ("chevron", "top", "right"),
    [("clockwise", (1, 0), (0, -1)), ("counterclockwise", (-1, 0), (0, 1))],
)
def test_chevrons(chevron, top, right):
    plt.figure()
    node = triangleNode(shape="rectangle", width=1.6, height=1.1, chevron=chevron)
    border = node.chevronBorderHandle
    assert (border.get_width(), border.get_height()) == pytest.approx((2, 1.5))
    assert node.shapeHandle.get_facecolor() == (0.9, 0.9, 1, 1)
    x, y = (np.reshape(v, (-1, 4))[:, :3] for v in node.chevronHandles.get_data())
    # 3 at the top and bottom, and 2 on the sides, half a unit apart
    assert len(x) == 10
    np.testing.assert_allclose(x[:3, 1], [-0.5, 0, 0.5])
    np.testing.assert_allclose(y[:3, 1], 0.65)
    np.testing.assert_allclose(y[3:5, 1], [-0.25, 0.25])

    def points(i):
        """Which way chevron number i points: from between its ends to its tip."""
        v = np.array([x[i, 1] - (x[i, 0] + x[i, 2]) / 2, y[i, 1] - (y[i, 0] + y[i, 2]) / 2])
        return pytest.approx(tuple(v / np.linalg.norm(v)), abs=1e-9)

    assert top == points(0)
    assert right == points(3)
    assert tuple(-v for v in top) == points(5)
    assert tuple(-v for v in right) == points(8)


def test_plot_hvh_line():
    plt.figure()
    node = triangleNode(position=(5, 0), width=2, height=3)
    line = triangleNode.plot_hvh_line((0, 2), node, 2, "b")
    # from 0.1 after the start to 0.1 before the input; three quarters of the way for input 2
    np.testing.assert_allclose(line.get_xdata(), [0.1, 2.95, 2.95, 3.9])
    np.testing.assert_allclose(line.get_ydata(), [2, 2, 0.5, 0.5])
    node.numberOfInputs = 1
    line = triangleNode.plot_hvh_line((0, 2), node, 1, "b")
    np.testing.assert_allclose(line.get_xdata()[1], 2)


def test_triangle_pipeline():
    fig, nodes = trianglePipeline()
    names = [n.name if isinstance(n.name, str) else " ".join(n.name) for n in nodes]
    assert names == [
        "spikes",
        "Select neurons",
        "Select epoch",
        "index_12345",
        "epoch_xyz",
        "stimulator",
        "Select epoch",
        "Sort stimuli",
        "Stimulus Responses",
        "Prop 1 Fit",
        "Plot",
        "Stats",
        "Sort stimuli",
        "Stimulus Responses",
        "Prop 2 Fit",
        "Plot",
        "Stats",
    ]
    assert nodes[2].position == (6, 0) and nodes[-1].position == (15, -11)
    (ax,) = fig.axes
    connections = [line for line in ax.lines if line.get_xdata().size == 4]
    connections = [line for line in connections if line.get_color() == (0, 0, 1)]
    assert len(connections) == 6 + 2 * 6
    # every connection begins at an output and ends at an input
    for line in connections:
        x, y = line.get_data()
        assert any(np.allclose(n.outputPort, (x[0] - 0.1, y[0])) for n in nodes)
        assert any(np.allclose(p, (x[3] + 0.1, y[3])) for n in nodes for p in n.inputPorts)
    # one centimeter for each unit
    fig.canvas.draw()
    width = ax.get_window_extent().width / fig.dpi * 2.54
    assert width == pytest.approx(np.diff(ax.get_xlim())[0], rel=0.01)
