"""The hartley calculator, in an NDI session and against MATLAB's results."""

# ruff: noqa: N803, N806

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from ndi.app.appdoc import DocExistsAction  # noqa: E402
from ndi.database_fun import write_presentation_time_structure  # noqa: E402
from ndi.document import ndi_document  # noqa: E402
from ndi.mock import subject_stimulator_neuron  # noqa: E402
from ndi.query import ndi_query  # noqa: E402
from ndi.session.dir import ndi_session_dir  # noqa: E402
from ndi.time import ndi_time_clocktype  # noqa: E402
from vhlab_newstim.stimuli import hartleystim  # noqa: E402

from ndi.calc.vis import hartley  # noqa: E402
from vis.revcorr import calculateHartleyResponse, setRF  # noqa: E402

LOCAL = ndi_time_clocktype("dev_local_time")
MATLAB = os.environ.get("NDICALC_VIS_MATLAB_PATH")

P_SMALL = {
    "M": 20,
    "L_absmax": 3,
    "K_absmax": 3,
    "sfmax": 100,
    "fps": 10,
    "chromhigh": [255, 255, 255],
    "chromlow": [0, 0, 0],
    "rect": [0, 0, 20, 20],
    "reps": 5,
    "distance": 30,
    "randState": [*np.random.default_rng(0).random(32).tolist(), 0, 0, 2.0**-21],
}


def make_session(path, P, frame_times, spiketimes, shift=0.0, utc=True):
    """A session with a cell and a presentation of the Hartley stimulus P.

    SHIFT is the time of the cell's clock when the stimulator's is at 0. Both
    elements also know the time in UTC, as MATLAB's mock elements do, unless
    UTC is False.
    """
    S = ndi_session_dir("mock", path)
    mock = subject_stimulator_neuron(S)
    spiketimes = np.asarray(spiketimes) + shift
    for element, times, start in (
        (mock["stimulator"], np.zeros(0), 1000),
        (mock["spikes"], spiketimes, 1000 - shift),
    ):
        if not S.database_search(ndi_query("base.id") == element.id):
            S.database_add(element.newdocument())
        span = (frame_times[0] - 1, frame_times[-1] + 5 + shift)
        _, doc = element.addepoch(
            "mockepoch", [LOCAL], [span], times, np.ones(times.size), add_to_database=False
        )
        if utc:
            doc.document_properties["element_epoch"] = {
                "epoch_clock": "dev_local_time,utc",
                "t0_t1": [[t, t + start] for t in span],
            }
        S.database_add(doc)
    stim = ndi_document(
        "stimulus_presentation",
        stimulus_presentation={"presentation_order": [1], "stimuli": [{"parameters": P}]},
        epochid={"epochid": "mockepoch"},
    )
    stim.set_session_id(S.id())
    stim.set_dependency_value("stimulus_element_id", mock["stimulator"].id)
    timing = {
        "clocktype": "dev_local_time",
        "stimopen": frame_times[0],
        "onset": frame_times[0],
        "offset": frame_times[-1],
        "stimclose": frame_times[-1],
        # frames have the mark 1; others are not frames
        "stimevents": np.vstack(
            [np.column_stack([frame_times, np.ones(len(frame_times))]), [[frame_times[-1], 2]]]
        ),
    }
    file = Path(path) / "presentation_time.bin"
    write_presentation_time_structure(str(file), [timing])
    S.database_add(stim.add_file("presentation_time.bin", str(file)))
    return S, mock["spikes"], stim


def test_hartley(tmp_path):
    P = {**P_SMALL, "reps": 20}
    S0, KX, KY, ORDER = hartleystim(P).hartleynumbers(pixels_per_cm=20)
    frame_times = np.arange(S0.size) / 10
    rf, _ = setRF(20, 40, 0.005)
    _, spikes = calculateHartleyResponse(S0, KX, KY, frame_times, rf, Verbose=False)
    assert spikes.size > 200
    spikes = spikes[spikes < frame_times[-1]]
    S, cell, stim = make_session(tmp_path, P, frame_times, spikes, shift=2)

    calc = hartley(S, pixels_per_cm=20)
    (made,) = calc.run(DocExistsAction.REPLACE)
    (doc,) = S.database_search(ndi_query("").isa("hartley_calc"))
    assert doc.id == made.id == calc.run(DocExistsAction.NO_ACTION)[0].id
    assert doc.dependency_value("element_id") == cell.id
    assert doc.dependency_value("stimulus_presentation_id") == stim.id

    p = doc.document_properties
    assert p["app"]["name"] == "ndi.calc.vis.hartley"
    assert p["reverse_correlation"] == {"method": "Hartley", "dimension_labels": ""}
    assert p["ngrid"]["data_dim"] == [20, 20, 36, 2]
    assert len(p["ngrid"]["coordinates"]) == 36 + 20 + 20
    hrc = p["hartley_reverse_correlation"]
    assert hrc["stimulus_properties"]["K_max"] == 3
    assert hrc["frameTimes"] == hrc["spiketimes"] == hrc["hartley_numbers"]["S"] == []

    # the files hold what went in, with the spikes on the stimulator's clock
    times, numbers, stored_spikes = calc.read_stimulus_and_spikes(doc.id)
    np.testing.assert_array_equal(times, frame_times)
    np.testing.assert_allclose(stored_spikes, spikes, atol=1e-9)
    for name, expected in (("S", S0), ("KXV", KX), ("KYV", KY), ("ORDER", ORDER)):
        np.testing.assert_array_equal(numbers[name], expected)

    sta, pval = calc.read_sta(doc)
    T = np.asarray(hrc["reconstruction_properties"]["T_coords"])
    np.testing.assert_allclose(T, np.arange(-10, 26) / 100)
    k = np.abs(sta).max(axis=(0, 1)).argmax()
    assert T[k] == pytest.approx(0.05, abs=0.02)  # the stimulus before the spike, not after it
    assert np.corrcoef(sta[:, :, k].ravel(), rf[:, :, 9].ravel())[0, 1] > 0.99
    assert pval.min() < 0.001 and pval.max() > 0.999

    h = calc.plot(doc, fig=plt.figure())
    assert h["figure"].get_suptitle() == f"{cell.elementstring()} mockepoch"
    assert h["axes"][0].get_title().endswith("10 ms per tile, -100 to 250 ms")
    h["figure"].canvas.draw()
    plt.close("all")


def test_one_presentation_and_the_time_that_is_read(tmp_path):
    n = hartleystim(P_SMALL).numframes(pixels_per_cm=20)
    frame_times = 5 + np.arange(n) / 10
    end = frame_times[-1]
    S, cell, stim = make_session(
        tmp_path, P_SMALL, frame_times, [1, 4.95, 5.05, 6, end - 5.5, end - 1, end + 0.05], shift=2
    )
    calc = hartley(S, pixels_per_cm=20)
    parameters = {
        "input_parameters": calc.default_search_for_input_parameters()["input_parameters"],
        "depends_on": [
            {"name": "element_id", "value": cell.id},
            {"name": "stimulus_presentation_id", "value": stim.id},
        ],
    }
    (doc,) = calc.calculate(parameters)
    S.database_add(doc)
    # from the first frame to the last, which start at 5 s and END
    np.testing.assert_allclose(
        calc.read_stimulus_and_spikes(doc)[2], [5.05, 6, end - 5.5, end - 1], atol=1e-9
    )
    parameters["depends_on"][1]["value"] = cell.id
    assert calc.calculate(parameters) == []


def test_what_can_be_missing(tmp_path):
    n = hartleystim(P_SMALL).numframes(pixels_per_cm=20)
    data = P_SMALL, np.arange(n - 1) / 10, [1.0, 2.0]
    (tmp_path / "local").mkdir()
    S, *_ = make_session(tmp_path / "local", *data, utc=False)
    with pytest.warns(UserWarning, match="could be matched in time"):
        assert hartley(S, pixels_per_cm=20).run(DocExistsAction.REPLACE) == []
    S, *_ = make_session(tmp_path, *data)
    with pytest.raises(ValueError, match="scale of the stimulus monitor"):
        hartley(S).run(DocExistsAction.REPLACE)
    with pytest.warns(UserWarning, match=f"{n - 1} frames, but the stimulus has {n}"):
        assert len(hartley(S, pixels_per_cm=20).run(DocExistsAction.REPLACE)) == 1
    with pytest.raises(ValueError, match="Could not find the element"):
        hartley(S).calculate({"depends_on": [], "input_parameters": {}})
    with pytest.raises(ValueError, match="No document"):
        hartley(S).read_sta("nothing")


def test_ishartleystim():
    doc = ndi_document("stimulus_presentation")
    stimuli = [{"parameters": {"angle": 0}}, {"parameters": P_SMALL}]
    doc.document_properties["stimulus_presentation"]["stimuli"] = stimuli
    assert hartley.ishartleystim(doc) == (True, [2])
    doc.document_properties["stimulus_presentation"]["stimuli"] = stimuli[:1]
    assert hartley.ishartleystim(doc) == (False, [])


@pytest.mark.skipif(not MATLAB, reason="NDICALC_VIS_MATLAB_PATH is not set")
def test_against_matlab(tmp_path):
    """MATLAB's self-test, from the stimulus parameters to the stored average."""
    mock = Path(MATLAB) / "+ndi/+calc/+vis/mock/hartley"
    expected = json.loads((mock / "mock.1.json").read_text())
    older = ndi_document("hartley_calc")
    older.document_properties["hartley_reverse_correlation"] = expected[
        "hartley_reverse_correlation"
    ]
    source = (Path(MATLAB) / "+ndi/+calc/+vis/hartley.m").read_text()
    state = source.split("P.randState = [")[1].split("]")[0].split(";")
    P = {
        **P_SMALL,
        "M": 200,
        "L_absmax": 20,
        "K_absmax": 20,
        "sfmax": 3,
        "rect": [0, -100, 800, 700],
        "randState": [float(v) for v in state],
    }
    S0, KX, KY, _ = hartleystim(P).hartleynumbers(pixels_per_cm=20)
    frame_times = np.arange(S0.size) / 10
    rf, _ = setRF(200, 40, 0.005)
    _, spikes = calculateHartleyResponse(
        S0, KX, KY, frame_times, rf, rfTimeRange=0.2, Verbose=False
    )
    S, *_ = make_session(tmp_path, P, frame_times, spikes)
    calc = hartley(S, pixels_per_cm=20)
    (doc,) = calc.run(DocExistsAction.REPLACE)

    ours, theirs = calc.read_stimulus_and_spikes(doc), calc.read_stimulus_and_spikes(older)
    np.testing.assert_allclose(ours[0], theirs[0], atol=1e-6)
    np.testing.assert_allclose(ours[2], theirs[2], atol=1e-6)
    for name in ("S", "KXV", "KYV", "ORDER"):
        np.testing.assert_array_equal(ours[1][name], theirs[1][name])
    p, q = doc.document_properties, expected
    for name in ("stimulus_properties", "reconstruction_properties"):
        a, b = (d["hartley_reverse_correlation"][name] for d in (p, q))
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-12)
    assert p["ngrid"]["data_dim"] == q["ngrid"]["data_dim"]

    sta, _ = calc.read_sta(doc)
    sta_matlab, _ = calc.readStaFromFile(
        mock / "mock.1_hartley_results.ngrid", q["ngrid"]["data_dim"], q["ngrid"]["data_type"]
    )
    # MATLAB's own self-test compares the tenth plane, to 1e-2
    np.testing.assert_allclose(sta[:, :, 9], sta_matlab[:, :, 9], atol=1e-2)
