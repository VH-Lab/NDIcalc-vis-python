"""A small NDI session shaped like one of the Li et al. (2008) dataset.

One two-photon imaging probe with one real, ingested movie epoch, four cells
(ROI elements) with positions, a registration document, and orientation /
direction fits for two recordings: one labeled as made before artificial
visual stimulation and one after. The "after" recording is the real epoch, so
its frames can be read; the "before" recording exists only as documents.

Nothing here comes from the published dataset.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

tifffile = pytest.importorskip("tifffile")

from ndi.daq.reader.image.ndr import ndi_daq_reader_image_ndr  # noqa: E402
from ndi.daq.system_image import ndi_daq_system_image  # noqa: E402
from ndi.element_timeseries import ndi_element_timeseries  # noqa: E402
from ndi.file.navigator import ndi_file_navigator  # noqa: E402
from ndi.gui.component.ProgressBarWindow import (  # noqa: E402
    ndi_gui_component_ProgressBarWindow as PBW,
)
from ndi.session.dir import ndi_session_dir  # noqa: E402
from ndi.subject import ndi_subject  # noqa: E402

Y, X, T = 24, 32, 6
BEFORE_EPOCH = "t00001"

#: name -> (x, y, {epoch: (direction preference, direction index, orientation index, p)})
#: The "after" epoch is filled in by the fixture, once its id is known.
CELLS = {
    "cell_1": (8.0, 6.0, [(0.0, 0.2, 0.6, 0.01), (90.0, 0.8, 0.7, 0.01)]),
    "cell_2": (20.0, 10.0, [(45.0, 0.1, 0.3, 0.20), (180.0, 0.9, 0.9, 0.001)]),
    "cell_3": (12.0, 18.0, [(270.0, 0.6, 0.5, 0.04), (270.0, 0.3, 0.4, 0.04)]),
    "cell_4": (26.0, 20.0, [(135.0, 0.7, 0.8, 0.03), (135.0, 0.7, 0.8, 0.50)]),
}


#: The least a 'stimulus_tuningcurve' document needs to pass its schema: two
#: directions, one response each. The viewers do not read these values.
TUNING_CURVE = {
    "independent_variable_label": ["Direction"],
    "independent_variable_value": [[0], [180]],
    "stimid": [[1], [2]],
    "response_mean": [[1, 2]],
    "response_stddev": [[0, 0]],
    "response_stderr": [[0, 0]],
    "individual_responses_real": [[1, 2]],
    "individual_responses_imaginary": [[0, 0]],
    "stimulus_presentation_number": [[1, 2]],
    "control_stimid": [[3]],
    "control_response_mean": [[0, 0]],
    "control_response_stddev": [[0, 0]],
    "control_response_stderr": [[0, 0]],
    "control_individual_responses_real": [[0, 0]],
    "control_individual_responses_imaginary": [[0, 0]],
}


@pytest.fixture(autouse=True)
def _silent_progress_bars():
    previous = PBW.silentModeDefault()
    PBW.silentModeDefault(True)
    yield
    PBW.silentModeDefault(previous)


def _movie() -> np.ndarray:
    """(Y, X, 1, 1, T) uint16; frame t is a ramp plus 100*t."""
    t, y, x = np.meshgrid(np.arange(T), np.arange(Y), np.arange(X), indexing="ij")
    stack = (200 + 100 * t + 5 * y + x).astype(np.uint16)
    return np.moveaxis(stack, 0, -1).reshape(Y, X, 1, 1, T)


@pytest.fixture
def li2008_like(tmp_path):
    """dict with session, probe, afterEpoch, beforeEpoch, cells, movie."""
    d = tmp_path / "f576"
    d.mkdir()
    movie = _movie()
    tifffile.imwrite(d / "movie.tif", np.moveaxis(movie[:, :, 0, 0, :], -1, 0))
    np.savetxt(d / "movie_frametimes.txt", np.arange(T) * 0.5 + 10, fmt="%.6f")
    (d / "movie.epochprobemap.ndi").write_text(
        "name\treference\ttype\tdevicestring\tsubjectstring\n"
        "tp\t1\ttwo-photon-imaging\tvhprairieview:image1\tf576@nosuchlab.org\n"
    )
    S = ndi_session_dir("f576", d)  # noqa: N806
    S.database_add(ndi_subject("f576@nosuchlab.org", "").newdocument())
    nav = ndi_file_navigator(
        session=S,
        fileparameters=["#.tif", "#.epochprobemap.ndi"],
        epochprobemap_class="ndi.epoch.epochprobemap_daqsystem",
        epochprobemap_fileparameters=[r"(.*)\.epochprobemap.ndi"],
    )
    dev = ndi_daq_system_image("vhprairieview", nav, ndi_daq_reader_image_ndr("tiffstack"))
    S.daqsystem_add(dev)
    S.cache.clear()
    loaded = S.daqsystem_load(name="vhprairieview")
    loaded = loaded[0] if isinstance(loaded, list) else loaded
    ok, _ = loaded.ingest(ShowProgress=False)
    assert ok
    S.cache.clear()

    probe = S.getprobes(type="two-photon-imaging")[0]
    after_epoch = probe.epochtable()[0][0]["epoch_id"]
    subject_id = probe.subject_id

    def add(doc_type, dependencies, **properties):
        doc = S.newdocument(doc_type, **properties)
        for name, value in dependencies.items():
            doc.set_dependency_value(name, value)
        S.database_add(doc)
        return doc.id

    # which recording was made when
    for epoch, when in ((BEFORE_EPOCH, "before"), (after_epoch, "after")):
        for name in (
            f"Recording {when} artificial visual stimulation",
            "Assessing direction of motion tuning",
        ):
            add(
                "metadata/openminds_stimulus",
                {"stimulus_element_id": probe.id},
                **{
                    "epochid.epochid": epoch,
                    "openminds.openminds_type": "https://openminds.om-i.org/types/Technique",
                    "openminds.fields": {"name": name},
                },
            )
    # a recording with another purpose
    add(
        "metadata/openminds_stimulus",
        {"stimulus_element_id": probe.id},
        **{
            "epochid.epochid": "t00009",
            "openminds.fields": {"name": "Assessing orientation tuning"},
        },
    )

    add(
        "data/imageFieldRegistration",
        {"image_element_id": probe.id},
        **{
            "epochid.epochid": after_epoch,
            "imageFieldRegistration.group_name": "stack1",
            "imageFieldRegistration.reference_epochid": after_epoch,
            "imageFieldRegistration.depth": 150,
            "imageFieldRegistration.offset_x": 3,
            "imageFieldRegistration.offset_y": 2,
            "imageFieldRegistration.initial_drift_x": 1,
            "imageFieldRegistration.initial_drift_y": 0.5,
            "imageFieldRegistration.has_drift_correction": 1,
        },
    )

    cells = {}
    for name, (cx, cy, fits) in CELLS.items():
        cell = ndi_element_timeseries(
            session=S,
            name=name,
            reference=1,
            type="roi",
            underlying_element=probe,
            direct=False,
            subject_id=subject_id,
        )
        S.database_add(cell.newdocument())
        cells[name] = cell.id
        add(
            "data/imageROI",
            {"element_id": cell.id, "image_element_id": probe.id},
            **{
                "epochid.epochid": after_epoch,
                "imageROI.centroid_x": cx,
                "imageROI.centroid_y": cy,
                "imageROI.n_vertices": 4,
                "imageROI.vertices_x": [cx - 1, cx + 1, cx + 1, cx - 1],
                "imageROI.vertices_y": [cy - 1, cy - 1, cy + 1, cy + 1],
                "imageROI.image_size": [Y, X],
            },
        )
        for epoch, (pref, di, oi, p) in zip((BEFORE_EPOCH, after_epoch), fits, strict=True):
            srs = add(
                "stimulus/stimulus_response_scalar",
                {
                    "element_id": cell.id,
                    "stimulator_id": probe.id,
                    "stimulus_presentation_id": probe.id,
                    "stimulus_control_id": probe.id,
                    "stimulus_response_scalar_parameters_id": probe.id,
                },
                **{
                    "stimulus_response.element_epochid": epoch,
                    "stimulus_response.stimulator_epochid": epoch,
                    "stimulus_response_scalar.response_type": "mean",
                },
            )
            tc = add(
                "stimulus/stimulus_tuningcurve",
                {"element_id": cell.id, "stimulus_response_scalar_id": srs},
                **{f"stimulus_tuningcurve.{k}": v for k, v in TUNING_CURVE.items()},
            )
            add(
                "calc/oridirtuning_calc",
                {"element_id": cell.id, "stimulus_tuningcurve_id": tc},
                **{
                    "orientation_direction_tuning.fit.direction_angle_preference": pref,
                    "orientation_direction_tuning.fit.direction_preferred_null_ratio": di,
                    "orientation_direction_tuning.fit.orientation_preferred_orthogonal_ratio": oi,
                    "orientation_direction_tuning.significance.visual_response_anova_p": p,
                    "orientation_direction_tuning.significance.across_stimuli_anova_p": p,
                },
            )
    return {
        "session": S,
        "probe": probe,
        "afterEpoch": after_epoch,
        "beforeEpoch": BEFORE_EPOCH,
        "cells": cells,
        "movie": movie,
    }
