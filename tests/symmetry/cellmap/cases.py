"""The vis.oridir.cellmap symmetry case, Python side.

MATLAB counterpart: tests/+vis/+symmetry/+cellmap/ in NDIcalc-vis-matlab
(buildSession.m, computeTables.m, compareTables.m). THE TWO MUST DESCRIBE THE
SAME SESSION: every constant here has a twin there. Change them together.

``build_session`` makes a small session shaped like one of the Li et al.
(2008) dataset. ``compute_tables`` runs the cellmap functions (and the NDI
image reader) on a session and returns plain lists and numbers, the same
structure MATLAB writes with jsonencode. A maker writes that as
``expected.json`` beside its session; a reader opens the session, computes the
tables with ITS OWN functions and compares.

So a Python reader on a MATLAB artifact checks that Python reads what MATLAB
wrote -- documents, and image frames ingested in compressed segments -- and
gets the numbers MATLAB got.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

SESSION_REFERENCE = "f576"
SUBJECT = "f576@nosuchlab.org"
DAQ_SYSTEM = "vhprairieview"
PROBE_NAME, PROBE_REFERENCE, PROBE_TYPE = "tp", 1, "two-photon-imaging"

Y, X, T = 24, 32, 6
FRAMES_PER_SEGMENT = 4  # so the six frames fall in two segment files
FRAME_TIMES = np.arange(T) * 0.5 + 10
BEFORE_EPOCH = "t00001"  # exists only as documents; the "after" recording is the movie

#: name -> x, y, then (direction preference, direction index, orientation
#: index, p) before and after.
CELLS = {
    "cell_1": (8.0, 6.0, (0.0, 0.2, 0.6, 0.01), (90.0, 0.8, 0.7, 0.01)),
    "cell_2": (20.0, 10.0, (45.0, 0.1, 0.3, 0.20), (180.0, 0.9, 0.9, 0.001)),
    "cell_3": (12.0, 18.0, (270.0, 0.6, 0.5, 0.04), (270.0, 0.3, 0.4, 0.04)),
    "cell_4": (26.0, 20.0, (135.0, 0.7, 0.8, 0.03), (135.0, 0.7, 0.8, 0.50)),
}
REGISTRATION = {"depth": 150, "offset_x": 3, "offset_y": 2, "drift_x": 1, "drift_y": 0.5}
APPROACH_BEFORE = "approach: before artificial visual stimulation"
APPROACH_AFTER = "approach: after artificial visual stimulation"
PURPOSE_DIRECTION = "purpose: assessing direction of motion tuning"
PURPOSE_OTHER = "purpose: assessing spatial frequency tuning"
OTHER_EPOCH = "t00009"
ANGLES = [0.0, 90.0, 180.0, 270.0, 45.0]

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


def movie() -> np.ndarray:
    """(Y, X, 1, 1, T) uint16: 200 + 100*t + 5*y + x, counting t, y, x from 0."""
    t, y, x = np.meshgrid(np.arange(T), np.arange(Y), np.arange(X), indexing="ij")
    stack = (200 + 100 * t + 5 * y + x).astype(np.uint16)
    return np.moveaxis(stack, 0, -1).reshape(Y, X, 1, 1, T)


def build_session(dirname: Path) -> tuple[Any, str]:  # noqa: C901
    """Build the session in ``dirname``; returns (session, id of the "after" epoch).

    The raw movie is ingested (in blosc-zstd segments of FRAMES_PER_SEGMENT
    frames) and then DELETED, so a reader can only get frames from the
    ingested documents -- the situation of a dataset downloaded from NDI
    Cloud.
    """
    import tifffile
    from ndi.daq.reader.image.ndr import ndi_daq_reader_image_ndr
    from ndi.daq.system_image import ndi_daq_system_image
    from ndi.element_timeseries import ndi_element_timeseries
    from ndi.file.navigator import ndi_file_navigator
    from ndi.session.dir import ndi_session_dir
    from ndi.subject import ndi_subject

    dirname.mkdir(parents=True)
    raw = [
        dirname / "movie.tif",
        dirname / "movie_frametimes.txt",
        dirname / "movie.epochprobemap.ndi",
    ]
    tifffile.imwrite(raw[0], np.moveaxis(movie()[:, :, 0, 0, :], -1, 0))
    np.savetxt(raw[1], FRAME_TIMES, fmt="%.10g")
    raw[2].write_text(
        "name\treference\ttype\tdevicestring\tsubjectstring\n"
        f"{PROBE_NAME}\t{PROBE_REFERENCE}\t{PROBE_TYPE}\t{DAQ_SYSTEM}:image1\t{SUBJECT}\n"
    )
    S = ndi_session_dir(SESSION_REFERENCE, dirname)  # noqa: N806
    S.database_add(ndi_subject(SUBJECT, "").newdocument())
    nav = ndi_file_navigator(
        session=S,
        fileparameters=["#.tif", "#.epochprobemap.ndi"],
        epochprobemap_class="ndi.epoch.epochprobemap_daqsystem",
        epochprobemap_fileparameters=[r"(.*)\.epochprobemap.ndi"],
    )
    S.daqsystem_add(ndi_daq_system_image(DAQ_SYSTEM, nav, ndi_daq_reader_image_ndr("tiffstack")))
    S.cache.clear()
    dev = S.daqsystem_load(name=DAQ_SYSTEM)
    dev = dev[0] if isinstance(dev, list) else dev
    with _image_ingestion(FRAMES_PER_SEGMENT * Y * X * 2, "blosc-zstd"):
        ok, _ = dev.ingest(ShowProgress=False)
    assert ok, "ingestion failed"
    S.cache.clear()

    probe = S.getprobes(type=PROBE_TYPE)[0]
    after_epoch = probe.epochtable()[0][0]["epoch_id"]

    def add(doc_type, dependencies, **properties):
        doc = S.newdocument(doc_type, **properties)
        for name, value in dependencies.items():
            doc.set_dependency_value(name, value)
        S.database_add(doc)
        return doc.id

    for epoch, names in (
        (BEFORE_EPOCH, (APPROACH_BEFORE, PURPOSE_DIRECTION)),
        (after_epoch, (APPROACH_AFTER, PURPOSE_DIRECTION)),
        (OTHER_EPOCH, (PURPOSE_OTHER,)),
    ):
        for name in names:
            add(
                "metadata/openminds_stimulus",
                {"stimulus_element_id": probe.id},
                **{"epochid.epochid": epoch, "openminds.fields": {"name": name}},
            )

    add(
        "data/imageFieldRegistration",
        {"image_element_id": probe.id},
        **{
            "epochid.epochid": after_epoch,
            "imageFieldRegistration.group_name": "stack1",
            "imageFieldRegistration.reference_epochid": after_epoch,
            "imageFieldRegistration.depth": REGISTRATION["depth"],
            "imageFieldRegistration.offset_x": REGISTRATION["offset_x"],
            "imageFieldRegistration.offset_y": REGISTRATION["offset_y"],
            "imageFieldRegistration.initial_drift_x": REGISTRATION["drift_x"],
            "imageFieldRegistration.initial_drift_y": REGISTRATION["drift_y"],
            "imageFieldRegistration.has_drift_correction": 1,
        },
    )

    for name, (cx, cy, before, after) in CELLS.items():
        cell = ndi_element_timeseries(
            session=S,
            name=name,
            reference=1,
            type="roi",
            underlying_element=probe,
            direct=False,
            subject_id=probe.subject_id,
        )
        S.database_add(cell.newdocument())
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
        for epoch, (pref, di, oi, p) in ((BEFORE_EPOCH, before), (after_epoch, after)):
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

    # only the ingested copy of the movie is left
    for f in raw:
        f.unlink()
    for f in dirname.glob(".movie*"):  # the epoch id / probe map side files of the raw epoch
        f.unlink()
    S.cache.clear()
    return S, after_epoch


class _image_ingestion:  # noqa: N801
    """Pin the image-ingestion preferences for one ingest (nothing is saved)."""

    def __init__(self, segment_bytes: float, codec: str):
        self.values = {
            "Ingestion.Image.Segment_Size": segment_bytes,
            "Ingestion.Image.Segment_Codec": codec,
        }

    def __enter__(self):
        import ndi.preferences

        self.real_get = ndi.preferences.get
        ndi.preferences.get = lambda path: self.values.get(path, self.real_get(path))
        return self

    def __exit__(self, *exc):
        import ndi.preferences

        ndi.preferences.get = self.real_get


# ---------------------------------------------------------------------------
# what a maker writes and a reader recomputes
# ---------------------------------------------------------------------------


def compute_tables(S: Any, after_epoch: str) -> dict[str, Any]:  # noqa: N803
    """The cellmap tables of a session, as plain lists (see the module docstring).

    Rows are in a fixed order (by epoch id, then cell name) and cells are
    named, so nothing depends on document ids or on the order the database
    returns documents. Nothing here is an index, so there is no 0-or-1
    question between the languages.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import ndi.fun.data
    import ndi.fun.doc_table

    import vis.oridir.cellmap as cellmap

    out: dict[str, Any] = {"afterEpoch": after_epoch}

    fit = cellmap.fitTable(S)
    roi, _probes = ndi.fun.doc_table.roiElement(S)
    fit = fit.merge(roi[["elementId", "elementName"]], on="elementId").sort_values(
        ["epochid", "elementName"]
    )
    out["fitTable"] = {
        c: fit[c].tolist()
        for c in (
            "elementName",
            "epochid",
            "directionPreference",
            "directionIndex",
            "orientationIndex",
            "visualResponseP",
            "acrossStimuliP",
        )
    }

    cond = cellmap.epochConditions(S).sort_values("epochid")
    out["epochConditions"] = {
        "epochid": cond["epochid"].tolist(),
        # the names in the order of the alphabet, not of the database
        "approach": ["|".join(sorted(a.split(","))) for a in cond["approach"]],
        "isBefore": [bool(v) for v in cond["isBefore"]],
        "isAfter": [bool(v) for v in cond["isAfter"]],
        "isDirection": [bool(v) for v in cond["isDirection"]],
    }

    choices, _ = cellmap.fieldChoices(S)
    choices = choices.sort_values("epochid")
    out["fieldChoices"] = {
        "probeName": choices["probeName"].tolist(),
        "probeReference": [float(v) for v in choices["probeReference"]],
        "epochid": choices["epochid"].tolist(),
        "numFits": [float(v) for v in choices["numFits"]],
    }

    for coordinates in ("image", "stack", "stored"):
        t, probe, _ = cellmap.fieldData(S, Epoch=after_epoch, Coordinates=coordinates)
        t = t.sort_values("elementName")
        out[f"fieldData_{coordinates}"] = {
            "elementName": t["elementName"].tolist(),
            "x": [float(v) for v in t["x"]],
            "y": [float(v) for v in t["y"]],
            "depth": [float(v) for v in t["depth"]],
        }

    t, probe, _ = cellmap.fieldData(S, Epoch=after_epoch)
    fig, ax = plt.subplots()
    try:
        t, _ = cellmap.plotSymbols(ax, t)
    finally:
        plt.close(fig)
    t = t.sort_values("elementName")
    out["symbols"] = {
        "elementName": t["elementName"].tolist(),
        "plotted": [bool(v) for v in t["plotted"]],
        "hasArrow": [bool(v) for v in t["hasArrow"]],
    }

    # the image, read from the ingested segments
    out["meanImage"] = ndi.fun.data.meanImage(probe, after_epoch, NumFrames=3).tolist()
    n = probe.numframes(after_epoch)
    t_last = float(probe.samples2times(after_epoch, [n - 1])[0])  # frame indexes count from 0 here
    frames, _, _ = probe.readframes(after_epoch, t_last - 1e-6, t_last + 1e-6)
    out["numFrames"] = float(n)
    out["lastFrameTime"] = t_last
    out["lastFrame"] = np.asarray(frames, dtype=float)[:, :, 0, 0, 0].tolist()

    colors, _ = cellmap.angleColors(ANGLES, 360)
    out["angleColors"] = colors.tolist()
    return out


def compare_tables(actual: Any, expected: Any, where: str = "") -> list[str]:
    """Differences between two results of compute_tables (one of them read from JSON).

    MATLAB's jsonencode writes a one-element array as a bare value and NaN as
    null, so shapes are compared after flattening and null is read as NaN.
    """
    problems: list[str] = []
    if isinstance(actual, dict):
        if not isinstance(expected, dict):
            return [f"{where}: expected a table, found {type(expected).__name__}"]
        for key in sorted(set(actual) | set(expected)):
            if key not in actual or key not in expected:
                problems.append(
                    f"{where}.{key}: only in {'expected' if key in expected else 'actual'}"
                )
            else:
                problems += compare_tables(actual[key], expected[key], f"{where}.{key}".strip("."))
        return problems
    a, e = _flat(actual), _flat(expected)
    if len(a) != len(e):
        return [f"{where}: {len(a)} value(s) here, {len(e)} expected"]
    for i, (x, y) in enumerate(zip(a, e, strict=True)):
        if isinstance(x, str) or isinstance(y, str):
            same = x == y
        elif isinstance(x, bool) or isinstance(y, bool):
            same = bool(x) == bool(y)
        else:
            x, y = float("nan") if x is None else float(x), float("nan") if y is None else float(y)
            same = (np.isnan(x) and np.isnan(y)) or abs(x - y) <= 1e-9
        if not same:
            problems.append(f"{where}[{i}]: {x!r} here, {y!r} expected")
            if len(problems) >= 5:
                problems.append(f"{where}: ...")
                break
    return problems


def _flat(value: Any) -> list[Any]:
    """A value, list or nested list as one flat list (row-major)."""
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for v in value:
            out += _flat(v)
        return out
    return [value]
