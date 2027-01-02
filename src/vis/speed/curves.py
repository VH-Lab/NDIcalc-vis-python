"""The speed tuning curve of a document, its half-peak contour, and its plot.

MATLAB equivalents: ``+vis/+speed/`` extract_tuning_curve.m, halfpeakcontour.m,
plottuning.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vlt.neuro.vision.speed.tuningfunc import tuningfunc

__all__ = ["extract_tuning_curve", "halfpeakcontour", "plottuning"]


def _by_stimulus(tuning_doc: Any) -> Any:
    """The tuning curve document with one row of trials per stimulus.

    MATLAB writes the individual responses with one row per repetition, and
    NDI-python with one row per stimulus. NDI-python's
    ``tuningdoc_fixcellarrays_static`` does not turn MATLAB's around. If there
    are as many repetitions as stimuli, the layout whose means are the
    ``response_mean`` of the document is used.
    """
    from ndi.document import ndi_document

    properties = dict(tuning_doc.document_properties)
    curve = properties["stimulus_tuningcurve"] = dict(properties["stimulus_tuningcurve"])
    fields = [
        f"{kind}individual_responses_{part}"
        for kind in ("", "control_")
        for part in ("real", "imaginary")
    ]
    means = np.abs(np.atleast_1d(np.asarray(curve["response_mean"], dtype=float)))
    n = means.size

    def rows(value: Any) -> list[list[float]]:
        value = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
        if any(isinstance(v, (list, tuple, np.ndarray)) for v in value):
            return [list(np.atleast_1d(v)) for v in value]
        # one repetition of every stimulus, or every repetition of one stimulus
        return [[v] for v in value] if len(value) == n else [list(value)]

    trials = {name: rows(curve[name]) for name in fields}
    real = trials["individual_responses_real"]
    if all(len(row) == n for row in real):
        turn = len(real) != n
        if not turn and n > 1:
            response = np.array(real, float) + 1j * np.array(
                trials["individual_responses_imaginary"], float
            )

            def misfit(axis: int) -> float:
                count = np.sum(~np.isnan(response), axis=axis)
                found = np.abs(np.nansum(response, axis=axis) / np.maximum(count, 1))
                return float(np.nansum(np.abs(found - means)))

            turn = misfit(0) < misfit(1)
        if turn:
            trials = {k: [list(c) for c in zip(*v, strict=True)] for k, v in trials.items()}
    curve.update(trials)
    return ndi_document(properties)


def _control_subtracted(curve: dict[str, Any]) -> list[np.ndarray]:
    """The individual responses of each stimulus minus those of its control.

    MATLAB's ``tuningcurvedoc2vhlabrespstruct`` returns these as ``ind``;
    NDI-python's (as of 74b8799) returns the responses with no subtraction.
    """
    out = []
    for real, imag, control_real, control_imag in zip(
        curve["individual_responses_real"],
        curve["individual_responses_imaginary"],
        curve["control_individual_responses_real"],
        curve["control_individual_responses_imaginary"],
        strict=True,
    ):
        response = np.atleast_1d(np.asarray(real, float)) + 1j * np.asarray(imag, float)
        control = np.atleast_1d(np.asarray(control_real, float)) + 1j * np.asarray(
            control_imag, float
        )
        difference = response - control
        out.append(np.abs(difference) if np.any(difference.imag != 0) else difference.real)
    return out


def extract_tuning_curve(session: Any, tuning_doc: Any) -> dict[str, Any]:
    """Pull the speed-tuning curve from a tuning curve document.

    MATLAB equivalent: ``vis.speed.extract_tuning_curve``

    Args:
        session: The ndi session that holds the document.
        tuning_doc: A 'stimulus_tuningcurve' document whose two independent
            variables are spatial and temporal frequency, in that order.

    Returns:
        A dict with

        - ``properties``: ``response_units`` and ``response_type``
        - ``resp``: the VH lab response structure
          (``curve``, ``ind``, ``blankind``, ``blankresp``, ...)
        - ``spatial_frequency``, ``temporal_frequency``: one value per stimulus
        - ``tuning_curve``: ``spatial_frequency``, ``temporal_frequency``,
          ``mean``, ``stddev``, ``stderr``, ``individual`` (one column per
          stimulus), ``control_stddev``, ``control_stderr``
        - ``significance``: ``visual_response_anova_p`` (with the blank) and
          ``across_stimuli_anova_p`` (without)

        As in MATLAB, ``resp['ind']`` and ``individual`` are the responses
        minus the control responses. The ``significance`` values are of the
        responses with no subtraction; see ``vis.tuningcurve_significance``.

    Raises:
        ValueError: If the 'stimulus_response_scalar' document that the tuning
            curve depends on is not found.
    """
    from ndi.app.stimulus.tuning_response import ndi_app_stimulus_tuning__response
    from ndi.query import ndi_query
    from vlt.data.cellarray2mat import cellarray2mat
    from vlt.stats.stderr import stderr

    from vis.tuningcurve_significance import tuningcurve_significance

    tuning_doc = _by_stimulus(tuning_doc)
    curve = tuning_doc.document_properties["stimulus_tuningcurve"]
    found = session.database_search(
        ndi_query("base.id") == tuning_doc.dependency_value("stimulus_response_scalar_id")
    )
    if len(found) != 1:
        raise ValueError("Could not find stimulus response scalar document.")
    properties = {
        "response_units": curve.get("response_units", ""),
        "response_type": found[0].document_properties["stimulus_response_scalar"]["response_type"],
    }

    resp = ndi_app_stimulus_tuning__response.tuningcurvedoc2vhlabrespstruct(tuning_doc)
    resp["ind"] = _control_subtracted(curve)
    blank = np.asarray(resp["blankind"], dtype=float).ravel()
    if blank.size:
        # MATLAB's std divides by n-1; NDI-python's struct divides by n
        blank_std = float(np.std(blank, ddof=1)) if blank.size > 1 else 0.0
        resp["blankresp"] = [float(np.mean(blank)), blank_std, float(stderr(blank))]
        if blank.size == 1:
            resp["blankresp"][2] = 0.0
        resp["spont"] = resp["blankresp"]

    across_stims, across_stims_blank = tuningcurve_significance(tuning_doc)

    frequencies = np.asarray(curve["independent_variable_value"], dtype=float)
    spatial_frequency, temporal_frequency = frequencies[:, 0], frequencies[:, 1]
    tuning_curve = {
        "spatial_frequency": spatial_frequency,
        "temporal_frequency": temporal_frequency,
        "mean": resp["curve"][1],
        "stddev": resp["curve"][2],
        "stderr": resp["curve"][3],
        "individual": cellarray2mat(resp["ind"]),
        "control_stddev": resp["blankresp"][1],
        "control_stderr": resp["blankresp"][2],
    }
    return {
        "properties": properties,
        "resp": resp,
        "spatial_frequency": spatial_frequency,
        "temporal_frequency": temporal_frequency,
        "tuning_curve": tuning_curve,
        "significance": {
            "visual_response_anova_p": across_stims_blank,
            "across_stimuli_anova_p": across_stims,
        },
    }


def halfpeakcontour(
    P: Any, *, MaxRadius: float = 10, RadiusStep: float = 1e-3  # noqa: N803
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The half-peak contour of a speed tuning function.

    MATLAB equivalent: ``vis.speed.halfpeakcontour``

    Searches outward from the peak (sf0, tf0), in log10 coordinates, for the
    first place where the response falls to half the peak response, in 360
    directions one degree apart.

    Args:
        P: The 7 parameters ``[A, zeta, xi, sigma_sf, sigma_tf, sf0, tf0]``.
        MaxRadius: How far to search, in log10 units.
        RadiusStep: Step of the search; the crossing is interpolated linearly.

    Returns:
        ``(X, Y, peak_sf, peak_tf)``: the spatial and temporal frequencies of
        the 360 points of the contour (NaN where there is no crossing) and of
        the peak.

    Raises:
        ValueError: If P does not have 7 elements or sf0 or tf0 is not positive.
    """
    P = np.asarray(P, dtype=float).ravel()  # noqa: N806
    if P.size != 7:
        raise ValueError(
            "P must be a 7-element parameter vector [A zeta xi sigma_sf sigma_tf sf0 tf0]."
        )
    peak_sf, peak_tf = float(P[5]), float(P[6])
    if peak_sf <= 0 or peak_tf <= 0:
        raise ValueError("The preferred frequencies sf0 (P[5]) and tf0 (P[6]) must be positive.")

    X, Y = np.full(360, np.nan), np.full(360, np.nan)  # noqa: N806
    peak = tuningfunc(peak_sf, peak_tf, P)
    if not peak > 0:
        return X, Y, peak_sf, peak_tf
    half = peak / 2
    r = np.arange(int(np.floor(MaxRadius / RadiusStep + 1e-9)) + 1) * RadiusStep
    log_sf, log_tf = np.log10(peak_sf), np.log10(peak_tf)
    for i, theta in enumerate(np.deg2rad(np.arange(360))):
        x, y = np.cos(theta), np.sin(theta)
        values = tuningfunc(10 ** (log_sf + r * x), 10 ** (log_tf + r * y), P)
        below = np.flatnonzero(values <= half)
        if below.size == 0 or below[0] == 0:
            continue
        k = below[0]
        low, high = values[k - 1], values[k]
        cross = r[k] if high == low else r[k - 1] + (half - low) * RadiusStep / (high - low)
        X[i], Y[i] = 10 ** (log_sf + cross * x), 10 ** (log_tf + cross * y)
    return X, Y, peak_sf, peak_tf


def _log_edges(centers: np.ndarray) -> np.ndarray:
    """Cell edges at the logarithmic midpoints between CENTERS."""
    c = np.log10(centers)
    if c.size == 1:
        return 10 ** np.array([c[0] - 0.5, c[0] + 0.5])
    middle = (c[:-1] + c[1:]) / 2
    return 10 ** np.concatenate([[2 * c[0] - middle[0]], middle, [2 * c[-1] - middle[-1]]])


def plottuning(
    SF: Any,  # noqa: N803
    TF: Any,  # noqa: N803
    R: Any,  # noqa: N803
    *,
    marker: str = "o",
    linestyle: str = "none",
    do_surf: bool = True,
    surf_colormap: Any = "gray",
    half_contour_params: Any = None,
    contour_color: Any = (1, 0, 0),
    contour_linewidth: float = 1.5,
    fig: Any = None,
) -> dict[str, Any]:
    """Plot speed tuning.

    MATLAB equivalent: ``vis.speed.plottuning``

    The left axes show the responses against speed (TF/SF), one color per
    spatial frequency; the right axes show a heat map of the responses against
    spatial and temporal frequency.

    Args:
        SF: Spatial frequencies as a mesh (one column per spatial frequency).
        TF: Temporal frequencies as a mesh (one row per temporal frequency).
        R: The responses, in the same shape.
        marker: Marker of the left plot.
        linestyle: Line style of the left plot.
        do_surf: Whether to draw the heat map.
        surf_colormap: Color map of the heat map.
        half_contour_params: If given, the 7 parameters of a speed tuning
            function whose peak and half-peak contour are drawn on the heat map.
        contour_color: Color of the contour.
        contour_linewidth: Line width of the contour.
        fig: The matplotlib figure to draw in. Default: the current figure.
            Axes that an earlier call made in it are drawn on again.

    Returns:
        A dict with ``figure``, ``axes`` (left and right; one if ``do_surf`` is
        False), ``lines``, ``surf``, ``contour`` and ``peak`` (None if not
        drawn).
    """
    import matplotlib.pyplot as plt

    SF, TF, R = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (SF, TF, R))  # noqa: N806
    fig = plt.gcf() if fig is None else fig
    axes = {ax.get_label(): ax for ax in fig.axes}

    def subplot(position: int, label: str) -> Any:
        return axes[label] if label in axes else fig.add_subplot(1, 2, position, label=label)

    ax = subplot(1, "vis.speed.speed")
    frequencies = np.unique(SF[~np.isnan(SF)])
    colors = plt.get_cmap("jet")(np.linspace(0, 1, frequencies.size))
    lines = []
    for sf, color in zip(frequencies, colors, strict=True):
        here = SF == sf
        speed = TF[here] / SF[here]
        order = np.argsort(speed)
        lines += ax.plot(
            speed[order], R[here][order], marker=marker, linestyle=linestyle, color=color
        )
    ax.set_xscale("log")
    ax.set_xlabel("Speed (deg/s)")
    ax.set_ylabel("Response")
    ax.spines[["top", "right"]].set_visible(False)
    h = {"figure": fig, "axes": [ax], "lines": lines, "surf": None, "contour": None, "peak": None}
    if not do_surf:
        return h

    ax = subplot(2, "vis.speed.surf")
    h["axes"].append(ax)
    sfs, tfs = np.nanmax(SF, axis=0), np.nanmax(TF, axis=1)
    h["surf"] = ax.pcolormesh(_log_edges(sfs), _log_edges(tfs), R, cmap=surf_colormap)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sfs, [f"{v:g}" for v in sfs])
    ax.set_yticks(tfs, [f"{v:g}" for v in tfs])
    ax.minorticks_off()
    ax.set_xlabel("Spatial frequency (c/deg)")
    ax.set_ylabel("Temporal frequency (Hz)")
    if half_contour_params is not None and np.size(half_contour_params):
        limits = ax.get_xlim(), ax.get_ylim()
        x, y, peak_sf, peak_tf = halfpeakcontour(half_contour_params)
        (h["contour"],) = ax.plot(
            np.append(x, x[0]),
            np.append(y, y[0]),
            "-",
            color=contour_color,
            linewidth=contour_linewidth,
        )
        (h["peak"],) = ax.plot(
            peak_sf, peak_tf, "+", color=contour_color, linewidth=contour_linewidth
        )
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    return h
