"""The calculator of reverse correlation with Hartley stimuli.

MATLAB equivalent: ``+ndi/+calc/+vis/hartley.m``
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from ndi.app.stimulus.decoder import ndi_app_stimulus_decoder
from ndi.calculator import ndi_calculator
from ndi.class_registry import get_class
from ndi.document import ndi_document
from ndi.element_timeseries import ndi_element_timeseries
from ndi.fun.data import readngrid, writengrid
from ndi.query import ndi_query
from ndi.time import ndi_time_clocktype, ndi_time_timereference
from vhlab_newstim.stimuli import hartleystim
from vlt.image.stack2tile import stack2tile

from vis.revcorr import (
    get_cmap,
    peak_time_profile,
    rescale_p_image,
    rotate_sta,
    sta_pipeline,
)
from vis.revcorr.display import _color_numbers

from .speed import _plain

__all__ = ["hartley"]


class _NoCommonEpoch(Exception):  # noqa: N818
    """An element has no epoch that can be matched in time to a stimulus."""


class hartley(ndi_calculator):  # noqa: N801
    """Reconstruct receptive fields by reverse correlation with Hartley stimuli.

    MATLAB equivalent: ``ndi.calc.vis.hartley``

    For each element with spikes, and each presentation of a Hartley stimulus
    (Ringach et al. 1997) while it was recorded, makes a 'hartley_calc'
    document with the average stimulus around a spike and its significance.

    Args:
        session: The NDI session.
        pixels_per_cm: The scale of the monitor that showed the stimulus. It
            is needed to know which images were shown, and it is not stored
            with the stimulus. MATLAB reads it from the global variables of
            NewStim, which are set up for each computer.

    Example:
        >>> from ndi.calc.vis import hartley
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = hartley(session, pixels_per_cm=20).run(DocExistsAction.REPLACE)
    """

    def __init__(self, session: Any = None, *, pixels_per_cm: float | None = None):
        super().__init__(session, "hartley_calc", "hartley_calc")
        self._name = "ndi.calc.vis.hartley"
        self.numberOfSelfTests = 1
        self.pixels_per_cm = pixels_per_cm

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'hartley_calc' documents of one element.

        Args:
            parameters: A dict with ``depends_on``, which names the
                'element_id' and can name one 'stimulus_presentation_id', and
                ``input_parameters``: ``T``, the time lags in seconds before
                the spike, and ``X_sample`` and ``Y_sample``, which are the
                steps of the stored pixel coordinates.

        Returns:
            One document for each presentation of a Hartley stimulus to the
            element. The files of a document wait in the folder 'hartley' of
            the session until it is added to the database. A JSON file with
            the stimulus and the spikes is written there too, and stays.
            There is a warning if the session has presentations of Hartley
            stimuli and the time of none could be found in the element.
        """
        wanted = {d["name"]: d["value"] for d in parameters["depends_on"]}
        found = self._session.database_search(ndi_query("base.id") == wanted.get("element_id", ""))
        if len(found) != 1:
            raise ValueError("Could not find the element document.")
        element = self._element(found[0])

        query = ndi_query("").isa("stimulus_presentation")
        if wanted.get("stimulus_presentation_id"):
            query = query & (ndi_query("base.id") == wanted["stimulus_presentation_id"])
        docs, unmatched = [], []
        for stim_doc in self._session.database_search(query):
            is_hartley, stimids = self.ishartleystim(stim_doc)
            if not is_hartley:
                continue
            try:
                docs.append(self._calculate_presentation(parameters, element, stim_doc, stimids[0]))
            except _NoCommonEpoch as reason:  # not recorded with this stimulus
                unmatched.append(str(reason))
        if unmatched and not docs:
            warnings.warn(
                f"None of the {len(unmatched)} presentations of Hartley stimuli could be matched "
                f"in time to {element.elementstring()}. The first reason: {unmatched[0]}",
                stacklevel=2,
            )
        return docs

    def _calculate_presentation(
        self, parameters: dict, element: Any, stim_doc: ndi_document, stimid: int
    ) -> ndi_document:
        presentation_time = ndi_app_stimulus_decoder(self._session).load_presentation_time(stim_doc)
        found = self._named(stim_doc, "stimulus_element_id")
        if len(found) != 1:
            raise ValueError("Could not find the stimulus element document.")
        stimulus_element = self._element(found[0])
        spiketimes = self._spiketimes(element, stimulus_element, stim_doc, presentation_time)
        properties = stim_doc.document_properties
        # As in MATLAB, only the first Hartley stimulus of a presentation is
        # used, and the frames of the first presentation of it.
        P = properties["stimulus_presentation"]["stimuli"][stimid - 1]["parameters"]  # noqa: N806
        events = np.asarray(presentation_time[0]["stimevents"], dtype=float).reshape(-1, 2)
        frame_times = events[events[:, 1] == 1, 0]
        if self.pixels_per_cm is None:
            raise ValueError(
                "The scale of the stimulus monitor is needed to know which Hartley stimuli were "
                "shown. Give it as hartley(session, pixels_per_cm=...)."
            )
        S, KXV, KYV, ORDER = hartleystim(P).hartleynumbers(  # noqa: N806
            pixels_per_cm=self.pixels_per_cm
        )
        epochid = properties["epochid"]["epochid"]
        if S.size != frame_times.size:
            message = (
                f"Epoch {epochid} has {frame_times.size} frames, but the stimulus has {S.size} "
                f"at {self.pixels_per_cm:g} pixels per cm. If that is not the scale of the "
                "stimulus monitor, the images are not those that were shown."
            )
            if S.size < frame_times.size:
                raise ValueError(message)
            warnings.warn(message, stacklevel=3)

        stimulus_properties = self.hartleystimdocstruct(P)
        ip = parameters["input_parameters"]
        M = int(stimulus_properties["M"])  # noqa: N806
        coordinates = {
            "T_coords": np.ravel(ip["T"]),
            "X_coords": np.arange(1, M + 1, ip["X_sample"]),
            "Y_coords": np.arange(1, M + 1, ip["Y_sample"]),
        }
        numbers = {"S": S, "KXV": KXV, "KYV": KYV, "ORDER": ORDER}
        reverse_correlation = {
            "stimulus_properties": stimulus_properties,
            "reconstruction_properties": coordinates,
            "hartley_numbers": numbers,
            "spiketimes": spiketimes,
            "frameTimes": frame_times,
        }
        folder = Path(self._session.path) / "hartley"
        folder.mkdir(exist_ok=True)
        # an element is named like 'cell | 1', and Windows allows no | in names
        name = re.sub(r'[<>:"/\\|?*]', "_", f"{epochid}_{element.elementstring()}_hartley.json")
        (folder / name).write_text(json.dumps(_plain(reverse_correlation)), encoding="utf-8")

        sta, p_val, _, _ = sta_pipeline(
            S,
            KXV,
            KYV,
            frame_times,
            spiketimes,
            coordinates["T_coords"],
            coordinates["X_coords"],
            coordinates["Y_coords"],
        )
        results = np.stack([sta[:, :, ::-1], p_val[:, :, ::-1]], axis=3)  # to match T

        # the values for each frame and spike go into files, not the document
        reverse_correlation["hartley_numbers"] = {name: [] for name in numbers}
        reverse_correlation["spiketimes"] = []
        reverse_correlation["frameTimes"] = []
        doc = ndi_document(
            "hartley_calc",
            hartley_calc=_plain(parameters),
            hartley_reverse_correlation=_plain(reverse_correlation),
            reverse_correlation={"method": "Hartley", "dimension_labels": ""},
            ngrid={
                "data_size": 8,
                "data_type": "double",
                "data_dim": list(results.shape),
                "coordinates": _plain(np.concatenate([np.ravel(c) for c in coordinates.values()])),
            },
        )
        doc.setproperties(app=self.newdocument().document_properties["app"])
        doc.set_session_id(self._session.id())
        doc.set_dependency_value("element_id", element.id)
        doc.set_dependency_value("stimulus_presentation_id", stim_doc.id)
        for name, data in (
            ("hartley_results.ngrid", results),
            ("hartley_frametimes.bin", frame_times),
            ("hartley_numbers.bin", np.column_stack(list(numbers.values()))),
            ("hartley_spiketimes.bin", spiketimes),
        ):
            path = folder / f"{doc.id}_{name}"
            self.writeDoublesToFile(path, data)
            doc = doc.add_file(name, str(path))
        return doc

    def _spiketimes(
        self, element: Any, stimulus_element: Any, stim_doc: ndi_document, presentation_time: list
    ) -> np.ndarray:
        """The spike times on the clock of the stimulus."""
        convert = self._session.syncgraph.time_convert
        device_clock = ndi_time_clocktype("dev_local_time")
        stimulus_clock = ndi_time_clocktype(presentation_time[0]["clocktype"])
        epochid = stim_doc.document_properties["epochid"]["epochid"]
        stim_timeref = ndi_time_timereference(stimulus_element, stimulus_clock, epochid, 0)

        # MATLAB reads from onset to offset of a time reference that itself
        # is at the onset, and time_convert subtracts that. So the spikes are
        # those from 0 to offset-onset on the stimulus clock, not from onset
        # to offset. Kept, so that both give the same result.
        duration = presentation_time[-1]["offset"] - presentation_time[0]["onset"]
        t0, element_timeref, message = convert(stim_timeref, 0.0, element, device_clock)
        if t0 is None:
            raise _NoCommonEpoch(message)
        t1, _, _ = convert(stim_timeref, float(duration), element, device_clock)
        _, times, _ = element.readtimeseries(element_timeref.epoch, float(t0), float(t1))
        times = np.asarray(times, dtype=float).ravel()
        if times.size == 0:
            return times
        back, _, message = convert(
            ndi_time_timereference(element, device_clock, element_timeref.epoch, 0),
            times,
            stimulus_element,
            stimulus_clock,
        )
        if back is None:
            raise ValueError(f"Could not convert the spike times: {message}")
        return np.asarray(back, dtype=float)

    def default_search_for_input_parameters(self) -> dict:
        """The default input parameters and query."""
        parameters: dict[str, Any] = {
            "input_parameters": {
                # -0.100:0.010:0.250
                "T": [k / 100 for k in range(-10, 26)],
                "X_sample": 1,
                "Y_sample": 1,
            },
            "depends_on": [],
        }
        parameters["query"] = self.default_parameters_query(parameters)
        return parameters

    def default_parameters_query(self, parameters_specification: dict) -> list[dict]:
        """The query that finds inputs: elements of the type 'spikes'."""
        query = ndi_query.from_search("element.type", "exact_string", "spikes", "")
        return [{"name": "element_id", "query": query}]

    def plot(self, doc: ndi_document, *, fig: Any = None) -> dict[str, Any]:
        """Plot the spike-triggered average of a 'hartley_calc' document.

        On the left is the average, one tile for each time lag, from left to
        right and then from top to bottom, above its significance. On the
        right is the profile in space and time at the strongest place, after
        rotating the average to its prevailing orientation, above its
        significance.

        Args:
            doc: A document of this calculator, in the database.
            fig: The matplotlib figure to draw in. Default: the current figure.

        Returns:
            A dict with ``figure`` and ``axes``: average, significance,
            profile and significance of the profile.
        """
        import matplotlib.pyplot as plt

        fig = plt.gcf() if fig is None else fig
        sta, pval = self.read_sta(doc)
        limit = np.max(np.abs(sta))
        gray = {"cmap": "gray", "vmin": -limit, "vmax": limit}
        colors = _color_numbers(get_cmap())
        significance = rescale_p_image(pval)
        planes = min(36, sta.shape[2])

        rp = doc.document_properties["hartley_reverse_correlation"]["reconstruction_properties"]
        T, Y = (np.asarray(rp[k], dtype=float) for k in ("T_coords", "Y_coords"))  # noqa: N806
        tiles = (
            rf"$\Delta$t = {1000 * np.median(np.diff(T)):g} ms per tile, "
            f"{1000 * T[0]:g} to {1000 * T[planes - 1]:g} ms"
        )
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.imshow(stack2tile(sta[:, :, :planes], 6, 6)[0][0], **gray)
        ax1.set_title(f"Spike-triggered average\n{tiles}")
        ax2 = fig.add_subplot(2, 2, 3, sharex=ax1, sharey=ax1)
        ax2.imshow(stack2tile(significance[:, :, :planes], 6, 6)[0][0], **colors)
        ax2.set_title(f"Significance\n{tiles}")
        ax1.set_axis_off()
        ax2.set_axis_off()

        _, sta_r, significance_r = rotate_sta(T, sta, significance)
        profile, profile_significance = peak_time_profile(T, sta_r, significance_r)
        half_t, half_y = np.median(np.diff(T)) / 2, np.median(np.diff(Y)) / 2
        extent = (T[0] - half_t, T[-1] + half_t, Y[-1] + half_y, Y[0] - half_y)
        ax3 = fig.add_subplot(2, 2, 2)
        ax3.imshow(profile, extent=extent, aspect="auto", interpolation="nearest", **gray)
        ax4 = fig.add_subplot(2, 2, 4, sharex=ax3, sharey=ax3)
        ax4.imshow(profile_significance, extent=extent, aspect="auto", **colors)
        ax4.set_title("Significance")
        for ax in (ax3, ax4):
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("Time lag (s)")
            ax.set_ylabel("Position, rotated to\npreferred orientation")

        # label the whole figure with the cell and the epoch
        label = ["", ""]
        for found in self._named(doc, "element_id"):
            label[0] = self._element(found).elementstring()
        for found in self._named(doc, "stimulus_presentation_id"):
            label[1] = found.document_properties["epochid"]["epochid"]
        fig.suptitle(" ".join(label), parse_math=False)
        return {"figure": fig, "axes": [ax1, ax2, ax3, ax4]}

    def _element(self, doc: ndi_document) -> Any:
        """The element of a document, with its id and epochs.

        ndi_document2ndi_object of NDI-python makes a new element with the
        same name instead, which has another id and no data.
        """
        cls = get_class(doc.document_properties["element"]["ndi_element_class"])
        if cls is None or not hasattr(cls, "readtimeseries"):
            cls = ndi_element_timeseries
        return cls(session=self._session, document=doc)

    def _named(self, doc: ndi_document, name: str) -> list[ndi_document]:
        return self._session.database_search(ndi_query("base.id") == doc.dependency_value(name))

    def _hartley_doc(self, doc_or_id: ndi_document | str) -> ndi_document:
        if not isinstance(doc_or_id, str):
            return doc_or_id
        found = self._session.database_search(ndi_query("base.id") == doc_or_id)
        if len(found) != 1:
            raise ValueError(f"No document with id {doc_or_id} found.")
        return found[0]

    def read_sta(self, doc_or_id: ndi_document | str) -> tuple[np.ndarray, np.ndarray]:
        """The spike-triggered average and its significance.

        Args:
            doc_or_id: A document of this calculator, in the database, or its id.

        Returns:
            ``(sta, pval)``, each X x Y x T. Plane k is at the lag
            ``T_coords[k]`` of the document. ``pval`` is the cumulative
            probability of each value: near 0 or near 1 is significant.
        """
        doc = self._hartley_doc(doc_or_id)
        ngrid = doc.document_properties["ngrid"]
        f = self._session.database_openbinarydoc(doc, "hartley_results.ngrid")
        try:
            return self.readStaFromFile(f, ngrid["data_dim"], ngrid["data_type"])
        finally:
            self._session.database_closebinarydoc(f)

    def read_stimulus_and_spikes(
        self, doc_or_id: ndi_document | str
    ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """The stimulus and the spikes that an average was calculated from.

        Older documents, which have these values in the document and not in
        files, can be read too.

        Args:
            doc_or_id: A document of this calculator, in the database, or its id.

        Returns:
            ``(frameTimes, hartley_numbers, spiketimes)``. The second is a
            dict with ``S``, ``KXV``, ``KYV`` and ``ORDER``, each with one
            value for each frame; see ``hartleystim.hartleynumbers``.
        """
        doc = self._hartley_doc(doc_or_id)
        names = ("S", "KXV", "KYV", "ORDER")
        if "hartley_frametimes.bin" not in doc.current_file_list():
            hrc = doc.document_properties["hartley_reverse_correlation"]
            stored = [np.ravel(hrc["hartley_numbers"][k]) for k in names]
            return (
                np.ravel(hrc["frameTimes"]),
                dict(zip(names, stored, strict=True)),
                np.ravel(hrc["spiketimes"]),
            )
        numbers = self._read_doubles(doc, "hartley_numbers.bin", 4)
        return (
            self._read_doubles(doc, "hartley_frametimes.bin", 1)[:, 0],
            dict(zip(names, numbers.T, strict=True)),
            self._read_doubles(doc, "hartley_spiketimes.bin", 1)[:, 0],
        )

    def _read_doubles(self, doc: ndi_document, filename: str, ncols: int) -> np.ndarray:
        f = self._session.database_openbinarydoc(doc, filename)
        try:
            return self.readDoublesFromFile(f, ncols)
        finally:
            self._session.database_closebinarydoc(f)

    @staticmethod
    def readStaFromFile(  # noqa: N802
        fileid_or_obj: Any, data_dim: Any, data_type: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """The average and its significance from an open file or a path.

        Args:
            fileid_or_obj: A file that is open for reading, or its path.
            data_dim: The ``data_dim`` of the document's ngrid.
            data_type: The ``data_type`` of the document's ngrid.
        """
        data = readngrid(fileid_or_obj, [int(n) for n in np.ravel(data_dim)], data_type)
        return data[:, :, :, 0], data[:, :, :, 1]

    @staticmethod
    def readDoublesFromFile(fileid_or_obj: Any, ncols: int) -> np.ndarray:  # noqa: N802
        """All of a file of doubles, as a matrix with NCOLS columns.

        Args:
            fileid_or_obj: A file that is open for reading, or its path.
            ncols: The number of columns. They are stored one after another.
        """
        if isinstance(fileid_or_obj, (str, Path)):
            data = Path(fileid_or_obj).read_bytes()
        else:
            data = fileid_or_obj.read()
        return np.frombuffer(data, dtype="<f8").reshape((-1, ncols), order="F").copy()

    @staticmethod
    def writeDoublesToFile(filename: str | Path, data: Any) -> None:  # noqa: N802
        """Write a matrix as little-endian doubles, one column after another."""
        writengrid(np.asarray(data, dtype=float), filename, "double")

    @staticmethod
    def ishartleystim(stim_presentation_doc: ndi_document) -> tuple[bool, list[int]]:
        """Does a presentation have Hartley stimuli, and which are they?

        A Hartley stimulus has the parameters M, chromhigh and K_absmax.

        Returns:
            ``(b, stimids)``: the numbers of the stimuli, counted from 1.
        """
        stimuli = stim_presentation_doc.document_properties["stimulus_presentation"]["stimuli"]
        if isinstance(stimuli, dict):  # a single stimulus from MATLAB
            stimuli = [stimuli]
        stimids = [
            k
            for k, stimulus in enumerate(stimuli, start=1)
            if {"M", "chromhigh", "K_absmax"} <= set(stimulus["parameters"])
        ]
        return bool(stimids), stimids

    @staticmethod
    def hartleystimdocstruct(hartleystim_parameters: dict) -> dict[str, Any]:
        """The parameters of a Hartley stimulus with the names used in documents."""
        names = {
            "M": "M",
            "L_max": "L_absmax",
            "K_max": "K_absmax",
            "sf_max": "sfmax",
            "fps": "fps",
            "color_high": "chromhigh",
            "color_low": "chromlow",
            "rect": "rect",
        }
        return {ours: hartleystim_parameters[theirs] for ours, theirs in names.items()}
