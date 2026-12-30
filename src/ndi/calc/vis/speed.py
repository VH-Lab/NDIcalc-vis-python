"""The speed tuning calculators.

MATLAB equivalents: ``+ndi/+calc/+vis/`` speed_tuning.m, speed_tuning_bootstrap.m
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
from ndi.calc.tuning_fit import ndi_calc_tuning__fit
from ndi.document import ndi_document
from ndi.fun.data import readngrid, writengrid
from ndi.query import ndi_query

from vis.speed import bootstrap, extract_tuning_curve, fit_priebe_triplet, plottuning, tuningfunc

__all__ = ["speed_tuning", "speed_tuning_bootstrap"]


def _plain(value: Any) -> Any:
    """VALUE as the lists and numbers a document stores; True and False as 1 and 0."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return int(value) if isinstance(value, bool) else value


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, (list, tuple)) and len(value) == 0)


class _speed_calculator(ndi_calc_tuning__fit):  # noqa: N801
    """What the two speed tuning calculators share: their inputs and mock grid."""

    #: Name of the class in MATLAB, recorded as the app of each document.
    matlab_name = ""
    document_type = ""
    #: The parameters of the mock cells, one row per cell.
    mock_cells: np.ndarray

    def __init__(self, session: Any = None):
        super().__init__(session, self.document_type, self.document_type)
        self._name = self.matlab_name
        self.defaultParametersCanFunction = True
        self.numberOfSelfTests = len(self.mock_cells)

    def default_parameters_query(self, parameters_specification: dict) -> list[dict]:
        """The query that finds inputs: tuning curves of spatial and temporal frequency."""
        label = "stimulus_tuningcurve.independent_variable_label"
        query = (
            ndi_query("").isa("stimulus_tuningcurve")
            & ndi_query.from_search(label, "contains_string", "spatial_frequency", "")
            & ndi_query.from_search(label, "contains_string", "temporal_frequency", "")
        )
        return [{"name": "stimulus_tuningcurve_id", "query": query}]

    def is_valid_dependency_input(self, name: str, value: str) -> bool:
        """Any input found by the query is valid."""
        return True

    def _input_document(self, parameters: dict) -> ndi_document:
        for dependency in parameters["depends_on"]:
            if dependency["name"] == "stimulus_tuningcurve_id":
                found = self._session.database_search(ndi_query("base.id") == dependency["value"])
                if len(found) == 1:
                    return found[0]
        raise ValueError("Could not find the stimulus_tuningcurve document.")

    def _output_document(self, tuning_doc: ndi_document, properties: dict) -> ndi_document:
        doc = ndi_document(self.document_type, **properties)
        doc.setproperties(app=self.newdocument().document_properties["app"])
        doc.set_session_id(self._session.id())
        doc.set_dependency_value("stimulus_tuningcurve_id", tuning_doc.id)
        doc.set_dependency_value("element_id", tuning_doc.dependency_value("element_id"))
        return doc

    def generate_mock_parameters(
        self, scope: str, index: int
    ) -> tuple[dict[str, Any], list[str], np.ndarray, np.ndarray]:
        """The stimuli and responses of mock cell number INDEX.

        Args:
            scope: ``'highSNR'`` or ``'lowSNR'``; it does not change the cell.
            index: 1-based number of the cell. Numbers above
                ``numberOfSelfTests`` start again from the first.

        Returns:
            ``(param_struct, independent_variable, x, r)``. x has the columns
            spatial and temporal frequency, and its last row is NaN, for a
            blank stimulus with the response 0. (As in MATLAB,
            independent_variable lists the two names in the other order.)
        """
        P = self.mock_cells[(index - 1) % len(self.mock_cells)]  # noqa: N806
        SF, TF = np.meshgrid(  # noqa: N806
            [0.05, 0.08, 0.1, 0.2, 0.4, 0.8, 1.2], [0.5, 1, 2, 4, 8, 16, 32]
        )
        sf, tf = SF.ravel(order="F"), TF.ravel(order="F")
        x = np.vstack([np.column_stack([sf, tf]), [np.nan, np.nan]])
        r = np.append(tuningfunc(sf, tf, P), 0)
        return {"contrast": 0.5}, ["temporal_frequency", "spatial_frequency"], x, r


class speed_tuning(_speed_calculator):  # noqa: N801
    """Fit the speed tuning model of Priebe et al. (2006) to tuning curves.

    MATLAB equivalent: ``ndi.calc.vis.speed_tuning``

    Takes 'stimulus_tuningcurve' documents of responses to spatial and
    temporal frequency and makes 'speedtuning_calc' documents, with a fit where
    the speed index xi is free, one where it is 0 and one where it is 1.

    Example:
        >>> from ndi.calc.vis import speed_tuning
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = speed_tuning(session).run(DocExistsAction.REPLACE)
    """

    matlab_name = "ndi.calc.vis.speed_tuning"
    document_type = "speedtuning_calc"
    mock_cells = np.array(
        [
            # A, zeta, xi, sigma_sf, sigma_tf, sf0, tf0, with the two sigmas
            # in units of the natural logarithm (converted below)
            [5, 0, 0.2, 1, 1, 0.2, 2],
            [5, 0, 0.0001, 1, 1, 0.2, 2],
            [5, 0, 1, 1, 1, 0.2, 2],
            [5, 0, 0.0001, 1.2, 0.5, 0.2, 2],
            [5, 0, 0.0001, 1.2, 0.5, 0.8, 2],
            [5, 0, 0.0001, 1.2, 0.5, 0.2, 16],
            [5, 0, 0.0001, 1.2, 0.5, 0.8, 16],
            [5, 0, 0.0001, 0.5, 1.2, 0.2, 2],
            [5, 0, 0.0001, 0.5, 1.2, 0.8, 2],
            [5, 0, 0.0001, 0.5, 1.2, 0.2, 16],
            [5, 0, 0.0001, 0.5, 1.2, 0.8, 16],
            [5, 0, 1, 1, 1, 0.2, 2],
            [5, 0, 1, 1, 1, 0.8, 2],
            [5, 0, 1, 1, 1, 0.2, 16],
            [5, 0, 1, 1, 1, 0.8, 16],
            [1, 0, 0.5, 1, 1, np.sqrt(2) / 5, 4],
            [2, 0.5, 0.5, 1, 1, np.sqrt(2) / 5, 4],
            [2, -0.5, 0.5, 1, 1, np.sqrt(2) / 5, 4],
        ]
    ) / [1, 1, 1, np.log(10), np.log(10), 1, 1]

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'speedtuning_calc' document of one tuning curve.

        Args:
            parameters: A dict with ``depends_on``, which names the
                'stimulus_tuningcurve_id', and ``input_parameters``, which may
                have ``min_xi`` (default 0) and ``max_xi`` (default 1).
        """
        tuning_doc = self._input_document(parameters)
        limits = parameters.get("input_parameters") or {}
        speed_doc = self.calculate_speed_indexes(
            tuning_doc, min_xi=limits.get("min_xi", 0), max_xi=limits.get("max_xi", 1)
        )
        return [
            self._output_document(
                tuning_doc,
                {
                    "speedtuning_calc": _plain(parameters),
                    "speed_tuning": speed_doc.document_properties["speed_tuning"],
                },
            )
        ]

    def default_search_for_input_parameters(self) -> dict:
        """The default input parameters and query."""
        parameters: dict[str, Any] = {
            "input_parameters": {"min_xi": 0, "max_xi": 1},
            "depends_on": [],
        }
        parameters["query"] = self.default_parameters_query(parameters)
        return parameters

    def calculate_speed_indexes(
        self, tuning_doc: ndi_document, *, min_xi: float = 0, max_xi: float = 1
    ) -> ndi_document:
        """The 'speed_tuning' document of a tuning curve document.

        Args:
            tuning_doc: The 'stimulus_tuningcurve' document.
            min_xi: Lower limit of xi in the free fit.
            max_xi: Upper limit of xi in the free fit.
        """
        tc = extract_tuning_curve(self._session, tuning_doc)
        curve = tc["tuning_curve"]
        f, f_no_speed, f_fullspeed, stats = fit_priebe_triplet(
            curve["spatial_frequency"], curve["temporal_frequency"], curve["mean"], min_xi, max_xi
        )
        SF, TF = np.meshgrid(np.geomspace(0.01, 60, 14), np.geomspace(0.01, 120, 14))  # noqa: N806
        sf, tf = SF.ravel(order="F"), TF.ravel(order="F")

        def described(P: np.ndarray, suffix: str) -> dict[str, Any]:  # noqa: N803
            d = {
                "Priebe_fit_parameters": P,
                "Priebe_fit_spatial_frequencies": sf,
                "Priebe_fit_temporal_frequencies": tf,
                "Priebe_fit_values": tuningfunc(sf, tf, P),
                "Priebe_fit_speed_tuning_index": P[2],
                "Priebe_fit_spatial_frequency_preference": P[5],
                "Priebe_fit_temporal_frequency_preference": P[6],
                "sse": stats["sse" + suffix],
                "r_squared": stats["r_squared" + suffix],
            }
            if suffix:
                d["partial_r2"] = stats["partial_r2" + suffix]
                d["Priebe_fit_nested_F_test_p_value"] = stats[f"nested_F{suffix}_p_value"]
            return d

        doc = ndi_document(
            "speed_tuning",
            speed_tuning=_plain(
                {
                    "properties": tc["properties"],
                    "tuning_curve": curve,
                    "significance": tc["significance"],
                    "fit": described(f, ""),
                    "fit_no_speed": described(f_no_speed, "_no_speed"),
                    "fit_fullspeed": described(f_fullspeed, "_fullspeed"),
                }
            ),
        )
        doc.set_session_id(self._session.id())
        doc.set_dependency_value("element_id", tuning_doc.dependency_value("element_id"))
        doc.set_dependency_value("stimulus_tuningcurve_id", tuning_doc.id)
        return doc

    def plot(self, doc: ndi_document, *, fig: Any = None) -> dict[str, Any]:
        """Plot the responses and the fit of a 'speedtuning_calc' document.

        The left axes show the responses (circles) and the fit (lines; dashed
        if the cell has no significant visual response) against speed. The
        right axes show the responses as a heat map with the half-peak contour
        of the fit.

        Args:
            doc: The document.
            fig: The matplotlib figure to draw in. Default: the current figure.

        Returns:
            The dict of ``vis.speed.plottuning``, with ``fit_lines`` too.
        """
        from ndi.database_fun import ndi_document2ndi_object
        from vlt.math.vector2mesh import vector2mesh

        st = doc.document_properties["speed_tuning"]
        curve, P = st["tuning_curve"], st["fit"]["Priebe_fit_parameters"]  # noqa: N806
        SF, TF, means, _ = vector2mesh(  # noqa: N806
            curve["spatial_frequency"], curve["temporal_frequency"], curve["mean"]
        )
        p = st["significance"]["visual_response_anova_p"]
        significant = p is not None and p < 0.05
        fitted = plottuning(
            SF,
            TF,
            tuningfunc(SF, TF, P),
            marker="none",
            linestyle="-" if significant else "--",
            do_surf=False,
            fig=fig,
        )
        h = plottuning(SF, TF, means, half_contour_params=P, fig=fitted["figure"])
        h["fit_lines"] = fitted["lines"]
        h["axes"][1].set_title(f"Speed tuning:{P[2]:.5g}, pref: {P[6] / P[5]:.5g}")

        def named(owner: ndi_document, name: str) -> list[ndi_document]:
            return self._session.database_search(
                ndi_query("base.id") == owner.dependency_value(name)
            )

        epoch = ""
        for tuning_doc in named(doc, "stimulus_tuningcurve_id"):
            for scalar_doc in named(tuning_doc, "stimulus_response_scalar_id"):
                d = scalar_doc.document_properties
                epoch = (
                    f"{d['stimulus_response']['element_epochid']} "
                    f"{d['stimulus_response_scalar']['response_type']}"
                )
        for element_doc in named(doc, "element_id"):
            element = ndi_document2ndi_object(element_doc, self._session)
            h["axes"][0].set_title(f"{element.elementstring()} {epoch}", parse_math=False)
        return h


class speed_tuning_bootstrap(_speed_calculator):  # noqa: N801
    """Bootstrap the speed-tuning fit, and classify cells from the result.

    MATLAB equivalent: ``ndi.calc.vis.speed_tuning_bootstrap``

    Repeats the fit of the speed tuning model, with the speed index xi free, on
    resamples of the single trials. Every fit is stored in the binary file
    'speed_tuning_bootstrap_fits.ngrid' of a 'speedtuning_bootstrap_calc'
    document, and the document holds the indexes of
    ``vis.speed.bootstrap.indexes``, which :meth:`recompute_indexes` can
    compute again with other thresholds and no new fits.

    Example:
        >>> from ndi.calc.vis import speed_tuning_bootstrap
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = speed_tuning_bootstrap(session).run(DocExistsAction.REPLACE)
    """

    matlab_name = "ndi.calc.vis.speed_tuning_bootstrap"
    document_type = "speedtuning_bootstrap_calc"
    fitsFileName = "speed_tuning_bootstrap_fits.ngrid"  # noqa: N815
    fitColumns = (  # noqa: N815
        "A",
        "zeta",
        "xi",
        "sigma_sf",
        "sigma_tf",
        "sf0",
        "tf0",
        "sse",
        "r_squared",
    )
    # separable; speed tuned; negative coupling; preferred SF below those shown
    mock_cells = np.array(
        [
            [10, 0, 0, 0.3, 0.4, 0.2, 4],
            [10, 0, 1, 0.3, 0.4, 0.2, 4],
            [10, 0, -0.5, 0.3, 0.4, 0.2, 4],
            [5, 0, 0.5, 0.3, 0.4, 0.03, 4],
        ]
    )

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'speedtuning_bootstrap_calc' document of one tuning curve.

        Args:
            parameters: A dict with ``depends_on``, which names the
                'stimulus_tuningcurve_id', and ``input_parameters``. Those not
                given are as in :meth:`default_input_parameters`.
        """
        tuning_doc = self._input_document(parameters)
        ip = self.complete_input_parameters(parameters.get("input_parameters"))
        result, B = self.calculate_bootstrap(tuning_doc, ip)  # noqa: N806
        doc = self._output_document(
            tuning_doc,
            {
                "speedtuning_bootstrap_calc": _plain({**parameters, "input_parameters": ip}),
                "speed_tuning_bootstrap": result,
                "ngrid": {
                    "data_size": 8,
                    "data_type": "double",
                    "data_dim": list(B.shape),
                    "coordinates": [],
                },
            },
        )
        # the file waits here until the document is added to the database
        folder = Path(self._session.path) / "speed_tuning_bootstrap"
        folder.mkdir(exist_ok=True)
        fits_file = folder / f"{doc.id}_{self.fitsFileName}"
        writengrid(B, fits_file, "double")
        return [doc.add_file(self.fitsFileName, str(fits_file))]

    def calculate_bootstrap(self, tuning_doc: ndi_document, ip: dict) -> tuple[dict, np.ndarray]:
        """The point estimate, bootstrap fits and indexes of one tuning curve.

        Args:
            tuning_doc: The 'stimulus_tuningcurve' document.
            ip: All input parameters; see :meth:`complete_input_parameters`.

        Returns:
            ``(result, B)``: the 'speed_tuning_bootstrap' part of the document,
            and the bootstrap fits, one row each.
        """
        tc = extract_tuning_curve(self._session, tuning_doc)
        sf, tf = tc["spatial_frequency"], tc["temporal_frequency"]
        trials = self.trials_matrix(tc["resp"]["ind"])
        seed = "shuffle" if _is_missing(ip["bootstrapSeed"]) else ip["bootstrapSeed"]
        B, info = bootstrap.fit(  # noqa: N806
            sf,
            tf,
            trials,
            int(ip["numBootstrap"]),
            min_xi=ip["min_xi"],
            max_xi=ip["max_xi"],
            pointEstimateStartPoints=int(ip["pointEstimateStartPoints"]),
            numberStartPoints=int(ip["numberStartPoints"]),
            scaleResiduals=bool(ip["scaleResiduals"]),
            RandomSeed=seed,
            useParallel=bool(ip["useParallel"]) and self.parallel,
        )
        pe = info["pointEstimate"]
        sf_range = [float(np.min(sf)), float(np.max(sf))]
        ix = self._indexes(B, pe, ip, sf_range)
        result = {
            "properties": tc["properties"],
            "significance": tc["significance"],
            "point_estimate": {
                "Priebe_fit_parameters": pe,
                "Priebe_fit_speed_tuning_index": pe[2],
                "Priebe_fit_spatial_frequency_preference": pe[5],
                "Priebe_fit_temporal_frequency_preference": pe[6],
                "sse": info["pointEstimateSSE"],
                "r_squared": info["pointEstimateR2"],
            },
            "bootstrap": {
                "numBootstrap": ip["numBootstrap"],
                "numValid": ix["quality"]["numBootstrap"],
                "columns": self.fitColumns,
                "trials_per_condition_median": np.median(np.sum(~np.isnan(trials), axis=1)),
                "stimulus_spatial_frequency_range": sf_range,
                "stimulus_temporal_frequency_range": [np.min(tf), np.max(tf)],
            },
            "indexes": self.indexes_for_document(ix),
        }
        return _plain(result), B

    #: Set to True to let ``useParallel`` start one process per processor.
    #: MATLAB uses a parallel pool if one is open and never opens one; Python
    #: has no such pool, so by default the fits run one after another.
    parallel = False

    @staticmethod
    def _indexes(B: np.ndarray, pe: Any, ip: dict, sf_range: Any) -> dict:  # noqa: N803
        names = (
            "alpha",
            "method",
            "deltaInseparable",
            "deltaSpeedTuned",
            "tfShiftOctaves",
            "speedConstancyOctaves",
            "min_xi",
            "max_xi",
        )
        return bootstrap.indexes(B, pe, sfRange=sf_range, **{name: ip[name] for name in names})

    def default_search_for_input_parameters(self) -> dict:
        """The default input parameters and query."""
        parameters: dict[str, Any] = {
            "input_parameters": self.default_input_parameters(),
            "depends_on": [],
        }
        parameters["query"] = self.default_parameters_query(parameters)
        return parameters

    def read_bootstrap_fits(self, doc: ndi_document) -> np.ndarray:
        """The bootstrap fits of a document in the database, one row each.

        The columns are ``fitColumns``.
        """
        ngrid = doc.document_properties["ngrid"]
        f = self._session.database_openbinarydoc(doc, self.fitsFileName)
        try:
            return readngrid(f, [int(n) for n in ngrid["data_dim"]], ngrid["data_type"])
        finally:
            self._session.database_closebinarydoc(f)

    def recompute_indexes(
        self,
        doc: ndi_document,
        *,
        alpha: float | None = None,
        method: str | None = None,
        deltaInseparable: Any = None,  # noqa: N803
        deltaSpeedTuned: Any = None,  # noqa: N803
        tfShiftOctaves: Any = None,  # noqa: N803
        speedConstancyOctaves: Any = None,  # noqa: N803
    ) -> dict[str, Any]:
        """The indexes of a document again, from its stored fits.

        Options that are not given are as in the document. See
        ``vis.speed.bootstrap.indexes`` for them and for the result.

        Example:
            >>> ix = calc.recompute_indexes(doc, deltaSpeedTuned=[0.25, 0.5, 1])
            >>> ix["speedTuned"]["equivalence"]  # one value per margin
        """
        properties = doc.document_properties
        ip = self.complete_input_parameters(
            properties["speedtuning_bootstrap_calc"]["input_parameters"]
        )
        given = {
            "alpha": alpha,
            "method": method,
            "deltaInseparable": deltaInseparable,
            "deltaSpeedTuned": deltaSpeedTuned,
            "tfShiftOctaves": tfShiftOctaves,
            "speedConstancyOctaves": speedConstancyOctaves,
        }
        ip.update({k: v for k, v in given.items() if not _is_missing(v)})
        sb = properties["speed_tuning_bootstrap"]
        return self._indexes(
            self.read_bootstrap_fits(doc),
            sb["point_estimate"]["Priebe_fit_parameters"],
            ip,
            sb["bootstrap"]["stimulus_spatial_frequency_range"],
        )

    def plot(
        self,
        doc: ndi_document,
        *,
        ax: Any = None,
        suppress_x_label: bool = False,
        suppress_y_label: bool = False,
        suppress_title: bool = False,
    ) -> dict[str, Any]:
        """Plot the bootstrap distribution of the coupling index xi.

        A histogram with the point estimate (black), the confidence interval
        (red, dashed) and dotted lines at xi = 0 (separable) and xi = 1 (speed
        tuned).

        Args:
            doc: A document of this calculator, in the database.
            ax: The matplotlib axes to draw in. Default: the current axes.
            suppress_x_label: Leave out the x label.
            suppress_y_label: Leave out the y label.
            suppress_title: Leave out the title.

        Returns:
            A dict of what was drawn: ``axes``, ``histogram``, ``ci_low``,
            ``ci_high``, ``point_estimate``, ``ref0``, ``ref1``.
        """
        import matplotlib.pyplot as plt

        ax = plt.gca() if ax is None else ax
        ix = doc.document_properties["speed_tuning_bootstrap"]["indexes"]
        xi = self.read_bootstrap_fits(doc)[:, 2]
        xi = xi[~np.isnan(xi)]
        estimate, (low, high) = ix["xi"]["estimate"], ix["xi"]["ci"]
        h: dict[str, Any] = {"axes": ax}
        edges = np.histogram_bin_edges(xi, bins="auto")
        _, _, h["histogram"] = ax.hist(xi, bins=edges, weights=np.full(xi.size, 1 / xi.size))
        h["ci_low"] = ax.axvline(low, color="r", linestyle="--", linewidth=1.5)
        h["ci_high"] = ax.axvline(high, color="r", linestyle="--", linewidth=1.5)
        h["point_estimate"] = ax.axvline(estimate, color="k", linewidth=2)
        h["ref0"] = ax.axvline(0, color="b", linestyle=":")
        h["ref1"] = ax.axvline(1, color="b", linestyle=":")
        if not suppress_x_label:
            ax.set_xlabel(r"$\xi$ (spatiotemporal coupling index)")
        if not suppress_y_label:
            ax.set_ylabel("bootstrap probability")
        if not suppress_title:
            ax.set_title(
                rf"$\xi$ = {estimate:.3g} [{low:.3g}, {high:.3g}] "
                f"({100 * (1 - ix['parameters']['alpha']):g}% CI); "
                f"inseparable: {ix['inseparable']['differentFrom0']:d}; "
                f"speed tuned (Priebe): {ix['speedTuned']['priebe']:d}"
            )
        ax.spines[["top", "right"]].set_visible(False)
        return h

    @staticmethod
    def default_input_parameters() -> dict[str, Any]:
        """Every input parameter at its default value."""
        return {
            "min_xi": -4,
            "max_xi": 4,
            "numBootstrap": 200,
            "pointEstimateStartPoints": 40,
            "numberStartPoints": 5,
            "scaleResiduals": 1,
            "bootstrapSeed": [],
            "useParallel": 1,
            "alpha": 0.05,
            "method": "percentile",
            "deltaInseparable": 0.2,
            "deltaSpeedTuned": 0.5,
            "tfShiftOctaves": 1,
            "speedConstancyOctaves": 1,
        }

    @staticmethod
    def complete_input_parameters(ip_in: dict | None) -> dict[str, Any]:
        """IP_IN with the default values of the parameters it does not have.

        Warns if numBootstrap is too small for any test to reject at alpha, or
        if 0 and 1 are not both inside the limits of xi.
        """
        ip = speed_tuning_bootstrap.default_input_parameters()
        if not ip_in:
            return ip
        ip.update(ip_in)
        for name in (
            "deltaInseparable",
            "deltaSpeedTuned",
            "tfShiftOctaves",
            "speedConstancyOctaves",
        ):
            if np.ndim(ip[name]):
                ip[name] = np.ravel(ip[name]).tolist()
        n, alpha = ip["numBootstrap"], ip["alpha"]
        if 2 / (n + 1) >= alpha:
            warnings.warn(
                f"numBootstrap = {n} is too small for alpha = {alpha:g}: the smallest possible "
                f"p-value is 2/(numBootstrap+1) = {2 / (n + 1):.3g}, so no test can reject. "
                f"Use at least {int(np.ceil(2 / alpha))} resamples (200 or more is recommended).",
                stacklevel=2,
            )
        if not (ip["min_xi"] < 0 and ip["max_xi"] > 1):
            warnings.warn(
                f"min_xi/max_xi = [{ip['min_xi']:g} {ip['max_xi']:g}] do not contain 0 and 1 in "
                "their interior; the tests of xi == 0 and xi == 1 are not meaningful at a bound.",
                stacklevel=2,
            )
        return ip

    @staticmethod
    def trials_matrix(ind: Any) -> np.ndarray:
        """Single-trial responses with one row per condition, filled up with NaN."""
        rows = [np.asarray(v, dtype=float).ravel() for v in ind]
        trials = np.full((len(rows), max((r.size for r in rows), default=0)), np.nan)
        for k, row in enumerate(rows):
            trials[k, : row.size] = row
        return trials

    @staticmethod
    def indexes_for_document(ix: dict) -> dict[str, Any]:
        """The indexes as a document stores them: True and False as 1 and 0."""
        ix = dict(ix)
        parameters = dict(ix["parameters"])
        if parameters["sfRange"] is None:
            parameters["sfRange"] = []
        ix["parameters"] = parameters
        return _plain(ix)
