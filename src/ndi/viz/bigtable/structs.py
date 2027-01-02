"""Selected values of calculator documents, for one row of a table.

MATLAB equivalents: ``+ndi/+viz/+bigtable/`` contrast_struct.m, dir_struct.m,
freq_struct.m, element_struct.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ndi.query import ndi_query
from vlt.math.bandwidth import bandwidth
from vlt.math.rectify import rectify

__all__ = ["contrast_struct", "dir_struct", "element_struct", "freq_struct"]

F1F0 = (
    ("f0_empirical", "f0"),
    ("f1_empirical", "f1"),
    ("f1f0_ratio", "f1f0_ratio"),
    ("f1f0_2f1overf1f0", "f1f0_2f1overf1f0"),
)


def _array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _number(value: Any) -> float:
    return float(_array(value))


def _mat2str(value: Any) -> str:
    """The text MATLAB's mat2str makes of VALUE when it was read from a document.

    A list of numbers is a column in MATLAB.
    """

    def one(x: float) -> str:
        if np.isnan(x):
            return "NaN"
        return ("Inf" if x > 0 else "-Inf") if np.isinf(x) else f"{x:.15g}"

    a = _array(value)
    if a.size == 1:
        return one(a.item())
    if a.size == 0:
        return "zeros(0,0)"
    a = a.reshape(-1, 1) if a.ndim == 1 else a
    return "[" + ";".join(" ".join(one(x) for x in row) for row in a) + "]"


def _first(values: np.ndarray, largest: bool) -> int:
    """Where the largest or smallest of VALUES is; 0 if all are NaN."""
    if np.all(np.isnan(values)):
        return 0
    return int(np.nanargmax(values) if largest else np.nanargmin(values))


def _common(
    fit_doc: Any, stimulus_response_doc: Any, response_type: str, tune_info: dict, x_axis_name: str
) -> tuple[dict[str, Any], int, int]:
    """The values all tuning curves have, and where the lowest and highest x are."""
    curve = tune_info["tuning_curve"]
    x, mean = _array(curve[x_axis_name]).ravel(), _array(curve["mean"]).ravel()
    low, high = _first(x, False), _first(x, True)
    least, most = _first(mean, False), _first(mean, True)
    s = {
        "tuning_curve_doc": fit_doc.id,
        "stimulus_response_doc": stimulus_response_doc.id,
        "response_type": response_type,
        "visual_response_anova_p": _number(tune_info["significance"]["visual_response_anova_p"]),
        "across_stimuli_anova_p": _number(tune_info["significance"]["across_stimuli_anova_p"]),
        "low_x_value": float(x[low]),
        "high_x_value": float(x[high]),
        "x_values": _mat2str(curve[x_axis_name]),
        "mean_values": _mat2str(curve["mean"]),
        "stddev_values": _mat2str(curve["stddev"]),
        "stderr_values": _mat2str(curve["stderr"]),
        "empirical_max_response_value": float(mean[most]),
        "empirical_max_response_location": float(x[most]),
        "empirical_min_response_value": float(mean[least]),
        "empirical_min_response_location": float(x[least]),
    }
    return s, low, high


def _f1f0(f1f0_struct: dict | None) -> dict[str, float]:
    return {name: f1f0_struct[key] if f1f0_struct else np.nan for name, key in F1F0}


def contrast_struct(
    fit_doc: Any,
    stimulus_response_doc: Any,
    response_type: str,
    f1f0_struct: dict | None,
    *,
    prefix: str = "",
    property_name: str = "contrast_tuning",
    x_axis_name: str = "contrast",
) -> dict[str, Any]:
    """The results of a 'contrasttuning_calc' document, for one row of a table.

    MATLAB equivalent: ndi.viz.bigtable.contrast_struct

    Args:
        fit_doc: The document.
        stimulus_response_doc: The 'stimulus_response_scalar' document it was
            made from.
        response_type: Its response type, e.g. ``'mean'``.
        f1f0_struct: A dict with ``f0``, ``f1``, ``f1f0_ratio`` and
            ``f1f0_2f1overf1f0``, or None, which gives NaN for these.
        prefix: Text to put before every name.
        property_name: The part of the document with the results.
        x_axis_name: The field with the stimulus values.
    """
    info = fit_doc.document_properties[property_name]
    s, _, _ = _common(fit_doc, stimulus_response_doc, response_type, info, x_axis_name)
    s["empirical_control_individual"] = 0
    s.update(_f1f0(f1f0_struct))
    s.update({f"fitless_{k}": v for k, v in info["fitless"].items()})
    for k, v in info["fit"].items():
        s[f"fit_{k}"] = v if isinstance(v, str) or np.size(v) <= 1 else _mat2str(v)
    return {prefix + k: v for k, v in s.items()}


def dir_struct(
    fit_doc: Any,
    stimulus_response_doc: Any,
    response_type: str,
    f1f0_struct: dict | None,
    *,
    prefix: str = "",
    property_name: str = "orientation_direction_tuning",
    x_axis_name: str = "direction",
) -> dict[str, Any]:
    """The results of an 'oridirtuning_calc' document, for one row of a table.

    MATLAB equivalent: ndi.viz.bigtable.dir_struct

    See :func:`contrast_struct` for the arguments.
    """
    info = fit_doc.document_properties[property_name]
    s, _, _ = _common(fit_doc, stimulus_response_doc, response_type, info, x_axis_name)
    s["empirical_control_individual"] = _mat2str(info["tuning_curve"]["control_individual"])
    s.update(_f1f0(f1f0_struct))
    s.update({f"vector_{k}": v for k, v in info["vector"].items()})
    as_text = (
        "double_gaussian_parameters",
        "double_gaussian_fit_angles",
        "double_gaussian_fit_values",
    )
    s.update({f"fit_{k}": _mat2str(v) if k in as_text else v for k, v in info["fit"].items()})
    return {prefix + k: v for k, v in s.items()}


def freq_struct(
    tuning_doc: Any,
    stimulus_response_doc: Any,
    response_type: str,
    f1f0_struct: dict,
    *,
    property_name: str,
    x_axis_name: str,
    prefix: str = "",
) -> dict[str, Any]:
    """The results of a spatial or temporal frequency tuning document, for one row of a table.

    MATLAB equivalent: ndi.viz.bigtable.freq_struct

    See :func:`contrast_struct` for the arguments; here ``f1f0_struct``,
    ``property_name`` and ``x_axis_name`` have to be given. The ``ultimate``
    values are those of the difference of gaussians fit, or, if its preferred
    frequency is not among the stimuli, the ones found without a fit.
    """
    info = tuning_doc.document_properties[property_name]
    s, low, high = _common(tuning_doc, stimulus_response_doc, response_type, info, x_axis_name)
    s["empirical_control_mean"] = float(np.mean(_array(info["tuning_curve"]["control_mean"])))
    s.update({name: f1f0_struct[key] for name, key in F1F0})
    mean = _array(info["tuning_curve"]["mean"]).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, k in (("low", low), ("high", high)):
            s[f"empirical_{name}_pass_index"] = float(
                rectify(mean[k]) / rectify(mean[_first(mean, True)])
            )
    for fit in ("fitless", "fit_dog"):
        for k in ("L50", "Pref", "H50"):
            s[f"{fit}_{k}"] = _number(info[fit][k])
        s[f"{fit}_bandwidth"] = bandwidth(s[f"{fit}_L50"], s[f"{fit}_H50"])
    parameters = _array(info["fit_dog"]["parameters"]).ravel()
    if parameters.size == 4:  # spatial frequency fits are stored without the offset, which is 0
        parameters = np.append(0, parameters)
    elif parameters.size < 4:  # the fit failed
        parameters = np.full(5, np.nan)
    for k, name in enumerate(("offset", "a1", "b1", "a2", "b2")):
        s[f"fit_dog_{name}"] = float(parameters[k])
    outside = s["fit_dog_Pref"] > s["high_x_value"] or s["fit_dog_Pref"] < s["low_x_value"]
    for k in ("L50", "Pref", "H50", "bandwidth"):
        s[f"ultimate_{k}"] = s[f"{'fitless' if outside else 'fit_dog'}_{k}"]
    s["ultimate_method"] = "empirical" if outside else "dog_fit"
    return {prefix + k: v for k, v in s.items()}


def element_struct(S: Any, element_doc: Any) -> dict[str, Any]:  # noqa: N803
    """The name, type and subject of an element, for one row of a table.

    MATLAB equivalent: ndi.viz.bigtable.element_struct

    Args:
        S: The ndi session or dataset.
        element_doc: The 'element' document.

    Raises:
        ValueError: If the subject is not in the database.
    """
    e = element_doc.document_properties
    s = {
        "element_full_name": f"{e['element']['name']} | {e['element']['reference']}",
        "element_name": e["element"]["name"],
        "element_reference": e["element"]["reference"],
        "element_class": e["element"]["ndi_element_class"],
        "element_type": e["element"]["type"],
        "element_doc_id": e["base"]["id"],
        "element_session_id": e["base"]["session_id"],
    }
    found = S.database_search(ndi_query("base.id") == element_doc.dependency_value("subject_id"))
    if not found:
        raise ValueError(f"Could not find subject for element {s['element_full_name']}.")
    s["subject_name"] = found[0].document_properties["subject"]["local_identifier"]
    return s
