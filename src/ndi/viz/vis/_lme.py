"""A linear mixed effects model of a category, with a random intercept for each group.

As vlt.stats.lme_category, plot_lme_category and plot_lme_array of
vhlab-toolbox-matlab, which vhlab-toolbox-python does not have.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, t
from vlt.plot.supersubplot import supersubplot

WITHIN, ACROSS = 2, 4  # space for a group, and between the categories
GRAY = (0.5, 0.5, 0.5)
COLORS = (
    (0, 0.4470, 0.7410),
    (0.8500, 0.3250, 0.0980),
    (0.9290, 0.6940, 0.1250),
    (0.4940, 0.1840, 0.5560),
    (0.4660, 0.6740, 0.1880),
    (0.3010, 0.7450, 0.9330),
    (0.6350, 0.0780, 0.1840),
)


@dataclass
class CategoryModel:
    """The fit of y = intercept + category + group, by maximum likelihood.

    ``estimate``, ``standard_error`` and ``p_value`` are those of the
    ``categories``: of the reference category, which is the first, and of the
    difference of each other category from it. ``random_effects`` has the
    effect of each group, ``sigma_group`` and ``sigma`` are the standard
    deviations of the groups and of the residuals, and ``data`` is the table
    that was fit.
    """

    categories: list[str]
    estimate: np.ndarray
    standard_error: np.ndarray
    p_value: np.ndarray
    degrees_of_freedom: int
    random_effects: dict[Any, float]
    sigma_group: float
    sigma: float
    log_likelihood: float
    data: pd.DataFrame


def _fit(y: np.ndarray, X: np.ndarray, group: np.ndarray, n_groups: int) -> tuple:  # noqa: N803
    """The maximum likelihood fit of a random intercept model."""
    n = y.size
    counts = np.bincount(group, minlength=n_groups)

    def at(ratio: float) -> tuple:
        """The best fit if the variance of the groups is RATIO times that of the residuals."""
        shrink = ratio / (1 + ratio * counts)

        def solve(v: np.ndarray) -> np.ndarray:  # the inverse of the covariance, times v
            sums = np.zeros((n_groups, v.shape[1]))
            np.add.at(sums, group, v)
            return v - (shrink[:, None] * sums)[group]

        XtVX = X.T @ solve(X)  # noqa: N806
        beta = np.linalg.solve(XtVX, X.T @ solve(y[:, None]))[:, 0]
        residual = y - X @ beta
        variance = residual @ solve(residual[:, None])[:, 0] / n
        effects = shrink * np.bincount(group, residual, n_groups)
        loglik = -0.5 * (n * np.log(2 * np.pi * variance) + np.log1p(ratio * counts).sum() + n)
        return loglik, beta, np.sqrt(variance * np.diag(np.linalg.inv(XtVX))), effects, variance

    grid = np.linspace(-12, 12, 49)
    best = grid[np.argmax([at(np.exp(g))[0] for g in grid])]
    found = minimize_scalar(
        lambda g: -at(np.exp(g))[0],
        bounds=(best - 0.5, best + 0.5),
        method="bounded",
        options={"xatol": 1e-10},
    )
    ratio = max((0.0, float(np.exp(found.x))), key=lambda r: at(r)[0])
    return *at(ratio), ratio


def lme_category(
    table: pd.DataFrame,
    category_name: str,
    Y_name: str,  # noqa: N803
    Y_op: Callable,  # noqa: N803
    reference: str,
    group_name: str,
    *,
    ranked: bool = False,
    log: bool = False,
) -> CategoryModel:
    """Fit a model of a category with a random intercept for each group.

    Args:
        table: The table, with one row per measurement.
        category_name: The column with the categories.
        Y_name: The column with the measurements.
        Y_op: A function of that column that gives the values to use.
        reference: The category that the others are compared with.
        group_name: The column with the groups, e.g. the animals.
        ranked: Fit the ranks of the values instead.
        log: Fit the base 10 logarithm of the values instead.

    Raises:
        ValueError: If there is no such reference category, or a value is infinite.
    """
    names = table[category_name].astype(str).to_numpy()
    others = sorted(set(names) - {reference})
    if reference not in names:
        raise ValueError(f"No category found named {reference}.")
    original = np.asarray(Y_op(table[Y_name]), dtype=float)
    values = original
    if ranked:
        values = rankdata(original, nan_policy="omit")
    elif log:
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log10(original)
    data = pd.DataFrame(
        {
            "category": names,
            "group": table[group_name].to_numpy(),
            "value": values,
            "original_data": original,
        }
    )
    used = data[~np.isnan(values)]
    if not np.all(np.isfinite(used["value"])):
        raise ValueError(f"{Y_name} has values that are infinite.")
    categories = [reference, *others]
    X = np.column_stack(  # noqa: N806
        [np.ones(len(used)), *(used["category"] == name for name in others)]
    ).astype(float)
    group, levels = pd.factorize(used["group"])
    loglik, beta, error, effects, variance, ratio = _fit(
        used["value"].to_numpy(), X, group, len(levels)
    )
    df = len(used) - len(categories)
    return CategoryModel(
        categories=categories,
        estimate=beta,
        standard_error=error,
        p_value=2 * t.sf(np.abs(beta / error), df),
        degrees_of_freedom=df,
        random_effects=dict(zip(levels, effects, strict=True)),
        sigma_group=float(np.sqrt(ratio * variance)),
        sigma=float(np.sqrt(variance)),
        log_likelihood=float(loglik),
        data=data,
    )


def plot_lme_category(
    model: CategoryModel,
    label: str,
    ax: Any,
    *,
    ranked: bool,
    log: bool,
    colors: Any,
    group_line_color: Any,
) -> None:
    """Plot the values of each category and group, with the means of the model.

    The groups are in the order of their random effects. Each has a bar at its
    mean; behind them are the mean and standard error of each category. The
    values are always the original ones, whether the model is of the ranks or
    of the logarithms.
    """
    data = model.data
    ranks = data.dropna().drop_duplicates("original_data").sort_values("original_data")

    def to_values(v: Any) -> np.ndarray:
        if log:
            return 10 ** np.asarray(v, dtype=float)
        if ranked:
            return np.interp(v, ranks["value"], ranks["original_data"], left=np.nan, right=np.nan)
        return np.asarray(v, dtype=float)

    rng = np.random.default_rng()
    levels = sorted(model.random_effects, key=model.random_effects.get)
    left, centers = 1, []
    for i, name in enumerate(model.categories):
        right = left
        mean = model.estimate[0] + (model.estimate[i] if i else 0)
        for level in levels:
            y = data["original_data"][(data["category"] == name) & (data["group"] == level)]
            if not len(y):
                continue
            center = right + WITHIN / 2
            ax.plot(
                center + (rng.random(len(y)) - 0.5) / 2,
                y,
                "o",
                color=colors[i % len(colors)],
                markersize=2,
                fillstyle="none",
                zorder=3,
            )
            ax.plot(
                [center - 0.5, center + 0.5],
                np.full(2, to_values(mean + model.random_effects[level])),
                color=group_line_color,
                linewidth=2,
                zorder=4,
            )
            right += WITHIN
        error = model.standard_error[i]
        centers.append((left + right) / 2)
        ax.plot([left, right], np.full(2, to_values(mean)), color=GRAY, linewidth=4, zorder=2)
        ax.plot(
            [centers[-1]] * 2,
            to_values([mean - error, mean + error]),
            color=GRAY,
            linewidth=4,
            zorder=2,
        )
        left = right + ACROSS
    if log:
        ax.set_yscale("log")
    ax.set_xlim(1 - WITHIN, right + WITHIN)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(label)
    ax.set_xticks(centers, model.categories)


def plot_lme_array(
    table: pd.DataFrame,
    category_name: str,
    measures: Sequence[tuple[str, str, Callable, int, int, int]],
    reference: str,
    group_name: str,
    *,
    colors: Any,
    group_line_color: Any,
) -> tuple[list[CategoryModel | None], list[CategoryModel], list[Any]]:
    """Fit and plot several measures, four to a figure.

    Args:
        table: The table, with one row per measurement.
        category_name: The column with the categories.
        measures: For each, its column, its label, a function that gives the
            values to use, whether to use their logarithm, whether to plot the
            model of the values (1) or of their ranks (2), and which of the two
            models the P values in the title are from.
        reference: The category that the others are compared with.
        group_name: The column with the groups.
        colors: The colors of the categories.
        group_line_color: The color of the means of the groups.

    Returns:
        The models of the values, those of the ranks, and the figures.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure()
    of_values, of_ranks = [], []
    for i, (name, label, op, log, plot_type, stat_type) in enumerate(measures, 1):
        ax = supersubplot(fig, 2, 2, i)
        args = (table, category_name, name, op, reference, group_name)
        try:
            of_values.append(lme_category(*args, log=bool(log)))
        except (ValueError, np.linalg.LinAlgError) as problem:
            warnings.warn(f"LME non-ranked calculation failed. {problem}", stacklevel=3)
            of_values.append(None)
            if 1 in (plot_type, stat_type):
                raise
        of_ranks.append(lme_category(*args, ranked=True))
        models = {1: of_values[-1], 2: of_ranks[-1]}
        plot_lme_category(
            models[plot_type],
            label,
            ax,
            ranked=plot_type == 2,
            log=bool(log),
            colors=colors,
            group_line_color=group_line_color,
        )
        ax.set_title("P < " + "  ".join(f"{p:.5g}" for p in models[stat_type].p_value))
        for item in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels()):
            item.set_fontsize(12)
    return of_values, of_ranks, list(fig._supersubplot_figures.values())
