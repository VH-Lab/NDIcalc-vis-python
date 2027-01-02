"""The example dataset of the calculators paper, and its example cells.

MATLAB equivalents: ``+ndi/+calc/+paperFigures/`` exampleCells.m,
findElements.m, lastHartley.m, openDataset.m
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from operator import or_
from pathlib import Path
from typing import Any

from ndi.document import ndi_document
from ndi.query import ndi_query

__all__ = ["exampleCells", "findElements", "lastHartley", "openDataset"]

CLOUD_DATASET_ID = "6acfaec58756f8d8d66f67a9"


def exampleCells(study: str) -> list[tuple[str, int]]:  # noqa: N802
    """The example cells that the paper shows from each session of its dataset.

    MATLAB equivalent: ndi.calc.paperFigures.exampleCells

    Args:
        study: ``'griswold'``, the session from Griswold and Van Hooser (2025),
            for all calculators but those of speed tuning and Hartley stimuli;
            these are the first 15 cells, in name order, with orientation and
            direction results. Or ``'suarezCasanova'``, the session from the
            study of Suarez Casanova et al., for those two.

    Returns:
        The name and reference number of the element of each cell.

    Raises:
        ValueError: If there is no such study.
    """
    numbers = {
        "griswold": ("LeftHemisphere", (1, 2, 5, 7, 17, 18, *range(20, 29))),
        "suarezCasanova": ("leftcortex", (11, 22, 26, 31)),
    }
    if study not in numbers:
        raise ValueError(f"study must be one of {', '.join(numbers)}; it is {study}.")
    name, cells = numbers[study]
    return [(f"{name}_{n}", 1) for n in cells]


def _of_elements(element_ids: Sequence[str]) -> ndi_query:
    """A query for the documents that depend on one of the elements as 'element_id'."""
    return reduce(
        or_, (ndi_query("").depends_on("element_id", i) for i in element_ids), ndi_query.none()
    )


def findElements(  # noqa: N802
    D: Any, cells: Sequence[tuple[str, int]]  # noqa: N803
) -> tuple[Any, list[str], ndi_query]:
    """Look up the elements of example cells in a dataset.

    MATLAB equivalent: ndi.calc.paperFigures.findElements

    Args:
        D: The ndi dataset.
        cells: The name and reference number of each element, as from
            :func:`exampleCells`.

    Returns:
        ``(S, elementIds, q)``: the session of the elements, their ids, and a
        query for the documents that depend on one of them as 'element_id'.

    Raises:
        ValueError: If there is not exactly one element for each cell, or they
            are not all from one session.
    """
    element_ids, session_ids = [], set()
    for name, reference in cells:
        found = D.database_search(
            ndi_query("").isa("element")
            & (ndi_query("element.name") == name)
            & (ndi_query("element.reference") == reference)
        )
        if len(found) != 1:
            raise ValueError(
                f"Expected one element named {name} | {reference}, found {len(found)}."
            )
        element_ids.append(found[0].id)
        session_ids.add(found[0].document_properties["base"]["session_id"])
    if len(session_ids) != 1:
        raise ValueError(f"The cells come from {len(session_ids)} sessions; expected one.")
    return D.open_session(session_ids.pop()), element_ids, _of_elements(element_ids)


def lastHartley(S: Any, docs: Sequence[ndi_document]) -> list[ndi_document]:  # noqa: N802, N803
    """Keep only the last Hartley document of each cell.

    MATLAB equivalent: ndi.calc.paperFigures.lastHartley

    A cell has a 'hartley_calc' document for each presentation of Hartley
    stimuli. The last one is that whose presentation has the last epoch id.

    Args:
        S: The ndi session of the documents.
        docs: The documents.

    Returns:
        One document per cell, in the order in which the cells first appear.
    """
    last: dict[str, tuple[str, ndi_document]] = {}
    for doc in docs:
        found = S.database_search(
            ndi_query("base.id") == doc.dependency_value("stimulus_presentation_id")
        )
        epoch = found[0].document_properties["epochid"]["epochid"] if found else ""
        element = doc.dependency_value("element_id")
        if element not in last or epoch >= last[element][0]:
            last[element] = epoch, doc
    return [doc for _, doc in last.values()]


def openDataset(  # noqa: N802
    targetPath: str | Path | None = None,  # noqa: N803
    *,
    cloudDatasetId: str = CLOUD_DATASET_ID,  # noqa: N803
    Verbose: bool = True,  # noqa: N803
) -> Any:
    """Open the example dataset of the paper. Download it first if it is not there.

    MATLAB equivalent: ndi.calc.paperFigures.openDataset

    The dataset is in the folder ``targetPath/cloudDatasetId``. If there is
    none it is downloaded from NDI Cloud, without the binary files, which are
    downloaded when they are needed.

    Args:
        targetPath: The folder to keep the dataset in. It is created if
            necessary. Default: ``Documents/NDI`` in the home directory.
        cloudDatasetId: The id of the dataset in NDI Cloud.
        Verbose: Print what is done.

    Returns:
        The ndi dataset. It has two sessions.

    Example:
        >>> D = openDataset()
    """
    target = Path.home() / "Documents" / "NDI" if targetPath is None else Path(targetPath)
    target.mkdir(parents=True, exist_ok=True)
    folder = target / cloudDatasetId
    if (folder / ".ndi").is_dir():
        from ndi.dataset import ndi_dataset_dir

        if Verbose:
            print(f"Opening existing dataset at {folder}.")
        return ndi_dataset_dir(folder)

    from ndi.cloud.orchestration import downloadDataset

    return downloadDataset(cloudDatasetId, str(target), sync_files=False, verbose=Verbose)
