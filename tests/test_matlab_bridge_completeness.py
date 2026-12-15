"""The bridge files against a checkout of NDIcalc-vis-matlab.

Four checks, described in docs/developer_notes/bridge.md:

1. every MATLAB package is accounted for;
2. every function of a bridged package has an entry (and no entry names a
   MATLAB file that is not there);
3. every recorded hash is a commit of NDIcalc-vis-matlab;
4. nothing has drifted: MATLAB has no commit touching an entry's file after
   the commit the entry records.

The rules themselves are NDI-python's (its
docs/developer_notes/ndi_matlab_python_bridge.yaml); this file enforces them
here.

The checkout is found through ``$NDICALC_VIS_MATLAB_PATH``, or as a sibling
directory ``NDIcalc-vis-matlab``. Without one the tests skip -- unless
``$NDICALC_VIS_BRIDGE_CHECK_STRICT`` is set, as CI sets it after checking the
repository out, and then they fail: a check that could not run must not
report the same result as a check that ran and passed.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
BRIDGE_NAME = "ndicalc_vis_matlab_python_bridge.yaml"
PACKAGES_FILE = REPO_ROOT / "docs" / "developer_notes" / "matlab_packages.yaml"

MATLAB_PATH_ENV_VAR = "NDICALC_VIS_MATLAB_PATH"
STRICT_ENV_VAR = "NDICALC_VIS_BRIDGE_CHECK_STRICT"

#: The top-level MATLAB packages of NDIcalc-vis-matlab.
MATLAB_ROOTS = ("+vis", "+ndi")
FUNCTION_SUFFIXES = (".m", ".mlapp")
#: Not ported entries; the vocabulary is NDI-python's.
NOT_PORTED = {"porting_deferred", "matlab_only", "retired", "ported_differently"}


# ---------------------------------------------------------------------------
# finding the MATLAB repository
# ---------------------------------------------------------------------------


def _strict() -> bool:
    return bool(os.environ.get(STRICT_ENV_VAR, "").strip())


def find_matlab_repo() -> Path | None:
    override = os.environ.get(MATLAB_PATH_ENV_VAR, "").strip()
    candidates = [Path(override)] if override else [REPO_ROOT.parent / "NDIcalc-vis-matlab"]
    for candidate in candidates:
        if (candidate / "+vis").is_dir():
            return candidate
    return None


def _cannot_run(message: str):
    """Skip, or fail under strict mode."""
    if _strict():
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="module")
def matlab_repo() -> Path:
    repo = find_matlab_repo()
    if repo is None:
        _cannot_run(
            "No NDIcalc-vis-matlab checkout found. Clone it beside this repository or set "
            f"${MATLAB_PATH_ENV_VAR}."
        )
    return repo


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )


@pytest.fixture(scope="module")
def full_history(matlab_repo) -> Path:
    """The checkout, once it is known to have its whole history."""
    shallow = _git(matlab_repo, "rev-parse", "--is-shallow-repository").stdout.strip()
    if shallow == "true":
        _cannot_run(
            f"The NDIcalc-vis-matlab checkout at {matlab_repo} is shallow, so recorded commits "
            "cannot be resolved and history cannot be walked. Clone with full history "
            "(CI: fetch-depth: 0)."
        )
    return matlab_repo


# ---------------------------------------------------------------------------
# reading both sides
# ---------------------------------------------------------------------------


def matlab_package_of(python_dir: Path) -> str:
    """src/vis/oridir/cellmap -> +vis/+oridir/+cellmap"""
    return "/".join("+" + part for part in python_dir.relative_to(SRC).parts)


def python_dir_of(matlab_package: str) -> Path:
    """+vis/+oridir/+cellmap -> src/vis/oridir/cellmap"""
    return SRC.joinpath(*[part.lstrip("+") for part in matlab_package.split("/")])


def bridge_files() -> list[Path]:
    return sorted(SRC.rglob(BRIDGE_NAME))


def bridge_entries(bridge: Path) -> list[dict]:
    data = yaml.safe_load(bridge.read_text()) or {}
    entries = []
    for section in ("functions", "classes"):
        entries.extend(data.get(section) or [])
    return entries


def all_entries() -> list[tuple[Path, dict]]:
    return [(bridge, entry) for bridge in bridge_files() for entry in bridge_entries(bridge)]


def matlab_functions(repo: Path, matlab_package: str) -> set[str]:
    """The function files directly in a MATLAB package (and its private folder)."""
    found = set()
    for folder in (repo / matlab_package, repo / matlab_package / "private"):
        if folder.is_dir():
            for f in folder.iterdir():
                if f.is_file() and f.suffix in FUNCTION_SUFFIXES:
                    found.add(f.relative_to(repo).as_posix())
    return found


def matlab_packages(repo: Path) -> set[str]:
    """Every package directory under the MATLAB roots that holds a function."""
    found = set()
    for root in MATLAB_ROOTS:
        for folder in [repo / root, *(repo / root).rglob("*")]:
            if not folder.is_dir() or folder.name == "private":
                continue
            if any(f.is_file() and f.suffix in FUNCTION_SUFFIXES for f in folder.iterdir()):
                found.add(folder.relative_to(repo).as_posix())
    return found


def listed_packages() -> dict[str, dict]:
    data = yaml.safe_load(PACKAGES_FILE.read_text())
    return {p["matlab_package"]: p for p in data["packages"]}


def drifted(repo: Path, entry: dict) -> str:
    """The MATLAB commits touching the entry's file after its recorded commit."""
    upto = "HEAD"
    if entry.get("matlab_branch"):
        upto = f"origin/{entry['matlab_branch']}"
    log = _git(
        repo,
        "log",
        "--format=%h %s",
        f"{entry['matlab_last_sync_hash']}..{upto}",
        "--",
        entry["matlab_path"],
    )
    assert log.returncode == 0, log.stderr
    return log.stdout.strip()


# ---------------------------------------------------------------------------
# 1. every MATLAB package is accounted for
# ---------------------------------------------------------------------------


class TestEveryPackageIsAccountedFor:
    def test_every_matlab_package_is_listed(self, matlab_repo):
        missing = sorted(matlab_packages(matlab_repo) - set(listed_packages()))
        assert not missing, (
            "NDIcalc-vis-matlab has package(s) that docs/developer_notes/matlab_packages.yaml "
            "does not list:\n  " + "\n  ".join(missing) + "\nAdd each as not_started, or port it."
        )

    def test_no_listed_package_is_gone(self, matlab_repo):
        gone = sorted(set(listed_packages()) - matlab_packages(matlab_repo))
        assert not gone, (
            "matlab_packages.yaml lists package(s) NDIcalc-vis-matlab no longer has:\n  "
            + "\n  ".join(gone)
        )

    def test_the_marks_agree_with_the_bridge_files(self):
        bridged = {matlab_package_of(b.parent) for b in bridge_files()}
        problems = []
        for name, package in listed_packages().items():
            status = package.get("status")
            if status not in ("bridged", "not_started"):
                problems.append(f"{name}: status must be bridged or not_started, not {status!r}")
            elif status == "bridged" and name not in bridged:
                problems.append(
                    f"{name}: marked bridged, but {python_dir_of(name)} has no {BRIDGE_NAME}"
                )
            elif status == "not_started" and name in bridged:
                problems.append(f"{name}: has a bridge file, but is marked not_started")
        problems += [
            f"{name}: has a bridge file, but is not listed"
            for name in sorted(bridged - set(listed_packages()))
        ]
        assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------
# 2. every function of a bridged package has an entry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bridge", bridge_files(), ids=lambda b: matlab_package_of(b.parent))
class TestTheBridgeFilesAreComplete:
    def test_every_matlab_function_is_recorded(self, bridge, matlab_repo):
        package = matlab_package_of(bridge.parent)
        recorded = {e.get("matlab_path") for e in bridge_entries(bridge)}
        missing = sorted(matlab_functions(matlab_repo, package) - recorded)
        assert not missing, (
            f"{len(missing)} MATLAB function(s) of {package} have no entry in "
            f"{bridge.relative_to(REPO_ROOT)}:\n  " + "\n  ".join(missing) + "\n"
            "Add an entry recording the port, or one with a status and a decision_log saying "
            "why there is none."
        )

    def test_every_entry_names_a_matlab_file_that_exists(self, bridge, matlab_repo):
        problems = []
        for entry in bridge_entries(bridge):
            path = entry.get("matlab_path")
            if entry.get("status") == "retired" or entry.get("matlab_branch"):
                continue  # no file on main to find, by definition
            if not path:
                problems.append(f"{entry.get('name')}: no matlab_path")
            elif not (matlab_repo / path).is_file():
                problems.append(f"{entry.get('name')}: {path} is not in NDIcalc-vis-matlab")
        assert not problems, "\n".join(problems)

    def test_an_unported_entry_says_why(self, bridge):
        problems = []
        for entry in bridge_entries(bridge):
            if "python_path" in entry and "status" not in entry:
                continue
            if entry.get("status") not in NOT_PORTED | {"ported"}:
                problems.append(f"{entry.get('name')}: status {entry.get('status')!r} is not legal")
            elif not str(entry.get("decision_log", "")).strip():
                problems.append(f"{entry.get('name')}: a status needs a decision_log")
        assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------
# 3. every recorded hash is a commit
# ---------------------------------------------------------------------------


class TestEverySyncHashIsACommit:
    def test_every_entry_records_a_hash(self):
        missing = [
            f"{b.relative_to(REPO_ROOT)}: {e.get('name')}"
            for b, e in all_entries()
            if e.get("matlab_path") and not e.get("matlab_last_sync_hash")
        ]
        assert (
            not missing
        ), "entries with a matlab_path and no matlab_last_sync_hash:\n" + "\n".join(missing)

    def test_no_entry_records_a_blob_or_a_typo(self, full_history):
        problems = []
        for bridge, entry in all_entries():
            recorded = str(entry.get("matlab_last_sync_hash", ""))
            kind = _git(full_history, "cat-file", "-t", recorded).stdout.strip()
            if kind != "commit":
                problems.append(
                    f"{bridge.relative_to(REPO_ROOT)}: {entry.get('name')} records {recorded!r}, "
                    f"which is {kind or 'not an object'} in NDIcalc-vis-matlab, not a commit"
                )
        assert not problems, (
            "\n".join(problems) + "\nRecord a commit: git log -1 --format=%h -- <matlab_path>"
        )


# ---------------------------------------------------------------------------
# 4. nothing has drifted
# ---------------------------------------------------------------------------


class TestNothingDriftsFromMatlab:
    def test_no_entry_has_drifted(self, full_history):
        offenders = []
        for bridge, entry in all_entries():
            if not entry.get("matlab_path") or entry.get("status") == "retired":
                continue
            commits = drifted(full_history, entry)
            if commits:
                offenders.append(
                    f"{bridge.relative_to(REPO_ROOT)}: {entry['name']} ({entry['matlab_path']}) -- "
                    f"MATLAB has moved since {entry['matlab_last_sync_hash']}:\n      "
                    + commits.replace("\n", "\n      ")
                )
        assert not offenders, (
            "these bridge entries have drifted -- NDIcalc-vis-matlab changed the file after "
            "the commit the entry was examined against:\n  " + "\n  ".join(offenders) + "\n\n"
            "Read the diff:\n"
            "    git -C ../NDIcalc-vis-matlab diff <matlab_last_sync_hash>..HEAD -- <matlab_path>\n"
            "then port the change and record the new commit, or record it and say in the "
            "decision_log that nothing had to follow. See docs/developer_notes/bridge.md."
        )


# ---------------------------------------------------------------------------
# the checks would actually catch something
# ---------------------------------------------------------------------------


class TestTheGuardWouldActuallyCatchOne:
    """Positive controls: each rule fails on a case built to break it."""

    def test_drift_is_seen(self, full_history):
        # epochConditions was changed by d3c0dd75; an entry still recording the
        # commit before it has drifted.
        stale = {
            "name": "epochConditions",
            "matlab_path": "+vis/+oridir/+cellmap/epochConditions.m",
            "matlab_last_sync_hash": "dd111b7d",
        }
        assert "d3c0dd7" in drifted(full_history, stale)

    def test_a_current_entry_has_not_drifted(self, full_history):
        head = _git(full_history, "rev-parse", "HEAD").stdout.strip()
        current = {
            "name": "epochConditions",
            "matlab_path": "+vis/+oridir/+cellmap/epochConditions.m",
            "matlab_last_sync_hash": head,
        }
        assert drifted(full_history, current) == ""

    def test_a_blob_is_not_a_commit(self, full_history):
        blob = _git(
            full_history, "rev-parse", "HEAD:+vis/+oridir/+cellmap/angleColors.m"
        ).stdout.strip()
        if _git(full_history, "cat-file", "-e", blob).returncode != 0:
            pytest.skip("blobs are not present in this (blobless) checkout")
        assert _git(full_history, "cat-file", "-t", blob).stdout.strip() == "blob"

    def test_an_unrecorded_function_is_seen(self, matlab_repo):
        package = "+vis/+oridir/+cellmap"
        recorded = {"+vis/+oridir/+cellmap/fitTable.m"}
        assert (
            "+vis/+oridir/+cellmap/plotField.m" in matlab_functions(matlab_repo, package) - recorded
        )

    def test_the_path_mapping_round_trips(self):
        d = SRC / "vis" / "oridir" / "cellmap"
        assert matlab_package_of(d) == "+vis/+oridir/+cellmap"
        assert python_dir_of("+vis/+oridir/+cellmap") == d
