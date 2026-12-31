import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Generated paths that must never be committed. Paths ending in "/" are directories.
IGNORED = [
    "pytest-of-someone/",
    ".pytest_tmp/",
    ".mypy_cache/",
    "data/chimpanzee/1.jpg",
    "data/LICENSES.csv",
    "reports/run1/metrics.json",
    "primate_model.keras",
    "primate_model.classes.json",
    "primate_model.tflite",
    # Other model files and checkpoints: only a wildcard rule catches these.
    "primate_model_v2.keras",
    "runs/epoch_07.keras",
    "primate_model_v2.tflite",
    "primate_model_v2.classes.json",
]
# Source and config files that must stay visible to git.
KEPT = ["train.py", "species.json", "keep.txt", "notes/keras_guide.md"]


def _create(root: Path, rel: str) -> None:
    # git only applies a trailing-slash pattern to something that is really a directory
    if rel.endswith("/"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    else:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x", encoding="utf-8")


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_generated_paths_are_git_ignored(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copy(ROOT / ".gitignore", tmp_path / ".gitignore")
    for rel in IGNORED + KEPT:
        _create(tmp_path, rel)
    out = subprocess.run(
        ["git", "-C", str(tmp_path), "check-ignore", *(p.rstrip("/") for p in IGNORED + KEPT)],
        capture_output=True, text=True, check=False,
    )
    ignored = set(out.stdout.split())
    expected = {p.rstrip("/") for p in IGNORED}
    assert ignored == expected, f"not ignored: {sorted(expected - ignored)}; wrongly ignored: {sorted(ignored - expected)}"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_no_generated_file_is_tracked():
    # An ignore rule does not untrack files already in the index. A tracked file that matches
    # .gitignore means a generated file was committed, so every test run would change it.
    # --is-inside-work-tree also succeeds when ROOT sits inside an unrelated parent repo, so
    # compare the repository top level with ROOT instead.
    probe = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0 or Path(probe.stdout.strip()).resolve() != ROOT.resolve():
        pytest.skip("project is not the root of a git checkout (for example, a zip download)")
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-ci", "--exclude-standard"],
        capture_output=True, text=True, check=True,
    )
    tracked = out.stdout.split()
    assert not tracked, (
        f"{len(tracked)} tracked file(s) match .gitignore, first: {tracked[:5]}. "
        "Untrack them with: git rm -r --cached <folder>"
    )
