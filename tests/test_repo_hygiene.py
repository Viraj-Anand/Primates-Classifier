import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_pytest_temp_folders_are_git_ignored(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copy(ROOT / ".gitignore", tmp_path / ".gitignore")
    (tmp_path / "pytest-of-someone").mkdir()
    (tmp_path / ".pytest_tmp").mkdir()
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    out = subprocess.run(
        ["git", "-C", str(tmp_path), "check-ignore", "pytest-of-someone", ".pytest_tmp", "keep.txt"],
        capture_output=True, text=True, check=False,
    )
    assert out.stdout.split() == ["pytest-of-someone", ".pytest_tmp"]
