from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_pytest_temp_output_is_ignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "pytest-of-*/" in ignore
    assert ".pytest_tmp/" in ignore


def test_pytest_uses_fixed_basetemp():
    ini = (ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert "--basetemp=.pytest_tmp" in ini
