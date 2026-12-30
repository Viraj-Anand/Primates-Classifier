"""The --json contract of predict.py: stdout is one JSON object with exactly "prediction" and "top"."""
import json
import sys

import pytest

# Skip (not error) when NumPy or Pillow is missing, as TESTING.md describes.
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

import predict  # noqa: E402


class FakeModel:
    def __init__(self, probs):
        self.probs = probs

    def predict(self, x, verbose=0):
        return np.array([self.probs])


def run_json(monkeypatch, tmp_path, capsys, probs, *extra):
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (8, 8)).save(photo)
    monkeypatch.setattr(predict, "load_model", lambda p: (FakeModel(probs), ["a", "b", "c"], (8, 8)))
    monkeypatch.setattr(sys, "argv", ["predict.py", str(photo), "--json", *extra])
    predict.main()
    return json.loads(capsys.readouterr().out)


def test_json_has_exactly_prediction_and_top(monkeypatch, tmp_path, capsys):
    out = run_json(monkeypatch, tmp_path, capsys, [0.7, 0.2, 0.1])
    assert set(out) == {"prediction", "top"}
    assert out["prediction"] == "a"
    assert [t["class"] for t in out["top"]] == ["a", "b", "c"]
    assert set(out["top"][0]) == {"class", "probability"}


def test_json_top_k_limits_the_list(monkeypatch, tmp_path, capsys):
    out = run_json(monkeypatch, tmp_path, capsys, [0.7, 0.2, 0.1], "--top-k", "1")
    assert out["top"] == [{"class": "a", "probability": 0.7}]


def test_json_min_confidence_gives_unknown(monkeypatch, tmp_path, capsys):
    out = run_json(monkeypatch, tmp_path, capsys, [0.7, 0.2, 0.1], "--min-confidence", "0.9")
    assert out["prediction"] == "unknown"
    assert set(out) == {"prediction", "top"}  # still the same contract, no extra "label" key


def test_json_min_confidence_met_keeps_class(monkeypatch, tmp_path, capsys):
    out = run_json(monkeypatch, tmp_path, capsys, [0.7, 0.2, 0.1], "--min-confidence", "0.5")
    assert out["prediction"] == "a"


def test_json_top_k_larger_than_class_count(monkeypatch, tmp_path, capsys):
    out = run_json(monkeypatch, tmp_path, capsys, [0.7, 0.2, 0.1], "--top-k", "10")
    assert len(out["top"]) == 3


def test_json_probabilities_are_rounded(monkeypatch, tmp_path, capsys):
    out = run_json(monkeypatch, tmp_path, capsys, [1 / 3, 1 / 3, 1 / 3])
    for t in out["top"]:
        assert t["probability"] == round(1 / 3, 4)


def test_demo_json_stdout_is_only_the_json_object(monkeypatch, capsys):
    # --demo trains in a child process. Stub that out, but record how it was called.
    calls = []

    def fake_check_call(cmd, **kwargs):
        calls.append(kwargs)  # prints nothing, like a quiet training run

    monkeypatch.setattr(predict.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(predict, "load_model", lambda p: (FakeModel([0.7, 0.2, 0.1]), ["a", "b", "c"], (8, 8)))
    monkeypatch.setattr(sys, "argv", ["predict.py", "--demo", "--json"])
    predict.main()
    captured = capsys.readouterr()
    out = json.loads(captured.out)  # fails if the banner or training text reached stdout
    assert set(out) == {"prediction", "top"}
    assert "DEMO" in captured.err  # the banner moved to stderr
    assert calls and calls[0]["stdout"] is sys.stderr  # training output goes to stderr too


def test_list_classes_with_json_is_a_usage_error(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["predict.py", "--list-classes", "--json"])
    with pytest.raises(SystemExit) as e:
        predict.main()
    assert e.value.code == 2


def test_source_with_json_is_a_usage_error(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["predict.py", "--source", "0", "--json"])
    with pytest.raises(SystemExit) as e:
        predict.main()
    assert e.value.code == 2
