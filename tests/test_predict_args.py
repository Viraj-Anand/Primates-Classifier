from pathlib import Path

import pytest

# predict imports dataset_utils, which needs NumPy and Pillow. Skip (not error) without them.
pytest.importorskip("numpy")
pytest.importorskip("PIL")

import predict  # noqa: E402


@pytest.mark.parametrize("flags", [["--top-k", "0"], ["--min-confidence", "1.5"], ["--min-confidence", "-0.1"]])
def test_bad_options_are_rejected_before_loading_a_model(monkeypatch, flags):
    monkeypatch.setattr("sys.argv", ["predict.py", "x.jpg", *flags])
    with pytest.raises(SystemExit) as e:
        predict.main()
    assert e.value.code == 2


def test_demo_with_species_config_is_rejected_before_any_model_is_read(monkeypatch, tmp_path):
    # Before the fix, the species check read the default model's sidecar instead of the demo model.
    def fail_if_trained(*a, **k):
        raise AssertionError("--demo started training although --species-config was also given")
    config = Path(__file__).resolve().parent.parent / "species.json"  # a valid config, so only the --demo check can reject it
    monkeypatch.setattr(predict.subprocess, "check_call", fail_if_trained)
    monkeypatch.setattr("sys.argv", ["predict.py", "--demo", "--species-config", str(config)])
    with pytest.raises(SystemExit) as e:
        predict.main()
    assert e.value.code == 2


@pytest.mark.parametrize("argv", [["mine.jpg", "--demo"], ["--demo", "--source", "0"]])
def test_demo_with_a_photo_or_source_is_rejected_before_training(monkeypatch, argv):
    # Before the fix, --demo ran train.py and then silently ignored the photo or camera the user gave.
    def fail_if_trained(*a, **k):
        raise AssertionError("--demo started training although a photo or --source was also given")
    monkeypatch.setattr(predict.subprocess, "check_call", fail_if_trained)
    monkeypatch.setattr("sys.argv", ["predict.py", *argv])
    with pytest.raises(SystemExit) as e:
        predict.main()
    assert e.value.code == 2
