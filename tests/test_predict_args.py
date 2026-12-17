import pytest

import predict


@pytest.mark.parametrize("flags", [["--top-k", "0"], ["--min-confidence", "1.5"], ["--min-confidence", "-0.1"]])
def test_bad_options_are_rejected_before_loading_a_model(monkeypatch, flags):
    monkeypatch.setattr("sys.argv", ["predict.py", "x.jpg", *flags])
    with pytest.raises(SystemExit) as e:
        predict.main()
    assert e.value.code == 2
