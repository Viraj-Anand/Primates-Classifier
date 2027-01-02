import csv
import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

import pytest

# numpy/Pillow are needed only by the predict tests. Importing them here must not skip the
# build_dataset tests, which run without them (see the autouse fixture below).
try:
    import numpy as np
    import predict
    ML_IMPORT_ERROR = None
except ImportError as e:
    ML_IMPORT_ERROR = str(e)

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_dataset", ROOT / "scripts" / "build_dataset.py")
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)


@pytest.fixture(autouse=True)
def _skip_predict_tests_without_numpy_or_pillow(request):
    # Only tests whose names start with test_build_dataset run without numpy/Pillow.
    if ML_IMPORT_ERROR and not request.node.name.startswith("test_build_dataset"):
        pytest.skip(f"numpy/Pillow not installed: {ML_IMPORT_ERROR}")


def test_build_dataset_keeps_only_allowed_first_photos(tmp_path, monkeypatch):
    obs = [
        {"id": 1, "photos": [{"license_code": "cc-by", "url": "https://x/1/square.jpg"}]},
        {"id": 2, "photos": [{"license_code": "cc-by-nd", "url": "https://x/2/square.jpg"}]},  # resizing not allowed
        {"id": 3, "photos": []},                                                                # no photo at all
        {"id": 4, "photos": [{"license_code": "cc0", "url": "https://x/broken/square.jpg"}]},   # download fails
        {"id": 5, "photos": [{"license_code": "cc0", "url": "https://x/5/square.jpg"}]},
    ]
    pages = {}

    def fake_get(url):
        if "api.inaturalist" in url:
            taxon = url.split("taxon_name=")[1].split("&")[0]
            pages[taxon] = pages.get(taxon, 0) + 1
            return json.dumps({"results": obs if pages[taxon] == 1 else []}).encode()
        if "broken" in url:
            raise urllib.error.URLError("timed out")
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "10"])
    bd.main()
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {(r["class"], r["file"]) for r in rows} == {(c, n) for c in bd.TAXA for n in ("1.jpg", "5.jpg")}
    assert sorted(p.name for p in (tmp_path / "gorilla").iterdir()) == ["1.jpg", "5.jpg"]


def test_build_dataset_keeps_credits_when_api_dies_and_skips_urlless(tmp_path, monkeypatch):
    obs = [{"id": 1, "photos": [{"license_code": "cc0"}]},  # no url
           {"id": 2, "photos": [{"license_code": "cc0", "url": "https://x/2/square.jpg"}]}]
    calls = []

    def fake_get(url):
        if "api.inaturalist" in url:
            calls.append(url)
            if len(calls) > 1:
                raise urllib.error.URLError("api down")
            return json.dumps({"results": obs}).encode()
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "5"])
    with pytest.raises(SystemExit) as exc:
        bd.main()
    assert "iNaturalist request failed for chimpanzee" in str(exc.value)
    assert "api down" in str(exc.value)
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        assert [r["file"] for r in csv.DictReader(f)] == ["2.jpg"]


@pytest.mark.parametrize("reply", [b"<html>maintenance</html>", b'{"error": "rate limited"}'])
def test_build_dataset_bad_api_reply_is_one_clear_error(tmp_path, monkeypatch, reply):
    def fake_get(url):
        if "api.inaturalist" in url:
            return reply
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "5"])
    with pytest.raises(SystemExit) as exc:
        bd.main()
    assert "iNaturalist request failed for chimpanzee" in str(exc.value)
    assert (tmp_path / "LICENSES.csv").is_file()  # the credits file is still written


@pytest.mark.parametrize("results", [5, "abc", {}])
def test_build_dataset_results_of_wrong_shape_is_one_clear_error(tmp_path, monkeypatch, results):
    # valid JSON whose "results" is not a list used to escape as a raw TypeError traceback
    def fake_get(url):
        if "api.inaturalist" in url:
            return json.dumps({"results": results}).encode()
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "5"])
    with pytest.raises(SystemExit) as exc:
        bd.main()
    assert "iNaturalist request failed for chimpanzee" in str(exc.value)
    assert (tmp_path / "LICENSES.csv").is_file()


def test_build_dataset_skips_malformed_entries_and_keeps_valid_ones(tmp_path, monkeypatch):
    obs = [
        {"photos": [{"license_code": "cc0", "url": "https://x/noid/square.jpg"}]},  # no id
        "not a dict",                                                               # not an object
        {"id": 7, "photos": "oops"},                                                # photos not a list
        {"id": 8, "photos": ["str"]},                                               # first photo not an object
        {"id": 9, "photos": []},                                                    # no photo at all
        {"id": 10, "photos": [{"license_code": "cc0", "url": "https://x/10/square.jpg"}]},
    ]

    def fake_get(url):
        if "api.inaturalist" in url:
            page = url.split("&page=")[1].split("&")[0]
            return json.dumps({"results": obs if page == "1" else []}).encode()
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "10"])
    bd.main()
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {(r["class"], r["file"]) for r in rows} == {(c, "10.jpg") for c in bd.TAXA}
    assert sorted(p.name for p in (tmp_path / "gorilla").iterdir()) == ["10.jpg"]


@pytest.mark.parametrize("bad_obs", [
    {"id": 30, "photos": [{"license_code": ["cc0"], "url": "https://x/30/square.jpg"}]},   # list licence (unhashable)
    {"id": 31, "photos": [{"license_code": {"a": 1}, "url": "https://x/31/square.jpg"}]},  # dict licence (unhashable)
    {"id": {"a": 1}, "photos": [{"license_code": "cc0", "url": "https://x/dict/square.jpg"}]},  # dict id -> bad file name
])
def test_build_dataset_skips_unhashable_licence_and_non_int_id(tmp_path, monkeypatch, bad_obs):
    # an unhashable licence used to raise TypeError at "in ALLOWED", and a dict id gave a file name
    # containing ':' that write_bytes rejects on Windows; both aborted the whole run
    obs = [bad_obs, {"id": 32, "photos": [{"license_code": "cc0", "url": "https://x/32/square.jpg"}]}]

    def fake_get(url):
        if "api.inaturalist" in url:
            page = url.split("&page=")[1].split("&")[0]
            return json.dumps({"results": obs if page == "1" else []}).encode()
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "10"])
    bd.main()  # must complete
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {(r["class"], r["file"]) for r in rows} == {(c, "32.jpg") for c in bd.TAXA}
    assert sorted(p.name for p in (tmp_path / "gorilla").iterdir()) == ["32.jpg"]


def test_build_dataset_skips_entries_with_wrong_url_or_user_types(tmp_path, monkeypatch):
    # A number where the URL should be, or a string where the observer should be, used to raise
    # AttributeError: that is not an OSError, so the whole download run stopped.
    obs = [
        {"id": 20, "user": {"login": "a"}, "photos": [{"license_code": "cc0", "url": 12345}]},
        {"id": 21, "user": "not an object", "photos": [{"license_code": "cc0", "url": "https://x/21/square.jpg"}]},
        {"id": 22, "user": {"login": "c"}, "photos": [{"license_code": "cc0", "url": "https://x/22/square.jpg"}]},
    ]

    def fake_get(url):
        if "api.inaturalist" in url:
            page = url.split("&page=")[1].split("&")[0]
            return json.dumps({"results": obs if page == "1" else []}).encode()
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "10"])
    bd.main()
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        rows = {(r["class"], r["file"]): r for r in csv.DictReader(f)}
    assert {f for c, f in rows if c == "gorilla"} == {"21.jpg", "22.jpg"}
    assert rows[("gorilla", "21.jpg")]["observer"] == ""
    assert rows[("gorilla", "22.jpg")]["observer"] == "c"


def test_build_dataset_rejects_per_class_below_one(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--per-class", "0"])
    with pytest.raises(SystemExit) as e:
        bd.main()
    assert e.value.code == 2 and "--per-class" in capsys.readouterr().err


def test_missing_model_or_sidecar_fails_before_tensorflow(tmp_path):
    model = tmp_path / "m.keras"
    with pytest.raises(SystemExit, match="m.keras not found"):
        predict.load_model(str(model))
    model.write_bytes(b"")
    with pytest.raises(SystemExit, match=r"m\.classes\.json not found"):
        predict.load_model(str(model))


class FakeModel:
    def predict(self, x, verbose=0):
        return np.array([[0.9, 0.1]])


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(predict, "load_model", lambda p: (FakeModel(), ["a", "b"], (8, 8)))
    monkeypatch.setattr(sys, "argv", ["predict.py", *argv])
    predict.main()


def test_unreadable_photo_gives_one_line_error(tmp_path, monkeypatch):
    bad = tmp_path / "notes.jpg"
    bad.write_text("not an image")
    for photo in (bad, tmp_path / "missing.jpg"):
        with pytest.raises(SystemExit, match="cannot read"):
            run_main(monkeypatch, str(photo))


def test_explain_keeps_json_stdout_valid(tmp_path, monkeypatch, capsys):
    from PIL import Image
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (8, 8)).save(photo)
    monkeypatch.setattr(predict, "grad_cam", lambda m, a: None)
    monkeypatch.setattr(predict, "save_overlay", lambda a, c, o: None)
    run_main(monkeypatch, str(photo), "--json", "--explain")
    assert json.loads(capsys.readouterr().out)["prediction"] == "a"


@pytest.mark.parametrize("flag,value", [("--top-k", "0"), ("--top-k", "two"),
                                        ("--min-confidence", "1.5"),
                                        ("--min-confidence", "nan")])
def test_bad_top_k_and_confidence_rejected(monkeypatch, capsys, flag, value):
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, "x.jpg", flag, value)
    assert e.value.code == 2 and flag in capsys.readouterr().err


def test_build_dataset_rerun_keeps_existing_and_adds_no_duplicates(tmp_path, monkeypatch):
    obs = [{"id": 1, "photos": [{"license_code": "cc0", "url": "https://x/1/square.jpg"}]}]
    downloads = []

    def fake_get(url):
        if "api.inaturalist" in url:
            page = url.split("&page=")[1].split("&")[0]
            return json.dumps({"results": obs if page == "1" else []}).encode()
        downloads.append(url)
        return b"jpeg"

    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "5"])
    bd.main()
    first = len(downloads)
    bd.main()
    assert len(downloads) == first  # nothing re-downloaded
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == len(bd.TAXA)


def test_build_dataset_rerun_drops_credit_rows_for_photos_no_longer_on_disk(tmp_path, monkeypatch):
    # A photo deleted by hand must not keep its credit row: LICENSES.csv would credit a picture that is gone.
    cls = "chimpanzee"
    (tmp_path / cls).mkdir()
    (tmp_path / cls / "1.jpg").write_bytes(b"jpeg")  # still on disk
    with open(tmp_path / "LICENSES.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "observation_id", "license", "observer", "url"])
        w.writerow([cls, "1.jpg", "1", "cc0", "a", ""])
        w.writerow([cls, "2.jpg", "2", "cc0", "b", ""])  # its photo was deleted; the API no longer returns it
    monkeypatch.setattr(bd, "get", lambda url: json.dumps({"results": []}).encode())
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path), "--per-class", "5"])
    bd.main()
    with open(tmp_path / "LICENSES.csv", encoding="utf-8") as f:
        assert {(r["class"], r["file"]) for r in csv.DictReader(f)} == {(cls, "1.jpg")}


@pytest.mark.parametrize("value", ["abc", "-1", "front"])
def test_bad_camera_source_rejected(monkeypatch, value):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--source", value)


def test_camera_index_rejects_superscript_digit():
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        predict.camera_index("²")


def test_epochs_must_be_positive():
    import argparse
    import train
    assert train.positive_int("3") == 3
    for bad in ("0", "-2", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            train.positive_int(bad)


def test_photo_and_source_together_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, str(tmp_path / "p.jpg"), "--source", "0")


def test_explain_with_webcam_is_an_error(monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, "--source", "0", "--explain")
    assert e.value.code == 2 and "--explain needs a photo" in capsys.readouterr().err


def test_list_classes_prints_names_from_sidecar_and_exits(tmp_path, monkeypatch, capsys):
    model = tmp_path / "m.keras"
    model.write_bytes(b"")
    (tmp_path / "m.classes.json").write_text(json.dumps({"classes": ["chimpanzee", "gorilla", "orangutan"],
                                                         "img_size": [256, 256]}))

    def boom(p):
        raise AssertionError("TensorFlow model loaded for --list-classes")
    monkeypatch.setattr(predict, "load_model", boom)
    monkeypatch.setattr(sys, "argv", ["predict.py", "--model", str(model), "--list-classes"])
    predict.main()  # returns normally: exit status 0
    assert capsys.readouterr().out == "chimpanzee\ngorilla\norangutan\n"


def test_list_classes_without_sidecar_fails_clearly(tmp_path, monkeypatch):
    model = tmp_path / "m.keras"
    monkeypatch.setattr(sys, "argv", ["predict.py", "--model", str(model), "--list-classes"])
    with pytest.raises(SystemExit, match=r"m\.classes\.json not found"):
        predict.main()


@pytest.mark.parametrize("text", ['{"classes": ["a", "b"', '{"img_size": [8, 8]}', '["a", "b"]',
                                  '{"classes": "a", "img_size": [8, 8]}', '{"classes": ["a"], "img_size": 8}'])
def test_damaged_sidecar_fails_with_one_clear_line(tmp_path, monkeypatch, text):
    # a truncated, hand-edited or wrong-shaped .classes.json must not give a raw traceback
    model = tmp_path / "m.keras"
    model.write_bytes(b"")
    (tmp_path / "m.classes.json").write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match=r"m\.classes\.json is damaged"):
        predict.load_model(str(model))  # fails before the TensorFlow import
    monkeypatch.setattr(sys, "argv", ["predict.py", "--model", str(model), "--list-classes"])
    with pytest.raises(SystemExit, match=r"m\.classes\.json is damaged"):
        predict.main()


def test_sidecar_with_no_classes_is_damaged(tmp_path):
    # {"classes": []} used to pass the check, then predict crashed with IndexError on classes[best]
    model = tmp_path / "m.keras"
    model.write_bytes(b"")
    (tmp_path / "m.classes.json").write_text(json.dumps({"classes": [], "img_size": [8, 8]}), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"m\.classes\.json is damaged"):
        predict.load_model(str(model))


@pytest.mark.parametrize("size", ['"88"', '[8]', '[8, "8"]', '[0, 8]', '[8.5, 8]', '[true, 8]'])
def test_sidecar_with_bad_img_size_is_damaged(tmp_path, size):
    # img_size "88" is a 2-character string, so the old len(tuple(...)) check accepted it,
    # then load_array failed on resize with a TypeError instead of one clear line
    model = tmp_path / "m.keras"
    model.write_bytes(b"")
    (tmp_path / "m.classes.json").write_text(f'{{"classes": ["a", "b"], "img_size": {size}}}', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"m\.classes\.json is damaged"):
        predict.read_sidecar(str(model))


def test_argument_errors_come_before_model_load(tmp_path, monkeypatch, capsys):
    def boom(p):
        raise AssertionError("model loaded before arguments were checked")
    monkeypatch.setattr(predict, "load_model", boom)
    for argv in (["p.jpg", "--source", "0"], []):
        monkeypatch.setattr(sys, "argv", ["predict.py", *argv])
        with pytest.raises(SystemExit) as e:
            predict.main()
        assert e.value.code == 2


