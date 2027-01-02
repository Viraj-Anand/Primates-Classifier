import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import species_config as sc  # noqa: E402


def _needs_numpy_pil():
    """dataset_utils and predict import numpy/PIL at module level; skip like the other suites do."""
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")


spec = importlib.util.spec_from_file_location("build_dataset", ROOT / "scripts" / "build_dataset.py")
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)


def write(tmp_path, data):
    p = tmp_path / "s.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return p


def test_bundled_example_is_valid_and_non_primate():
    species = sc.load_species_config(ROOT / "species.json")
    names = {s["name"] for s in species}
    assert len(names) >= 3
    assert not names & set(sc.DEFAULT_TAXA)
    assert any(s["taxon_id"] for s in species)


def test_default_species_keep_primates():
    assert [s["name"] for s in sc.default_species()] == ["chimpanzee", "gorilla", "orangutan"]
    assert bd.TAXA == sc.DEFAULT_TAXA


def test_string_entries_and_sorted_class_names(tmp_path):
    p = write(tmp_path, {"species": ["wolf", {"name": "bear", "taxon_id": 5}]})
    assert sc.class_names(p) == ["bear", "wolf"]
    assert sc.load_species_config(p)[0] == {"name": "wolf", "taxon_name": None, "taxon_id": None}


@pytest.mark.parametrize("data", [
    "not json", "{}", {"species": []}, {"species": [3]}, {"species": [{"taxon_id": 1}]},
    {"species": ["a", "a"]}, {"species": ["Lion", "lion"]}, {"species": ["../x"]}, {"species": [{"name": "a", "taxon_id": "7"}]},
    {"species": [{"name": "a", "taxon_id": True}]}, {"species": [{"name": "a", "taxon_name": ""}]},
])
def test_bad_configs_raise_value_error(tmp_path, data):
    with pytest.raises(ValueError):
        sc.load_species_config(write(tmp_path, data))


def test_missing_config_file_is_value_error(tmp_path):
    with pytest.raises(ValueError):
        sc.load_species_config(tmp_path / "nope.json")


def test_discover_classes_only_uses_listed_folders(tmp_path):
    _needs_numpy_pil()
    import dataset_utils as du
    for n in ("lion", "zebra", "extra"):
        (tmp_path / n).mkdir()
    assert du.discover_classes(tmp_path) == ["extra", "lion", "zebra"]
    assert du.discover_classes(tmp_path, ["zebra", "lion"]) == ["lion", "zebra"]
    with pytest.raises(SystemExit, match="giraffe"):
        du.discover_classes(tmp_path, ["lion", "giraffe"])


def test_build_dataset_uses_species_config(tmp_path, monkeypatch):
    cfg = write(tmp_path, {"species": [{"name": "lion", "taxon_id": 41964}, {"name": "zebra", "taxon_name": "Hippotigris"}]})
    urls = []

    def fake_get(url):
        if "api.inaturalist" in url:
            urls.append(url)
            return json.dumps({"results": []}).encode()
        return b"jpeg"

    out = tmp_path / "data"
    monkeypatch.setattr(bd, "get", fake_get)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(out), "--per-class", "2",
                                      "--species-config", str(cfg)])
    bd.main()
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["lion", "zebra"]
    assert "taxon_id=41964" in urls[0] and "taxon_name" not in urls[0]
    assert "taxon_name=Hippotigris" in urls[1]


def test_build_dataset_bad_config_is_argument_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out", str(tmp_path / "d"),
                                      "--species-config", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit) as e:
        bd.main()
    assert e.value.code == 2
    assert "species config" in capsys.readouterr().err


def test_predict_species_config_must_match_model(tmp_path, monkeypatch):
    _needs_numpy_pil()
    import predict
    model = tmp_path / "m.keras"
    (tmp_path / "m.classes.json").write_text(json.dumps({"classes": ["lion", "zebra"], "img_size": [256, 256]}))
    ok = write(tmp_path, {"species": ["zebra", "lion"]})
    monkeypatch.setattr(sys, "argv", ["predict.py", "--model", str(model), "--species-config", str(ok), "--list-classes"])
    predict.main()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"species": ["lion", "wolf"]}))
    monkeypatch.setattr(sys, "argv", ["predict.py", "--model", str(model), "--species-config", str(bad), "--list-classes"])
    with pytest.raises(SystemExit, match="wolf"):
        predict.main()
