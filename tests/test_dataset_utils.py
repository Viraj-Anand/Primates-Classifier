import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

import dataset_utils as du  # noqa: E402


@pytest.fixture
def folder(tmp_path):
    du.make_demo_dataset(tmp_path, per_class=10, size=64)
    return tmp_path


def test_classes_are_alphabetical(folder):
    assert du.discover_classes(folder) == ["chimpanzee", "gorilla", "orangutan"]


def test_count_images_per_class(tmp_path):
    (tmp_path / "cat").mkdir()
    (tmp_path / "dog").mkdir()
    for n in ("a.jpg", "b.PNG", "c.webp", "notes.txt", ".hidden.jpg"):
        (tmp_path / "cat" / n).write_bytes(b"x")
    (tmp_path / "cat" / "sub.jpg").mkdir()  # a folder named like an image is not counted
    (tmp_path / "dog" / "only.bmp").write_bytes(b"x")
    (tmp_path / "loose.jpg").write_bytes(b"x")  # outside any class folder: ignored
    assert du.count_images_per_class(tmp_path) == {"cat": 3, "dog": 1}


def test_count_images_per_class_empty_class(tmp_path):
    (tmp_path / "empty").mkdir()
    assert du.count_images_per_class(tmp_path) == {"empty": 0}


def test_scan_skips_bad_files_by_content(folder):
    (folder / "gorilla" / "fake.jpg").write_text("not an image")
    (folder / "gorilla" / "notes.txt").write_text("hi")
    (folder / "gorilla" / "phone.heic").write_bytes(b"x")
    _, photos, skipped = du.scan(folder)
    assert len(photos) == 30
    assert len(skipped) == 3


def test_fourth_class_is_picked_up(folder):
    Image.new("RGB", (8, 8)).save(folder / "extra.png")
    (folder / "bonobo").mkdir()
    Image.new("RGB", (8, 8)).save(folder / "bonobo" / "a.png")
    assert du.discover_classes(folder)[0] == "bonobo"


def test_split_is_disjoint_seeded_and_per_class(folder):
    _, photos, _ = du.scan(folder)
    a, b = du.split(photos, 42)[0], du.split(photos, 42)[0]
    assert a == b
    tr, va, te = du.split(photos, 42)
    assert not ({p for p, _ in tr} & {p for p, _ in te})
    assert not ({p for p, _ in va} & {p for p, _ in te})
    assert len(tr) + len(va) + len(te) == 30
    assert {l for _, l in te} == {0, 1, 2}


def test_duplicates_stay_in_one_split(tmp_path):
    for c in ("a", "b"):
        (tmp_path / c).mkdir()
    rng = np.random.default_rng(0)
    base = du.synthetic_image((100, 100, 100), 64, rng)
    for i in range(10):
        (base if i < 4 else du.synthetic_image((i * 20, 255 - i * 20, 90), 64, rng)).save(tmp_path / "a" / f"{i}.png")
        du.synthetic_image((10 * i, 30, 200 - i * 10), 64, rng).save(tmp_path / "b" / f"{i}.png")
    _, photos, _ = du.scan(tmp_path)
    groups = du.duplicate_clusters([p for p, _ in photos])
    assert any(len(g) >= 4 for g in groups)
    sets = du.split(photos, 1, groups)
    for g in groups:
        assert sum(any(p in {q for q, _ in s} for p in g) for s in sets) == 1


def test_duplicate_across_two_classes_stays_in_one_split():
    # The same picture filed under two class folders must not be in train for one class
    # and in test for the other: that is a leak, so the pair has to share one set.
    photos = [(f"a{i}.jpg", 0) for i in range(10)] + [(f"b{i}.jpg", 1) for i in range(10)]
    groups = [["a0.jpg", "b0.jpg"]]
    for seed in range(20):
        sets = du.split(photos, seed, groups)
        holding = [k for k, s in enumerate(sets) if {"a0.jpg", "b0.jpg"} & {p for p, _ in s}]
        assert len(holding) == 1
        assert sorted(sum(sets, [])) == sorted(photos)


def test_shared_duplicate_group_leaves_no_class_without_train():
    # Class "b" has one photo, and it is a duplicate of a0 in class "a". Whichever class is
    # placed first, b0 must still reach train: the group moves to train as a whole.
    photos = [("a0.jpg", 0), ("a1.jpg", 0), ("b0.jpg", 1)]
    for seed in range(20):
        tr, va, te = du.split(photos, seed, groups=[["a0.jpg", "b0.jpg"]])
        assert {l for _, l in tr} == {0, 1}
        assert sorted(tr + va + te) == sorted(photos)


def test_split_big_burst_never_empties_train():
    # 10 photos of one class: 8 are one burst, 2 are singles. The burst is bigger than
    # the 10% test quota, so it must not be moved into test (or val) just because it is first.
    photos = [(f"burst{i}.jpg", 0) for i in range(8)] + [("single1.jpg", 0), ("single2.jpg", 0)]
    burst = [p for p, _ in photos[:8]]
    for seed in range(20):
        tr, va, te = du.split(photos, seed, groups=[burst])
        assert sum(1 for _, l in tr if l == 0) >= 1
        assert sorted(tr + va + te) == sorted(photos)
        for part in (tr, va, te):
            names = {p for p, _ in part}
            assert names.issuperset(burst) or not names & set(burst)


def test_duplicate_clusters_chains_and_keeps_order(monkeypatch):
    h = {k: np.zeros(64, bool) for k in "abcdef"}
    h["b"][:4] = True          # 4 bits from a
    h["c"][:8] = True          # 4 from b, 8 from a: joins via b
    h["d"][:] = True
    h["e"][:] = True
    h["e"][0] = False          # 1 bit from d
    h["f"][::2] = True         # far from everything
    monkeypatch.setattr(du, "average_hash", h.__getitem__)
    assert du.duplicate_clusters(list("abcdef")) == [list("abc"), list("de")]
    assert du.duplicate_clusters(list("abcdef"), max_bits=0) == []
    assert du.duplicate_clusters([]) == []


def test_check_data_flags_too_few(tmp_path, capsys):
    for c in ("a", "b"):
        (tmp_path / c).mkdir()
        Image.new("RGB", (8, 8)).save(tmp_path / c / "1.png")
    assert du.check_data(tmp_path) is False
    assert "NOT ready" in capsys.readouterr().out


def test_check_data_flags_class_with_no_test_photos(tmp_path, capsys):
    # Class "a" is six copies of one photo: they all stay in train, so the test set has no "a".
    # check_data must say so instead of reporting OK.
    for c in ("a", "b"):
        (tmp_path / c).mkdir()
    base = du.synthetic_image((100, 100, 100), 64, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for i in range(6):
        base.save(tmp_path / "a" / f"{i}.png")
        du.synthetic_image((10 * i, 30, 200 - i * 10), 64, rng).save(tmp_path / "b" / f"{i}.png")
    assert du.check_data(tmp_path) is False
    assert "a has no test photos" in capsys.readouterr().out


def test_load_array_range_and_shape(folder):
    p = next((folder / "gorilla").iterdir())
    a = du.load_array(p)
    assert a.shape == (256, 256, 3) and 0 <= a.min() and a.max() <= 1


def test_check_data_lists_exact_duplicates(folder, capsys):
    cls = du.discover_classes(folder)[0]
    src = sorted((folder / cls).iterdir())[0]
    (folder / cls / ("copy_" + src.name)).write_bytes(src.read_bytes())
    du.check_data(folder)
    out = capsys.readouterr().out
    assert "Exact duplicate groups: 1" in out
    assert f"  {src.name}  ==  copy_{src.name}" in out


def test_print_groups_caps_at_ten(capsys):
    du.print_groups([[f"a{i}.jpg", f"b{i}.jpg"] for i in range(12)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 11 and lines[-1] == "  ... and 2 more"


def test_check_data_caps_skipped_list(folder, capsys):
    for i in range(12):
        (folder / "gorilla" / f"bad{i}.jpg").write_text("x")
    du.check_data(folder)
    assert "  ... and 2 more" in capsys.readouterr().out


def test_scan_ignores_os_litter_and_reports_subfolders(folder):
    for n in (".DS_Store", "Thumbs.db", "desktop.ini"):
        (folder / "gorilla" / n).write_bytes(b"x")
    (folder / "gorilla" / "extra").mkdir()
    _, photos, skipped = du.scan(folder)
    assert len(photos) == 30
    assert len(skipped) == 1 and "sub-folder" in skipped[0][1]


def test_scan_skips_truncated_jpeg_that_would_crash_loading(folder):
    # Image.verify() does not decode JPEG data, so a cut-off file used to pass the check
    # and then fail later in load_array, in the middle of training.
    good = sorted((folder / "gorilla").iterdir())[0]
    data = good.read_bytes()
    cut = folder / "gorilla" / "cut_off.jpg"
    cut.write_bytes(data[: len(data) // 2])
    _, photos, skipped = du.scan(folder)
    assert str(cut) not in {p for p, _ in photos}
    assert (str(cut), "unreadable or corrupt image") in skipped
    for p, _ in photos:
        du.load_array(p)  # every photo that scan keeps must load
