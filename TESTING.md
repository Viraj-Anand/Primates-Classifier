# Testing

```
pip install -r requirements-dev.txt
pytest -q
```

16 tests. CI runs all 16; the last local run (2026-12-13, no TensorFlow) gave 13 passed with the model file skipped.

- `tests/test_dataset_utils.py` (7): classes are alphabetical, non-images are skipped by content, a 4th folder is picked up, the seeded split is disjoint, near-duplicates stay in one split, `--check-data` fails on too few photos, loaded arrays have the right shape and range.
- `tests/test_model_and_predict.py` (3): the original network has 9,238,239 parameters, the `gap` network has 15,039, and the `--min-confidence` threshold turns a weak prediction into `unknown`.
- `tests/test_build_dataset_and_predict_cli.py` (4): the dataset builder keeps only first photos whose own licence allows resizing, skips observations without photos and failed downloads (and still writes `LICENSES.csv`); `predict.py` names a missing model or `.classes.json` before importing TensorFlow, gives a one-line `cannot read` for a missing or non-image photo, and keeps `--json --explain` stdout valid JSON.
- `tests/test_repo_hygiene.py` (2): pytest temporary output goes to a fixed, git-ignored folder.

Without NumPy or Pillow, the dataset and model test files are skipped; without TensorFlow, the model tests are skipped. **Green-but-skipped is not green**: check the summary line says `16 passed` with nothing skipped (`pytest -rs` shows why something was skipped).

These tests check that the code works. None of them says anything about accuracy on real primate photos.

CI runs the same command on Python 3.11 and 3.12 ([workflow](.github/workflows/tests.yml)).
