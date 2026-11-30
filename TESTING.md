# Testing

```
pip install -r requirements-dev.txt
pytest -q
```

12 tests (last run: 12 passed in 4.4 s on 2026-11-30, Python 3.11, TensorFlow 2.21).

- `tests/test_dataset_utils.py` (7): classes are alphabetical, non-images are skipped by content, a 4th folder is picked up, the seeded split is disjoint, near-duplicates stay in one split, `--check-data` fails on too few photos, loaded arrays have the right shape and range.
- `tests/test_model_and_predict.py` (3): the original network has 9,238,239 parameters, the `gap` network has 15,039, and the `--min-confidence` threshold turns a weak prediction into `unknown`.
- `tests/test_repo_hygiene.py` (2): pytest temporary output goes to a fixed, git-ignored folder.

Without NumPy or Pillow, the dataset and model test files are skipped; without TensorFlow, the model tests are skipped. **Green-but-skipped is not green**: check the summary line says `12 passed` with nothing skipped (`pytest -rs` shows why something was skipped).

These tests check that the code works. None of them says anything about accuracy on real primate photos.

CI runs the same command on Python 3.11 and 3.12 ([workflow](.github/workflows/tests.yml)).
