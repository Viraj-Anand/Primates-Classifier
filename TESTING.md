# Testing

```
pip install -r requirements-dev.txt
pytest -q -rs --strict-markers
```

With TensorFlow, NumPy and Pillow installed, the summary line should be `38 passed` with nothing skipped.

Without TensorFlow, the 3 model tests are skipped. The summary then reads `35 passed, 1 skipped`, and `-rs` prints the reason. Without NumPy or Pillow, the dataset tests are skipped as well.

**Green-but-skipped is not full coverage.** Check that the summary has no `skipped` before relying on a run.

## Test files

Counts come from `pytest --co -q`.

- `tests/test_dataset_utils.py` (15): the photo folder logic that needs no TensorFlow. Covers class discovery, file validation by content, the seeded per-class split, duplicate detection and keeping duplicates in one split, the case where one large burst must not empty a class's training set, the preflight report, and image loading.
- `tests/test_model_and_predict.py` (3): the model and prediction code. Needs TensorFlow.
- `tests/test_build_dataset_and_predict_cli.py` (19): the dataset builder and the `predict.py` command line.
- `tests/test_repo_hygiene.py` (1): pytest's temporary folders are git-ignored. Runs `git check-ignore` in a temporary repository. Skipped if git is not installed.

## Limits

These tests check that the code works. None of them says anything about accuracy on real primate photos.

## CI

[The workflow](.github/workflows/tests.yml) runs `pytest -q -rs --strict-markers` on Python 3.11 and 3.12. The `-rs` flag prints the reason for each skip in the log.
