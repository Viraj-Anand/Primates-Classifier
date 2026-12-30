# Testing

```
pip install -r requirements-dev.txt
pytest -q -rs --strict-markers
```

Run `pytest -q -rs --strict-markers` and read the summary line. A run with nothing skipped is the full suite; a run with `skipped` is not, so check the `-rs` reasons before relying on it.

Without TensorFlow, `tests/test_model_and_predict.py` is skipped as one module at import time, and the `-rs` summary shows a line like `SKIPPED [1] tests/test_model_and_predict.py: could not import 'tensorflow'`. With NumPy and Pillow installed, that should be the only skip. The summary line from a run in this environment (Windows, Python 3.11.9, NumPy 2.4.6, Pillow 10.1.0, no TensorFlow):

```
87 passed, 1 skipped in 1.29s
```

Without NumPy or Pillow, the dataset and prediction tests are skipped as well.

The with-TensorFlow run has not been recorded for this version of the suite, so no pass count is quoted for it here. Run it and read the summary line.

**Green-but-skipped is not full coverage.** Check that the summary has no `skipped` before relying on a run.

## Test files

Run `pytest --co -q` to see the current test count for each file.

- `tests/test_dataset_utils.py`: the photo folder logic that needs no TensorFlow. Covers class discovery, file validation by content, the seeded per-class split, duplicate detection and keeping duplicates in one split, the case where one large burst must not empty a class's training set, the preflight report, and image loading.
- `tests/test_model_and_predict.py`: the model and prediction code. Needs TensorFlow; skipped without it.
- `tests/test_build_dataset_and_predict_cli.py`: the dataset builder and the `predict.py` command line.
- `tests/test_predict_json.py`: the `predict.py --json` contract. Exactly the keys `prediction` and `top`; `--top-k` and `--min-confidence` with `--json`; rounded probabilities; `--demo --json` keeps stdout to the JSON object; `--json` with `--list-classes` or `--source` exits with code 2.
- `tests/test_predict_args.py`: bad `--top-k` and `--min-confidence` values exit with code 2 before the model loads.
- `tests/test_model_checks.py`: the class-count check against the model's output size.
- `tests/test_config.py`: species config loading and validation.
- `tests/test_repo_hygiene.py`: generated paths are git-ignored. Copies the project `.gitignore` into a temporary repository, creates generated paths (pytest temp folders, `.mypy_cache/`, downloaded photos and `LICENSES.csv`, `reports/`, model files) and source files, then checks with `git check-ignore` that exactly the generated paths are ignored. Skipped if git is not installed.

## Limits

These tests check that the code works. None of them says anything about accuracy on real primate photos.

## CI

[The workflow](.github/workflows/tests.yml) runs `pytest -q -rs --strict-markers` on Python 3.11 and 3.12. The `-rs` flag prints the reason for each skip in the log.
