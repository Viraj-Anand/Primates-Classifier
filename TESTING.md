# Testing

```
pip install -r requirements-dev.txt
pytest -q -rs --strict-markers
```

Run `pytest -q -rs --strict-markers` and read the summary line. A run with nothing skipped is the full suite; a run with `skipped` is not, so check the `-rs` reasons before relying on it.

Without TensorFlow, `tests/test_model_and_predict.py` is skipped as one module at import time, and the `-rs` summary shows a line like `SKIPPED [1] tests/test_model_and_predict.py: could not import 'tensorflow'`. With NumPy and Pillow installed, that should be the only skip. The summary line from a run on 2026-12-31 in this environment (Windows, Python 3.11.9, NumPy and Pillow installed, TensorFlow not importable):

```
90 passed, 1 skipped in 2.74s
```

The skip line is `SKIPPED [1] tests/test_model_and_predict.py:5: could not import 'tensorflow': No module named 'tensorflow.python'`.

Without NumPy or Pillow, the dataset and prediction tests are skipped as well.

On a Python where an unrelated pytest plugin fails at startup (for example, a broken `libvcs` entry point on the system Python used here), run `python -m pytest -p no:libvcs -q -rs --strict-markers`. `-p no:libvcs` only disables that plugin; it does not change which tests run.

The with-TensorFlow run on 2026-12-31 (`C:\pv`, Python 3.11.9, NumPy 2.4.6, TensorFlow 2.21.0) gave:

```
93 passed in 10.15s
```

Repo hygiene check on 2026-12-31 (project is a git checkout, so nothing is skipped for that reason):

```
tests/test_repo_hygiene.py::test_generated_paths_are_git_ignored PASSED
tests/test_repo_hygiene.py::test_no_generated_file_is_tracked PASSED
```

Both were run with `pytest tests/test_repo_hygiene.py -v -rs --strict-markers`. A zip download or a copy outside a git checkout would show the second one as `SKIPPED` with the reason "project is not the root of a git checkout".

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
- `tests/test_repo_hygiene.py`: two checks on generated files. `test_generated_paths_are_git_ignored` copies the project `.gitignore` into a temporary repository, creates generated paths (pytest temp folders, `.mypy_cache/`, downloaded photos and `LICENSES.csv`, `reports/`, model files) and source files, then checks with `git check-ignore` that exactly the generated paths are ignored. `test_no_generated_file_is_tracked` runs `git ls-files -ci --exclude-standard` on the project and fails if any tracked file matches `.gitignore`; an ignore rule alone does not untrack a file already in git. Both are skipped if git is not installed; the second is also skipped if the project is not the root of a git checkout (it compares `git rev-parse --show-toplevel` with the project folder, so a project unpacked inside an unrelated repository is skipped rather than checked against that repository).

## Limits

These tests check that the code works. None of them says anything about accuracy on real primate photos.

## CI

[The workflow](.github/workflows/tests.yml) runs `pytest -q -rs --strict-markers` on Python 3.11 and 3.12. The `-rs` flag prints the reason for each skip in the log.
