# Progress report

## Current state (2026-12-31)

Test files and counts (`pytest --co -q`, 88 tests without TensorFlow, 91 with it):

| File | Tests |
|------|-------|
| `tests/test_dataset_utils.py` | 19 |
| `tests/test_model_and_predict.py` | 3 with TensorFlow, 0 without (module skipped at import) |
| `tests/test_build_dataset_and_predict_cli.py` | 33 |
| `tests/test_config.py` | 18 |
| `tests/test_model_checks.py` | 4 |
| `tests/test_predict_args.py` | 3 |
| `tests/test_predict_json.py` | 9 |
| `tests/test_repo_hygiene.py` | 2 |

`tests/test_repo_hygiene.py` has two tests:
- `test_generated_paths_are_git_ignored`: copies `.gitignore` into a temporary repo and checks with `git check-ignore` that exactly the generated paths are ignored.
- `test_no_generated_file_is_tracked`: runs `git ls-files -ci --exclude-standard` on the project and fails if any tracked file matches `.gitignore`. Skipped if the project is not a git checkout.

Results, run 2026-12-31 (after the `.gitignore` and hygiene-test changes):
- System Python 3.11 (NumPy and Pillow installed, TensorFlow not importable): `python -m pytest -p no:libvcs -q -rs --strict-markers` gives `88 passed, 1 skipped in 1.43s`. The only skip is `SKIPPED [1] tests\test_model_and_predict.py:5: could not import 'tensorflow': No module named 'tensorflow.python'`. Both `test_repo_hygiene.py` tests pass, not skipped (`-v`).
- The same system Python without `-p no:libvcs` (`python -m pytest -q`) does not start: a broken `libvcs` pytest plugin entry point fails with `ModuleNotFoundError: No module named 'libvcs'`. It is outside this project and was not changed, so no tests run.
- `C:\pv\Scripts\python.exe -m pytest -q -rs --strict-markers` (Python 3.11.9, NumPy 2.4.6, TensorFlow 2.21.0): `91 passed in 5.66s`, no skips.

Hygiene fix status: the generated fixture folders are untracked (`git rm -r --cached .pytest_tmp pytest-of-unknown`). `git diff --name-status main...HEAD` shows 492 deleted paths: 401 under `.pytest_tmp/` and 91 under `pytest-of-unknown/`. The files stay on disk and are ignored. Test runs no longer change tracked files. The untracking is part of commit `5c78bcd` ("implementation (claude)"), not a separate commit. It was not split out, because that would rewrite branch history. A fresh clone of the branch shows `git ls-files -ci --exclude-standard` printing nothing.

Older sections below mention `tests/test_train_utils.py`, `sandbox/pytest_sandbox.ini` and `img_classification.ipynb`. None of these exist in the repo now. They are kept as history.

## History: state on 2026-12-26 (superseded by the section above)

The test names and counts below are out of date. `test_pytest_temp_folders_are_git_ignored` and the `--basetemp` string check no longer exist, and 38 is not the current count. Kept as a record of what was fixed that day.

Test files that existed then: `tests/test_dataset_utils.py` (15 tests), `tests/test_model_and_predict.py` (3), `tests/test_build_dataset_and_predict_cli.py` (19), `tests/test_repo_hygiene.py` (1). Total 38 (`pytest --co -q`).

| # | Problem | Fix |
|---|---------|-----|
| 1 | `split()` put any cluster into test, then validation, with no size check. One oversized near-duplicate burst could fill test and leave a class with no training photos | `dataset_utils.split` only places a group in test or validation if it fits that quota. If a class would have no training group, one group goes back to train. Regression test `test_split_big_burst_never_empties_train` (8-photo burst out of 10) fails on the old code and passes now |
| 2 | `tests/test_repo_hygiene.py` only checked strings in `.gitignore` and `pytest.ini` | Removed both string checks. Added `test_pytest_temp_folders_are_git_ignored`, which runs `git check-ignore` in a temporary repo on `pytest-of-*/` and `.pytest_tmp/`. Skipped if git is not installed. The `--basetemp` string check was deleted, not replaced with a behaviour check |
| 3 | CI log hid skipped tests | `.github/workflows/tests.yml` runs `pytest -q -rs --strict-markers`, so each skip prints its reason |
| 4 | This file and `TESTING.md` named files that do not exist and had stale counts | Rewritten to match the tree (see above) |

Results:
- `C:\pv\Scripts\python.exe -m pytest -q -rs --strict-markers` (Python 3.11.9, NumPy 2.4.6, TensorFlow 2.21.0): **38 passed**, no skips.
- System Python (no working TensorFlow import: `No module named 'tensorflow.python'`): **35 passed, 1 skipped**. The skip is `tests/test_model_and_predict.py`, reason shown by `-rs`.

## Pass: make the git-ignore rules real (2026-12-31)

Problem: the sections below say `.gitignore` covers `data/`, `reports/`, model files and pytest temp folders. On this branch it did not. The file still had only the four original lines, so `tests/test_repo_hygiene.py::test_generated_paths_are_git_ignored` failed (`set() == {...}`). `data/LICENSES.csv` lists observer usernames, so an unignored `data/` is a real leak risk.

| # | Problem | Fix |
|---|---------|-----|
| 1 | The generated-path rules were never written to `.gitignore` | Appended `.pytest_tmp/`, `pytest-of-*/`, `.mypy_cache/`, `data/`, `reports/`, `*.keras`, `*.tflite`, `*.classes.json`. The four original lines are unchanged and the file keeps CRLF endings |
| 2 | The earlier note said the wildcard model rules were in `.gitignore`. Only the exact names were there, so `primate_model_v2.keras`, `runs/epoch_07.keras`, `primate_model_v2.tflite` and `primate_model_v2.classes.json` were not ignored | Added the `*.keras`, `*.tflite` and `*.classes.json` wildcards. `tests/test_repo_hygiene.py` now lists these four paths, and `test_generated_paths_are_git_ignored` checks that exactly the generated paths are ignored |
| 3 | An earlier report of a 20-test run with 9 skips was not backed by a run | Removed. The results below are the only counts this pass relies on |

Results: `python -m pytest -q -rs --strict-markers` (Python 3.11.9, no TensorFlow importable): **87 passed, 1 skipped**. The skip is `tests/test_model_and_predict.py`.

Done (2026-12-31, follow-up): the tracked fixtures are untracked with `git rm -r --cached .pytest_tmp pytest-of-unknown`, 492 deleted paths on the branch, and `test_no_generated_file_is_tracked` guards against them returning. See *Current state (2026-12-31)*.

## Pass: git-ignore rules and hygiene test (2026-12-30)

Problem: the hygiene test failed. `.pytest_tmp/` and `pytest-of-*/` were not ignored. Also, `PROGRESS.md` said `data/` and the saved model were ignored, but `.gitignore` did not cover them. `data/` holds downloaded photos and `LICENSES.csv`, which lists observer usernames.

| # | Problem | Fix |
|---|---------|-----|
| 1 | `.pytest_tmp/` and `pytest-of-*/` were not git-ignored; the hygiene test failed | Added them to `.gitignore`, with `.mypy_cache/`. The four original lines are unchanged |
| 2 | `data/`, `reports/` and model files were not ignored, though earlier notes said they were | Added `data/`, `reports/`, `*.keras`, `*.tflite`, `*.classes.json` |
| 3 | The hygiene test checked only two paths | `test_generated_paths_are_git_ignored` builds generated and source paths in a temporary repo and asserts the ignored set is exactly the expected one |

Results:
- `python -m pytest -q -rs --strict-markers` (Python 3.11.9, no TensorFlow): **87 passed, 1 skipped**. The skip is `tests/test_model_and_predict.py` (`could not import 'tensorflow'`), as expected.
- Test runs rewrote the tracked `.pytest_tmp/` fixtures, so `git status` showed them as modified. Ignoring them did not untrack them; that was fixed in the 2026-12-31 pass.

## Previous pass: sandbox collection error (2026-11-23)

Problem reported: `pytest` (interpreter without numpy/TensorFlow, config `sandbox/pytest_sandbox.ini`) stopped at collection with `ModuleNotFoundError: No module named 'numpy'` in `tests/test_train_utils.py`, which imported numpy and TensorFlow at module level. Nothing ran.

| # | Problem | Fix |
|---|---------|-----|
| 1 | Test collection needed numpy/TensorFlow, so a plain `pytest` ran zero tests | `tests/test_train_utils.py` now uses `pytest.importorskip` for numpy and TensorFlow, placed before the `train` / `predict` imports. Without the packages, the module is reported as SKIPPED with a reason that names the install command. |
| 2 | Pure logic (`split`, `format_matrix`, constants) could only be tested with TensorFlow installed | Moved them to `dataset_utils.py`, which imports only `random`. `train.py` re-imports the names, so `train.split`, `train.CLASSES` etc. still work, and `predict.py` is unchanged. |
| 3 | The split and table rules had no tests that run without the ML stack | Added `tests/test_dataset_utils.py` (16 tests): split counts per class, disjoint sets covering every photo, every set has every class, reproducibility, too-few-photos error, table layout, and a check that importing `dataset_utils` does not load TensorFlow or numpy. |
| 4 | `format_matrix` in `train.py` printed float counts as `2.0` (numpy can return floats) | Shared version uses `int(count)`; covered by a test. |

Results:
- `C:\pv` (full dependencies): `python -m pytest` → **35 passed**, 10 NumPy `DeprecationWarning`s from Keras (library versions, not this code).
- System Python (TensorFlow install broken, the sandbox-like case): **16 passed, 1 skipped**. The skipped item is the TF test module, with its reason shown.
- Numpy blocked on purpose (simulated): same result, 16 passed, 1 skipped, no collection error.

Decision: a missing ML package now shows as a SKIP with a reason, not an error. The earlier decision to keep it an error would make a plain `pytest` report nothing useful in an environment without TensorFlow. The TF tests still run in full after `pip install -r requirements-dev.txt`. Check that the skip count is 0 before relying on a green run.

## Previous pass: test run failure (2026-11-23)

Problem reported: `pytest` stopped at collection with `ModuleNotFoundError: No module named 'numpy'`, because the interpreter that ran pytest (the Microsoft Store Python 3.11) did not have the project's dependencies installed.

| # | Problem | Fix |
|---|---------|-----|
| 1 | Working copy of `tests/test_train_utils.py` had been truncated: 19 of 21 tests were gone, and the hard imports were replaced with `pytest.importorskip`, which would hide a missing dependency as a skip | Restored the committed file with `git checkout`. The hard imports stay, so a missing package is an error, not a skip. The truncated version is kept outside the repo in the session scratchpad. |
| 2 | Dependencies not installed for the interpreter running pytest | Ran the suite with the existing venv at `C:\pv` (Python 3.11.9, NumPy 2.4.6, TensorFlow 2.21.0, pytest 9.2.0), which has `requirements-dev.txt` installed. |

Result: `python -m pytest -q` in `C:\pv` → **19 passed** (10 NumPy `DeprecationWarning`s from Keras, the same as before).

Setup for tests (also in README): `pip install -r requirements-dev.txt`, then `pytest`.

## Previous pass: review fixes

Review findings and what was done:

| # | Problem | Fix |
|---|---------|-----|
| 1 | Tests failed to import (`numpy` missing) | Installed requirements in a Python 3.11 venv (see *Environment* below). |
| 2 | Bare `pytest` could not `import train` | `tests/test_train_utils.py` adds the project root to `sys.path`. |
| 3 | Overlap test did not check disjointness | Test now checks the three sets are pairwise disjoint and cover every photo. |
| 4 | Corrupt or renamed "photos" crashed training later; README said they were skipped | `list_photos` checks each file's content with TensorFlow and skips unreadable files, with a message. |
| 5 | A class with 1-2 photos gave an empty training set | `split` stops with a clear message if a class has fewer than `MIN_PER_CLASS` (3) photos. |
| 6 | Missing folder gave a confusing error | Clear "Folder not found" message. |
| 7 | `predict.py` duplicated preprocessing, and gave a raw TensorFlow error for bad input | Shares `prepare_image` from `train.py`; clear errors for a missing photo, missing model, or unreadable photo. |
| 8 | Test helper used deprecated `keras.preprocessing.image.save_img` | Images are written with `tf.io`. |
| 9 | `test_predict_main` monkeypatched `argparse` in confusing ways | `main(argv)` takes arguments directly; tests pass them in. |
| 10 | No test of the training script | Added an end-to-end test that trains for 1 epoch on tiny generated data and checks the confusion matrix agrees with the reported accuracy. |
| 11 | Model output could in theory change between calls | Test checks that augmentation is off at inference time. |
| 12 | Output of `model.fit` warned about `shuffle` on a dataset | Passed `shuffle=False`, since the training dataset is already shuffled. |
| 13 | `requirements.txt` had no minimum version; no dev requirements | Added `tensorflow>=2.16` (needed for `.keras` saving) and `requirements-dev.txt` with `pytest`. |
| 14 | `data/` and the saved model could be committed by accident | Added both to `.gitignore`. |
| 15 | Test-only path bug, and `str()` on a symbolic tensor in `tf.data.map` (introduced and caught while editing) | `prepare_image` only converts real `Path` objects. |

## Test results

- `pytest` (bare, from the project root): **19 passed**.
- Command-line check on generated stand-in images: `train.py` ran, skipped a renamed text file, saved the model; `predict.py` gave a prediction; missing-model error shown.
- The only warning is a NumPy `DeprecationWarning` raised inside Keras, caused by library versions.

## Environment

- The system Python is the Microsoft Store build, and pip failed to install TensorFlow there because Windows long paths are disabled (the TensorFlow headers exceed the 260-character limit).
- The tests were run in a virtualenv at `C:\pv` (short path). Nothing outside the project was changed except that venv.

## Not done yet

- The notebook `notebooks/01_first_experiment.ipynb` was not edited. (Earlier notes called it `img_classification.ipynb`, which does not exist.)
- No real photos were available, so accuracy on real data is still unknown.
- Untracking of generated fixtures: commit `5c78bcd` (inside "implementation (claude)"; not a separate commit).
- These changes are not committed yet. Once committed, the hash is shown by `git log -1 --oneline`, since a commit cannot record its own hash.
