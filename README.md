# pytc-bench

Versioned datasets and reproducible evaluation for EM instance segmentation.
PyTorch Connectomics (PyTC) owns training and recipes. The dependency direction
is `em_erl` ← `pytc-bench` ← PyTC. The core package has no torch dependency.

## Install

Use Python 3.10 or newer. Install from this checkout with `pip install .`.
For SNEMI preparation add `pip install '.[prepare]'`. Skeleton scoring uses
`pip install '.[erl]'`, which installs NetworkX and a pinned Git revision of
`em_erl`. Only load trusted skeleton pickles. The adapter caches converted
graphs beside the pickle in a `.erl_cache.*.npz` file.

## SNEMI quickstart

```sh
pytc-bench check
pytc-bench --json list
pytc-bench info snemi
pytc-bench fetch snemi
pytc-bench verify snemi --json
pytc-bench path snemi train
pytc-bench eval snemi --split train --pred prediction.h5 --json
pytc-bench pack-submission snemi --pred test-prediction.h5 --out test-input.h5
```

For an offline fetch use `pytc-bench fetch snemi --source-file snemi.zip=/path/to/snemi.zip`.
Fetch checks the pinned source size and SHA-256, prepares ZYX HDF5 files with
key `main`, then checks their array hashes. It reuses verified data unless
`--force` is set. The local manifest also records HDF5 file hashes. The cache
defaults to `~/.cache/pytc-bench` and follows `PYTC_BENCH_DATA`.

**The pinned pytc/tutorial ZIP contains test-labels.h5.** The raw source cache
retains the ZIP. Preparation reads only the two training TIFFs and the test
image. Local scoring refuses the test split. Submit the full integer volume
as `test-input.h5` with key `main` to the
[SNEMI3D Grand Challenge evaluator](https://github.com/PytorchConnectomics/snemi3d-gc).
Packing preserves all voxels and the prediction dtype. It does no upload.

Local training scores use the evaluator's adapted Rand error and default
`gc` crop `[25:75, 97:928, 97:928]` in ZYX. Use `--region full` for the
entire volume and `--pred-key` for a different HDF5 input key. Each successful
CLI evaluation writes a JSON receipt to the cache's `receipts/` directory
or to `--out PATH`. It includes file and array hashes, region, scores, package
version, Git state when available, and UTC time.

`--json` works before or after a command. Exit codes are 0 for success,
1 for data, scoring or I/O errors, 2 for usage, and 3 for policy refusals.
EMNeuron, NISB base and zebrafinch are draft cards. For local cards, set
`PYTC_BENCH_CARDS` to one or more directories separated by the OS path
separator. Each contains `<id>/card.yaml`. Use trusted cards since fetch
imports their preparation functions.

## Tests

```sh
pip install -e '.[prepare,test]'
python -m pytest -q -rs
```

The real-data test reads `PYTC_BENCH_SNEMI_ZIP`. Reference parity tests need:

- `PYTC_BENCH_PYTC_ROOT`: a `pytorch_connectomics` checkout, also first on `PYTHONPATH`.
- `PYTC_BENCH_REFS`: a directory with `em_erl/` (PytorchConnectomics/em_erl at
  `875516b95e12604e9af004422fee276d190c7a57`, also on `PYTHONPATH`) and `refs/` holding
  `pytc_20e8746_evaluate.py` (zudi-lin/pytorch_connectomics
  `20e8746a45881161a4614326c7e703b168034ba3:connectomics/utils/evaluate.py`) and
  `snemi3d-gc_evaluation.py` (PytorchConnectomics/snemi3d-gc
  `63b2c142a57f3bdacf7741395bd077e1e29f6cde:evaluation.py`). Their sha256 values are
  checked by `tests/test_provenance.py`.

Without them those tests skip; set `PYTC_BENCH_REQUIRE_PARITY=1` to make them fail instead.
