# pytc-bench

Versioned EM instance segmentation datasets and reproducible evaluation.
The package prepares training pairs, lists paths and scores predictions without
PyTorch Connectomics (PyTC), torch, or tutorial configurations. It requires
Python 3.10 or newer.

| Dataset | Status | Splits and roles | Metrics |
|---|---|---|---|
| `snemi` | ready | train, test (heldout) | Adapted Rand error, precision, recall |
| `zebrafinch` | ready | train (33 cubes), tune (valid12), test (test50) | NERL, ERL, skeleton VOI |
| `nisb_base` | ready | train (5 seeds), val (tune), test | NERL at threshold 0, ERL, skeleton VOI |
| `emneuron` | ready | train (308 chunks), tune (10), valid (8 test volumes) | SegNeuron ARE and VI |

Install from a checkout with `pip install .`. SNEMI preparation needs
`pip install '.[prepare]'`. Exporting nodes and scoring skeletons need
`pip install '.[erl]'` for NetworkX and the pinned em_erl revision. Zebrafinch
preparation uses the core package. NISB preparation needs `pip install '.[nisb]'`
(numcodecs and NetworkX). EMNeuron extraction needs a RAR tool on PATH (`7zz`,
`7z`, `unrar` or `bsdtar`) or `PYTC_BENCH_UNRAR`.

## Training recipes

```sh
pytc-bench check
pytc-bench list --json
pytc-bench info zebrafinch
pytc-bench fetch zebrafinch
pytc-bench verify zebrafinch --json
pytc-bench paths zebrafinch --split train --json > train.json
```

`paths` returns one entry per split and volume. Without `--split` it lists
every split. Read `fields.image.path` and `fields.label.path` for each training
pair. Arrays are ZYX HDF5 datasets named `main`. The entry includes
`voxel_size_nm`, the mip-0 origin `offset_zyx` (default zero), and each
field's kind, absolute path, existence and optional `ignore_value`. Remote
images have a `remote` object with format, URL, mip and voxel size. Both
`path` and `paths` work before fetching.

The default data root is `~/.cache/pytc-bench`. Override it with
`PYTC_BENCH_DATA`. Fetch verifies source sizes and SHA-256 pins before
preparation. It checks the resulting content against the card, records local
file hashes and annotations in a manifest, and reuses verified data unless
`--force` is set. For offline use, repeat `--source-file NAME=PATH` for each
source, for example `pytc-bench fetch snemi --source-file "snemi.zip=$PWD/snemi.zip"`.

## Scoring policy

Use `train` and `tune` data locally for development. A **test** role has public
ground truth and requires `eval --final`. Each successful test score appends
a line to `$PYTC_BENCH_DATA/receipts/test-ledger.jsonl` (under the default root
when unset). The receipt records the one-based `test_ledger_index`, including
when `--out` selects a custom receipt file. Repeated test evaluations remain visible.
A **heldout** role reserves official scoring for its external evaluator.
`eval` refuses this role even with `--final`. Check the role even when the
split name is `test`.

Each `eval` score saves a `pytc-bench.receipt/2` JSON file in the data root's
`receipts/` directory or at `--out PATH`. It includes the split role, prediction
kind, hashes, region, scores, package version, Git state when available and UTC.

For a split with multiple volumes, pass a directory containing exactly one
`<volume>.h5` per volume. Use the same dataset key in every file (`main` or
`--pred-key KEY`). Only full regions are supported and LUTs require a single
volume. Each score appears as `<volume>/<metric>` and each shared metric also
has an unweighted `mean/<metric>`. One receipt and one test ledger entry
cover the split. The receipt lists paths and hashes under `pred_volumes`.
The two combined prediction hashes cover compact, sorted JSON maps from
volume names to file or array SHA-256 values, respectively.

## NISB base

Install `pip install '.[nisb,erl]'`. The [NISB](https://doi.org/10.17617/1.r2mm-1h33)
base seeds come from the anonymous MPCDF S3 bucket. Allow about 107 GB for
source objects **plus** space for prepared HDF5 files and temporary preparation.
Each seed has a card-pinned gzip manifest of relative object keys, byte counts,
SHA-256 hashes and S3 ETags. Preparation rehashes every listed object, reads
Blosc Zarr v2 image and segmentation chunks into ZYX slabs and converts
available skeletons to HDF5 through a restricted pickle reader. Skeletons
are required for val and test. NERL uses physical lengths in nm.

Once measured and ready, use `pytc-bench fetch nisb_base` or seed all seven
sources from a local mirror with the following Bash commands. Each directory
must contain the contents of the corresponding prefix. A missing or mismatched
object fails the override.

```bash
mirror=/data/shared/datasets/nisb/base
sources=()
for path in train/seed{0..4} val/seed100 test/seed101; do
    sources+=(--source-file "base-${path/\//-}=$mirror/$path")
done
pytc-bench fetch nisb_base "${sources[@]}"
pytc-bench paths nisb_base --split train --json
pytc-bench eval nisb_base --split test --pred seed101.h5 --final --json
```

Maintainers can pin a prefix with one command per seed. Run it from the
card directory. With `--local`, every file must match its S3 size and ETag.
Omit that flag to stream the upstream objects directly.

```bash
pytc-bench pin-objects --name base-test-seed101 \
    --url https://s3.nexus.mpcdf.mpg.de/nisb/base/test/seed101/ \
    --local "$mirror/test/seed101" --out objects/base-test-seed101.json.gz
```

Install each printed source block under `sources` and keep its manifest in
the card's `objects/` directory **before** running `pytc-bench measure nisb_base`.
The source SHA-256 covers the compressed manifest bytes. Its size is the sum
of all listed object sizes. Only listed chunks are visible to preparation.

## EMNeuron

Install `pip install '.[prepare]'` and a RAR5 extractor. Set
`PYTC_BENCH_UNRAR` to its executable path or put `7zz`, `7z`, `7za`, `unrar`
or `bsdtar` on PATH. The pinned [EMNeuron archives](https://huggingface.co/datasets/yanchaoz/EMNeuron/tree/62df92b933550cc2a5d3849fe8543191c356f2d4)
provide the training TIFFs and the eight paper volumes. Training chunks follow
[PyTC's preparation script](https://github.com/PytorchConnectomics/pytorch_connectomics/blob/1598f3a19f89f9ffd95bd5f063534959cb026a5d/scripts/prepare_emneuron.py).
Use `paths` for each chunk's uint8 image, int32 label, ignored label value
(`-1` for train and tune) and resolution. The Z spacing includes the stride.
Each source contributes its last chunk at stride 1 to tune. Higher-stride
copies of the holdout are omitted. The CREMI resolution is inferred from
FAFB in [SegNeuron Table 1](https://papers.miccai.org/miccai-2024/paper/0518_paper.pdf).

Once the card is ready, the following commands score the eight `valid` volumes
(PyTC's `val` split) against the top-level distribution trees' `label.tif`.
The card corrects two of these labels:

- **Harris (version 2):** upstream splits one neuron into labels 15 and 1043.
  Preparation merges them.
- **Ionsem (version 3):** a [corrected label](https://huggingface.co/datasets/pytc/tutorial/blob/9b9c25a330a3c4dbc4c1da58e5634ffd70c874c4/emneuron/corrected/Ionsem_label.h5)
  replaces the upstream one. It divides wrongly joined neurons and joins wrongly
  divided ones, changing 6.8% of labeled voxels. We found the errors by reviewing
  where one PyTC segmentation disagreed with the upstream label, and divided neurons
  follow its boundaries. **This favors that model.** Compare methods on version 1
  labels too.

Version 1 scores, including SegNeuron's published ones, use the upstream labels.
Run `fetch` again after upgrading.

```sh
pytc-bench fetch emneuron
pytc-bench paths emneuron --split train --json
pytc-bench paths emneuron --split valid --json
pytc-bench eval emneuron --split valid --pred predictions/ --final --json
```

`are_vi` ignores nonpositive ground truth and reports scikit-image's adapted
Rand error, precision and recall, VI in bits, and its split and merge terms.
For comparison with the paper, use `vi_old`, the scikit-image 0.17.2 convention
of multiplying VI by the foreground fraction `gt_fg_frac`.

### Recorded EMNeuron result (2026-12-22)

Adapted Rand error / VI in the paper's convention (`vi_old`) on the three `valid`
volumes from sources outside the training data. Lower is better.

| Volume | SegNeuron, [Table 2](https://papers.miccai.org/miccai-2024/paper/0518_paper.pdf) | PyTC, ABISS only | PyTC, ABISS + agglomeration |
|---|---|---|---|
| Harris | 0.1170 / 1.0221 | 0.0869 / 0.9371 | 0.0826 / 0.8145 |
| Ionsem | 0.1022 / 0.8655 | 0.1174 / 1.0246 | 0.1086 / 0.9600 |
| MicronsB | 0.1531 / 0.7719 | 0.0959 / 0.6050 | 0.0934 / 0.5591 |
| Mean | 0.1241 / 0.8865 | 0.1001 / 0.8556 | 0.0949 / 0.7779 |

The ABISS settings were fixed before scoring. The agglomeration was designed after
examining errors on these volumes. Treat that column as a retrospective result.
PyTC's own scorer produced these numbers. They have no pytc-bench receipt.
All columns use the upstream labels (card version 1). With the version 3 labels,
ABISS + agglomeration scores 0.0664 / 0.7849 on Harris, 0.0501 / 0.7572 on Ionsem
and 0.0700 / 0.7004 on average.

The run used the [Retino2D-MedNeXt-L EMA weights](https://huggingface.co/pytc/tutorial/tree/0379195c0584c49f0183371cb55167acb6c4cad0/neuron_segneuron).
Follow the [PyTC reproduction instructions](https://github.com/PytorchConnectomics/pytorch_connectomics/blob/5dab00232efdd3815e40003f9f0de4eb2f1a4a47/tutorials/neuron_segneuron/README.md).

## Zebrafinch j0126

The 33 training pairs use real EM context padded by 4, 32 and 32 voxels per
side in ZYX. The signed int32 training labels have `ignore_value: -1` in the
padding. Each origin is the unpadded box start minus that padding.
The tune and test skeletons refer to the full remote precomputed EM image,
which pytc-bench never downloads.

```sh
pytc-bench path zebrafinch test50 --field image --json
pytc-bench nodes zebrafinch --split test --out nodes.h5
# Sample your segmentation in nodes_zyx row order to make lut.h5.
pytc-bench eval zebrafinch --split test --pred-lut lut.h5 --final --json
```

Canonical skeleton HDF5 groups use integer IDs with int64 `vertices` (N×3)
and `edges` (M×2 vertex indices). Exported `nodes_zyx` are int64 **dataset-grid
mip-0 voxel coordinates** in scoring order. Reverse the columns for XYZ readers.
`nodes` also exposes the public grouping in `node_skeleton_id`, so a test export
reveals skeleton membership as in the source file. Export needs no `--final`.
Heldout splits refuse export.

Supply an em_erl/FFN HDF5 LUT or a one-dimensional integer HDF5 dataset
named `main` (override with `--pred-key`), one nonnegative segment ID per node.
For a local image, `--pred seg.h5` accepts an integer volume of the image's
shape. Sampling subtracts `offset_zyx` and rejects out-of-bounds nodes.

Zebrafinch uses native **voxel** lengths to match the FFN protocol despite
the anisotropic 20 × 9 × 9 nm grid. For cards specifying `nm`, lengths use
the ZYX voxel sizes. Node coordinates stay in voxels. The card's
`ignore_label: 0` denotes background. VOI includes predicted zeros and uses
the one-based graph skeleton index for ground truth.

The public `ffn_node_lut_test_50.h5` is an optional prediction. With
`test_50_skeletons.h5`, PyTC's `evaluate_j0126.py` and em_erl at `875516b`
give 500845 nodes on 50 skeletons and these reference scores.

| Merge threshold | NERL | Predicted ERL | GT ERL |
|---|---:|---:|---:|
| 0 | 0.5257660402446543 | 94146.74286716549 | 179065.84994222195 |
| 5 | 0.5380027779485205 | 96337.92470462833 | 179065.84994222195 |

Background-inclusive VOI is 1.728621881165883 split, 0.12717323572583528
merge and 1.8557951168917182 total.

## SNEMI

```sh
pytc-bench fetch snemi
pytc-bench verify snemi --json
pytc-bench path snemi train
pytc-bench eval snemi --split train --pred prediction.h5 --json
pytc-bench pack-submission snemi --pred test-prediction.h5 --out test-input.h5
```

**The pinned pytc/tutorial ZIP contains test-labels.h5.** The raw cache
retains the ZIP. Preparation reads only the two training TIFFs and the test
image. Submit the full integer volume as `test-input.h5` with key `main` to the
[SNEMI3D Grand Challenge evaluator](https://github.com/PytorchConnectomics/snemi3d-gc).
Packing preserves all voxels and the prediction dtype and does no upload.
Training scores use the evaluator's default `gc` crop
`[25:75, 97:928, 97:928]` in ZYX. Use `--region full` for the entire volume.

### Compare a fixed segmentation with an explicit reference

For a **retrospective comparison** with pytc-bench 0.2.0 or newer, supply two local HDF5 files. This
example uses the output and data paths from the
[PyTC tutorial](https://pytorchconnectomics.github.io/pytorch_connectomics/tutorials/neuron/snemi3d.html).

```sh
pytc-bench compare snemi \
  --pred outputs/snemi-xy/test-input.h5 \
  --reference datasets/SNEMI/test-labels.h5 \
  --out outputs/snemi-xy/metrics.json
```

Both files must contain full-size integer labels shaped `[100, 1024, 1024]`
in ZYX order. The default key is `main` in each file. Use `--pred-key`
or `--reference-key` to change it. The command applies the card's `gc` crop
and prints adapted Rand error, precision, recall and both file hashes as
JSON. Optional `--out` saves the same report to a new file.

`compare` never fetches labels or resolves a split. The user provides the
reference, so the report has scope `retrospective` and makes no claim about
the reference's origin. It creates no official receipt or leaderboard entry.
Keep test labels out of model selection and use `pack-submission` for the
external challenge.

### Recorded SNEMI3D result (2026-12-19)

On the challenge test volume (card v1, ZYX crop `[25:75, 97:928, 97:928]`),
the XY E1 run recorded **0.027302 adapted Rand error**, 0.976999 precision
and 0.968435 recall. The run was selected from several configurations
compared on this test volume. Treat it as a retrospective result.
For comparison, [Lee et al. (2017)](https://arxiv.org/abs/1706.00120) report
0.02576 on the challenge leaderboard and list 0.05998 for human annotators.
The `--split train` example above scores a different volume.

The run used [MedNeXt-S EMA weights at step 16,000](https://huggingface.co/pytc/tutorial/tree/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi)
with two in-plane levels. The network predicts 12 affinity logits.
The recorded pipeline used 16-way augmentation with per-crop normalization
(`step3_tta16_percrop_export.py`), ABISS at 0.20 and two passes of the R6
merge rule (`step3_decode_and_score.py`, run
`XY_E1_tta16_percrop_t020__R6_unified_neck_or_mean_2pass`).

Follow the [PyTC reproduction instructions](https://github.com/PytorchConnectomics/pytorch_connectomics/blob/61d1c3cba02b39b04051432241a9c3a602bc1a5b/docs/source/tutorials/neuron/snemi3d.rst)
for the [single YAML](https://github.com/PytorchConnectomics/pytorch_connectomics/blob/61d1c3cba02b39b04051432241a9c3a602bc1a5b/tutorials/neuron_snemi/neuron_snemi.yaml),
the pinned ABISS build and the command to generate `test-input.h5`.
The model downloads cover the network only.

## Cards and tests

`--json` works before or after a command. Exit codes are 0 for success,
1 for data, scoring or I/O errors, 2 for usage and 3 for policy refusals.
For local cards set `PYTC_BENCH_CARDS` to one or more directories separated by
the OS path separator. Each contains `<id>/card.yaml`. A local card replaces
the packaged card of the same ID. Repeated IDs across local roots are errors.
Use trusted cards
because fetch and measure import their preparation functions. The separate
NetworkX adapter loads trusted pickles and caches converted graphs beside them.

For schema v2, pin the sources first, then run
`pytc-bench measure ID --source-file NAME=PATH` with all source overrides as
needed. It prepares in a temporary directory and prints the measured
`volumes:` block as YAML (`--json` also available). Review and copy that block
into the card. Keep the data version independent of the card and receipt schemas.

```sh
pip install -e '.[prepare,nisb,erl,test]' scikit-image
python -m pytest -q -rs
```

Real-data tests use `PYTC_BENCH_SNEMI_ZIP` and `PYTC_BENCH_ZEBRAFINCH_DIR`
(the three pinned sources and FFN LUT). Run them with `-m slow` in temporary
data roots. For reference parity set the following variables.

- `PYTC_BENCH_PYTC_ROOT` points to the reference `pytorch_connectomics` checkout,
  first among PyTC checkouts on `PYTHONPATH`.
- `PYTC_BENCH_REFS` contains `em_erl/` (PytorchConnectomics/em_erl at
  `875516b95e12604e9af004422fee276d190c7a57`, also on `PYTHONPATH`),
  `zebrafinch/` with both skeleton HDF5 files, and `refs/` holding
  `pytc_20e8746_evaluate.py` (zudi-lin/pytorch_connectomics
  `20e8746a45881161a4614326c7e703b168034ba3:connectomics/utils/evaluate.py`) and
  `snemi3d-gc_evaluation.py` (PytorchConnectomics/snemi3d-gc
  `63b2c142a57f3bdacf7741395bd077e1e29f6cde:evaluation.py`). The source
  hashes are checked by `tests/test_provenance.py`.

Missing references skip parity tests unless `PYTC_BENCH_REQUIRE_PARITY=1`.
For offline wheel testing, substitute the pinned local em_erl checkout and
`networkx` explicitly for the `erl` extra's Git dependency and NetworkX
requirement. Install these alongside the wheel with `[prepare,test]`.
