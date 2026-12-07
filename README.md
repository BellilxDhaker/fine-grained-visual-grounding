# Fine-Grained Visual Grounding

A CLI-first toolkit for locating and segmenting objects from natural-language
referring expressions with Grounding DINO, CLIP, and optional SAM 2. Every
candidate detection is retained through ranking, so thresholds, region scores,
failures, and segmentation outputs remain auditable.

The package is `fvg`, with typed configuration, official-split data validation,
resumable batch inference, grouped evaluation, local experiment tracking, and
thin notebooks used as examples and reports.

## Status

The real Grounding DINO + CLIP baseline has been executed on a 64-expression
clean smoke subset from Kaggle `armelyara/refcoco-d` (CC BY 4.0):

- Coverage: `1.000` (64 / 64)
- Mean box IoU: `0.511`
- Accuracy@0.50: `0.516`
- Accuracy@0.75: `0.469`
- Error analysis: `30` resolved, `16` ranking, `15` localization, `3` partial overlap

| Successful examples | | |
| :---: | :---: | :---: |
| ![refcoco_clean_000001](assets/results/baseline-success-refcoco_clean_000001.png) | ![refcoco_clean_000058](assets/results/baseline-success-refcoco_clean_000058.png) | ![refcoco_clean_000063](assets/results/baseline-success-refcoco_clean_000063.png) |
| `refcoco_clean_000001`, IoU `0.978` | `refcoco_clean_000058`, IoU `0.977` | `refcoco_clean_000063`, IoU `0.969` |

The examples are successful localizations from the 64-expression smoke baseline:
red is the target box and green is the selected candidate.

These are smoke-benchmark results, not official RefCOCO-D numbers. The full
official clean split contains 3,811 expressions and must be downloaded before
reporting benchmark results. SAM 2 segmentation requires the official package,
tiny checkpoint, and COCO-derived target masks.

## Installation

Use Python 3.10 or later. Dependencies are defined once in `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[models,notebooks,data,dev]"
```

SAM 2 uses the official `facebookresearch/sam2` package. The full clean benchmark
is designed to run on Google Colab with a T4 GPU; `notebooks/06_colab_gpu_run.ipynb`
installs dependencies, downloads data, derives masks, runs dev/test evaluation,
and executes the report notebooks.

To install SAM 2 locally or on Colab:

```bash
python -m pip install -e ".[sam2]"
```

Download the tiny SAM 2.1 checkpoint and place it at
`checkpoints/sam2.1_hiera_tiny.pt`.

To build the project bundle for Colab from PowerShell, excluding Git data, raw
data, outputs, checkpoints, and caches:

```powershell
$exclude = @('.git','datasets','outputs','checkpoints','.venv','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','*.egg-info')
$items = Get-ChildItem -Force | Where-Object { $name = $_.Name; -not ($exclude | Where-Object { $name -like $_ }) }
Compress-Archive -Path $items.FullName -DestinationPath 'fvg_project.zip' -Force
```

Upload `fvg_project.zip` to `MyDrive/fvg/fvg_project.zip` before running the
Colab notebook.

## CLI

```bash
fvg validate-data --official --condition clean --checksum
fvg prepare-masks --official --condition clean \
  --coco-annotations datasets/raw/coco/annotations/instances_train2014.json
fvg infer --official --condition clean --run-id clean-dino-clip
fvg evaluate --run-dir outputs/runs/clean-dino-clip --include-segmentation
fvg report
```

For SAM 2 without editing YAML:

```bash
fvg infer --official --condition clean --run-id clean-sam2 --device cuda \
  --sam2-config configs/sam2.1/sam2.1_hiera_t.yaml \
  --sam2-checkpoint checkpoints/sam2.1_hiera_tiny.pt
```

Command behavior:

- `validate-data` checks records, image dimensions, missing files, optional checksums, and target masks when a mask manifest is present.
- `prepare-masks` derives target masks from COCO instances and writes `datasets/processed/refcoco_d/target_masks.json`.
- `infer` runs resumable per-sample inference and writes predictions plus optional masks.
- `evaluate` computes localization, candidate ranking, oracle recall, grouped bootstrap intervals, condition summaries, and optional segmentation metrics.
- `report` writes a Markdown comparison table from registered runs.

Use `python -m fvg ...` if the console script is not on `PATH`.

## Official evaluation protocol

RefCOCO-Degraded does not publish a held-out test split. `val_split.json` contains
the full 3,811-expression evaluation set, which is derived from the RefCOCO `unc`
validation split. The honest protocol is therefore:

1. Download the full clean split: 3,811 expressions over 1,500 images.
2. Build an image-disjoint dev/test split with `fvg.data.build_grouped_split`.
3. Tune only on dev; report final numbers on test.
4. Run all 12 degraded conditions later against the frozen test split.
5. Report 3,811 x 13 = 49,543 cases for the full benchmark.

The local 64-expression sample is only a smoke test. It contains 64 expressions
but 25 unique COCO image IDs, so it must not be used for benchmark claims.

Ground-truth masks are not included in RefCOCO-D annotations. Derive them from
COCO `instances_train2014` instance annotations with `fvg prepare-masks`. The
resulting mask manifest is attached to official records automatically by
`validate-data` and `infer`.

## Configuration

Edit these files to change model IDs, thresholds, seeds, and metric thresholds:

- `configs/model.yaml`: CLIP, Grounding DINO, and SAM 2 settings
- `configs/inference.yaml`: seed, device, detection thresholds, CLIP batch size
- `configs/evaluation.yaml`: box and mask IoU thresholds

Local Hugging Face snapshots are resolved from `FVG_MODEL_ROOT` in this layout:

```text
hf-models/
  grounding-dino-tiny/
  clip-vit-base-patch32/
```

If a local snapshot is absent, the Hugging Face identifier is used. Large weights
are never committed.

Enable SAM 2 only after installing the official package and checkpoint:

```yaml
sam2:
  enabled: true
  config: configs/sam2.1/sam2.1_hiera_t.yaml
  checkpoint: checkpoints/sam2.1_hiera_tiny.pt
  multimask_output: true
  segment_all: false
  mask_threshold: 0.0
```

## Reproducibility

- `fvg.registry.RunRegistry` appends JSONL run records with config fingerprint,
  dataset fingerprint, Git commit, dirty state, device, metrics, and artifacts.
- Batch inference writes one JSON file per sample and resumes by skipping existing
  outputs. Failures are stored per sample rather than silently dropped.
- Evaluation keeps unavailable values missing and reports grouped bootstrap
  confidence intervals over image groups.
- Seeds are set through `fvg.utils.reproducibility.set_seed`.

Outputs are generated under `outputs/` and ignored by Git:

- `outputs/runs/<run-id>/predictions/`
- `outputs/runs/<run-id>/masks/`
- `outputs/runs/<run-id>/metrics/`
- `outputs/registry/runs.jsonl`
- `outputs/reports/runs.md`

## Notebooks

The notebooks are examples and reports, not the primary interface:

1. `01_environment_and_model_exploration.ipynb`: environment, config, and model inspection.
2. `02_baseline_pipeline.ipynb`: candidate-preserving sample inference.
3. `03_dataset_preparation.ipynb`: dataset provenance, validation, and statistics.
4. `04_baseline_evaluation.ipynb`: localization, coverage, ranking, and IoU charts.
5. `05_error_analysis.ipynb`: failure categories, oracle IoU, and failure visualization.
6. `06_colab_gpu_run.ipynb`: end-to-end T4 workflow for clean data, SAM 2, official dev/test evaluation, and notebook execution.

## Verification

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy fvg
python -m pytest -q -p no:cacheprovider
python -m pip check
```

The same lint, format, type, test, and dependency checks run in GitHub Actions on
pushes to `main` and pull requests.

## Repository layout

```text
fvg/
  cli/          CLI commands
  data/         official records, splits, manifests, downloads, masks
  evaluation/   localization, segmentation, bootstrap, error analysis
  models/       Grounding DINO, CLIP, SAM 2 adapters and factories
  pipeline/     inference pipeline and resumable batch runner
  processing/   image loading and region extraction
  registry.py   local JSONL experiment registry
  config.py     typed YAML configuration
  schemas.py    versioned data records
configs/        model, inference, and evaluation YAML
datasets/       local data; raw files ignored by Git
outputs/        generated runs, metrics, and reports; ignored by Git
tests/          unit and integration tests with fake models
notebooks/      thin examples and executed reports
```

## References

- [CLIP](https://github.com/openai/CLIP)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [SAM 2](https://github.com/facebookresearch/sam2)
- [RefCOCO / RefCOCO+ / RefCOCOg](https://github.com/lichengunc/refer)
- [RefCOCO-Degraded on Kaggle](https://www.kaggle.com/datasets/armelyara/refcoco-d) (CC BY 4.0)
