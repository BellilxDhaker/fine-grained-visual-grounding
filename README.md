# Fine-Grained Visual Grounding

A notebook-first research baseline for locating and segmenting a natural-language
referring expression with Grounding DINO, CLIP, and optional SAM 2. Candidate
detections are retained through ranking so thresholds, region scores, and failure
modes remain auditable.

## Status

The source modules, tests, cleanup, and five consolidated notebooks are complete.
All notebooks have been executed with real Grounding DINO and CLIP weights against
a 64-image clean subset from Kaggle `armelyara/refcoco-d` (CC BY 4.0).

Real-model sample results:

- Coverage: `1.000` (64 / 64)
- Mean box IoU: `0.511`
- Accuracy@0.50: `0.516`
- Accuracy@0.75: `0.469`
- Error analysis: `30` resolved, `16` ranking, `15` localization, `3` partial overlap

These are sample results, not an official RefCOCO-D benchmark. SAM 2 segmentation
metrics remain omitted because no SAM 2 checkpoint is configured.

## Notebook order

Run notebooks in numeric order from `notebooks/`:

1. `01_environment_and_model_exploration.ipynb` — reproducibility, config, architecture, component inspection.
2. `02_baseline_pipeline.ipynb` — candidate-preserving inference records and qualitative check.
3. `03_dataset_preparation.ipynb` — Kaggle provenance, validation, and dataset statistics.
4. `04_baseline_evaluation.ipynb` — localization, coverage, ranking, and IoU charts.
5. `05_error_analysis.ipynb` — failure categories, oracle IoU, and failure visualization.

The former eight notebooks were replaced by this five-notebook sequence.

## Setup

Use Python 3.10 or later. In a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
jupyter lab
```

To execute every notebook non-interactively with local model weights:

```powershell
$env:FVG_MODEL_ROOT = "C:\path\to\hf-models"
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/01_environment_and_model_exploration.ipynb notebooks/02_baseline_pipeline.ipynb notebooks/03_dataset_preparation.ipynb notebooks/04_baseline_evaluation.ipynb notebooks/05_error_analysis.ipynb
```

Verify the code with:

```powershell
python -m pytest -q -p no:cacheprovider
python -m pip check
```

## Model checkpoints

CLIP and Grounding DINO use the Hugging Face identifiers in `configs/model.yaml`.
Notebooks resolve local snapshots under `FVG_MODEL_ROOT` in this layout:

```text
hf-models/
  grounding-dino-tiny/
  clip-vit-base-patch32/
```

If a matching local directory is absent, the code falls back to the Hugging Face
identifier and downloads the model. Large weights are not committed to this
repository. The executed run used `grounding-dino-tiny` plus
`clip-vit-base-patch32` on CPU.

SAM 2 is optional and requires the official
[facebookresearch/sam2](https://github.com/facebookresearch/sam2) package plus a
local config and checkpoint. With no SAM 2 configuration, segmentation metrics are
intentionally omitted rather than estimated.

## Configuration and reproducibility

Edit `configs/model.yaml`, `configs/inference.yaml`, and `configs/evaluation.yaml`
to define model IDs, thresholds, seeds, and metrics. Each notebook sets the seed
through `src.utils.reproducibility.set_seed` and records device metadata in
`outputs/logs/experiments/environment.json`.

Every reported metric comes from an actual run. Evaluation helpers preserve
missing values as missing; failed or unavailable evaluations are never converted
to zero. Save CSV and JSON metrics with `src.utils.io.save_metrics` and generate
Markdown tables from the resulting records.

## Dataset

The executed sample comes from `armelyara/refcoco-d`, licensed CC BY 4.0. The
workspace contains only annotations, a validation split file, and 64 clean images.
See `datasets/README.md` for exact paths and refresh instructions. Do not mix
official splits or assume other referring-expression datasets share this schema.

## Outputs

`outputs/` is generated and ignored by Git. The executed notebooks create:

- `outputs/architecture/system_architecture.png`
- `outputs/logs/experiments/environment.json`
- `outputs/figures/` — exploration, baseline, evaluation, and error-analysis figures.
- `outputs/predictions/baseline/` — all candidates and selected targets.
- `outputs/evaluation_records/` — merged evaluation records.
- `outputs/metrics/` — dataset, localization, and error-analysis metrics.
- `outputs/tables/` — Markdown summaries derived from recorded data.

## References

- [CLIP](https://github.com/openai/CLIP) — follow the upstream model card.
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) — follow the selected checkpoint terms.
- [SAM 2](https://github.com/facebookresearch/sam2) — follow the upstream license and checkpoint terms.
- [RefCOCO / RefCOCO+ / RefCOCOg](https://github.com/lichengunc/refer) — follow the dataset terms.
- [PhraseCut](https://github.com/ChenyunWu/PhraseCutDataset) — follow the dataset terms.
- [RefCOCO-Degraded on Kaggle](https://www.kaggle.com/datasets/armelyara/refcoco-d) — CC BY 4.0.
