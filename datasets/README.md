# Datasets

## Source and license

The project uses `armelyara/refcoco-d` (`RefCOCO-Degraded`) from Kaggle.

- Source: `https://www.kaggle.com/datasets/armelyara/refcoco-d`
- License: CC BY 4.0
- Raw annotations: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/annotations.json`
- Full evaluation split: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/val_split.json`
- Clean images: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/images/clean/`
- Degraded images: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/images/<condition>/`
- Smoke manifest: `datasets/processed/refcoco_d/sample.json`

Do not redistribute downloaded images or annotations outside the source license.
Raw datasets, checkpoints, and generated outputs are ignored by Git.

## Benchmark facts

RefCOCO-Degraded does not publish a separate held-out test split.
`val_split.json` contains all 3,811 samples (`sample_ids` 0 through 3810) and is
built from the RefCOCO `unc` validation split. The full benchmark has 3,811
expressions across 13 conditions: `clean` plus 12 degraded variants, for 49,543
cases total.

The local repository currently contains:

- 64 clean smoke images: `000000.jpg` through `000063.jpg`
- 64 corresponding expressions in `sample.json`
- only 25 unique COCO image IDs in the smoke sample

The 64-expression sample is only for smoke testing and notebook execution. It is
not an official benchmark subset.

The local `annotations.json` and `val_split.json` are byte-identical to the
upstream Kaggle files. `evaluation_prompts.json` is not present locally and must
be downloaded for prompt-conditioned degraded evaluation.

## Official clean split workflow

Download the full clean split and annotation files. The clean downloader is
resumable, retries transient Kaggle failures, and preserves Kaggle's nested path:

```bash
python -c "from fvg.data.download import download_annotation_files, download_clean_images; download_annotation_files('.'); download_clean_images('.')"
```

Rerun the same command after an interruption; already downloaded files are skipped.
For a partial download during development, pass a limit:

```bash
python -c "from fvg.data.download import download_clean_images; download_clean_images('.', limit=64)"
```

Validate the official records:

```bash
fvg validate-data --official --condition clean --checksum
```

Build an image-disjoint dev/test split. Do not split expressions randomly, because
multiple expressions can refer to objects in the same COCO image:

```python
from fvg.data import build_grouped_split, load_annotations, official_records

annotations = load_annotations(
    "datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/annotations.json"
)
records = official_records(annotations, ".", condition="clean")
split = build_grouped_split(records, dev_fraction=0.2, seed=42)
split.save("datasets/processed/refcoco_d/official_grouped_split.json")
```

The deterministic seed-42 split currently produces 300 dev images / 764
expressions and 1,200 test images / 3,047 expressions in
`datasets/processed/refcoco_d/official_grouped_split.json`.

Tune only on the dev split, freeze the configuration, and report final numbers on
the test split. Run degraded conditions after freezing the system.

The end-to-end Colab T4 workflow is in `notebooks/06_colab_gpu_run.ipynb`. It
mounts Drive, reuses a resumable clean-image cache, rebuilds the grouped split,
derives masks, downloads the SAM 2.1 tiny checkpoint, runs dev/test inference and
evaluation, and copies executed notebooks back to Drive.

## COCO masks for segmentation

RefCOCO-Degraded annotations provide boxes only. SAM 2 evaluation requires target
masks derived from COCO instance annotations:

```bash
python -c "from fvg.data.download import download_coco_annotations; download_coco_annotations('.')"
```

The COCO archive is large; download it only when segmentation metrics are needed.
Use `instances_train2014.json` for RefCOCO image identities and derive target masks
with the indexed CLI:

```bash
fvg prepare-masks --official --condition clean \
  --coco-annotations datasets/raw/coco/annotations/instances_train2014.json
```

For a dry run, add `--limit 20`. The command stores masks under
`datasets/processed/refcoco_d/masks/` and writes
`datasets/processed/refcoco_d/target_masks.json`. Official `validate-data` and
`infer` attach this manifest automatically, so prediction records carry the target
mask path needed by `fvg evaluate --include-segmentation`.

## Refresh commands

```bash
python -m kaggle datasets download -d armelyara/refcoco-d \
  -f "refcoco_degraded_benchmark/annotations/annotations.json" \
  -p datasets/raw/refcoco_d --unzip

python -m kaggle datasets download -d armelyara/refcoco-d \
  -f "refcoco_degraded_benchmark/annotations/val_split.json" \
  -p datasets/raw/refcoco_d --unzip

python -m kaggle datasets download -d armelyara/refcoco-d \
  -f "refcoco_degraded_benchmark/images/clean/000000.jpg" \
  -p datasets/raw/refcoco_d --unzip
```

The full Kaggle dataset is about 6.6 GB. Download only the files needed for a run.
