# Datasets

## Current executed sample

The notebooks execute against a small local subset of
`armelyara/refcoco-d` (`RefCOCO-Degraded`) from Kaggle.

- Source: `https://www.kaggle.com/datasets/armelyara/refcoco-d`
- License: CC BY 4.0
- Raw annotations: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/annotations.json`
- Validation split: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/val_split.json`
- Clean images: `datasets/raw/refcoco_d/refcoco_degraded_benchmark/images/clean/000000.jpg` … `000063.jpg`
- Sample manifest: `datasets/processed/refcoco_d/sample.json`

The manifest stores relative image paths, expressions, target boxes, image sizes,
and dataset provenance. It is regenerated and validated by
`notebooks/03_dataset_preparation.ipynb`.

Do not redistribute the downloaded images or annotations outside the terms of the
source license. Do not mix train/validation/test splits or assume that RefCOCO+,
RefCOCOg, and PhraseCut use the same annotation schema.

## Refresh command

```powershell
python -m kaggle datasets download -d armelyara/refcoco-d -f "refcoco_degraded_benchmark/annotations/annotations.json" -p datasets/raw/refcoco_d --unzip
python -m kaggle datasets download -d armelyara/refcoco-d -f "refcoco_degraded_benchmark/images/clean/000000.jpg" -p datasets/raw/refcoco_d --unzip
```

The full dataset is about 6.6 GB; download only the files needed for a run.
