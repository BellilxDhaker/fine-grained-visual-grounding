"""Command-line interface for data validation, inference, evaluation, and reports."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from fvg.config import ProjectConfig, load_config
from fvg.data import (
    RefCOCODDataset,
    apply_mask_manifest,
    load_annotations,
    load_coco_instances,
    load_mask_manifest,
    load_official_split,
    load_sample_manifest,
    official_records,
    prepare_target_masks,
    save_mask_manifest,
    validate_target_masks,
)
from fvg.data.official import (
    DEFAULT_GROUPED_SPLIT,
    OFFICIAL_ANNOTATIONS,
    OFFICIAL_SPLIT,
    official_split_issues,
)
from fvg.data.split import SplitDefinition
from fvg.evaluation import evaluate_batch
from fvg.pipeline import BatchSettings, load_batch_predictions, run_batch
from fvg.registry import RunRegistry
from fvg.utils.io import save_markdown_table, save_metrics


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fvg", description="Fine-grained visual grounding toolkit.")
    parser.add_argument("--root", type=Path, default=None, help="Project root; defaults to discovery.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-data", help="Validate a manifest or official split.")
    validate.add_argument("--manifest", type=Path, default=None)
    validate.add_argument("--official", action="store_true", help="Validate the official RefCOCO-D split.")
    validate.add_argument("--condition", default="clean")
    validate.add_argument("--limit", type=int, default=None)
    validate.add_argument("--checksum", action="store_true")
    validate.add_argument("--target-mask-manifest", type=Path, default=None)
    validate.add_argument("--output", type=Path, default=None)

    prepare = subparsers.add_parser("prepare-masks", help="Derive target masks from COCO annotations.")
    prepare.add_argument("--official", action="store_true", help="Use the full official RefCOCO-D records.")
    prepare.add_argument("--condition", default="clean")
    prepare.add_argument("--limit", type=int, default=None)
    prepare.add_argument("--coco-annotations", type=Path, required=True)
    prepare.add_argument("--output", type=Path, default=None)
    prepare.add_argument("--manifest", type=Path, default=None)
    prepare.add_argument("--threshold", type=float, default=0.9)
    prepare.add_argument("--no-overwrite", action="store_true")
    prepare.add_argument("--strict", action="store_true")

    infer = subparsers.add_parser("infer", help="Run batch grounding inference.")
    infer.add_argument("--manifest", type=Path, default=None)
    infer.add_argument("--official", action="store_true")
    infer.add_argument("--condition", default="clean")
    infer.add_argument("--limit", type=int, default=None)
    infer.add_argument("--split-file", type=Path, default=None)
    infer.add_argument("--split-part", choices=("dev", "test"), default="test")
    infer.add_argument("--run-id", default=None)
    infer.add_argument("--output-dir", type=Path, default=None)
    infer.add_argument("--device", default=None)
    infer.add_argument("--target-mask-manifest", type=Path, default=None)
    infer.add_argument("--sam2-config", type=str, default=None)
    infer.add_argument("--sam2-checkpoint", type=Path, default=None)
    infer.add_argument("--segment-all", action="store_true")
    infer.add_argument("--no-resume", action="store_true")
    infer.add_argument("--no-masks", action="store_true")
    infer.add_argument("--fail-fast", action="store_true")
    infer.add_argument("--no-register", action="store_true")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate persisted batch predictions.")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--include-segmentation", action="store_true")
    evaluate.add_argument("--bootstrap-samples", type=int, default=1000)
    evaluate.add_argument("--output", type=Path, default=None)
    evaluate.add_argument("--no-register", action="store_true")
    evaluate.add_argument("--replace-registry", action="store_true")

    report = subparsers.add_parser("report", help="Write a Markdown table of registered runs.")
    report.add_argument("--output", type=Path, default=None)
    return parser


def _config(args) -> ProjectConfig:
    return load_config(args.root)


def _default_manifest(root: Path) -> Path:
    return root / "datasets" / "processed" / "refcoco_d" / "sample.json"


def _default_mask_manifest(root: Path) -> Path:
    return root / "datasets" / "processed" / "refcoco_d" / "target_masks.json"


def _mask_manifest_path(config: ProjectConfig, args) -> Path | None:
    explicit = getattr(args, "target_mask_manifest", None)
    if explicit is not None:
        return explicit
    if getattr(args, "official", False) and _default_mask_manifest(config.root).is_file():
        return _default_mask_manifest(config.root)
    return None


def _apply_infer_overrides(config: ProjectConfig, args) -> ProjectConfig:
    sam2 = config.model.sam2
    config_value = getattr(args, "sam2_config", None) or sam2.config
    checkpoint_value = getattr(args, "sam2_checkpoint", None) or sam2.checkpoint
    enabled = sam2.enabled or config_value is not None or checkpoint_value is not None
    segment_all = sam2.segment_all or bool(getattr(args, "segment_all", False))
    if enabled and (not config_value or not checkpoint_value):
        raise SystemExit("SAM 2 requires both --sam2-config and --sam2-checkpoint when enabled.")
    updated_sam2 = replace(
        sam2,
        enabled=enabled,
        config=config_value,
        checkpoint=str(checkpoint_value) if checkpoint_value is not None else None,
        segment_all=segment_all,
    )
    return replace(config, model=replace(config.model, sam2=updated_sam2))


def _load_records(config: ProjectConfig, args) -> tuple[list, Path | None]:
    if args.official:
        annotations = load_annotations(config.root / OFFICIAL_ANNOTATIONS)
        records = official_records(annotations, config.root, condition=args.condition, limit=args.limit)
        split_path = config.root / OFFICIAL_SPLIT
    else:
        manifest = args.manifest or _default_manifest(config.root)
        records = load_sample_manifest(manifest, root=config.root, limit=args.limit)
        split_path = None
    split_file = getattr(args, "split_file", None)
    automatic_split = config.root / DEFAULT_GROUPED_SPLIT
    if split_file is None and getattr(args, "split_part", None) and automatic_split.is_file():
        split_file = automatic_split
    if split_file is not None:
        split = SplitDefinition.load(split_file)
        selected = set(split.dev_sample_ids if args.split_part == "dev" else split.test_sample_ids)
        records = [record for record in records if record.sample_id in selected]
        split_path = split_file
    mask_manifest = _mask_manifest_path(config, args)
    if mask_manifest is not None:
        manifest = load_mask_manifest(mask_manifest)
        strict = getattr(args, "target_mask_manifest", None) is not None
        records = apply_mask_manifest(records, manifest, config.root, strict=strict)
    return records, split_path


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _validate(args) -> int:
    config = _config(args)
    records, _ = _load_records(config, args)
    dataset = RefCOCODDataset(records, config.root)
    validation = dataset.validate(check_images=True, checksum=args.checksum)
    if args.official:
        annotations = load_annotations(config.root / OFFICIAL_ANNOTATIONS)
        split = load_official_split(config.root / OFFICIAL_SPLIT)
        validation.issues.extend(official_split_issues(annotations, split))
    mask_manifest = _mask_manifest_path(config, args)
    if mask_manifest is not None:
        validation.issues.extend(
            validate_target_masks(records, load_mask_manifest(mask_manifest), config.root)
        )
    payload = validation.to_dict()
    payload["condition"] = getattr(args, "condition", "clean")
    if args.output:
        _write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if validation.ok else 1


def _prepare_masks(args) -> int:
    config = _config(args)
    annotations = load_annotations(config.root / OFFICIAL_ANNOTATIONS)
    records = official_records(annotations, config.root, condition=args.condition, limit=args.limit)
    coco_path = args.coco_annotations
    if not coco_path.is_absolute():
        coco_path = config.root / coco_path
    coco_annotations = load_coco_instances(coco_path)
    output = args.output or config.root / "datasets" / "processed" / "refcoco_d" / "masks"
    manifest_path = args.manifest or _default_mask_manifest(config.root)
    result = prepare_target_masks(
        records,
        coco_annotations,
        output,
        config.root,
        threshold=args.threshold,
        overwrite=not args.no_overwrite,
        strict=args.strict,
    )
    save_mask_manifest(result.manifest, manifest_path)
    issues = validate_target_masks(result.records, result.manifest, config.root)
    payload = result.to_dict()
    payload["manifest"] = str(manifest_path)
    payload["validation_issues"] = issues
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if not result.failures and not issues else 1


def _infer(args) -> int:
    config = _apply_infer_overrides(_config(args), args)
    records, split_path = _load_records(config, args)
    dataset = RefCOCODDataset(records, config.root)
    validation = dataset.validate(check_images=True)
    if not validation.ok:
        raise SystemExit(f"Dataset validation failed with {len(validation.issues)} issues.")
    run_id = args.run_id or _run_id()
    run_dir = args.output_dir or config.outputs_dir / "runs" / run_id
    settings = BatchSettings(
        box_threshold=config.inference.grounding.box_threshold,
        text_threshold=config.inference.grounding.text_threshold,
        max_candidates=config.inference.grounding.max_candidates,
        clip_batch_size=config.inference.clip.batch_size,
        segment_all=config.model.sam2.segment_all,
        mask_threshold=config.model.sam2.mask_threshold,
        save_masks=not args.no_masks,
    )
    from fvg.models.factory import build_pipeline

    pipeline = build_pipeline(config, device=args.device)
    summary = run_batch(
        dataset,
        pipeline,
        run_dir,
        run_id,
        settings=settings,
        resume=not args.no_resume,
        fail_fast=args.fail_fast,
    )
    summary_path = _write_json(run_dir / "batch_summary.json", summary.to_dict())
    if not args.no_register:
        registry = RunRegistry(config.root)
        dataset_paths: list[str | Path] = (
            [split_path] if split_path else [args.manifest or _default_manifest(config.root)]
        )
        registry.record(
            run_id,
            command="fvg infer",
            dataset_paths=dataset_paths,
            device=args.device or config.inference.device,
            metrics={},
            artifacts={"run_dir": str(run_dir), "summary": str(summary_path)},
            notes=f"conditions={getattr(args, 'condition', 'clean')}",
            replace=True,
        )
    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0


def _evaluate(args) -> int:
    config = _config(args)
    rows = load_batch_predictions(args.run_dir)
    metrics = evaluate_batch(
        rows,
        thresholds=config.evaluation.box_iou_thresholds,
        include_segmentation=args.include_segmentation,
        root=config.root,
        bootstrap_samples=args.bootstrap_samples,
        seed=config.inference.seed,
    )
    output = args.output or args.run_dir / "metrics"
    json_path, csv_path = save_metrics(metrics, output, "evaluation")
    if not args.no_register:
        run_id = args.run_dir.name
        registry = RunRegistry(config.root)
        registry.record(
            run_id,
            command="fvg evaluate",
            dataset_paths=[args.run_dir],
            metrics=metrics,
            artifacts={"metrics_json": str(json_path), "metrics_csv": str(csv_path)},
            replace=args.replace_registry,
        )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def _report(args) -> int:
    config = _config(args)
    rows = RunRegistry(config.root).summary_rows()
    if not rows:
        raise SystemExit("The registry contains no runs.")
    output = args.output or config.outputs_dir / "reports" / "runs.md"
    save_markdown_table(rows, output)
    print(output)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = {
        "validate-data": _validate,
        "prepare-masks": _prepare_masks,
        "infer": _infer,
        "evaluate": _evaluate,
        "report": _report,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
