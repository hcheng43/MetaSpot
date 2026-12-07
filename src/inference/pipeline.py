"""Live MetaSpot inference: coarse screening, budget selection, then fine scoring.

Unlike the cached evaluation, this scores only the chosen fine patches.
Timing includes model setup, WSI patch reads, inference and selection, but
excludes initial WSI preprocessing, metric calculation and file export.
Use the validation split while developing the inference strategy.
"""
import argparse
import json
import time
import threading
import psutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.wsi_dataset import WSIPatchDataset, MANIFEST
from src.inference.predict import load_model, score_patches, METADATA
from src.inference.region_mapping import map_regions
from src.inference.budget_selection import select_patches

ROOT = Path(__file__).resolve().parents[2]


def timed(fn, device):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize(device)
    return result, time.perf_counter() - start


def run_pipeline(split, strategy, budget, exploration, seed, batch_size, device,
                 manifest=MANIFEST, coarse_checkpoint=None,
                 fine_checkpoint=None, workers=0):
    timings = dict(coarse_setup_s=0.0, coarse_inference_s=0.0,
                   fine_setup_s=0.0, mapping_selection_s=0.0,
                   fine_inference_s=0.0)
    coarse_scores = None
    selection = None
    coarse_data = fine_data = None
    coarse_model = fine_model = None
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        def setup(scale):
            path = coarse_checkpoint if scale == 'coarse' else fine_checkpoint
            path = path or ROOT / 'results/training' / f'{scale}_v1' / 'best.pt'
            model, transform = load_model(scale, path, device)
            return model, WSIPatchDataset(
                split=split, scale=scale,
                transform=transform, manifest=manifest
            )

        if strategy != 'exhaustive':
            (coarse_model, coarse_data), timings['coarse_setup_s'] = timed(lambda: setup('coarse'), device)
            coarse_scores, timings['coarse_inference_s'] = timed(
                lambda: score_patches(coarse_model, coarse_data, device, batch_size=batch_size, workers=workers), device)
            coarse_data.close()
            coarse_data = None
            coarse_model = None

        (fine_model, fine_data), timings['fine_setup_s'] = timed(lambda: setup('fine'), device)
        if not fine_data.df.patch_id.is_unique:
            raise ValueError('Fine dataset has duplicate patch IDs')

        if strategy != 'exhaustive':
            def choose():
                # Only geometry and coarse scores may influence selection.
                mapping = map_regions(coarse_scores, fine_data.df[METADATA].copy())
                variants = select_patches(mapping, [budget], exploration, seed)
                return variants.loc[variants.strategy.eq(strategy)].copy()
            selection, timings['mapping_selection_s'] = timed(choose, device)
            chosen_ids = set(selection.patch_id)
            indices = np.flatnonzero(fine_data.df.patch_id.isin(chosen_ids).to_numpy()).tolist()
            if len(indices) != len(selection) or len(chosen_ids) != len(selection):
                raise RuntimeError('Selected fine IDs do not match the dataset')
            counts = fine_data.df.groupby('slide_id').size()
            selected_counts = selection.groupby('slide_id').size()
            for slide, n in counts.items():
                expected = min(n, max(1, int(np.floor(budget * n + 1e-10))))
                if int(selected_counts.get(slide, 0)) != expected:
                    raise RuntimeError(f'Budget violation on {slide}')
        else:
            indices = list(range(len(fine_data)))

        # Use manifest order for both methods to reduce artificial random I/O.
        # This is the only fine-model inference call: unselected patches are not read.
        fine_scores, timings['fine_inference_s'] = timed(
            lambda: score_patches(fine_model, fine_data, device, indices=indices,
                                  batch_size=batch_size, workers=workers), device)
        if set(fine_scores.patch_id) != set(fine_data.df.iloc[indices].patch_id) or not fine_scores.patch_id.is_unique:
            raise RuntimeError('Fine predictions do not match selected IDs')
        torch.cuda.synchronize(device)
        timings['pipeline_s'] = time.perf_counter() - start
        # Ground truth is accessed only after selection and inference are finished.
        truth = fine_data.df[['patch_id', 'slide_id', 'label']].copy()
        return coarse_scores, fine_scores, selection, truth, timings
    finally:
        for dataset in (coarse_data, fine_data):
            if dataset is not None:
                dataset.close()


def evaluate_live(truth, fine_scores, coarse_scores, threshold):
    keys = ['patch_id', 'slide_id']
    if truth.empty or not truth.patch_id.is_unique or not truth.label.isin([0, 1]).all():
        raise ValueError('Invalid fine ground truth')
    if fine_scores.empty or not fine_scores.patch_id.is_unique:
        raise ValueError('Invalid fine predictions')
    values = fine_scores.tumor_score.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Invalid fine scores')
    joined = truth.merge(fine_scores[keys + ['tumor_score']], on=keys,
                         how='left', validate='one_to_one', indicator=True)
    if int(joined['_merge'].eq('both').sum()) != len(fine_scores):
        raise ValueError('Fine predictions contain unknown IDs')
    joined['selected'] = joined['_merge'].eq('both')
    joined['detected'] = joined.selected & joined.tumor_score.ge(threshold)
    coarse_counts = {} if coarse_scores is None else coarse_scores.groupby('slide_id').size().to_dict()
    rows = []
    for slide, group in joined.groupby('slide_id', sort=True):
        pos = group.label.eq(1)
        rows.append(dict(slide_id=slide, total_fine=len(group), coarse_scans=int(coarse_counts.get(slide, 0)),
                         scanned_fine=int(group.selected.sum()), total_positive=int(pos.sum()),
                         selected_positive=int((group.selected & pos).sum()),
                         true_positive=int((group.detected & pos).sum()),
                         false_positive=int((group.detected & ~pos).sum())))
    per_slide = pd.DataFrame(rows)
    def metrics(df):
        df = df.copy()
        df['selection_recall'] = df.selected_positive / df.total_positive.replace(0, np.nan)
        df['detection_recall'] = df.true_positive / df.total_positive.replace(0, np.nan)
        df['precision'] = df.true_positive / (df.true_positive + df.false_positive).replace(0, np.nan)
        df['fine_scan_savings'] = 1 - df.scanned_fine / df.total_fine
        df['patch_eval_savings_proxy'] = 1 - (df.coarse_scans + df.scanned_fine) / df.total_fine
        return df
    summary = metrics(pd.DataFrame([per_slide.drop(columns='slide_id').sum().to_dict()]))
    return summary, metrics(per_slide)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strategy', choices=['greedy', 'hybrid', 'exhaustive'], required=True)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--budget', type=float, default=0.2)
    p.add_argument('--exploration', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p.add_argument('--coarse-checkpoint', type=Path)
    p.add_argument('--fine-checkpoint', type=Path)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=None)
    args = p.parse_args()

    if args.workers < 0:
        p.error('workers must be nonnegative')

    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            p.error('cpu-threads must be positive')
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)

    if args.manifest.resolve() != MANIFEST.resolve():
        if args.fine_checkpoint is None or args.output_dir is None:
            p.error('Custom manifest requires explicit checkpoint and output')
        if args.strategy != 'exhaustive' and args.coarse_checkpoint is None:
            p.error('Guided inference requires a coarse checkpoint')
    if not (0 < args.budget <= 1 and 0 <= args.exploration <= 1 and 0 < args.threshold <= 1 and args.seed >= 0 and args.batch_size >= 1):
        p.error('Invalid experiment configuration')
    if args.strategy == 'exhaustive':
        args.budget = 1.0
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.split == 'test':
        print('WARNING: use the test split only after freezing the experiment configuration.')
    out = args.output_dir or ROOT / 'results/pipeline' / f'{args.split}_{args.strategy}_b{args.budget:g}'
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}; choose another --output-dir')
    device = torch.device('cuda')
    print(f'LIVE inference | {args.split} | {args.strategy} | budget {args.budget:.1%} | {torch.cuda.get_device_name(0)}', flush=True)
    process = psutil.Process()
    stop_monitor = threading.Event()
    peak_rss = [0]

    def sample_memory():
        while not stop_monitor.is_set():
            processes = [process] + process.children(recursive=True)
            rss = 0

            for proc in processes:
                try:
                    rss += proc.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            peak_rss[0] = max(peak_rss[0], rss)
            stop_monitor.wait(0.25)

    torch.cuda.reset_peak_memory_stats(device)

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()

    try:
        coarse, fine, selection, truth, timing = run_pipeline(
            args.split, args.strategy, args.budget,
            args.exploration, args.seed, args.batch_size, device,
            manifest=args.manifest,
            coarse_checkpoint=args.coarse_checkpoint,
            fine_checkpoint=args.fine_checkpoint,
            workers=args.workers
        )
    finally:
        stop_monitor.set()
        monitor.join()

    timing['peak_gpu_allocated_gib'] = (
        torch.cuda.max_memory_allocated(device) / 2**30
    )

    timing['peak_gpu_reserved_gib'] = (
        torch.cuda.max_memory_reserved(device) / 2**30
    )

    timing['peak_process_tree_rss_gib'] = peak_rss[0] / 2**30
    summary, per_slide = evaluate_live(truth, fine, coarse, args.threshold)
    config = dict(split=args.split, strategy=args.strategy, budget=args.budget,
                  seed=args.seed, exploration_fraction=args.exploration,
                  fine_score_threshold=args.threshold, batch_size=args.batch_size,
                  gpu=torch.cuda.get_device_name(0),
                  workers=args.workers,
                  cpu_threads=torch.get_num_threads(),
                  manifest=str(args.manifest),
                  coarse_checkpoint=str(args.coarse_checkpoint),
                  fine_checkpoint=str(args.fine_checkpoint))
    for key, value in config.items():
        summary[key] = value
        per_slide[key] = value
    for key, value in timing.items():
        summary[key] = value
    out.mkdir(parents=True, exist_ok=False)
    if coarse is not None:
        coarse.to_parquet(out / 'coarse_scores.parquet', index=False)
    if selection is not None:
        selection.to_parquet(out / 'selected_patches.parquet', index=False)
    fine.to_parquet(out / 'fine_scores.parquet', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    per_slide.to_csv(out / 'per_slide.csv', index=False)
    (out / 'run.json').write_text(json.dumps({**config, **timing}, indent=2), encoding='utf-8')
    print(summary[['strategy', 'budget', 'coarse_scans', 'scanned_fine', 'true_positive',
                   'false_positive', 'selection_recall', 'detection_recall', 'precision',
                   'fine_scan_savings', 'patch_eval_savings_proxy', 'pipeline_s']].to_string(index=False))
    print('Timing (seconds):', {k: round(v, 3) for k, v in timing.items()})
    print(f'PASS: Live inference results saved to {out}')
    print('Timing includes model setup, WSI reads and inference; excludes preprocessing, evaluation and export. Disk cache and run order affect timing.')


if __name__ == '__main__':
    main()
