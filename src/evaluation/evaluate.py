"""Offline patch-level budget evaluation. Default: validation only.

Selection is fixed before joining fine-model scores or ground-truth labels.
Unselected fine patches count as negative for end-to-end detection recall.
This is a replay of cached predictions, not a measured runtime benchmark.
"""
import argparse
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['patch_id', 'slide_id', 'split', 'scale']
STRATEGIES = {'random', 'greedy', 'hybrid'}


def ratio(a, b):
    return a / b if b else float('nan')


def evaluate(manifest, scores, selections, threshold=0.5):
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('Threshold must be in (0, 1]')
    if manifest.split.nunique() != 1 or not manifest.patch_id.is_unique:
        raise ValueError('Expected unique manifest IDs from one split')
    fine = manifest.loc[manifest.scale.eq('fine'), KEY + ['label', 'tumor_fraction']].copy()
    coarse = manifest.loc[manifest.scale.eq('coarse')]
    if fine.empty or coarse.empty or not fine.label.isin([0, 1]).all():
        raise ValueError('Invalid manifest labels or missing scales')
    tf = fine.tumor_fraction.to_numpy(dtype=float)
    if not np.isfinite(tf).all() or ((tf < 0) | (tf > 1)).any() or not np.array_equal(tf > 0, fine.label.to_numpy() == 1):
        raise ValueError('Invalid tumor fractions or label inconsistency')
    if not scores.patch_id.is_unique or not scores.scale.eq('fine').all():
        raise ValueError('Invalid fine prediction IDs or scale')
    pd.testing.assert_frame_equal(fine[KEY].sort_values('patch_id').reset_index(drop=True),
                                  scores[KEY].sort_values('patch_id').reset_index(drop=True), check_dtype=False)
    fine = fine.merge(scores[KEY + ['tumor_score']], on=KEY, validate='one_to_one')
    probs = fine.tumor_score.to_numpy(dtype=float)
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError('Invalid fine scores')
    if selections.empty or selections.duplicated(['strategy', 'budget', 'patch_id']).any():
        raise ValueError('Empty or duplicate selections')
    if set(selections.strategy) != STRATEGIES or not selections.scale.eq('fine').all():
        raise ValueError('Unexpected selection strategies or scale')
    if selections.seed.nunique() != 1 or selections.exploration_fraction.nunique() != 1:
        raise ValueError('Expected a single seed and exploration fraction')
    for col in ['patch_id', 'slide_id', 'split', 'scale', 'strategy', 'budget']:
        if selections[col].isna().any():
            raise ValueError(f'Missing selection field {col}')
    selected = selections.merge(fine, on=KEY, how='left', validate='many_to_one', indicator=True)
    if not selected['_merge'].eq('both').all():
        raise ValueError('Selection contains unknown or mismatched fine patches')
    selected = selected.drop(columns='_merge')
    counts = fine.groupby('slide_id').size()
    coarse_counts = coarse.groupby('slide_id').size()
    budgets = sorted(selected.budget.unique())
    if not budgets or any(not np.isfinite(b) or not 0 < b <= 1 for b in budgets) or 1.0 not in budgets:
        raise ValueError('Budgets must include 100% for the exhaustive reference check')

    rows = []
    def record(strategy, budget, slide, all_fine, chosen):
        n = len(all_fine)
        positives = int(all_fine.label.sum())
        selected_pos = int(chosen.label.sum())
        flagged = chosen.tumor_score.ge(threshold)
        tp = int((flagged & chosen.label.eq(1)).sum())
        fp = int((flagged & chosen.label.eq(0)).sum())
        nc = int(coarse_counts.get(slide, 0)) if strategy in {'greedy', 'hybrid'} else 0
        rows.append(dict(strategy=strategy, budget=float(budget), slide_id=slide,
                         total_fine=n, scanned_fine=len(chosen), coarse_scans=nc,
                         total_positive=positives, selected_positive=selected_pos,
                         true_positive=tp, false_positive=fp,
                         false_negative=positives-tp, true_negative=n-positives-fp))

    for slide, all_fine in fine.groupby('slide_id', sort=True):
        n = int(counts[slide])
        record('exhaustive', 1.0, slide, all_fine, all_fine)
        for budget in budgets:
            k = min(n, max(1, int(np.floor(budget*n + 1e-10))))
            for strategy in sorted(STRATEGIES):
                chosen = selected.loc[(selected.slide_id == slide) & (selected.budget == budget) & (selected.strategy == strategy)]
                if len(chosen) != k or not chosen.slide_budget_count.eq(k).all() or not chosen.slide_fine_patches.eq(n).all():
                    raise ValueError(f'Budget mismatch: {slide}/{strategy}/{budget}')
                record(strategy, budget, slide, all_fine, chosen)
    per_slide = pd.DataFrame(rows)
    numeric = ['total_fine', 'scanned_fine', 'coarse_scans', 'total_positive', 'selected_positive',
               'true_positive', 'false_positive', 'false_negative', 'true_negative']
    summary = per_slide.groupby(['strategy', 'budget'], as_index=False)[numeric].sum()

    def add_metrics(frame):
        frame = frame.copy()
        frame['actual_fine_fraction'] = frame.scanned_fine / frame.total_fine
        frame['fine_scan_savings'] = 1 - frame.actual_fine_fraction
        frame['selection_recall'] = [ratio(a,b) for a,b in zip(frame.selected_positive,frame.total_positive)]
        frame['detection_recall'] = [ratio(a,b) for a,b in zip(frame.true_positive,frame.total_positive)]
        frame['precision'] = [ratio(a,b) for a,b in zip(frame.true_positive,frame.true_positive + frame.false_positive)]
        frame['total_model_patch_evals'] = frame.scanned_fine + frame.coarse_scans
        frame['patch_eval_savings_proxy'] = 1 - frame.total_model_patch_evals / frame.total_fine
        frame['fine_score_threshold'] = threshold
        frame['split'] = str(manifest.split.iloc[0])
        frame['seed'] = int(selections.seed.iloc[0])
        frame['exploration_fraction'] = float(selections.exploration_fraction.iloc[0])
        return frame

    # At 100% all strategies must give identical fine detections; guided methods
    # may have additional coarse inference overhead.
    ref = summary.loc[summary.strategy.eq('exhaustive')].iloc[0]
    fields = [x for x in numeric if x != 'coarse_scans']
    for _, row in summary.loc[summary.budget.eq(1.0)].iterrows():
        if any(row[c] != ref[c] for c in fields):
            raise RuntimeError('100% budget does not reproduce exhaustive detection')
    if (summary.true_positive > summary.selected_positive).any():
        raise RuntimeError('Detection count exceeds selected positives')
    return add_metrics(summary).sort_values(['budget','strategy']), add_metrics(per_slide)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/manifests/patches_30slides_split.parquet')
    p.add_argument('--fine-scores', type=Path)
    p.add_argument('--selections', type=Path)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if args.split == 'test':
        print('WARNING: use only a frozen strategy and threshold on the held-out test set.')
    folder = ROOT / 'results/inference'
    out = args.output_dir or ROOT / 'results/evaluation' / f'{args.split}_v1'
    if out.exists():
        raise FileExistsError(f'Output directory already exists: {out}; choose another --output-dir')
    manifest = pd.read_parquet(args.manifest, columns=KEY + ['label','tumor_fraction'])
    manifest = manifest.loc[manifest.split.eq(args.split)].copy()
    scores = pd.read_parquet(args.fine_scores or folder / f'{args.split}_fine.parquet', columns=KEY + ['tumor_score'])
    selection_columns = KEY + ['strategy','budget','slide_budget_count','slide_fine_patches','seed','exploration_fraction']
    selections = pd.read_parquet(args.selections or folder / f'{args.split}_budget_selection.parquet', columns=selection_columns)
    summary, per_slide = evaluate(manifest, scores, selections, args.threshold)
    view = summary[['budget','strategy','scanned_fine','selected_positive','true_positive','false_positive','selection_recall','detection_recall','precision','fine_scan_savings','patch_eval_savings_proxy']]
    print(f'Split: {args.split} | fine score threshold: {args.threshold} | cached prediction replay')
    print(f'Fine candidates: {int(summary.total_fine.iloc[0])} | Positive fine patches: {int(summary.total_positive.iloc[0])}')
    print(view.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in [('budget_metrics.csv',summary),('per_slide_metrics.csv',per_slide)]:
        temp = out / f'.{name}.{uuid4().hex}.tmp'
        try:
            frame.to_csv(temp,index=False)
            temp.replace(out / name)
        finally:
            temp.unlink(missing_ok=True)
    print('PASS: All 100% budgets reproduce exhaustive fine detection.')
    print(f'PASS: Saved patch-level evaluation to {out}')
    print('Note: patch counts are a cost proxy, not measured wall-clock speedup or lesion-level sensitivity.')


if __name__ == '__main__':
    main()
