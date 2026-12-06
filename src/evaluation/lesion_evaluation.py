"""Connected-component lesion proxy evaluation for MetaSpot.

Uses existing raster tumor masks and cached predictions. A component is hit if
at least one selected fine patch with score >= threshold overlaps its mask.
All components in the raster mask are counted, even those with no candidate
patch. This is not official CAMELYON16 lesion matching or FROC evaluation.
Run from repo root: python -m src.evaluation.lesion_evaluation
"""
import argparse
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['patch_id', 'slide_id', 'split', 'scale']
GEOMETRY = ['x', 'y', 'patch_size', 'downsample', 'actual_mpp']
STRATEGIES = ['random', 'greedy', 'hybrid']


def component_geometry(fine, mask, meta):
    """Return component stats and patch-to-component incidence for one slide."""
    if mask is None or mask.ndim != 2:
        raise ValueError('Missing or invalid tumor mask')
    if (int(meta['height']), int(meta['width'])) != mask.shape:
        raise ValueError('Mask dimensions differ from metadata')
    binary = (mask > 0).astype(np.uint8)
    if int(binary.sum(dtype=np.int64)) != int(meta['tumor_pixels']):
        raise ValueError('Mask pixel count differs from metadata')
    ds = float(meta['downsample'])
    if not np.isfinite(ds) or ds <= 0:
        raise ValueError('Invalid mask downsample')
    vals = fine[GEOMETRY].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals[:, :2] < 0).any() or (vals[:, 2:] <= 0).any():
        raise ValueError('Invalid patch geometry')
    mpp = vals[:, 4] / vals[:, 3]
    if not np.allclose(mpp, mpp[0], rtol=1e-6, atol=1e-9):
        raise ValueError('Inconsistent level-0 MPP on slide')
    mask_mpp = mpp[0] * ds
    n, cc, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = mask.shape
    hits = []
    available = np.zeros(n, dtype=np.int64)
    for row, (x, y, size, down, _) in zip(fine.itertuples(index=False), vals):
        # Same mask-space footprint as src/data/patch_extraction.py.
        span = size * down
        x0, y0 = int(x / ds), int(y / ds)
        x1, y1 = min(w, int(np.ceil((x + span) / ds))), min(h, int(np.ceil((y + span) / ds)))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'Empty mask footprint: {row.patch_id}')
        ids = np.unique(cc[y0:y1, x0:x1])
        ids = ids[ids > 0]
        if bool(len(ids)) != bool(row.label):
            raise ValueError(f'Patch label inconsistent with tumor mask: {row.patch_id}')
        available[ids] += 1
        hits.append(ids)
    components = pd.DataFrame({
        'component_id': np.arange(1, n, dtype=int),
        'mask_pixels': stats[1:, cv2.CC_STAT_AREA],
        'mask_bbox_x': stats[1:, cv2.CC_STAT_LEFT],
        'mask_bbox_y': stats[1:, cv2.CC_STAT_TOP],
        'mask_bbox_width': stats[1:, cv2.CC_STAT_WIDTH],
        'mask_bbox_height': stats[1:, cv2.CC_STAT_HEIGHT],
        'available_patches': available[1:],
    })
    # Descriptive approximations using x-axis MPP for both axes, not clinical
    # lesion staging or a true maximum Feret diameter.
    components['area_mm2_approx'] = components.mask_pixels * (mask_mpp / 1000)**2
    components['bbox_max_mm_approx'] = components[['mask_bbox_width', 'mask_bbox_height']].max(axis=1) * mask_mpp / 1000
    components['mask_downsample'] = ds
    return components, hits, n


def count_hits(hits, flags, n):
    counts = np.zeros(n, dtype=np.int64)
    for ids, flag in zip(hits, flags):
        if flag:
            counts[ids] += 1
    return counts[1:]


def evaluate_components(fine, scores, selections, mask_loader, budget=0.2, thresholds=(0.5, 0.05)):
    if not 0 < budget < 1 or not thresholds or any(not 0 < t <= 1 for t in thresholds):
        raise ValueError('Require partial budget and thresholds in (0,1]')
    if fine.empty or not fine.patch_id.is_unique or not fine.scale.eq('fine').all() or fine.split.nunique() != 1:
        raise ValueError('Expected unique fine manifest IDs from one split')
    if not fine.label.isin([0, 1]).all() or not scores.patch_id.is_unique:
        raise ValueError('Invalid labels or duplicate score IDs')
    pd.testing.assert_frame_equal(fine[KEY].sort_values('patch_id').reset_index(drop=True),
                                  scores[KEY].sort_values('patch_id').reset_index(drop=True), check_dtype=False)
    fine = fine.merge(scores[KEY + ['tumor_score']], on=KEY, validate='one_to_one')
    prob = fine.tumor_score.to_numpy(dtype=float)
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError('Invalid model scores')
    sel = selections.loc[np.isclose(selections.budget.to_numpy(dtype=float), budget, rtol=0, atol=1e-10)].copy()
    if set(sel.strategy) != set(STRATEGIES) or sel.duplicated(['strategy','patch_id']).any():
        raise ValueError('Invalid strategy or duplicate selections')
    if sel.seed.nunique() != 1 or sel.exploration_fraction.nunique() != 1:
        raise ValueError('Expected one selection seed and exploration setting')
    if not sel[KEY].merge(fine[KEY], on=KEY, how='left', indicator=True, validate='many_to_one')._merge.eq('both').all():
        raise ValueError('Unknown or mismatched selected patch')
    seed = int(sel.seed.iloc[0])
    exploration = float(sel.exploration_fraction.iloc[0])
    split = str(fine.split.iloc[0])
    results = []
    slide_rows = []
    for slide, f in fine.groupby('slide_id', sort=True):
        mask, meta = mask_loader(slide)
        if meta.get('slide_id') != slide:
            raise ValueError(f'Mask metadata slide mismatch: {slide}')
        components, hits, n = component_geometry(f, mask, meta)
        print(f'{slide}: raster components={n-1}, with candidates={int(components.available_patches.gt(0).sum())}', flush=True)
        k = min(len(f), max(1, int(np.floor(budget * len(f) + 1e-10))))
        for strategy in ['exhaustive'] + STRATEGIES:
            if strategy == 'exhaustive':
                selected = np.ones(len(f), dtype=bool)
            else:
                chosen = sel.loc[sel.slide_id.eq(slide) & sel.strategy.eq(strategy)]
                selected = f.patch_id.isin(chosen.patch_id).to_numpy()
                if len(chosen) != k or int(selected.sum()) != k:
                    raise ValueError(f'Budget mismatch: {slide}/{strategy}')
            selected_count = count_hits(hits, selected, n)
            for threshold in thresholds:
                detected = selected & f.tumor_score.ge(threshold).to_numpy()
                detected_count = count_hits(hits, detected, n)
                if (detected_count > selected_count).any() or (selected_count > components.available_patches.to_numpy()).any():
                    raise RuntimeError('Invalid component hit counts')
                config = dict(slide_id=slide, split=split, strategy=strategy,
                              budget=1.0 if strategy == 'exhaustive' else budget,
                              threshold=threshold, seed=seed, exploration_fraction=exploration)
                part = components.assign(**config, selected_patches=selected_count,
                                         detected_patches=detected_count,
                                         selected_hit=selected_count > 0, detected_hit=detected_count > 0)
                results.append(part)
                slide_rows.append(dict(**config, total_components=n-1,
                    candidate_components=int(components.available_patches.gt(0).sum()),
                    selected_components=int((selected_count > 0).sum()),
                    detected_components=int((detected_count > 0).sum()),
                    fine_scans=int(selected.sum()),
                    false_positive_patches=int((detected & f.label.eq(0).to_numpy()).sum())))
    detail = pd.concat(results, ignore_index=True)
    per_slide = pd.DataFrame(slide_rows)
    totals = ['total_components','candidate_components','selected_components','detected_components','fine_scans','false_positive_patches']
    keys = ['split','strategy','budget','threshold','seed','exploration_fraction']
    summary = per_slide.groupby(keys, as_index=False)[totals].sum()
    for frame in [summary, per_slide]:
        for numerator, denominator, name in [
            ('candidate_components','total_components','candidate_coverage'),
            ('selected_components','total_components','component_selection_recall'),
            ('detected_components','total_components','component_detection_recall'),
            ('detected_components','candidate_components','detection_recall_given_candidate')]:
            frame[name] = frame[numerator] / frame[denominator].replace(0, np.nan)
    return summary.sort_values(['threshold','budget','strategy'], ascending=[False,True,True]), per_slide, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=['val','test'], default='val')
    p.add_argument('--budget', type=float, default=0.2)
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.5,0.05])
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/manifests/patches_30slides_split.parquet')
    p.add_argument('--fine-scores', type=Path)
    p.add_argument('--selections', type=Path)
    p.add_argument('--mask-dir', type=Path, default=ROOT / 'data/processed')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if args.split == 'test':
        print('WARNING: evaluate test only after freezing configuration.')
    out = args.output_dir or ROOT / 'results/evaluation' / f'{args.split}_lesion_proxy_v1'
    if out.exists():
        raise FileExistsError(f'Output directory exists: {out}; choose another --output-dir')
    manifest = pd.read_parquet(args.manifest, columns=KEY + GEOMETRY + ['label'])
    fine = manifest.loc[manifest.split.eq(args.split) & manifest.scale.eq('fine')].copy()
    folder = ROOT / 'results/inference'
    scores = pd.read_parquet(args.fine_scores or folder / f'{args.split}_fine.parquet', columns=KEY+['tumor_score'])
    selections = pd.read_parquet(args.selections or folder / f'{args.split}_budget_selection.parquet',
                                 columns=KEY+['strategy','budget','seed','exploration_fraction'])
    def mask_loader(slide):
        mask = cv2.imread(str(args.mask_dir / f'{slide}_tumor_mask.png'), cv2.IMREAD_GRAYSCALE)
        meta = json.loads((args.mask_dir / f'{slide}_tumor_mask.json').read_text(encoding='utf-8-sig'))
        return mask, meta
    summary, per_slide, detail = evaluate_components(fine, scores, selections, mask_loader, args.budget, tuple(dict.fromkeys(args.thresholds)))
    view = ['threshold','strategy','budget','total_components','candidate_components','selected_components',
            'detected_components','component_detection_recall','false_positive_patches']
    print(summary[view].to_string(index=False, float_format=lambda x:f'{x:.4f}'))
    print('\nTumor-slide breakdown:')
    print(per_slide.loc[per_slide.total_components.gt(0), ['slide_id'] + view].to_string(index=False, float_format=lambda x:f'{x:.4f}'))
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in [('summary.csv',summary),('per_slide.csv',per_slide),('per_component.csv',detail)]:
        temp = out / f'.{name}.{uuid4().hex}.tmp'
        try:
            frame.to_csv(temp, index=False)
            temp.replace(out / name)
        finally:
            temp.unlink(missing_ok=True)
    print(f'PASS: Raster connected-component evaluation saved to {out}')
    print('Note: mask-resolution overlap proxy, not official lesion-level sensitivity or FROC; false positives are patch counts.')


if __name__ == '__main__':
    main()
