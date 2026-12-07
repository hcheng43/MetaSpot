"""Pure budget/geometry routines for the single-slide live reviewer."""
import math
import numpy as np


def select_live(mapping, strategy, c, slide_no, seed=42, exploration=0.2):
    """Same sorted slide index and tie-breaking as src/inference/budget_selection.py."""
    g = mapping.sort_values('patch_id').reset_index(drop=True)
    n = len(g)
    if not n or not g.patch_id.is_unique:
        raise ValueError('Invalid candidate IDs')
    if strategy == 'exhaustive':
        return g.assign(selection_reason='exhaustive')
    k = min(n, max(1, math.floor(c * n + 1e-10)))
    rng = np.random.default_rng(np.random.SeedSequence([seed, slide_no]))
    random_order = rng.permutation(n)
    if strategy == 'random':
        return g.iloc[random_order[:k]].assign(selection_reason='random')
    has_parent = g.has_coarse_parent.to_numpy(dtype=bool)
    score = g.coarse_score.to_numpy(dtype=float, na_value=np.nan)
    tie = np.empty(n, dtype=int)
    tie[random_order] = np.arange(n)
    guided = np.lexsort((tie, -np.where(has_parent, score, -np.inf)))
    if strategy == 'greedy':
        idx = guided[:k]
        return g.iloc[idx].assign(selection_reason=np.where(has_parent[idx], 'guided', 'fallback'))
    if strategy != 'hybrid':
        raise ValueError('Unknown strategy')
    explore_k = min(k, math.floor(exploration * k + 1e-10))
    first = guided[:k-explore_k]
    used = np.zeros(n, dtype=bool)
    used[first] = True
    explore = random_order[~used[random_order]][:explore_k]
    return g.iloc[np.concatenate([first, explore])].assign(
        selection_reason=np.concatenate([np.where(has_parent[first], 'guided', 'fallback'), np.repeat('exploration', explore_k)]))


def rank_windows(scores, tissue, ds, b):
    """Rank by fine score and ID; union masked tissue, no label or threshold.

    Stop before the first window that would exceed B (prefix, no skipping).
    Coordinates use the same level-0 to raster floor/ceil convention as patches.
    """
    if not scores.patch_id.is_unique or not np.isfinite(scores.tumor_score).all():
        raise ValueError('Invalid scored candidates')
    tissue = np.asarray(tissue, dtype=bool)
    total = int(tissue.sum())
    if total <= 0 or not 0 < b <= 1 or ds <= 0:
        raise ValueError('Invalid tissue mask or review budget')
    cap = math.floor(b * total + 1e-10)
    covered = np.zeros_like(tissue)
    h, w = tissue.shape
    used = 0
    queue = []
    for r in scores.sort_values(['tumor_score','patch_id'], ascending=[False,True]).itertuples(index=False):
        span = r.patch_size * r.downsample
        x0, y0 = max(0, math.floor(r.x/ds)), max(0, math.floor(r.y/ds))
        x1, y1 = min(w, math.ceil((r.x+span)/ds)), min(h, math.ceil((r.y+span)/ds))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'Patch outside mask: {r.patch_id}')
        t = tissue[y0:y1,x0:x1]
        u = covered[y0:y1,x0:x1]
        inc = int(np.count_nonzero(t & ~u))
        if used + inc > cap:
            break
        u |= t
        used += inc
        queue.append(dict(patch_id=str(r.patch_id), x=int(r.x), y=int(r.y),
                          patch_size=int(r.patch_size), downsample=float(r.downsample),
                          tumor_score=float(r.tumor_score), review_rank=len(queue)+1,
                          cumulative_tissue_pixels=used,
                          cumulative_review_fraction=used/total,
                          selection_reason=str(r.selection_reason)))
    return queue, used/total
