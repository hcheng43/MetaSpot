"""MetaSpot retrospective research dashboard.

Install as src/dashboard/app.py and run from repository root:
    python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1
Read-only: uses saved predictions and evaluations; never retrains or retunes.
"""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.05
PRIMARY_BUDGET = 0.2
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]
STRATEGIES = ['random', 'greedy', 'hybrid', 'exhaustive']
KEY = ['patch_id', 'slide_id', 'split', 'scale']
NAMES = {'random': 'Random', 'greedy': 'Greedy', 'hybrid': 'Hybrid',
         'exhaustive': 'Exhaustive'}


def paths(split):
    evaluation = ROOT / 'results/evaluation'
    return (evaluation / ('val_threshold_0.05' if split == 'val' else 'test_v1'),
            evaluation / f'{split}_lesion_proxy_v1',
            ROOT / 'results/pipeline' / f'{split}_benchmark_v1')


def review_rows(fine, selection, strategy, budget):
    """Show only scores available to the selected retrospective strategy."""
    if not fine.patch_id.is_unique:
        raise ValueError('Duplicate fine patch IDs')
    rows = fine.copy()
    if strategy == 'exhaustive':
        rows['selected'] = True
    else:
        chosen = selection.loc[selection.strategy.eq(strategy) &
                               np.isclose(selection.budget, budget)]
        if not chosen.patch_id.is_unique or not set(chosen.patch_id) <= set(rows.patch_id):
            raise ValueError('Selection and prediction IDs do not match')
        expected = min(len(rows), max(1, int(math.floor(budget * len(rows) + 1e-10))))
        if len(chosen) != expected:
            raise ValueError(f'Budget mismatch: expected {expected}, got {len(chosen)}')
        rows['selected'] = rows.patch_id.isin(chosen.patch_id)
    rows['flagged'] = rows.selected & rows.tumor_score.ge(THRESHOLD)
    # Hide unscanned predictions rather than implying access to them.
    rows.loc[~rows.selected, 'tumor_score'] = np.nan
    return rows


def draw_overlay(image, dimensions, rows, mode='fine', mask=None):
    """Draw level-0 patch footprints on a display-sized WSI thumbnail."""
    base = image.convert('RGBA')
    w, h = base.size
    full_w, full_h = dimensions
    sx, sy = w / full_w, h / full_h
    layer = Image.new('RGBA', (w, h))
    draw = ImageDraw.Draw(layer)
    if mode == 'fine':
        # Draw unselected, selected negative, then flagged tiles in that order.
        order = rows.sort_values(['selected', 'flagged'])
    elif mode == 'coarse':
        order = rows
    else:
        raise ValueError('Unknown overlay mode')
    for r in order.itertuples(index=False):
        span = r.patch_size * r.downsample
        box = (max(0, int(math.floor(r.x * sx))), max(0, int(math.floor(r.y * sy))),
               min(w - 1, int(math.ceil((r.x + span) * sx)) - 1),
               min(h - 1, int(math.ceil((r.y + span) * sy)) - 1))
        if box[2] < box[0] or box[3] < box[1]:
            continue
        if mode == 'coarse':
            p = float(r.tumor_score)
            color = (int(35 + 220 * p), int(130 - 75 * p), int(235 - 210 * p), 150)
        else:
            color = ((242, 52, 48, 205) if r.flagged else
                     (0, 190, 210, 120) if r.selected else (85, 92, 105, 52))
        draw.rectangle(box, fill=color)
    result = Image.alpha_composite(base, layer)
    if mask is not None:
        # Display-only nearest-neighbor resampling of the raster annotation.
        mask = mask.convert('L').resize((w, h), Image.Resampling.NEAREST)
        mask = mask.point(lambda v: 95 if v > 0 else 0)
        gt = Image.new('RGBA', (w, h), (190, 35, 215, 0))
        gt.putalpha(mask)
        result = Image.alpha_composite(result, gt)
    return result.convert('RGB')


def timing_table(folder):
    records = []
    for strategy in ['exhaustive', 'greedy', 'hybrid']:
        for run in (1, 2, 3):
            p = folder / f'{strategy}_run{run}' / 'summary.csv'
            frame = pd.read_csv(p)
            if len(frame) != 1 or frame.strategy.iloc[0] != strategy:
                raise ValueError(f'Unexpected run summary: {p}')
            expected = 1.0 if strategy == 'exhaustive' else PRIMARY_BUDGET
            if not np.isclose(frame.budget.iloc[0], expected) or not np.isclose(frame.fine_score_threshold.iloc[0], THRESHOLD):
                raise ValueError(f'Configuration mismatch: {p}')
            records.append({'strategy': strategy, 'run': run,
                            'pipeline_s': float(frame.pipeline_s.iloc[0])})
    raw = pd.DataFrame(records)
    table = raw.pivot(index='strategy', columns='run', values='pipeline_s')
    table.columns = [f'Run {x} (s)' for x in table.columns]
    table['Mean (s)'] = table.mean(axis=1)
    table['SD (s)'] = raw.groupby('strategy').pipeline_s.std()
    baseline = table.loc['exhaustive', 'Mean (s)']
    table['Speedup (x)'] = baseline / table['Mean (s)']
    table['Time saved (%)'] = 100 * (1 - table['Mean (s)'] / baseline)
    return table.loc[['exhaustive', 'greedy', 'hybrid']].rename(index=NAMES)


def primary_rows(df):
    return df.loc[(df.strategy.eq('exhaustive') & np.isclose(df.budget, 1.0)) |
                  (~df.strategy.eq('exhaustive') & np.isclose(df.budget, PRIMARY_BUDGET))].copy()


def main():
    import streamlit as st
    import openslide

    st.set_page_config(page_title='MetaSpot | Selective WSI Review', layout='wide')
    st.title('MetaSpot | Selective WSI Review')
    st.caption('Columbia University · EECS E6893 · Retrospective research prototype · Not for clinical use')

    @st.cache_data(show_spinner=False)
    def csv(path):
        return pd.read_csv(path)

    @st.cache_data(show_spinner=False)
    def parquet(path, columns=None):
        return pd.read_parquet(path, columns=columns)

    @st.cache_data(show_spinner=False)
    def thumb(slide_id):
        with openslide.OpenSlide(str(ROOT / 'data/raw' / f'{slide_id}.tif')) as slide:
            return slide.get_thumbnail((2000, 2000)).convert('RGB'), slide.dimensions

    @st.cache_data(show_spinner=False)
    def mask_image(slide_id):
        with Image.open(ROOT / 'data/processed' / f'{slide_id}_tumor_mask.png') as image:
            return image.convert('L').copy()

    split = st.sidebar.radio('Data split', ['test', 'val'], format_func=lambda x: 'Held-out internal test (6 WSIs)' if x == 'test' else 'Validation (4 WSIs)')
    st.sidebar.markdown('**Frozen primary configuration**')
    st.sidebar.write('Fine budget: 20%  |  Exploration: 20%\n\nFine score threshold: 0.05  |  Seed: 42')
    st.sidebar.caption('All views replay saved results. Other budgets are descriptive comparisons, not test-set tuning.')
    eval_path, lesion_path, time_path = paths(split)
    try:
        summary = csv(eval_path / 'budget_metrics.csv')
        per_slide = csv(eval_path / 'per_slide_metrics.csv')
        lesions = csv(lesion_path / 'summary.csv')
        lesion_slides = csv(lesion_path / 'per_slide.csv')
        timings = timing_table(time_path)
        if not np.isclose(summary.fine_score_threshold, THRESHOLD).all() or not summary.split.eq(split).all():
            raise ValueError('Unexpected evaluation split or threshold')
        lesions = lesions.loc[np.isclose(lesions.threshold, THRESHOLD)]
        lesion_slides = lesion_slides.loc[np.isclose(lesion_slides.threshold, THRESHOLD)]
        primary = primary_rows(summary).set_index('strategy')
        hybrid = primary.loc['hybrid']
        ref = primary.loc['exhaustive']
        component = primary_rows(lesions).set_index('strategy').loc['hybrid']
    except (OSError, KeyError, ValueError) as exc:
        st.error(f'Missing or incompatible experiment outputs: {exc}')
        st.stop()

    st.subheader('Primary results | Hybrid at 20% fine budget')
    metrics = st.columns(5)
    metrics[0].metric('Fine patches reviewed', f'{int(hybrid.scanned_fine):,}', f'{hybrid.fine_scan_savings:.1%} fewer', delta_color='off')
    metrics[1].metric('Patch recall', f'{hybrid.detection_recall:.2%}', f'{100 * (hybrid.detection_recall - ref.detection_recall):+.2f} pp vs full', delta_color='off')
    metrics[2].metric('Patch precision', f'{hybrid.precision:.2%}')
    metrics[3].metric('Components detected', f'{int(component.detected_components)}/{int(component.total_components)}', f'{component.component_detection_recall:.1%}', delta_color='off')
    metrics[4].metric('Measured speedup', f"{timings.loc['Hybrid', 'Speedup (x)']:.2f}x", f"{timings.loc['Hybrid', 'Mean (s)']:.2f} s mean", delta_color='off')
    st.caption('Component recall is a raster-mask overlap proxy, not official CAMELYON16 FROC or clinical sensitivity. Timing excludes preprocessing, evaluation and export.')

    overview, viewer, failures = st.tabs(['Strategy comparison', 'WSI viewer', 'Slide-level analysis'])
    with overview:
        st.subheader('Patch recall vs fine scanning budget')
        curve = summary.loc[summary.strategy.ne('exhaustive')].copy()
        curve['Fine budget (%)'] = (100 * curve.budget).round().astype(int)
        curve['Method'] = curve.strategy.map(NAMES)
        left, right = st.columns(2)
        for col, metric, title in [(left, 'detection_recall', 'Detection recall (%)'), (right, 'precision', 'Precision (%)')]:
            chart = curve.pivot(index='Fine budget (%)', columns='Method', values=metric) * 100
            with col:
                st.markdown(f'**{title}**')
                st.line_chart(chart)
        st.subheader('Primary operating-point comparison')
        cols = ['budget','scanned_fine','true_positive','false_positive','selection_recall','detection_recall','precision','fine_scan_savings','patch_eval_savings_proxy']
        view = primary.loc[STRATEGIES, cols].copy()
        for c in ['budget','selection_recall','detection_recall','precision','fine_scan_savings','patch_eval_savings_proxy']:
            view[c] = view[c].map(lambda v: f'{v:.2%}')
        st.dataframe(view.rename(index=NAMES), use_container_width=True)
        st.subheader('Raster component detection')
        component_table = primary_rows(lesions).set_index('strategy').loc[STRATEGIES, ['total_components','selected_components','detected_components','component_detection_recall','false_positive_patches']]
        st.dataframe(component_table.rename(index=NAMES), use_container_width=True)
        st.subheader('Live GPU runtime | three repetitions')
        st.bar_chart(timings[['Mean (s)']])
        st.dataframe(timings.round(3), use_container_width=True)
        st.caption('The patch-count reduction is a cost proxy; measured runtime includes model loading, WSI patch reads, inference and selection. No live timing for Random.')

    with viewer:
        st.subheader('Whole-slide image and review overlay')
        slide_ids = sorted(per_slide.slide_id.unique())
        cols = st.columns(3)
        slide_id = cols[0].selectbox('Slide', slide_ids, index=slide_ids.index('tumor_011' if split == 'test' else 'tumor_014'), key=f'slide_{split}')
        strategy = cols[1].selectbox('Strategy', ['hybrid','greedy','random','exhaustive'], format_func=NAMES.get)
        budget = 1.0 if strategy == 'exhaustive' else cols[2].selectbox('Fine budget', BUDGETS, index=2, format_func=lambda x:f'{x:.0%}')
        mode = st.radio('Overlay', ['fine','coarse'], horizontal=True, format_func=lambda x: 'Fine review map' if x == 'fine' else 'Coarse score heatmap')
        show_gt = st.checkbox('Overlay ground-truth tumor mask (evaluation only)', value=False)
        try:
            inf = ROOT / 'results/inference'
            fine_all = parquet(inf / f'{split}_fine.parquet')
            fine = fine_all.loc[fine_all.slide_id.eq(slide_id)].copy()
            selection_all = parquet(inf / f'{split}_budget_selection.parquet', KEY + ['strategy','budget'])
            selection = selection_all.loc[selection_all.slide_id.eq(slide_id)]
            rows = review_rows(fine, selection, strategy, budget)
            base, dimensions = thumb(slide_id)
            if mode == 'coarse':
                coarse_all = parquet(inf / f'{split}_coarse.parquet')
                overlay_rows = coarse_all.loc[coarse_all.slide_id.eq(slide_id)]
            else:
                overlay_rows = rows
            rendered = draw_overlay(base, dimensions, overlay_rows, mode,
                                    mask_image(slide_id) if show_gt else None)
            chosen = per_slide.loc[per_slide.slide_id.eq(slide_id) & per_slide.strategy.eq(strategy) & np.isclose(per_slide.budget, budget)]
            if len(chosen) != 1:
                raise ValueError('Missing slide-level evaluation')
            row = chosen.iloc[0]
            if int(rows.selected.sum()) != int(row.scanned_fine) or int(rows.flagged.sum()) != int(row.true_positive + row.false_positive):
                raise ValueError('Overlay and saved evaluation counts differ')
        except (OSError, KeyError, ValueError, openslide.OpenSlideError) as exc:
            st.error(f'Unable to display slide: {exc}')
            return
        a, b, c, d = st.columns(4)
        a.metric('Fine candidates', f'{len(rows):,}')
        b.metric('Reviewed fine patches', f'{int(rows.selected.sum()):,}')
        c.metric('Flagged patches', f'{int(rows.flagged.sum()):,}')
        d.metric('Missed positive patches', f'{int(row.false_negative):,}')
        if mode == 'fine':
            st.caption('Gray: not reviewed  |  Cyan: reviewed below threshold  |  Red: reviewed at or above threshold (model flag, not confirmed tumor)')
        else:
            st.caption('Blue: lower coarse score  |  Orange/red: higher coarse score. Softmax scores are not calibrated probabilities. This map uses cached coarse results even for baselines that do not run the coarse model.')
        if show_gt:
            st.caption('Purple overlay: rasterized ground truth; independent of model scores.')
        a, b = st.columns(2)
        a.image(base, caption=f'{slide_id} | WSI thumbnail')
        b.image(rendered, caption=f'{slide_id} | {mode.title()} overlay')
        st.caption('Thumbnail visualization approximates patch footprints at display resolution. It is not a diagnostic image viewer. Unselected fine scores are hidden in the review map.')
        st.dataframe(chosen[['total_positive','selected_positive','true_positive','false_positive','false_negative','selection_recall','detection_recall','precision']], hide_index=True)

    with failures:
        st.subheader('Per-slide results | primary operating points')
        slide_table = primary_rows(per_slide)[['slide_id','strategy','total_positive','selected_positive','true_positive','false_positive','false_negative','detection_recall','precision']]
        st.dataframe(slide_table, hide_index=True, use_container_width=True)
        st.subheader('Tumor component coverage and detection')
        components = primary_rows(lesion_slides)
        components = components.loc[components.total_components.gt(0), ['slide_id','strategy','total_components','selected_components','detected_components','component_detection_recall']]
        st.dataframe(components, hide_index=True, use_container_width=True)
        if split == 'test':
            st.warning('Failure case: at the frozen 20% budget, tumor_010 has no detected components under Random, Greedy or Hybrid, although exhaustive fine review detects all three. Hybrid has lower component recall than Greedy. This is a limitation, not a reason to retune on test data.')
        else:
            st.info('At the frozen threshold of 0.05, both guided strategies detect all six validation components. Only two tumor validation WSIs are represented.')
        st.caption('Small selected cohort from the labeled CAMELYON16 training data; internal held-out slides, not the official challenge test. Patient-level independence is not established. Components are raster connectivity proxies and can differ from annotated biological lesions.')


if __name__ == '__main__':
    main()
