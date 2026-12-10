"""MetaSpot V2 local HTTP application. Read-only experiment files; live GPU jobs.

Run using the project's existing .venv from repository root:
    python app/server.py --root . --port 4173
"""
import argparse
import hashlib
import io
import json
import math
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs, unquote

import numpy as np
import pandas as pd
from PIL import Image
from review_engine import select_live, rank_windows
from reference_view import reference_info, render_reference

APP = Path(__file__).resolve().parent
STRATEGIES = ['greedy','hybrid','random','exhaustive']
CS = [0.05,0.10,0.20,0.25,0.30,0.50]
BS = [0.01,0.05,0.10]
EXPECTED_SPLITS = {'train':120,'val':20,'test':34,'legacy_test':6}
FIGURES = ['01_compute_budget_recall','02_tissue_review_budget','03_lesion_size_comparison',
           '04_primary_endpoint_ci','05_paired_recall_differences','06_live_runtime','07_compute_workload']


def records(df):
    return json.loads(df.to_json(orient='records', double_precision=15))


def png(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return buf.getvalue()


def index_manifest(metadata, expected=None):
    expected = EXPECTED_SPLITS if expected is None else expected
    required=['slide_id','slide_path','scale','split','patch_id']
    if metadata[required].isna().any().any() or not metadata.patch_id.is_unique:
        raise RuntimeError('Missing manifest metadata or duplicate patch IDs')
    if not metadata.scale.isin(['coarse','fine']).all():
        raise RuntimeError('Unknown patch scale')
    membership=metadata[['slide_id','split']].drop_duplicates()
    if not membership.slide_id.is_unique:
        raise RuntimeError('Slide occurs in multiple splits')
    split_slides={str(k):sorted(g.slide_id.tolist()) for k,g in membership.groupby('split')}
    if {k:len(v) for k,v in split_slides.items()}!=expected:
        raise RuntimeError(f'Unexpected split counts: { {k:len(v) for k,v in split_slides.items()} }')
    counts=metadata.groupby(['slide_id','scale']).size().unstack(fill_value=0)
    if not {'coarse','fine'}<=set(counts.columns) or (counts[['coarse','fine']]<=0).any().any():
        raise RuntimeError('A slide is missing coarse or fine candidates')
    return dict(zip(membership.slide_id,membership.split)),split_slides,counts.fine.to_dict()


class Workspace:
    def __init__(self, root):
        self.root = root.resolve()
        self.eval = self.root / 'results/evaluation/v2'
        self.review = self.eval / 'test_review_budget'
        self.inf = self.root / 'results/inference/v2'
        self.frozen = json.loads((self.root / 'configs/experiment_v2_frozen.json').read_text(encoding='utf-8-sig'))
        self.manifest = self.root / self.frozen['manifest']
        self.checkpoints = {s: self.root / self.frozen[f'{s}_checkpoint'] for s in ['coarse','fine']}
        # Verify the model/data/code freeze before enabling the live model.
        for name, expected in self.frozen['sha256'].items():
            with (self.root / name).open('rb') as f:
                actual = hashlib.file_digest(f, 'sha256').hexdigest()
            if actual != expected:
                raise RuntimeError(f'Frozen file has changed: {name}')
        if (self.frozen['primary_strategy'] != 'greedy' or self.frozen['primary_C'] != .5 or self.frozen['primary_B'] != .05
                or self.frozen['seed'] != 42 or self.frozen['hybrid_exploration'] != .2 or self.frozen['secondary_patch_threshold'] != .95):
            raise RuntimeError('Unexpected frozen V2 configuration')
        self.fingerprint = hashlib.sha256(json.dumps(self.frozen,sort_keys=True).encode()).hexdigest()
        self.metadata = pd.read_parquet(self.manifest, columns=['slide_id','slide_path','scale','split','patch_id'])
        self.slide_splits, self.split_slides, self.fine_counts = index_manifest(self.metadata)
        self.slides = sorted(self.slide_splits)
        self.test_slides = self.split_slides['test']
        # SeedSequence must use the original sorted index WITHIN the split,
        # not the position in the expanded 180-slide library.
        self.slide_numbers = {slide:i for slides in self.split_slides.values() for i,slide in enumerate(slides)}
        self.paths = {}
        for slide, group in self.metadata.groupby('slide_id'):
            paths = group.slide_path.unique()
            if len(paths) != 1:
                raise RuntimeError(f'Ambiguous WSI path for {slide}')
            p = (self.root / str(paths[0])).resolve()
            if not p.is_relative_to(self.root) or not p.is_file():
                raise FileNotFoundError(p)
            self.paths[slide] = p
            for suffix in ['_tissue_mask.png','_tissue_mask.json','_tumor_mask.png']:
                mask = self.root/'data/processed'/f'{slide}{suffix}'
                if not mask.is_file(): raise FileNotFoundError(mask)
        self.per_slide = pd.read_csv(self.review/'per_slide.csv')
        self.sizes = pd.read_csv(self.review/'size_metrics.csv')
        self.summary = pd.read_csv(self.review/'summary.csv')
        self.bootstrap = pd.read_csv(self.eval/'test_bootstrap/recall_confidence_intervals.csv')
        self.paired = pd.read_csv(self.eval/'test_bootstrap/paired_comparisons.csv')
        self.runtime = pd.read_csv(self.eval/'test_live_benchmark/benchmark_summary.csv')
        self.runs = pd.read_csv(self.eval/'test_live_benchmark/all_runs.csv')
        self.patch_metrics = pd.read_csv(self.eval/'test_threshold_095/budget_metrics.csv')
        self.rank_path = self.review/'ranked_review_windows.parquet'
        self.selection_path = self.inf/'test_selections.parquet'
        for p in [self.rank_path,self.selection_path,*[self.eval/'figures'/f'{f}.png' for f in FIGURES]]:
            if not p.is_file(): raise FileNotFoundError(p)
        if set(self.per_slide.slide_id) != set(self.test_slides):
            raise RuntimeError('Review evaluation and test manifest disagree')
        # The validation review artifacts were produced before the test freeze.
        # Only advertise a saved replay when the required files actually exist.
        self.saved_artifacts = {'test': (self.per_slide,self.rank_path,self.selection_path)}
        val_review = self.eval/'val_review_budget'
        val_files = [val_review/'per_slide.csv',val_review/'ranked_review_windows.parquet',self.inf/'val_selections.parquet']
        if all(p.is_file() for p in [*val_files,self.inf/'val_fine.parquet',self.inf/'val_coarse.parquet']):
            val_rows = pd.read_csv(val_files[0])
            if set(val_rows.slide_id) != set(self.split_slides['val']):
                raise RuntimeError('Validation review evaluation and manifest disagree')
            self.saved_artifacts['val'] = (val_rows,val_files[1],val_files[2])
        # Only metadata is retained; raw pixels remain on disk.
        del self.metadata
        self.lock = threading.RLock()
        self.jobs = OrderedDict()
        self.results = OrderedDict()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='metaspot-gpu')
        # Import the actual project's frozen model/data modules only after locating root.
        sys.path.insert(0,str(self.root))
        import torch
        import openslide
        from src.data.wsi_dataset import WSIPatchDataset
        from src.inference.predict import load_model, score_patches, METADATA
        from src.inference.region_mapping import map_regions
        self.torch, self.openslide = torch, openslide
        self.Dataset, self.load_model, self.score_patches, self.METADATA, self.map_regions = WSIPatchDataset, load_model, score_patches, METADATA, map_regions
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    def validate(self, slide, strategy, c, b):
        if slide not in self.slides or strategy not in STRATEGIES or b not in BS:
            raise ValueError('Unknown slide, strategy or review budget')
        if strategy == 'exhaustive':
            if c != 1.0: raise ValueError('Exhaustive requires C=100%')
        elif c not in CS: raise ValueError('Unsupported compute budget')

    @lru_cache(maxsize=64)
    def dimensions(self, slide):
        with self.openslide.OpenSlide(str(self.paths[slide])) as wsi:
            return tuple(map(int,wsi.dimensions))

    @lru_cache(maxsize=16)
    def thumbnail(self, slide, reference=False):
        with self.openslide.OpenSlide(str(self.paths[slide])) as wsi:
            im = wsi.get_thumbnail((1600,1600)).convert('RGB')
        if reference:
            with Image.open(self.root/'data/processed'/f'{slide}_tumor_mask.png') as mask:
                alpha = mask.convert('L').resize(im.size, Image.Resampling.NEAREST).point(lambda v: 105 if v else 0)
            overlay = Image.new('RGBA',im.size,(185,35,215,0)); overlay.putalpha(alpha)
            im = Image.alpha_composite(im.convert('RGBA'),overlay).convert('RGB')
        return png(im)

    def library(self):
        return dict(slides=[dict(id=s,name=self.paths[s].name,source='CAMELYON16',split=self.slide_splits[s],
                                 fine_candidates=int(self.fine_counts[s]),saved_available=self.slide_splits[s] in self.saved_artifacts) for s in self.slides],
                    split_counts={k:len(v) for k,v in self.split_slides.items()},
                    gpu=self.gpu, live_available=bool(self.gpu), frozen_sha256=self.fingerprint,
                    default_slide=self.test_slides[0], compute_budgets=CS, review_budgets=BS)

    def experiments(self):
        rows=[]
        for s in STRATEGIES:
            c=1.0 if s=='exhaustive' else .5
            p=self.bootstrap[(self.bootstrap.strategy==s)&(self.bootstrap.size_group=='small_all')].iloc[0]
            r=self.summary[(self.summary.strategy==s)&np.isclose(self.summary.C,c)&np.isclose(self.summary.B,.05)].iloc[0]
            t=self.runtime[self.runtime.strategy==s]
            rows.append(dict(strategy=s,C=c,B=.05,recall=float(p.recall),total_components=int(p.total_components),detected_components=int(p.detected_components),ci95_low=float(p.ci95_low),ci95_high=float(p.ci95_high),false_windows_per_slide=float(r.false_windows_per_slide),runtime_s=None if t.empty else float(t.iloc[0].runtime_mean_s),runtime_sd_s=None if t.empty else float(t.iloc[0].runtime_std_s),speedup=None if t.empty else float(t.iloc[0].speedup)))
        return dict(primary=rows, sizes=records(self.sizes), summary=records(self.summary),paired=records(self.paired),runtime=records(self.runtime),runs=records(self.runs),patch_metrics=records(self.patch_metrics),figures=FIGURES,source='Frozen V2 internal held-out test (34 slides), saved experiment artifacts')

    # Display provenance only. Timings are not part of frozen research metrics.
    def recorded_analysis_time(self, result):
        import csv
        from warnings import warn
        key = json.dumps([self.fingerprint, result['slide_id'], result['strategy'],
                          result['C'], result['B']], separators=(',', ':'))
        path = self.root / 'results' / 'app_analysis_timings.json'
        current = result.get('live_seconds')
        with self.lock:
            try:
                store = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
                if not isinstance(store, dict):
                    raise ValueError('Invalid timing registry')
            except (OSError, ValueError) as exc:
                warn(f'Cannot read app timing registry: {exc}')
                store = None
            prior = store.get(key) if store is not None else None
            if prior and isinstance(prior, dict):
                try:
                    seconds = float(prior['seconds'])
                    if math.isfinite(seconds) and seconds > 0:
                        return seconds, str(prior['source'])
                except (KeyError, TypeError, ValueError):
                    pass
            # These archived smoke tests used the frozen Greedy C=.5 B=.05.
            # Require matching slide, candidate counts, queue length and area.
            if result['strategy']=='greedy' and result['C']==.5 and result['B']==.05:
                for name in ('v2_1_tumor_smoke.csv', 'v2_1_live_smoke.csv'):
                    source = self.root / 'docs/experiments/v2/app_validation' / name
                    if not source.is_file():
                        continue
                    try:
                        with source.open(encoding='utf-8-sig', newline='') as f:
                            for row in csv.DictReader(f):
                                if (row['Slide']==result['slide_id'] and row['Source']=='live'
                                    and row.get('Split',result['split'])==result['split']
                                    and int(row['FineCandidates'])==result['fine_candidates']
                                    and int(row['FineScored'])==result['fine_scored']
                                    and int(row['ReviewWindows'])==len(result['regions'])
                                    and math.isclose(float(row['ActualB']),result['actual_B'],rel_tol=0,abs_tol=1e-8)):
                                    seconds=float(row['RuntimeSeconds'])
                                    if math.isfinite(seconds) and seconds>0:
                                        return seconds,'Archived live integration test'
                    except (OSError, KeyError, ValueError) as exc:
                        warn(f'Cannot read archived app timing: {exc}')
            if current is not None and math.isfinite(current) and current>0:
                if store is not None:
                    store[key]={'seconds':float(current),'source':'First recorded live run for these settings'}
                    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
                    try:
                        path.parent.mkdir(parents=True,exist_ok=True)
                        tmp.write_text(json.dumps(store,indent=2),encoding='utf-8')
                        tmp.replace(path)
                    except OSError as exc:
                        warn(f'Cannot persist app timing: {exc}')
                    finally:
                        try: tmp.unlink(missing_ok=True)
                        except OSError: pass
                return float(current),'First recorded live run for these settings'
        return None,None

    def queue_result(self, slide, strategy, c, b, queue, actual, total, scanned, source, elapsed=None, evaluation=None):
        w,h=self.dimensions(slide)
        rid=uuid.uuid4().hex
        provenance={s:dict(path=self.frozen[f'{s}_checkpoint'],sha256=self.frozen['sha256'][self.frozen[f'{s}_checkpoint']]) for s in ['coarse','fine'] if s=='fine' or strategy in ['greedy','hybrid']}
        key=f'{self.fingerprint}:{slide}:{strategy}:{c}:{b}:{source}'
        if source=='live': key+=':'+rid
        out=dict(id=rid,analysis_key=key,slide_id=slide,split=self.slide_splits[slide],source=source,strategy=strategy,C=c,B=b,actual_B=float(actual),dimensions=[w,h],fine_candidates=int(total),fine_scored=int(scanned),regions=queue,live_seconds=elapsed,evaluation=evaluation,checkpoints=provenance,seed=42,exploration=.2 if strategy=='hybrid' else 0,experiment_fingerprint=self.fingerprint)
        out['recorded_seconds'],out['recorded_time_source']=self.recorded_analysis_time(out)
        with self.lock:
            self.results[rid]=(out,{r['patch_id']:r for r in queue})
            self.results.move_to_end(rid)
            while len(self.results)>48: self.results.popitem(last=False)
        return out

    def saved(self, slide, strategy, c, b):
        self.validate(slide,strategy,c,b)
        split=self.slide_splits[slide]
        if split not in self.saved_artifacts:
            raise ValueError('No saved review queue for this split. Run the live model.')
        per_slide,rank_path,selection_path=self.saved_artifacts[split]
        p=per_slide[(per_slide.slide_id==slide)&(per_slide.strategy==strategy)&np.isclose(per_slide.C,c)&np.isclose(per_slide.B,b)]
        if len(p)!=1: raise RuntimeError('Missing or duplicate saved evaluation')
        row=p.iloc[0]
        q=pd.read_parquet(rank_path,filters=[('slide_id','==',slide),('strategy','==',strategy)])
        q=q[np.isclose(q.C,c)].sort_values('review_rank').head(int(row.review_windows)).copy()
        if len(q)!=int(row.review_windows) or not q.patch_id.is_unique or list(q.review_rank)!=list(range(1,len(q)+1)):
            raise RuntimeError('Saved review prefix is incomplete')
        actual=float(q.cumulative_review_fraction.iloc[-1]) if len(q) else 0.0
        if actual>b+1e-9 or not np.isclose(actual,row.actual_B,atol=1e-8):
            raise RuntimeError('Saved review area violates B')
        if strategy=='exhaustive': q['selection_reason']='exhaustive'
        else:
            sel=pd.read_parquet(selection_path,columns=['patch_id','slide_id','strategy','budget','selection_reason'],filters=[('slide_id','==',slide),('strategy','==',strategy)])
            sel=sel[np.isclose(sel.budget,c)]
            q=q.merge(sel[['patch_id','selection_reason']],on='patch_id',how='left',validate='one_to_one')
            if q.selection_reason.isna().any(): raise RuntimeError('Saved window outside selection')
        cols=['patch_id','x','y','patch_size','downsample','tumor_score','review_rank','cumulative_tissue_pixels','cumulative_review_fraction','selection_reason']
        evaluation=dict(total_components=int(row.total_components),detected_components=int(row.detected_components),negative_review_windows=int(row.false_positive_windows))
        return self.queue_result(slide,strategy,c,b,records(q[cols]),actual,row.total_fine,row.scanned_fine,'saved',evaluation=evaluation)

    def tissue(self, slide):
        p=self.root/'data/processed'/f'{slide}_tissue_mask'
        meta=json.loads(p.with_suffix('.json').read_text(encoding='utf-8-sig'))
        with Image.open(p.with_suffix('.png')) as im:
            tissue=np.asarray(im.convert('L'))>0
        return tissue,float(meta['downsample'])

    def live(self, slide, strategy, c, b, progress):
        """Real coarse and selected fine inference, no cached prediction reads."""
        self.validate(slide,strategy,c,b)
        if not self.gpu: raise RuntimeError('CUDA unavailable on this host')
        torch=self.torch
        device=torch.device('cuda')
        start=time.perf_counter()
        split=self.slide_splits[slide]
        coarse=fine=None
        try:
            progress('Preparing fine candidates')
            fine_model,transform=self.load_model('fine',self.checkpoints['fine'],device)
            fine=self.Dataset(split=split,scale='fine',transform=transform,manifest=self.manifest)
            fine_idx=np.flatnonzero(fine.df.slide_id.eq(slide).to_numpy())
            geom=fine.df.iloc[fine_idx][self.METADATA].copy()
            if strategy in ('greedy','hybrid'):
                progress('Running coarse model on selected WSI')
                coarse_model,trans=self.load_model('coarse',self.checkpoints['coarse'],device)
                coarse=self.Dataset(split=split,scale='coarse',transform=trans,manifest=self.manifest)
                coarse_idx=np.flatnonzero(coarse.df.slide_id.eq(slide).to_numpy())
                pred=self.score_patches(coarse_model,coarse,device,indices=coarse_idx,batch_size=32,workers=0)
                mapping=self.map_regions(pred,geom)
                coarse.close(); coarse=None; del coarse_model
            else: mapping=geom
            progress('Applying fine compute budget')
            chosen=select_live(mapping,strategy,c,self.slide_numbers[slide],seed=42,exploration=.2)
            ids=set(chosen.patch_id)
            indices=np.flatnonzero((fine.df.slide_id.eq(slide) & fine.df.patch_id.isin(ids)).to_numpy()).tolist()
            if len(indices)!=len(ids): raise RuntimeError('Selected IDs do not match manifest')
            progress(f'Running fine model on {len(indices):,} selected patches')
            scores=self.score_patches(fine_model,fine,device,indices=indices,batch_size=32,workers=0)
            if set(scores.patch_id)!=ids: raise RuntimeError('Prediction selection mismatch')
            scores=scores.merge(chosen[['patch_id','selection_reason']],on='patch_id',validate='one_to_one')
            progress('Ranking native review windows within tissue budget')
            tissue,ds=self.tissue(slide)
            queue,actual=rank_windows(scores,tissue,ds,b)
            torch.cuda.synchronize(device)
            return self.queue_result(slide,strategy,c,b,queue,actual,len(geom),len(scores),'live',elapsed=time.perf_counter()-start)
        finally:
            for ds in (coarse,fine):
                if ds is not None: ds.close()

    def submit(self,slide,strategy,c,b):
        self.validate(slide,strategy,c,b)
        if not self.gpu: raise RuntimeError('CUDA unavailable; saved results are available only for supported splits')
        job=uuid.uuid4().hex
        with self.lock:
            if any(v['status'] in ('queued','running') for v in self.jobs.values()):
                raise ValueError('A GPU job is already active; wait for it to finish')
            while len(self.jobs)>=32: self.jobs.popitem(last=False)
            self.jobs[job]={'status':'queued','message':'Waiting for GPU'}
        def update(message):
            with self.lock: self.jobs[job]={'status':'running','message':message}
        def work():
            try:
                out=self.live(slide,strategy,c,b,update)
                with self.lock: self.jobs[job]={'status':'done','result':out}
            except Exception as exc:
                traceback.print_exc()
                with self.lock: self.jobs[job]={'status':'error','message':str(exc)}
        self.executor.submit(work)
        return {'job_id':job,'status':'queued'}

    def job(self,jid):
        with self.lock:
            if jid not in self.jobs: raise ValueError('Unknown or expired job')
            return dict(self.jobs[jid])

    # MetaSpot slide review quality v1: cached overview and display-only detail.
    @lru_cache(maxsize=12)
    def review_thumbnail(self, slide):
        if slide not in self.paths:
            raise ValueError('Unknown slide')
        with self.openslide.OpenSlide(str(self.paths[slide])) as wsi:
            image = wsi.get_thumbnail((3200,3200)).convert('RGB')
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=92, subsampling=0, optimize=True)
        return buf.getvalue()

    def review_patch(self, rid, pid):
        # Keep the original analysis-ID and patch-ID access checks.
        with self.lock:
            if rid not in self.results:
                raise ValueError('Analysis expired; reload saved results or run live again')
            result, by_id = self.results[rid]
            if pid not in by_id:
                raise ValueError('Patch is outside this review queue')
            r = by_id[pid]
            slide = result['slide_id']
        return self._review_detail(slide, int(r['x']), int(r['y']),
                                   int(r['patch_size']), float(r['downsample']))

    @lru_cache(maxsize=64)
    def _review_detail(self, slide, x, y, size, downsample):
        # Use the same level-0 origin and physical extent as the model patch.
        # Select the finest available native level bounded by 2048 pixels.
        if not 0 < size <= 1024 or not math.isfinite(downsample) or downsample < 1:
            raise ValueError('Invalid review patch geometry')
        with self.openslide.OpenSlide(str(self.paths[slide])) as wsi:
            fine_level = min(range(wsi.level_count), key=lambda i: abs(wsi.level_downsamples[i]-downsample))
            if not np.isclose(wsi.level_downsamples[fine_level], downsample):
                raise RuntimeError('Native resolution mismatch')
            span = size * downsample
            level = next(i for i in range(fine_level+1)
                         if round(span / wsi.level_downsamples[i]) <= 2048)
            pixels = max(1, round(span / wsi.level_downsamples[level]))
            region = wsi.read_region((x,y), level, (pixels,pixels))
            image = Image.alpha_composite(Image.new('RGBA',region.size,'white'),region).convert('RGB')
        return png(image)

    # Display-only context; never counted in the ranked review budget.
    def review_context(self, rid, pid):
        with self.lock:
            if rid not in self.results:
                raise ValueError('Analysis expired; reload saved results or run live again')
            result, by_id = self.results[rid]
            if pid not in by_id:
                raise ValueError('Patch is outside this review queue')
            r = by_id[pid]
            slide = result['slide_id']
        return self._review_context(slide, int(r['x']), int(r['y']),
                                    int(r['patch_size']), float(r['downsample']))

    @lru_cache(maxsize=24)
    def _review_context(self, slide, x, y, size, downsample):
        from PIL import ImageDraw
        if not 0 < size <= 1024 or not math.isfinite(downsample) or downsample < 1:
            raise ValueError('Invalid review patch geometry')
        span = max(1, round(size * downsample))
        with self.openslide.OpenSlide(str(self.paths[slide])) as wsi:
            w,h = map(int,wsi.dimensions)
            if x < 0 or y < 0 or x+span > w+1 or y+span > h+1:
                raise ValueError('Patch outside the WSI')
            side = min(w, h, 2048, max(1024, 2*span))
            if side <= span:
                raise ValueError('Additional level-0 context is unavailable for this patch')
            left = min(max(0, x+(span-side)//2), w-side)
            top = min(max(0, y+(span-side)//2), h-side)
            region = wsi.read_region((left,top), 0, (side,side))
            image = Image.alpha_composite(Image.new('RGBA',region.size,'white'),region).convert('RGB')
        draw = ImageDraw.Draw(image)
        box = (x-left,y-top,min(side-1,x-left+span-1),min(side-1,y-top+span-1))
        draw.rectangle(box,outline='white',width=6)
        draw.rectangle(box,outline='#147e72',width=3)
        return png(image)

    def patch(self,rid,pid):
        with self.lock:
            if rid not in self.results: raise ValueError('Analysis expired; reload saved results or run live again')
            result,by_id=self.results[rid]
            if pid not in by_id: raise ValueError('Patch is outside this review queue')
            r=by_id[pid]; slide=result['slide_id']
        with self.openslide.OpenSlide(str(self.paths[slide])) as wsi:
            level=min(range(wsi.level_count),key=lambda i:abs(wsi.level_downsamples[i]-r['downsample']))
            if not np.isclose(wsi.level_downsamples[level],r['downsample']): raise RuntimeError('Native resolution mismatch')
            size=int(r['patch_size'])
            region=wsi.read_region((int(r['x']),int(r['y'])),level,(size,size))
            image=Image.alpha_composite(Image.new('RGBA',region.size,'white'),region).convert('RGB')
        return png(image)

    def check(self):
        """Verify saved data, geometry, local ranking and selection against frozen replay."""
        for slide in self.slides:
            self.dimensions(slide)
            tissue,ds=self.tissue(slide)
            if tissue.ndim!=2 or not tissue.any() or not np.isfinite(ds) or ds<=0:
                raise RuntimeError(f'Invalid tissue mask: {slide}')
            split=self.slide_splits[slide]
            if split in self.saved_artifacts:
                _,_,selection_path=self.saved_artifacts[split]
                fine=pd.read_parquet(self.inf/f'{split}_fine.parquet',filters=[('slide_id','==',slide)])
                coarse=pd.read_parquet(self.inf/f'{split}_coarse.parquet',filters=[('slide_id','==',slide)])
                mapping=self.map_regions(coarse,fine[self.METADATA])
                selections=pd.read_parquet(selection_path,filters=[('slide_id','==',slide)])
                for strategy in STRATEGIES:
                    c=1.0 if strategy=='exhaustive' else .5
                    chosen=select_live(mapping,strategy,c,self.slide_numbers[slide])
                    if strategy!='exhaustive':
                        ref=selections[(selections.strategy==strategy)&np.isclose(selections.budget,c)]
                        assert set(chosen.patch_id)==set(ref.patch_id), (slide,strategy,'selection mismatch')
                    scored=fine.merge(chosen[['patch_id','selection_reason']],on='patch_id',validate='one_to_one')
                    queue,actual=rank_windows(scored,tissue,ds,.05)
                    saved=self.saved(slide,strategy,c,.05)
                    assert [r['patch_id'] for r in queue]==[r['patch_id'] for r in saved['regions']], (slide,strategy,'review prefix mismatch')
                    assert np.isclose(actual,saved['actual_B'],atol=1e-8), (slide,strategy,'review area mismatch')
                if slide==self.split_slides[split][0] and saved['regions']:
                    self.patch(saved['id'],saved['regions'][0]['patch_id'])
                    self.thumbnail(slide)
                print(f'PASS: {slide} | {split} | saved primary queue',flush=True)
            else:
                print(f'PASS: {slide} | {split} | WSI and tissue mask',flush=True)
        print(f'PASS: {len(self.slides)} indexed slides; split counts: {self.library()["split_counts"]}',flush=True)
        print(f'PASS: primary cached queues verified for {sum(len(self.split_slides[k]) for k in self.saved_artifacts)} slides.',flush=True)
        print('GPU:',self.gpu or 'unavailable',flush=True)


def make_handler(ws):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self,data,ctype,status=200,cache="no-store"):
            self.send_response(status); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control',cache); self.send_header('X-Content-Type-Options','nosniff'); self.send_header('X-Frame-Options','DENY')
            self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError): pass
        def json(self,value,status=200): self.send_bytes(json.dumps(value,allow_nan=False).encode(),'application/json; charset=utf-8',status)
        def params(self,q): return q['slide'][0],q['strategy'][0],float(q['C'][0]),float(q['B'][0])
        def do_GET(self):
            try:
                u=urlsplit(self.path); p=unquote(u.path); q=parse_qs(u.query)
                if p=='/api/library': return self.json(ws.library())
                if p=='/api/experiments': return self.json(ws.experiments())
                if p=='/api/saved': return self.json(ws.saved(*self.params(q)))
                if p=='/api/job': return self.json(ws.job(q['id'][0]))
                if p=='/api/thumbnail': return self.send_bytes(ws.thumbnail(q['slide'][0]),'image/png')
                if p=='/api/review-thumbnail': return self.send_bytes(ws.review_thumbnail(q['slide'][0]),'image/jpeg',cache='private, max-age=1800')
                if p=='/api/review-patch': return self.send_bytes(ws.review_patch(q['run'][0],q['patch'][0]),'image/png')
                if p=='/api/review-context': return self.send_bytes(ws.review_context(q['run'][0],q['patch'][0]),'image/png')
                if p=='/api/reference-info': return self.json(reference_info(ws,q['slide'][0]))
                if p=='/api/reference':
                    show=q.get('mask',['1'])[0]
                    if show not in ('0','1'): raise ValueError('Invalid mask setting')
                    return self.send_bytes(render_reference(ws,q['slide'][0],q.get('view',['whole'])[0],show=='1',q.get('bounds',[None])[0]),'image/png')
                if p=='/api/patch': return self.send_bytes(ws.patch(q['run'][0],q['patch'][0]),'image/png')
                if p=='/api/figure':
                    name=q['name'][0]
                    if name not in FIGURES: raise ValueError('Unknown figure')
                    return self.send_bytes((ws.eval/'figures'/f'{name}.png').read_bytes(),'image/png')
                static={'/':'index.html','/index.html':'index.html','/styles.css':'styles.css','/theme.css':'theme.css','/app.js':'app.js','/data.js':'data.js','/assets/mark.svg':'assets/mark.svg'}
                if p not in static: return self.json({'error':'Not found'},404)
                file=APP/static[p]
                types={'.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.html':'text/html; charset=utf-8','.svg':'image/svg+xml'}
                return self.send_bytes(file.read_bytes(),types.get(file.suffix,'application/octet-stream'))
            except (ValueError,KeyError) as exc: self.json({'error':str(exc)},400)
            except Exception as exc:
                traceback.print_exc(); self.json({'error':str(exc)},500)
        def do_POST(self):
            try:
                if urlsplit(self.path).path!='/api/live': return self.json({'error':'Not found'},404)
                # No cross-origin requests or arbitrary paths/uploads.
                origin=self.headers.get('Origin')
                if origin and urlsplit(origin).netloc!=self.headers.get('Host'): return self.json({'error':'Cross-origin request rejected'},403)
                if self.headers.get('Content-Type','').split(';')[0]!='application/json': return self.json({'error':'JSON required'},415)
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=4096: raise ValueError('Invalid request size')
                d=json.loads(self.rfile.read(n))
                return self.json(ws.submit(d['slide'],d['strategy'],float(d['C']),float(d['B'])),202)
            except (ValueError,KeyError) as exc: self.json({'error':str(exc)},400)
            except Exception as exc:
                traceback.print_exc(); self.json({'error':str(exc)},500)
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=APP.parent)
    p.add_argument('--port',type=int,default=4173)
    p.add_argument('--check',action='store_true',help='Validate cached selection/ranking; no GPU inference')
    args=p.parse_args()
    ws=Workspace(args.root)
    if args.check: ws.check(); return
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(ws))
    print(f'MetaSpot V2 | http://127.0.0.1:{args.port} | GPU: {ws.gpu or "unavailable"}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        server.server_close(); ws.executor.shutdown(wait=True)

if __name__=='__main__': main()
