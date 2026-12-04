from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import openslide

ROOT = Path(__file__).resolve().parents[2]
SIZE = 256
MIN_TISSUE = 0.2


def build_manifest(slide_id):
    folder = ROOT / 'data/processed'
    tissue = cv2.imread(str(folder / f'{slide_id}_tissue_mask.png'), 0)
    tumor = cv2.imread(str(folder / f'{slide_id}_tumor_mask.png'), 0)
    if tissue is None or tumor is None or tissue.shape != tumor.shape:
        raise ValueError(f'Missing or mismatched masks: {slide_id}')
    meta = json.loads((folder / f'{slide_id}_tumor_mask.json').read_text(encoding='utf-8-sig'))
    ds = float(meta['downsample'])
    h, w = tissue.shape
    ti = cv2.integral((tissue > 0).astype(np.uint8), sdepth=cv2.CV_64F)
    tu = cv2.integral((tumor > 0).astype(np.uint8), sdepth=cv2.CV_64F)
    rows = []
    path = ROOT / 'data/raw' / f'{slide_id}.tif'
    with openslide.OpenSlide(str(path)) as slide:
        mpp = float(slide.properties['openslide.mpp-x'])
        width, height = slide.dimensions
        for scale, target in [('coarse', 2.0), ('fine', 0.5)]:
            level = min(range(slide.level_count), key=lambda i: abs(np.log(mpp * slide.level_downsamples[i] / target)))
            down = float(slide.level_downsamples[level])
            span = SIZE * down
            nx, ny = int(width // span), int(height // span)
            start = len(rows)
            for j in range(ny):
                for i in range(nx):
                    x, y = round(i * span), round(j * span)
                    x0, y0 = int(x / ds), int(y / ds)
                    x1, y1 = min(w, int(np.ceil((x + span) / ds))), min(h, int(np.ceil((y + span) / ds)))
                    area = (x1-x0)*(y1-y0)
                    if area <= 0: continue
                    def fraction(a):
                        return float((a[y1,x1]-a[y0,x1]-a[y1,x0]+a[y0,x0])/area)
                    tf = fraction(ti)
                    if tf < MIN_TISSUE: continue
                    uf = fraction(tu)
                    rows.append(dict(slide_id=slide_id, slide_path=path.relative_to(ROOT).as_posix(), scale=scale, level=level, x=x, y=y, patch_size=SIZE, downsample=down, actual_mpp=mpp*down, tissue_fraction=tf, tumor_fraction=uf, label=int(uf>0), patch_id=f'{slide_id}_{scale}_{x}_{y}'))
            print(f'{slide_id} {scale}: level={level}, MPP={mpp*down:.4f}, patches={len(rows)-start}')
    return rows


if __name__ == '__main__':
    rows = []
    for slide_id in ['tumor_091', 'normal_001']:
        rows.extend(build_manifest(slide_id))
    if not rows:
        raise RuntimeError('No patches selected')
    df = pd.DataFrame(rows)
    out = ROOT / 'data/manifests/patches.parquet'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(df.groupby(['slide_id', 'scale', 'label']).size().to_string())
    print(f'Saved {len(df)} patches to {out}')
