from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import openslide
from uuid import uuid4
from slide_selection import (slide_parser, select_slides, slide_path,
                             validate_annotations, processing_slide)

ROOT = Path(__file__).resolve().parents[2]
SIZE = 256
MIN_TISSUE = 0.2

# build manifest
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
    path = slide_path(ROOT, slide_id)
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


def main():
    parser = slide_parser('Build the multi-resolution patch manifest')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'data/manifests/patches.parquet',
                        help='Output Parquet path; default: data/manifests/patches.parquet')
    args = parser.parse_args()
    slide_ids = select_slides(ROOT, args.slides)
    validate_annotations(ROOT, slide_ids)
    rows = []
    for index, slide_id in enumerate(slide_ids, 1):
        with processing_slide(slide_id, index, len(slide_ids)):
            slide_rows = build_manifest(slide_id)
            if not slide_rows:
                raise RuntimeError(f'No patches selected for {slide_id}')
            rows.extend(slide_rows)
    if not rows:
        raise RuntimeError('No patches selected')
    df = pd.DataFrame(rows)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the manifest only after all selected slides succeed.
    tmp = out.with_name(f'.{out.name}.{uuid4().hex}.tmp.parquet')
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(df.groupby(['slide_id', 'scale', 'label']).size().to_string())
    print(f'Saved {len(df)} patches to {out}')


if __name__ == '__main__':
    main()
