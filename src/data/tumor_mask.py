from pathlib import Path
import json
import cv2
import numpy as np
import openslide
from annotations import load_annotations
from slide_selection import (slide_parser, select_slides, slide_path,
                             validate_annotations, processing_slide)

ROOT = Path(__file__).resolve().parents[2]


def generate_tumor_mask(slide_id):
    validate_annotations(ROOT, [slide_id])
    processed = ROOT / 'data/processed'
    tissue = cv2.imread(str(processed / f'{slide_id}_tissue_mask.png'), cv2.IMREAD_GRAYSCALE)
    if tissue is None:
        raise FileNotFoundError(f'Missing tissue mask: {slide_id}')
    with openslide.OpenSlide(str(slide_path(ROOT, slide_id))) as slide:
        matches = [i for i, dims in enumerate(slide.level_dimensions) if dims == (tissue.shape[1], tissue.shape[0])]
        if not matches:
            raise ValueError('Tissue mask dimensions do not match a native slide level')
        level = matches[0]
        ds = slide.level_downsamples[level]
        image = np.array(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert('RGB'))
    mask = np.zeros_like(tissue)
    xml = ROOT / 'data/annotations' / f'{slide_id}.xml'
    annotations = load_annotations(xml) if slide_id.startswith('tumor_') else []
    unknown = {a['group'] for a in annotations} - {'Tumor', 'Exclusion'}
    if unknown:
        raise ValueError(f'Unexpected annotation groups: {unknown}')
    for group, value in [('Tumor', 255), ('Exclusion', 0)]:
        for a in annotations:
            if a['group'] == group:
                points = np.rint(a['points'] / ds).astype(np.int32)
                cv2.fillPoly(mask, [points], value)
    positive = mask > 0
    count = int(positive.sum())
    coverage = float(np.count_nonzero(positive & (tissue > 0)) / count) if count else None
    metadata = dict(slide_id=slide_id, level=level, downsample=ds, width=mask.shape[1], height=mask.shape[0], tumor_pixels=count, tumor_retained_by_tissue_mask=coverage)
    path = processed / f'{slide_id}_tumor_mask.png'
    if not cv2.imwrite(str(path), mask):
        raise OSError(f'Could not write {path}')
    (processed / f'{slide_id}_tumor_mask.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    overlay = image.copy()
    overlay[positive] = (0.5 * image[positive] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    preview = np.concatenate([image, cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB), overlay], axis=1)
    scale = min(1, 2400 / max(preview.shape[:2]))
    preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = ROOT / 'results' / f'{slide_id}_tumor_mask_preview.png'
    out.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(out), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Could not write {out}')
    print(json.dumps(metadata, indent=2))


def main():
    args = slide_parser('Generate ground-truth tumor masks').parse_args()
    slide_ids = select_slides(ROOT, args.slides)
    validate_annotations(ROOT, slide_ids)
    for index, slide_id in enumerate(slide_ids, 1):
        with processing_slide(slide_id, index, len(slide_ids)):
            generate_tumor_mask(slide_id)


if __name__ == '__main__':
    main()
