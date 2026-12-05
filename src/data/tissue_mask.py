from pathlib import Path
import json

import cv2
import numpy as np
import openslide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from slide_selection import slide_parser, select_slides, slide_path, processing_slide

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def generate_tissue_mask(slide_path, target_downsample=32):
    with openslide.OpenSlide(str(slide_path)) as slide:
        level = slide.get_best_level_for_downsample(target_downsample)
        dimensions = slide.level_dimensions[level]
        downsample = slide.level_downsamples[level]
        rgba = slide.read_region((0, 0), level, dimensions)
        from PIL import Image
        background = Image.new('RGBA', rgba.size, 'white')
        image = np.array(Image.alpha_composite(background, rgba).convert('RGB'))

    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1]
    otsu_threshold, _ = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = max(10, otsu_threshold * 0.5)
    _, mask = cv2.threshold(saturation, threshold, 255, cv2.THRESH_BINARY)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= 100
    keep[0] = False
    clean_mask = (keep[labels].astype(np.uint8) * 255)
    tissue_ratio = np.count_nonzero(clean_mask) / clean_mask.size

    print(f'Level: {level}')
    print(f'Downsample: {downsample}')
    print(f'Otsu threshold: {otsu_threshold}')
    print(f'Adjusted threshold: {threshold}')
    print(f'Tissue coverage: {tissue_ratio:.2%}')
    return image, clean_mask, downsample


def save_visualization(image, mask, output_path):
    overlay = image.copy()
    overlay[mask == 0] = (overlay[mask == 0] * 0.25).astype(np.uint8)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, content, title in zip(axes, [image, mask, overlay],
                                  ['Original WSI', 'Tissue Mask', 'Tissue Overlay']):
        ax.imshow(content, cmap='gray' if content.ndim == 2 else None,
                  vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    args = slide_parser('Generate tissue masks for CAMELYON16 slides').parse_args()
    slide_ids = select_slides(PROJECT_ROOT, args.slides)
    output_dir = PROJECT_ROOT / 'results'
    mask_dir = PROJECT_ROOT / 'data/processed'
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for index, slide_id in enumerate(slide_ids, 1):
        with processing_slide(slide_id, index, len(slide_ids)):
            path = slide_path(PROJECT_ROOT, slide_id)
            image, mask, downsample = generate_tissue_mask(path)
            mask_path = mask_dir / f'{slide_id}_tissue_mask.png'
            if not cv2.imwrite(str(mask_path), mask):
                raise IOError(f'Cannot write {mask_path}')
            with openslide.OpenSlide(str(path)) as slide:
                metadata = {
                    'slide_id': slide_id,
                    'level': slide.get_best_level_for_downsample(32),
                    'downsample': downsample,
                    'level0_dimensions': list(slide.dimensions),
                    'mask_dimensions': [mask.shape[1], mask.shape[0]],
                    'origin_level0': [0, 0],
                    'tissue_pixels': int(np.count_nonzero(mask)),
                    'tissue_fraction': float(np.count_nonzero(mask) / mask.size),
                    'method': 'hsv_otsu_v2_baseline',
                    'parameters': {'threshold_factor': 0.5, 'minimum_threshold': 10,
                                   'closing_kernel': 11, 'opening_kernel': 3,
                                   'minimum_component_pixels': 100},
                }
            (mask_dir / f'{slide_id}_tissue_mask.json').write_text(
                json.dumps(metadata, indent=2), encoding='utf-8')
            save_visualization(image, mask, output_dir / f'{slide_id}_tissue_preview.png')
            print(f'Saved: {mask_path}')


if __name__ == '__main__':
    main()
