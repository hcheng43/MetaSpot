"""Shared command-line slide selection for CAMELYON16 preprocessing."""
import argparse
from contextlib import contextmanager


def discover_slides(root):
    raw = root / 'data/raw'
    if not raw.is_dir():
        raise FileNotFoundError(f'Missing raw data directory: {raw}')
    slides = {}
    for path in sorted(raw.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {'.tif', '.tiff'}:
            continue
        slide_id = path.stem
        if not slide_id.startswith(('normal_', 'tumor_')):
            continue
        if slide_id in slides:
            raise ValueError(f'Multiple WSI files for {slide_id}: {slides[slide_id]}, {path}')
        slides[slide_id] = path
    return slides


def slide_path(root, slide_id):
    slides = discover_slides(root)
    if slide_id not in slides:
        raise FileNotFoundError(f'Missing WSI for {slide_id} in {root / "data/raw"}')
    return slides[slide_id]


def slide_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--slides', nargs='+', metavar='SLIDE_ID',
                        help='Slide IDs without file extensions; default: all discovered slides.')
    return parser


def select_slides(root, requested):
    slides = discover_slides(root)
    if not slides:
        raise ValueError(f'No normal_* or tumor_* TIFF files found in {root / "data/raw"}')
    selected = list(slides) if requested is None else list(requested)
    missing = [slide_id for slide_id in selected if slide_id not in slides]
    if missing:
        raise ValueError(f'Unknown or missing slides: {", ".join(missing)}')
    if len(set(selected)) != len(selected):
        raise ValueError('Duplicate slide IDs in --slides')
    return selected


def validate_annotations(root, slide_ids):
    for slide_id in slide_ids:
        xml = root / 'data/annotations' / f'{slide_id}.xml'
        if slide_id.startswith('tumor_') and not xml.is_file():
            raise FileNotFoundError(f'Missing tumor annotation for {slide_id}: {xml}')
        if slide_id.startswith('normal_') and xml.exists():
            raise ValueError(f'Unexpected annotation for normal slide {slide_id}: {xml}')


@contextmanager
def processing_slide(slide_id, index, total):
    print(f'\n[{index}/{total}] Processing {slide_id}', flush=True)
    try:
        yield
    except Exception as exc:
        print(f'FAILED {slide_id}: {exc}', flush=True)
        raise
    else:
        print(f'Completed {slide_id}', flush=True)
