"""Read-only reference annotation views. Never used by inference or ranking."""
from functools import lru_cache
import io
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

MAX_DISPLAY = 1600
MAX_READ_PIXELS = 12_000_000
ORANGE = (255, 78, 0)


def _mask_path(ws, slide):
    if slide not in ws.paths:
        raise ValueError('Unknown slide')
    return ws.root / 'data/processed' / f'{slide}_tumor_mask.png'


def _read_mask(ws, slide):
    with Image.open(_mask_path(ws, slide)) as im:
        return im.convert('L').point(lambda p: 255 if p else 0)


def _focus_box(bounds, dimensions, margin=0.25):
    x0, y0, x1, y1 = bounds
    w, h = dimensions
    # A minimum context field is useful for tiny annotated components.
    pad = max(128, margin * max(x1-x0, y1-y0))
    width = max(1024, x1-x0+2*pad)
    height = max(1024, y1-y0+2*pad)
    width = min(w, math.ceil(width))
    height = min(h, math.ceil(height))
    left = min(max(0, math.floor((x0+x1-width)/2)), w-width)
    top = min(max(0, math.floor((y0+y1-height)/2)), h-height)
    return [left, top, left+width, top+height]


@lru_cache(maxsize=32)
def reference_info(ws, slide):
    path = _mask_path(ws, slide)
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    mask = _read_mask(ws, slide)
    ds = float(meta['downsample'])
    level = int(meta['level'])
    if (not math.isfinite(ds) or ds <= 0 or
            mask.size != (int(meta['width']), int(meta['height']))):
        raise ValueError('Invalid reference mask geometry')
    with ws.openslide.OpenSlide(str(ws.paths[slide])) as wsi:
        dimensions = tuple(map(int, wsi.dimensions))
        if (not 0 <= level < wsi.level_count or
                tuple(wsi.level_dimensions[level]) != mask.size or
                not math.isclose(float(wsi.level_downsamples[level]), ds, rel_tol=1e-6)):
            raise ValueError('Reference mask does not match the native WSI level')
    arr = np.asarray(mask)
    if int(np.count_nonzero(arr)) != int(meta['tumor_pixels']):
        raise ValueError('Reference mask pixel count differs from metadata')
    n, _, stats, _ = cv2.connectedComponentsWithStats(arr, connectivity=8)
    boxes = []
    for x, y, width, height, area in stats[1:]:
        x, y, width, height, area = map(int, (x,y,width,height,area))
        x0 = max(0, math.floor(x*ds))
        y0 = max(0, math.floor(y*ds))
        x1 = min(dimensions[0], math.ceil((x+width)*ds))
        y1 = min(dimensions[1], math.ceil((y+height)*ds))
        if x1 > x0 and y1 > y0:
            boxes.append(dict(bounds=[x0,y0,x1,y1], mask_pixels=area))
        else:
            raise ValueError('Reference component outside WSI')
    boxes.sort(key=lambda b: (-b['mask_pixels'], b['bounds'][1], b['bounds'][0]))
    views = [dict(id='whole', label='Whole slide', bounds=[0,0,*dimensions])]
    if boxes:
        b = [min(c['bounds'][0] for c in boxes), min(c['bounds'][1] for c in boxes),
             max(c['bounds'][2] for c in boxes), max(c['bounds'][3] for c in boxes)]
        views.append(dict(id='all', label='All annotated components', bounds=_focus_box(b, dimensions)))
        for i, box in enumerate(boxes, 1):
            label = f'Component {i}' + (' (largest)' if i == 1 else '')
            views.append(dict(id=f'component-{i}', label=label,
                              bounds=_focus_box(box['bounds'], dimensions)))
    return dict(slide=slide, dimensions=list(dimensions), mask_downsample=ds,
                component_count=len(boxes), components=boxes, views=views,
                default_view='component-1' if boxes else 'whole')


def parse_reference_bounds(raw, dimensions):
    """Validate a viewport in level-0 coordinates; never accept file paths."""
    if raw is None:
        return None
    if not isinstance(raw, str) or len(raw) > 100:
        raise ValueError('Invalid reference bounds')
    try:
        parts = raw.split(',')
        if len(parts) != 4 or any(not p.isascii() or not p.isdecimal() for p in parts):
            raise ValueError('Expected four nonnegative integer coordinates')
        x0,y0,x1,y1 = map(int, parts)
    except (TypeError, ValueError):
        raise ValueError('Invalid reference bounds') from None
    w,h = dimensions
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('Reference viewport is outside the WSI')
    return (x0,y0,x1,y1)


@lru_cache(maxsize=8)
def _base_view(ws, slide, view, bounds=None):
    info = reference_info(ws, slide)
    selected = next((v for v in info['views'] if v['id']==view), None)
    if selected is None:
        raise ValueError('Unknown reference view')
    bounds = tuple(selected['bounds']) if bounds is None else bounds
    x0,y0,x1,y1 = bounds
    width, height = x1-x0, y1-y0
    if width <= 0 or height <= 0:
        raise ValueError('Invalid reference field of view')
    desired_ds = max(1.0, max(width,height)/MAX_DISPLAY)
    with ws.openslide.OpenSlide(str(ws.paths[slide])) as wsi:
        level = wsi.get_best_level_for_downsample(desired_ds)
        def read_size(i):
            ds = float(wsi.level_downsamples[i])
            return math.ceil(width/ds), math.ceil(height/ds)
        rw,rh = read_size(level)
        while rw*rh > MAX_READ_PIXELS and level+1 < wsi.level_count:
            level += 1
            rw,rh = read_size(level)
        if rw*rh > MAX_READ_PIXELS:
            raise ValueError('Reference view exceeds the safe image read size')
        ds = float(wsi.level_downsamples[level])
        region = wsi.read_region((x0,y0),level,(rw,rh)).convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA',region.size,'white'),region).convert('RGB')
    # Maintain the exact level-0 crop extent when resizing; do not stretch
    # a whole-slide thumbnail or upscale beyond the selected native level.
    out_ds = max(desired_ds, ds)
    ow,oh = max(1,round(width/out_ds)),max(1,round(height/out_ds))
    image = image.resize((ow,oh),Image.Resampling.LANCZOS,
                         box=(0,0,min(rw,width/ds),min(rh,height/ds)))
    return image, bounds


def render_reference(ws, slide, view='whole', show_mask=True, viewport=None):
    info = reference_info(ws, slide)
    bounds = parse_reference_bounds(viewport, info['dimensions'])
    base, bounds = _base_view(ws, slide, view, bounds)
    image = base.copy()
    if show_mask and info['component_count']:
        x0,y0,x1,y1 = bounds
        ow,oh = image.size
        sx,sy = (x1-x0)/ow, (y1-y0)/oh
        ds = info['mask_downsample']
        # Both WSI and mask use the same level-0 origin and crop extent.
        mask = _read_mask(ws, slide).transform(image.size, Image.Transform.AFFINE,
                    (sx/ds,0,x0/ds,0,sy/ds,y0/ds), Image.Resampling.NEAREST,
                    fillcolor=0)
        rgb = Image.new('RGB',image.size,ORANGE)
        image = Image.composite(rgb,image,mask.point(lambda p: 105 if p else 0))
        # Use a white halo plus a strong orange border so the overlay is
        # distinct from naturally pink/purple H&E tissue.
        edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)),
                                   mask.filter(ImageFilter.MinFilter(3)))
        halo = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(9)),
                                   mask.filter(ImageFilter.MinFilter(7)))
        image = Image.composite(Image.new('RGB',image.size,'white'),image,halo)
        image = Image.composite(rgb,image,edge)
        # Tiny components can disappear when downsampled in the overview.
        # A locator ring shows their bounding-box center, NOT their extent.
        draw = ImageDraw.Draw(image)
        for component in info['components']:
            a,b,c,d = component['bounds']
            if c<=x0 or a>=x1 or d<=y0 or b>=y1:
                continue
            if max((c-a)/sx,(d-b)/sy) >= 16:
                continue
            cx,cy = ((a+c)/2-x0)/sx, ((b+d)/2-y0)/sy
            if 0<=cx<ow and 0<=cy<oh:
                ring = (round(cx-10),round(cy-10),round(cx+10),round(cy+10))
                draw.ellipse(ring, outline='white',width=6)
                draw.ellipse(ring, outline=ORANGE,width=3)
    buf = io.BytesIO()
    image.save(buf,format='PNG')
    return buf.getvalue()
