"""Build the roll's offline contact sheet, including optional indoor warmth variants."""

from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from .roll_core import load_config, make_renderer
from .roll_io import read_preview, render_preview
from .color_profiles import srgb_profile


PREVIEW_EDGE = 1500
# (preview filename suffix, saved curve field, fraction of warmth retained)
WARM_ALTERNATIVES = (("no-warm", "no_warm_curves", 0.0), ("warm-72", "warm_72_curves", 0.72))


def default_label(params):
    keep = params.get("warm_keep")
    return "默认" if keep is None else f"默认（{keep:.0%}）"


def _save_preview(pixels, target, profile):
    # Round the encoded sRGB16 samples to the nearest displayable 8-bit value.
    rgb8 = ((pixels.astype(np.uint32) + 128) // 257).astype(np.uint8)
    Image.fromarray(rgb8).save(target, quality=91, subsampling=0, icc_profile=profile)


def _save_alternate(source, target, params, curves, config, profile):
    alternate = dict(params, curves=curves)
    pixels = render_preview(source, lambda edge: make_renderer(alternate, edge, config), PREVIEW_EDGE)
    _save_preview(pixels, target, profile)


def _save_row(output, profile, item, config):
    index, (source, corrected) = item
    pixels = read_preview(source, max_edge=PREVIEW_EDGE)
    prefix = output / "previews" / f"{index:03d}"
    _save_preview(pixels, f"{prefix}-source.jpg", profile)
    _save_preview(read_preview(corrected, PREVIEW_EDGE), f"{prefix}-new.jpg", profile)
    sidecar = corrected.with_suffix(".json")
    if sidecar.is_file():
        params = json.loads(sidecar.read_text(encoding="utf-8"))
        for suffix, field, _ in WARM_ALTERNATIVES:
            if field in params:
                _save_alternate(source, f"{prefix}-{suffix}.jpg", params, params[field], config, profile)


def _frame_table(output, index, source):
    prefix = f"previews/{index:03d}-"
    sidecar = output / (source.stem + ".json")
    params = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    alternates = [(suffix, f"{keep:.0%}") for suffix, _, keep in WARM_ALTERNATIVES
                  if (output / f"{prefix}{suffix}.jpg").is_file()]
    links = []
    if alternates or params.get("group") == "indoor":
        columns = [("new", default_label(params)), *alternates]
        links.append(f'<a href="{prefix}source.jpg">原图</a>')
    else:
        columns = [("source", "原图"), ("new", "新版")]
    headings, cells = [], []
    for suffix, label in columns:
        file = f"{prefix}{suffix}.jpg"
        if not (output / file).is_file():
            raise FileNotFoundError(output / file)
        alt = escape(f"{source.name} · {label}")
        headings.append(f'<th scope="col">{label}</th>')
        cells.append(f'<td><a href="{file}" aria-label="打开大图 · {alt}">'
                     f'<img src="{file}" loading="lazy" decoding="async" alt="{alt}"></a></td>')
    anchor = escape(source.stem, quote=True)
    name = escape(source.name)
    return (f'<table id="{anchor}"><caption><a href="#{quote(source.stem, safe="")}">{name}</a>'
            f'<span>{" · ".join(links)}</span></caption><thead><tr>{"".join(headings)}</tr></thead>'
            f'<tbody><tr class="frame">{"".join(cells)}</tr></tbody></table>')


def write_compare(output_dir, roll_name, frames, config=None):
    """Write portable previews and one comparison per frame, in caller order."""
    output = Path(output_dir)
    (output / "previews").mkdir(parents=True, exist_ok=True)
    profile = srgb_profile()
    if config is None:
        config = load_config()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda item: _save_row(output, profile, item, config), enumerate(frames, 1)))
    return write_compare_page(output, roll_name, [source for source, _ in frames])


def write_compare_page(output, roll_name, sources):
    """Build the local page from already generated, consistently numbered previews."""
    rows = [_frame_table(output, i, source) for i, source in enumerate(sources, 1)]
    title = escape(roll_name)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · FilmDiag 对比</title>
<style>
* {{ box-sizing: border-box; }}
html {{ color-scheme: dark; }}
body {{ margin: 0; padding: 1.5rem clamp(.75rem, 2vw, 2rem);
       background: #242424; color: #eee; font: 1rem/1.55 system-ui, sans-serif; }}
header {{ margin-bottom: 1.2rem; }}
h1 {{ font-size: clamp(1.4rem, 3vw, 2rem); margin: 0 0 .25rem; }}
p {{ margin: 0; color: #c7c7c7; }}
table {{ width: 100%; border-spacing: 0; table-layout: fixed; margin-bottom: 1.25rem; }}
caption {{ text-align: left; font-weight: 600; padding: .5rem 0; }}
caption span {{ margin-left: 1.2rem; font-size: .88rem; font-weight: 400; }}
th, td {{ padding: .35rem; border-bottom: 1px solid #525252; }}
th {{ background: #242424; text-align: center; }}
a {{ color: inherit; }}
td a, img {{ display: block; }}
img {{ width: 100%; max-height: 48vh; object-fit: contain; }}
a:focus-visible {{ outline: 2px solid white; outline-offset: 2px; }}
</style></head><body>
<header><h1>{title}</h1><p>{len(sources)} 帧。点击照片可打开大图。</p></header>
{chr(10).join(rows)}</body></html>
"""
    page = output / "compare.html"
    page.write_text(html, encoding="utf-8")
    return page
