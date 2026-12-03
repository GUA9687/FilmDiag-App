"""Photometric and spatial lighting classification for positive scans."""

from functools import lru_cache
from importlib.resources import files
import tomllib

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from skimage.color import rgb2lab


@lru_cache(maxsize=1)
def _config():
    with files("filmdiag").joinpath("lighting.toml").open("rb") as stream:
        return tomllib.load(stream)


def _analysis_image(image, long_edge):
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint16 or not image.size:
        raise ValueError("需要非空 16 位 sRGB 正像")
    h, w = image.shape[:2]
    scale = max(w, h) / long_edge
    if scale <= 1:
        return image
    # Average rather than skipping grain. A power-of-two area reduction first
    # gives scans and their area-averaged previews comparable colour estimates.
    block = 2 ** int(np.floor(np.log2(scale)))
    if block > 1 and min(w, h) >= block:
        area = image[:h//block*block, :w//block*block]
        image = np.rint(area.reshape(h//block, block, w//block, block, 3).mean((1, 3), dtype=np.float32))
    size = (max(1, round(w/scale)), max(1, round(h/scale)))
    planes = [np.asarray(Image.fromarray(image[..., c].astype(np.float32)).resize(
              size, Image.Resampling.BOX)) for c in range(3)]
    return np.rint(np.stack(planes, axis=-1)).astype(np.uint16)


def _photometric_axis(pixels, cfg):
    """Fallback neutral estimate from low-chroma pixels in each luminance band."""
    light = pixels[:, 0]
    edges = np.unique(np.quantile(light, np.linspace(0, 1, cfg["bands"] + 1)))
    points = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        subset = pixels[(light >= lo) & ((light <= hi) if i == len(edges) - 2 else (light < hi))]
        if len(subset) < cfg["min_pixels"]:
            continue
        chroma = np.hypot(subset[:, 1], subset[:, 2])
        near_gray = subset[chroma <= np.percentile(chroma, cfg["neutral_percentile"])]
        points.append(np.median(near_gray, axis=0))
    if not points:
        points.append(np.median(pixels, axis=0))
    return np.array(points)


def _infer_group(axis, pixels, cfg):
    light = pixels[:, 0]
    mid = np.median(light)
    dark = np.mean(light <= cfg["dark_pixel_lightness"])
    if (dark >= cfg["night_dark_fraction"] and mid <= cfg["night_median_ceiling"]
            and np.percentile(light, cfg["night_high_percentile"]) - mid >= cfg["night_highlight_span"]):
        return "night"
    probes = [cfg["shadow_probe_lightness"], cfg["mid_probe_lightness"]]
    a, b = (np.interp(probes, axis[:, 0], axis[:, c]) for c in (1, 2))
    if mid >= cfg["daylight_median_floor"] and np.max(np.abs([a, b])) <= cfg["daylight_axis_limit"]:
        return "daylight"
    if a[1] >= cfg["indoor_mid_red"] or b[0] <= cfg["indoor_shadow_blue"] or b[1] >= cfg["indoor_mid_yellow"]:
        return "indoor"
    return "unknown"


def _spatial_measures(preview, border, minimum_span, settings):
    height, width = preview.shape[:2]
    valid = np.ones((height, width), dtype=bool)
    dy, dx = int(height * border), int(width * border)
    crop = np.s_[dy:height - dy, dx:width - dx]
    valid = valid[crop]
    if not valid.any():
        return {}
    lab = rgb2lab(preview[crop].astype(np.float32) / 65535)
    light, a, b = lab[valid].T
    if np.ptp(light) < minimum_span:
        return {}
    levels = [settings["shadow_percentile"], settings["lower_midtone_percentile"], 50,
              settings["upper_midtone_percentile"], settings["highlight_percentile"], settings["peak_percentile"]]
    low, lower_mid, middle, upper_mid, bright, peak = np.percentile(light, levels)
    span = peak - middle
    if span <= 0:
        # A large uniform plateau has no resolved upper-tone structure.
        return {}
    exposed = (lab[..., 0] >= middle + settings["exposed_level"] * span) & valid
    # How much of the scene contains a sustained illuminated surface? A few
    # bright points in dark sky can have the very same upper percentiles.
    size = max(1, round(min(valid.shape) * settings["neighbourhood_width"]))
    seen = uniform_filter(valid.astype(np.float32), size, mode="reflect")
    lit = uniform_filter(exposed.astype(np.float32), size, mode="reflect")
    resolved = valid & (seen >= settings["minimum_valid_neighbourhood"])
    if not resolved.any():
        return {}
    diffuse = lit[resolved] >= settings["local_exposed_fraction"] * seen[resolved]
    highlights = b[light >= bright]
    mid_a = a[(light >= lower_mid) & (light <= upper_mid)]
    if not mid_a.size:
        return {}
    a_range = np.percentile(mid_a, [settings["lower_a_percentile"], settings["upper_a_percentile"]])
    return dict(diffuse_area=float(np.mean(diffuse)), shadow_span_ratio=float((middle - low) / span),
                highlight_b=float(np.percentile(highlights, settings["highlight_b_percentile"])),
                warm_crossover=float(np.median(highlights) - np.median(b[light <= middle])),
                median_b=float(np.median(b)), midtone_a_spread=float(np.ptp(a_range)))


def lighting_evidence(image):
    """Classify the scene using tonal balance and the extent of diffuse light."""
    config = _config()
    settings = config["spatial_grouping"]
    sampling = config["sampling"]
    preview = _analysis_image(image, sampling["long_edge"])
    h, w = preview.shape[:2]
    dy, dx = int(h * sampling["border"]), int(w * sampling["border"])
    lab = rgb2lab(preview.astype(np.float32) / 65535)
    pixels = lab[dy:h-dy, dx:w-dx].reshape(-1, 3)
    previous = "unknown"
    if np.ptp(pixels[:, 0]) >= sampling["minimum_span"]:
        previous = _infer_group(_photometric_axis(pixels, sampling), pixels, config["grouping"])
    measured = _spatial_measures(preview, sampling["border"], sampling["minimum_span"], settings)
    group, reason = previous, "photometry"
    if measured:
        diffuse = (measured["diffuse_area"] >= settings["minimum_diffuse_area"] and
                   measured["shadow_span_ratio"] >= settings["minimum_shadow_span_ratio"])
        warm = (measured["highlight_b"] > settings["maximum_highlight_b"] or
                measured["warm_crossover"] > settings["maximum_warm_crossover"])
        # A wide red-to-green spread amongst warm midtones is evidence for
        # different materials. It cannot confirm a common magenta cast there.
        mixed_materials = (measured["median_b"] > 0 and measured["warm_crossover"] > 0 and
                           measured["midtone_a_spread"] > settings["maximum_midtone_a_spread"])
        if diffuse and not warm and not (previous == "indoor" and mixed_materials):
            group, reason = "daylight", "diffuse_light_without_warm_crossover"
        elif warm:
            reason = "warm_highlights_or_crossover"
        elif not diffuse:
            reason = "concentrated_light_or_unresolved_shadows"
        else:
            reason = "mixed_warm_materials"
    else:
        reason = "insufficient_spatial_evidence"
    return dict(group=group, photometric_group=previous, reason=reason, **measured)
