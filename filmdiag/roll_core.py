"""Fit editable sRGB channel curves from a roll of positive film scans."""

from importlib.resources import files
import tomllib

import numpy as np
from scipy.interpolate import PchipInterpolator
from skimage.color import lab2rgb, rgb2lab

from scipy.ndimage import gaussian_filter
from .lighting import lighting_evidence


def load_config():
    with files("filmdiag").joinpath("roll_defaults.toml").open("rb") as stream:
        return tomllib.load(stream)


def _has_dark_sky(source_y):
    """Look for a flat dark upper field with more resolved detail below."""
    h, w = source_y.shape
    if h < 16 or w < 24:
        return False
    tiles = source_y[:h // 8 * 8, :w // 12 * 12].reshape(8, h // 8, 12, w // 12)
    low, high = np.percentile(tiles, [10, 90], axis=(1, 3))
    tolerance = 4 / 255
    dark = tiles.mean(axis=(1, 3)) < np.percentile(source_y, 10) + tolerance
    flat = dark & (high - low < tolerance)
    return flat[:4].mean() >= 2 / 3 and flat[4:].mean() < .5


def _shadow_recovery(rgb, leveled, black, group, headroom, contrast, finish):
    """Meter a dark sky or backlit foreground independently of the channel blacks."""
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    light = leveled @ weights
    if np.median(light) >= .16:
        return {}
    source = rgb @ weights
    third = max(1, light.shape[0] // 3)
    if group == "night" and _has_dark_sky(source):
        region = "dark_sky"
        end = finish["shadow_lift_end"]
    elif np.percentile(light[:third], 75) > .65 and np.percentile(light[-third:], 75) < .16:
        source, light = source[-third:], light[-third:]
        region = "backlit_foreground"
        end = finish["backlit_lift_end"]
    else:
        return {}

    level = float(np.median(light))
    toe = finish["shadow_toe_end"]
    level = max(level, (level + headroom) * toe / (toe + headroom))
    level += contrast * (level * level * (3 - 2 * level) - level)
    target = float(np.median(source) - finish["fog_deduction"] * (black @ weights))
    if not 0 < level < end or target <= level:
        return {}
    # For x < end the map is x + gain*x*(1-x/end)^3. Keeping gain < 4
    # makes it monotone; its slope rejoins the untouched midtones at 1.
    gain = min(3.5, (target / level - 1) / (1 - level / end) ** 3)
    return dict(shadow_lift_gain=gain, shadow_lift_end=end, exposure_region=region)


def analyze_frame(preview, config, *, group=None, nikon_scan=False):
    """Measure a full, already downsampled float sRGB preview once."""
    if group not in (None, "daylight", "indoor", "night"):
        raise ValueError(f"未知分组 {group}")
    cfg = config["analysis"]
    pixels = np.asarray(preview, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[-1] != 3 or not pixels.size:
        raise ValueError("分析图需要非空 RGB 像素")
    evidence = lighting_evidence(np.rint(pixels * 65535).astype(np.uint16))
    h, w = pixels.shape[:2]
    dy, dx = int(h * cfg["border"]), int(w * cfg["border"])
    samples = pixels[dy:h-dy, dx:w-dx].reshape(-1, 3)
    black = np.percentile(samples, cfg["black_percentile"], axis=0)
    white = float(np.percentile(samples, cfg["white_percentile"], axis=0).max())
    if nikon_scan:
        black = np.maximum(black, cfg["nikon_black_floor"])
    # A flat channel has no meaningful stretch. A flat frame keeps its levels.
    if white <= black.max() + 1 / 65535:
        black, white = np.zeros(3), 1.0
    leveled = np.clip((samples - black.astype(np.float32)) / (white - black).astype(np.float32), 0, 1)
    light, chroma = leveled.mean(axis=1), np.ptp(leveled, axis=1)
    edges = np.percentile(light, np.linspace(*cfg["bin_percentiles"], cfg["bins"] + 1))
    bins = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        band = (light >= lower) & (light < upper)
        if not band.any():
            continue
        selected = band & (chroma <= np.percentile(chroma[band], cfg["neutral_percentile"]))
        anchor = np.median(leveled[selected], axis=0)
        bins.append(dict(light=float(anchor.mean()), anchor=anchor.tolist(),
                         chroma=float(np.median(chroma[selected]))))
    automatic = evidence["group"]
    assigned = group or (automatic if automatic != "unknown" else "daylight")
    finish = config["finish"]
    shadow_fraction = float(np.mean(light < finish["deep_shadow_level"]))
    dark_frame = assigned == "night" or shadow_fraction >= finish["deep_shadow_fraction"]
    # Allow space below the measured channel blacks only if the scan contains it.
    headroom = min(finish["shadow_headroom"], float(np.min(black / (white - black)))) if dark_frame else 0.
    contrast = 0. if assigned == "night" else finish["contrast"]
    shape = (h - 2 * dy, w - 2 * dx, 3)
    lift = _shadow_recovery(samples.reshape(shape), leveled.reshape(shape), black, assigned,
                            headroom, contrast, finish) if dark_frame else {}
    if lift.get("exposure_region") == "dark_sky" and white < 1:
        lift["lamp_shoulder_start"] = 0.85
    return dict(**lift, shadow_headroom=headroom, deep_shadow_fraction=shadow_fraction, shadow_toe_end=finish["shadow_toe_end"],
                finish_contrast=contrast,
                group=assigned, group_source="manual" if group else "auto", automatic_group=automatic,
                group_reason=evidence["reason"], black=black.tolist(), white=white, bins=bins)


def _colour_axes(config):
    """Columns are tint and the yellow-orange lighting axis in the Lab a*b* plane."""
    angle = np.deg2rad(config["curve"]["warm_hue_degrees"])
    return np.array([[np.sin(angle), np.cos(angle)], [-np.cos(angle), np.sin(angle)]])


def _rgb_offset(light, ab):
    """Represent a Lab cast on the gray of this band as a mean-zero sRGB offset."""
    if not np.any(ab):
        return np.zeros(3)
    lab = rgb2lab(np.full((1, 3), light))[0]
    lab[1:] = ab
    rgb = lab2rgb(lab[None, :])[0]
    return rgb - rgb.mean()


def _axis_consensus(votes, direction, light, cfg):
    values = np.asarray(votes)
    median = float(np.median(values)) if values.size else 0.0
    aligned = values[values * median > 0]
    agreement = len(aligned) / len(values) if values.size else 0.0
    if len(values) < cfg["min_frames"]:
        reason = "too_few_frames"
    elif np.abs(_rgb_offset(light, direction * median)).max() < cfg["min_cast"]:
        reason = "small_cast"
    elif agreement < cfg["min_agreement"]:
        reason = "inconsistent_direction"
    else:
        reason = "applied"
    diagnostics = dict(frames=len(values), agreeing_frames=len(aligned), agreement=agreement, reason=reason)
    if reason != "applied":
        return 0., 0., diagnostics
    estimate = float(np.median(aligned))
    # The observed inter-frame spread accommodates useful neutral candidates on
    # the stronger side of the roll's median tint, without extending past Q3.
    spread = np.sign(estimate) * (np.percentile(np.abs(aligned), 75) - abs(estimate))
    return estimate, spread, diagnostics


def estimate_roll(measurements, config):
    """All frames vote on tint, only identified daylight frames on colour temperature."""
    cfg = config["roll"]
    edges = cfg["band_edges"]
    axes = _colour_axes(config)
    centers, offsets, tint_ranges, diagnostics = [], [], [], []
    measurements = list(measurements)
    for left, right in zip(edges, edges[1:]):
        light = (left + right) / 2
        centers.append(light)
        tint, warmth = [], []
        for frame in measurements:
            anchors = [b["anchor"] for b in frame["bins"] if left <= b["light"] < right]
            if not anchors:
                continue
            # Each frame has one vote per occupied band on each eligible axis.
            vote = np.median(rgb2lab(np.asarray(anchors))[:, 1:] @ axes, axis=0)
            tint.append(vote[0])
            if frame["group"] == "daylight" and (
                frame["group_source"] == "manual" or frame["automatic_group"] != "unknown"
            ):
                warmth.append(vote[1])
        shared_tint, spread, tint_evidence = _axis_consensus(tint, axes[:, 0], light, cfg)
        shared_warmth, _, warm_evidence = _axis_consensus(warmth, axes[:, 1], light, cfg)
        offsets.append(_rgb_offset(light, axes @ [shared_tint, shared_warmth]).tolist())
        tint_ranges.append(_rgb_offset(light, axes[:, 0] * spread).tolist())
        diagnostics.append(dict(tint=tint_evidence, warmth=warm_evidence))
    return dict(centers=centers, offsets=offsets, tint_ranges=tint_ranges, bands=diagnostics)


def _blue_light_reference(measurement, roll, config):
    """Check if the roll correction makes visibly blue reference pixels bluer."""
    bins = sorted(measurement["bins"], key=lambda b: b["light"])
    upper = bins[-max(1, (len(bins) + 3) // 4):]
    if len(upper) < 2:
        return False
    offsets = np.asarray(roll["offsets"])
    votes = 0
    for band in upper:
        anchor = np.asarray(band["anchor"])
        if anchor[2] <= max(anchor[0], anchor[1]):
            continue
        common = [np.interp(band["light"], roll["centers"], c) for c in offsets.T]
        chroma = np.ptp(anchor - common)
        if (chroma > config["curve"]["guard_chroma"][0] and
                chroma - np.ptp(anchor) > config["roll"]["min_cast"]):
            votes += 1
    return votes > len(upper) / 2


def refine_neutrals(preview, measurement, roll, config):
    """Select neutral samples around the confirmed roll cast before fitting the frame."""
    if _blue_light_reference(measurement, roll, config):
        # The roll estimate still applies. Use the measured blue-lit reference
        # and its original confidence, since moving the search would compound blue.
        return dict(measurement, neutral_reference="blue_light")
    cfg = config["analysis"]
    h, w = preview.shape[:2]
    dy, dx = int(h * cfg["border"]), int(w * cfg["border"])
    samples = preview[dy:h-dy, dx:w-dx].reshape(-1, 3)
    black = np.asarray(measurement["black"], dtype=np.float32)
    rgb = np.clip((samples - black) / (measurement["white"] - black), 0, 1)
    light = rgb.mean(axis=1)

    def interpolate(vectors):
        return np.column_stack([np.interp(light, roll["centers"], c) for c in np.asarray(vectors).T])

    residual = rgb - interpolate(roll["offsets"])
    tint_range = interpolate(roll["tint_ranges"])
    deviation = residual - residual.mean(axis=1, keepdims=True)
    fraction = (deviation * tint_range).sum(axis=1) / np.maximum((tint_range**2).sum(axis=1), 1e-12)
    distance = np.ptp(residual - np.clip(fraction, 0, 1)[:, None] * tint_range, axis=1)

    edges = np.percentile(light, np.linspace(*cfg["bin_percentiles"], cfg["bins"] + 1))
    bins = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        # A percentile bucket can span the entire facade of a dark building and
        # the sky above it. Split broad intervals while retaining the dense bins.
        count = max(1, int(np.ceil((upper - lower) * cfg["bins"])))
        sub_edges = np.linspace(lower, upper, count + 1)
        for lo, hi in zip(sub_edges[:-1], sub_edges[1:]):
            band = np.flatnonzero((light >= lo) & (light < hi))
            if band.size < max(12, light.size // 10000):
                continue
            cut = np.percentile(distance[band], cfg["neutral_percentile"])
            selected = band[distance[band] <= cut]
            anchor = np.median(rgb[selected], axis=0)
            bins.append(dict(light=float(anchor.mean()), anchor=anchor.tolist(),
                             chroma=float(np.median(np.ptp(rgb[selected], axis=1))),
                             residual_chroma=float(np.median(np.ptp(residual[selected], axis=1)))))
    return dict(measurement, bins=bins, neutral_reference="roll") if bins else measurement


def _warm_target(rgb, cfg):
    """Keep only the positive yellow-orange projection in Lab at the same L*."""
    lab = rgb2lab(np.clip(rgb, 0, 1)[None, :])[0]
    angle = np.deg2rad(cfg["warm_hue_degrees"])
    direction = np.array([np.cos(angle), np.sin(angle)])
    projection = max(0.0, lab[1:] @ direction)
    lab[1:] = direction * projection * cfg["warm_keep"]
    retained = lab2rgb(lab[None, :])[0]
    return rgb.mean() + (retained - retained.mean())


def _daylight_target(anchor, residual, common, strength, *, blue_light=False):
    """Return a split-axis target only for residual tint confirmed by the roll."""
    if not np.any(common):
        return None
    before, after = rgb2lab(np.clip([anchor, residual], 0, 1))
    shared_a, shared_b = (before - after)[1:]
    # A shared tint can cross zero on a near-white anchor. Neutralize the
    # confirmed source tint there instead of adding its complementary colour.
    tint = after[1] if blue_light else before[1]
    if abs(shared_a) < abs(shared_b) or shared_a * tint <= 0:
        return None
    # At the neutral anchor, remove all remaining a* and only the configured
    # fraction of b*. Preserve mean encoded brightness when converting back.
    after[1] = 0
    after[2] *= 1 - strength
    retained = lab2rgb(after[None, :])[0]
    return residual.mean() + (retained - retained.mean())


def _bounded_knots(inputs, targets, cfg):
    """Limit each secant while preserving (0,0), (1,1) and maximum displacement."""
    x, inverse = np.unique(inputs, return_inverse=True)
    desired = np.bincount(inverse, weights=targets) / np.bincount(inverse) if len(x) else x
    interior = (x > 0) & (x < 1)
    x = np.r_[0., x[interior], 1.]
    desired = np.r_[0., desired[interior], 1.]
    y = np.zeros_like(x)
    low, high = cfg["slope_min"], cfg["slope_max"]
    for i in range(1, len(x)):
        step, remaining = x[i] - x[i - 1], 1 - x[i]
        # Reserve enough slope to reach the fixed white endpoint.
        lower = max(y[i-1] + low * step, 1 - high * remaining, x[i] - cfg["max_shift"])
        upper = min(y[i-1] + high * step, 1 - low * remaining, x[i] + cfg["max_shift"])
        y[i] = np.clip(desired[i], lower, upper)
    return dict(x=x.tolist(), y=y.tolist())


def fit_frame(measurement, roll, config):
    cfg = config["curve"]
    group = measurement["group"]
    offsets = np.asarray(roll["offsets"])
    tint_axis = _colour_axes(config)[:, 0]
    blue_light = measurement.get("neutral_reference") == "blue_light"
    inputs, targets, bands = [], [], []
    for band in measurement["bins"]:
        light = band["light"]
        anchor = np.asarray(band["anchor"])
        common = np.array([np.interp(light, roll["centers"], channel) for channel in offsets.T])
        residual = anchor - common
        if group == "night":
            base_strength = cfg["night_strength"][int(light >= cfg["night_shadow_end"])]
        else:
            base_strength = cfg[f"{group}_strength"]

        # Legacy measurements retain the original sample chroma. If they have
        # no residual measurement, use the corrected anchor when a roll cast exists.
        residual_chroma = band.get("residual_chroma")
        if residual_chroma is None:
            residual_chroma = float(np.ptp(residual)) if np.any(common) else band["chroma"]
        guard_chroma = band["chroma"] if blue_light else residual_chroma
        guard = float(np.interp(guard_chroma, cfg["guard_chroma"], [1., cfg["min_guard"]]))
        target = _warm_target(residual, cfg) if group == "indoor" else np.full(3, residual.mean())
        strength = base_strength * guard
        tint_base = base_strength
        if group == "daylight":
            split = _daylight_target(anchor, residual, common, base_strength, blue_light=blue_light)
            if split is not None:
                target = split
                tint_base = 1.

        corrected = residual + tint_base * guard * (target - residual)
        tint_strength = tint_base * guard
        if guard < 1 and not blue_light:
            # In already low-chroma candidates, positive tint is stronger
            # evidence for a cast than yellow is. Relax half of the guard on
            # that axis only, leaving the selected warm projection intact.
            src_lab = rgb2lab(np.clip(residual, 0, 1)[None, :])[0]
            if src_lab[1:] @ tint_axis > 0:
                dst_lab = rgb2lab(np.clip(target, 0, 1)[None, :])[0]
                corrected_lab = rgb2lab(np.clip(corrected, 0, 1)[None, :])[0]
                extra = tint_base * (1 - guard) / 2
                corrected_lab[1:] += tint_axis * ((dst_lab[1:] - src_lab[1:]) @ tint_axis) * extra
                rgb = lab2rgb(corrected_lab[None, :])[0]
                corrected += (rgb - rgb.mean()) - (corrected - corrected.mean())
                tint_strength += extra
        inputs.append(anchor)
        targets.append(corrected)
        bands.append(dict(light=light, chroma=band["chroma"], residual_chroma=residual_chroma,
                          strength=float(strength), tint_strength=float(tint_strength)))
    inputs = np.array(inputs).reshape(-1, 3)
    targets = np.array(targets).reshape(-1, 3)
    curves = {name: _bounded_knots(x, y, cfg) for name, x, y in zip("RGB", inputs.T, targets.T)}
    params = {k: v for k, v in measurement.items() if k != "bins"}
    return dict(**params, roll=roll, curves=curves, bands=bands)


def channel_table(parameters):
    """Map input sRGB codes to linear RGB after levels, PCHIP and the shadow toe."""
    codes = np.linspace(0, 1, 65536)
    # Input samples are 8/16-bit. Fold levels, PCHIP and linearization into
    # a lookup table once per frame, outside the full-resolution strip loop.
    table = np.empty((65536, 3), dtype=np.float32)
    headroom = parameters.get("shadow_headroom", 0.)
    for i, name in enumerate("RGB"):
        knots = parameters["curves"][name]
        curve = PchipInterpolator(knots["x"], knots["y"])
        black = parameters["black"][i]
        leveled = (codes - black) / (parameters["white"] - black)
        if "lamp_shoulder_start" in parameters:
            # An isolated lamp may extend above the 99.8th-percentile white.
            # Keep the old slope at the knee and leave one 8-bit code of headroom for colour finishing.
            knee = parameters["lamp_shoulder_start"]
            excess = np.maximum(leveled - knee, 0.)
            compression = 1 / (254 / 255 - knee) - 1 / (leveled[-1] - knee)
            leveled = np.minimum(leveled, knee) + excess / (1 + compression * excess)
        v = np.clip(curve(np.clip(leveled, 0, 1)), 0, 1)
        if headroom:
            # Extend below the old black, joining the fitted curve at the end
            # of the toe. Leave all brighter values and the white point intact.
            v = np.where(leveled < 0, leveled, v)
            end = parameters["shadow_toe_end"]
            v = np.clip(np.maximum(v, (v + headroom) * end / (end + headroom)), 0, 1)
        table[:, i] = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return table


def _ycc_blur(rgb, sigma):
    """Blur R'-Y' and B'-Y' around each original encoded BT.601 luma."""
    y = .299*rgb[..., 0]+.587*rgb[..., 1]+.114*rgb[..., 2]
    diff = rgb[..., (0, 2)]-y[..., None]
    smooth = gaussian_filter(diff, (sigma, sigma, 0), mode="reflect")
    dr, db = smooth[..., 0], smooth[..., 1]
    dg = -(.299*dr+.114*db)/.587
    delta = np.stack((dr, dg, db), axis=-1)
    # If a combination lies outside sRGB, reduce both colour differences by
    # the same factor at constant Y' instead of clipping one channel.
    upper, lower = delta.max(axis=-1), -delta.min(axis=-1)
    factor = np.minimum(1, np.minimum((1-y)/np.maximum(upper, 1e-10), y/np.maximum(lower, 1e-10)))
    return np.clip(y[..., None]+factor[..., None]*delta, 0, 1)


def make_renderer(parameters, long_edge, config):
    """Return a float RGB strip renderer and its required vertical overlap."""
    cfg = config["finish"]
    sigma = cfg["chroma_sigma"] * long_edge / cfg["sigma_long_edge"]
    halo = int(4 * sigma + 0.5)  # scipy.ndimage.gaussian_filter's default radius
    table = channel_table(parameters)
    contrast = parameters.get("finish_contrast", cfg["contrast"])
    shadow_gain = parameters.get("shadow_lift_gain", 0.)
    channels = np.arange(3)
    luminance = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    def render_block(rgb):
        index = np.rint(np.clip(rgb, 0, 1) * 65535).astype(np.uint16)
        linear = table[index, channels]
        y = (linear @ luminance)[..., None]
        linear = np.clip(y + cfg["saturation"] * (linear - y), 0, 1)
        encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        smooth = encoded * encoded * (3 - 2 * encoded)
        toned = encoded + contrast * (smooth - encoded)
        if shadow_gain:
            # A shared scale preserves channel ratios. Already bright colours
            # and lamps get exactly unity gain, including saturated channels.
            peak = toned.max(axis=-1, keepdims=True)
            toned *= 1 + shadow_gain * np.maximum(1 - peak / parameters["shadow_lift_end"], 0) ** 3
        return _ycc_blur(toned, sigma) if halo else toned

    return render_block, halo
