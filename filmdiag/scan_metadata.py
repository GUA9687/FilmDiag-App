"""Identify TIFF scan pages and retain their resolution."""

from dataclasses import dataclass

import numpy as np
import tifffile


@dataclass(frozen=True)
class TiffScan:
    pixels: np.ndarray
    icc_profile: bytes | None
    scanner_model: str | None = None
    resolution: tuple[tuple[int, int], tuple[int, int]] | None = None
    resolution_unit: tifffile.RESUNIT | None = None


def _scan_resolution(page):
    axes = (page.tags.valueof("XResolution"), page.tags.valueof("YResolution"))
    if not all(isinstance(axis, tuple) and len(axis) == 2 and
               all(isinstance(value, int) and value > 0 for value in axis) for axis in axes):
        return None, None
    # Keep an aspect ratio without inventing physical units for an untagged scale.
    try:
        unit = tifffile.RESUNIT(page.tags.valueof("ResolutionUnit", tifffile.RESUNIT.NONE))
    except (TypeError, ValueError):
        unit = tifffile.RESUNIT.NONE
    return axes, unit


def _scan_page(source):
    if len(source.pages) == 1:
        return source.pages[0]
    primary = [page for page in source.pages
               if not page.is_reduced and page.tags.valueof(255) != 2]
    if len(primary) == 1:
        return primary[0]
    if len(primary) == 2 and len(source.pages) == 2:
        main, preview = primary
        # Nikon Scan's auxiliary 320×218 RGB image can have no reduced-image
        # flag, even after Windows Photo Viewer resaves or rotates the main IFD.
        model = str(main.tags.valueof("Model", "")).upper()
        if ("COOLSCAN" in model and main.photometric == tifffile.PHOTOMETRIC.RGB
                and main.bitspersample == 16 and preview.bitspersample == 8
                and preview.photometric == tifffile.PHOTOMETRIC.RGB and preview.samplesperpixel == 3
                and sorted((preview.imagewidth, preview.imagelength)) == [218, 320]
                and min(main.imagewidth, main.imagelength) > max(preview.imagewidth, preview.imagelength)
                and main.tags.valueof("PageNumber") is None
                and main.tags.valueof("NewSubfileType", 0) == 0
                and preview.tags.valueof("NewSubfileType", 0) == 0
                and preview.tags.valueof(255) is None and preview.tags.valueof("PageNumber") is None
                and not preview.tags.get("Model")):
            return main
    raise ValueError(f"{source.filehandle.name}: 无法唯一识别 TIFF 主图，请提供单帧扫描")
