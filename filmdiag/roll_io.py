"""Colour-managed input and full-resolution strip rendering for the roll command."""

from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import tifffile

from .scan_metadata import TiffScan, _scan_page, _scan_resolution
from .color_profiles import _lcms, _working_scan, srgb_profile


_srgb = lru_cache(maxsize=1)(srgb_profile)


def _orient(pixels, orientation):
    # EXIF 5..8 transpose the image axes in addition to possible reflections.
    if orientation in (5, 6, 7, 8):
        pixels = pixels.swapaxes(0, 1)
    if orientation in (3, 4, 7, 8):
        pixels = pixels[::-1]
    if orientation in (2, 3, 6, 7):
        pixels = pixels[:, ::-1]
    return pixels


def _opaque_color(pixels):
    if (pixels[..., -1] != np.iinfo(pixels.dtype).max).any():
        raise ValueError("扫描含有透明或半透明像素，请先在指定底色上合成")
    return pixels[..., 0] if pixels.shape[-1] == 2 else pixels[..., :-1]


def _tiff_pixels(path, page):
    try:
        pixels = page.asarray()
        return np.moveaxis(pixels, 0, -1) if page.axes == "SYX" else pixels
    except ValueError as exc:
        if page.compression != tifffile.COMPRESSION.LZW or "imagecodecs" not in str(exc):
            raise
    tiffcp = shutil.which("tiffcp")
    if not tiffcp:
        raise ValueError("此 LZW TIFF 需要 imagecodecs 或 PATH 上的 libtiff tiffcp")
    with TemporaryDirectory(prefix="filmdiag-lzw-") as work:
        unpacked = Path(work) / "scan.tif"
        member = f"{path.resolve()}|{page.index}"
        result = subprocess.run([tiffcp, "-,=|", "-8", "-c", "none", "-p", "contig", member,
                                 str(unpacked)], capture_output=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise ValueError(f"{path}: 无法解压 LZW TIFF")
        pixels = tifffile.imread(unpacked)
    shape = (page.imagelength, page.imagewidth)
    if page.samplesperpixel > 1:
        shape += (page.samplesperpixel,)
    if pixels.shape != shape or pixels.dtype != page.dtype:
        raise ValueError(f"{path}: LZW 解码后的尺寸或位深与原图不符")
    return pixels


def _read_tiff(path):
    with tifffile.TiffFile(path) as source:
        page = _scan_page(source)
        gray = page.photometric in (tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.MINISWHITE)
        alpha = page.extrasamples in ((tifffile.EXTRASAMPLE.ASSOCALPHA,),
                                      (tifffile.EXTRASAMPLE.UNASSALPHA,))
        if ((not gray and page.photometric != tifffile.PHOTOMETRIC.RGB) or
                page.samplesperpixel != (1 if gray else 3) + int(alpha) or
                page.dtype.kind != "u" or page.bitspersample not in (8, 16) or
                page.axes not in ("YX", "YXS", "SYX")):
            raise ValueError(f"{path}: 需要 8 或 16 位灰度或 RGB 扫描")
        pixels = _tiff_pixels(path, page)
        if alpha:
            pixels = _opaque_color(pixels)
        if page.photometric == tifffile.PHOTOMETRIC.MINISWHITE:
            pixels = np.iinfo(pixels.dtype).max - pixels
        orientation = page.tags.valueof("Orientation", 1)
        resolution, unit = _scan_resolution(page)
        if resolution and orientation in (5, 6, 7, 8):
            resolution = resolution[::-1]
        scanner = " ".join(str(page.tags.valueof(tag, "")) for tag in ("Model", "Software"))
        return TiffScan(_orient(pixels, orientation), page.tags.valueof(34675),
                        scanner, resolution, unit)


def _qt_png16(path, size, channels):
    from PySide6.QtGui import QImage, QImageReader

    reader = QImageReader(str(path), b"png")
    # Pillow already checked the dimensions. Qt's default allocation limit can
    # otherwise reject a single 24 MP scan because RGBA64 needs eight bytes/pixel.
    required_mb = (size[0] * size[1] * 8 >> 20) + 1
    if 0 < reader.allocationLimit() < required_mb:
        reader.setAllocationLimit(required_mb)
    image = reader.read()
    if image.isNull() or image.depth() != 64:
        raise ValueError(f"{path}: 无法以 16 位精度读取 PNG（{reader.errorString()}）")
    image = image.convertToFormat(QImage.Format.Format_RGBA64)
    rgba = np.frombuffer(image.constBits(), dtype=np.uint16).reshape(size[1], size[0], 4)
    return rgba[..., [0, 3]].copy() if channels == 2 else rgba[..., :channels].copy()


def _png16(path, size, channels):
    # Pillow decodes RGB16 PNG into an 8-bit RGB buffer. Both alternatives
    # below keep the original encoded integer samples for the ICC transform.
    try:
        from imagecodecs import png_decode
    except ImportError:
        executable = shutil.which("magick")
        if not executable:
            try:
                return _qt_png16(path, size, channels)
            except ImportError as exc:
                raise ValueError("16 位多通道 PNG 需要 PySide6、imagecodecs 或 Q16+ ImageMagick") from exc
        version = subprocess.check_output([executable, "-version"])
        if b"Q16" not in version and b"Q32" not in version and b"Q64" not in version:
            raise ValueError("ImageMagick 必须支持至少 16 位精度")
        raw = {2: "graya:-", 3: "rgb:-", 4: "rgba:-"}[channels]
        result = subprocess.run([executable, "png:-", "-depth", "16", "-endian", "LSB", raw],
                                input=path.read_bytes(), capture_output=True)
        if result.returncode:
            raise ValueError(f"{path}: ImageMagick 无法解码 16 位 PNG")
        pixels = np.frombuffer(result.stdout, dtype="<u2").reshape(size[1], size[0], channels)
    else:
        pixels = png_decode(path.read_bytes())
    if pixels.dtype != np.uint16 or pixels.shape != (size[1], size[0], channels):
        raise ValueError(f"{path}: 未取得完整 16 位 PNG 像素")
    return pixels


def _read_source(path):
    if path.suffix.lower() in (".tif", ".tiff"):
        return _read_tiff(path)
    with Image.open(path) as source:
        if source.format not in ("JPEG", "PNG") or source.mode not in ("L", "LA", "I;16", "RGB", "RGBA"):
            raise ValueError(f"{path}: 需要灰度或 RGB TIFF、JPEG 或 PNG 扫描")
        if source.format == "PNG":
            with path.open("rb") as stream:
                depth, kind = stream.read(26)[24:26]
            if depth not in (8, 16):
                raise ValueError(f"{path}: 需要 8 或 16 位扫描")
            channels = {0: 1, 2: 3, 4: 2, 6: 4}[kind]
            pixels = (_png16(path, source.size, channels) if depth == 16 and channels > 1
                      else np.asarray(source))
            if channels in (2, 4):
                pixels = _opaque_color(pixels)
            if "transparency" in source.info:
                matches = pixels == source.info["transparency"]
                if (matches if channels == 1 else matches.all(axis=-1)).any():
                    raise ValueError(f"{path}: PNG 含有透明像素，请先在指定底色上合成")
        else:
            pixels = np.asarray(source)
        return TiffScan(_orient(pixels, source.getexif().get(274, 1)), source.info.get("icc_profile"))


def _gray_to_srgb(scan):
    gray = scan.pixels.astype(np.uint16, copy=False)
    if scan.pixels.dtype.itemsize == 1:
        gray = gray * 257
    if not scan.icc_profile:
        return np.repeat(gray[..., None], 3, axis=2)
    lib = _lcms()
    if lib is None:
        raise ValueError("灰度 ICC 需要 LittleCMS 2 做 16 位转换")
    src = lib.cmsOpenProfileFromMem(scan.icc_profile, len(scan.icc_profile))
    dest = lib.cmsOpenProfileFromMem(_srgb(), len(_srgb()))
    transform = None
    try:
        if src and dest:
            # lcms2 TYPE_GRAY_16 to TYPE_RGB_16, matching the RGB transform intent.
            transform = lib.cmsCreateTransform(src, (3 << 16) | (1 << 3) | 2,
                                               dest, (4 << 16) | (3 << 3) | 2, 1, 0x0100)
        if not transform:
            raise ValueError("无法把嵌入的灰度 ICC 转为 sRGB")
        rgb = np.empty((*gray.shape, 3), dtype=np.uint16)
        for top in range(0, len(gray), 256):
            strip = np.ascontiguousarray(gray[top:top + 256])
            lib.cmsDoTransform(transform, strip.ctypes.data, rgb[top].ctypes.data, strip.size)
        return rgb
    finally:
        if transform:
            lib.cmsDeleteTransform(transform)
        if dest:
            lib.cmsCloseProfile(dest)
        if src:
            lib.cmsCloseProfile(src)


def _load(path):
    scan = _read_source(path)
    if scan.pixels.ndim == 2:
        rgb, profile_name = _gray_to_srgb(scan), None
    else:
        rgb, profile_name, _ = _working_scan(scan, _srgb())
    scanner = (scan.scanner_model or "").casefold()
    nikon = "nikon scan" in scanner
    if not nikon and profile_name == "Nikon sRGB 4.0.0.3001":
        # Derived Nikon scans can keep the embedded scanner profile but lose
        # the software tag during orientation fixes or TIFF resampling.
        nikon = (("coolscan" in scanner and "windows photo viewer" in scanner)
                 or scanner.strip() in ("", "tifffile.py"))
    return rgb, nikon, scan.resolution, scan.resolution_unit


def _resize(rgb, size):
    if size == (rgb.shape[1], rgb.shape[0]):
        return rgb
    channels = [np.asarray(Image.fromarray(rgb[..., c]).resize(size, Image.Resampling.BOX))
                for c in range(3)]
    return np.stack(channels, axis=-1)


def read_analysis(path, factor=4):
    """Return an uncropped, reduced float32 sRGB image and Nikon Scan evidence."""
    rgb, nikon, _, _ = _load(Path(path))
    height, width = rgb.shape[:2]
    size = (max(1, round(width / factor)), max(1, round(height / factor)))
    return _resize(rgb, size).astype(np.float32) / 65535, nikon


def native_dimensions(path):
    """Read the selected page's oriented dimensions without decoding its pixels."""
    if path.suffix.lower() in (".tiff", ".tif"):
        with tifffile.TiffFile(path) as tif:
            page = _scan_page(tif)
            size = page.imagewidth, page.imagelength
            orientation = page.tags.valueof("Orientation", 1)
    else:
        with Image.open(path) as photo:
            size = photo.size
            orientation = photo.getexif().get(274, 1)
    return size[::-1] if orientation in (5, 6, 7, 8) else size


def read_native(path):
    return _load(path)[0]


def native_pair(rgb, bounds, make_renderer):
    """Render a viewport with the same native coordinates and halo as a full TIFF."""
    left, top, right, bottom = bounds
    if not (0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]):
        raise ValueError("取景区域超出扫描尺寸")
    original = rgb[top:bottom, left:right]
    def to_uint8(a):
        return ((a.astype(np.uint32) + 128) // 257).astype(np.uint8)
    result = np.empty(original.shape, dtype=np.uint8)
    row = 0
    for strip in _render_strips(rgb, make_renderer, bounds):
        result[row:row + len(strip)] = to_uint8(strip)
        row += len(strip)
    return to_uint8(original), result


def _limit_size(rgb, max_edge):
    height, width = rgb.shape[:2]
    scale = min(1, max_edge / max(width, height))
    return _resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))))


def read_preview(path, max_edge=1500):
    """Return uint16 sRGB, oriented and reduced to fit max_edge."""
    rgb, _, _, _ = _load(Path(path))
    return _limit_size(rgb, max_edge)


def _render_strips(rgb, make_renderer, bounds, rows=256):
    """Yield quantized strips, including surrounding source pixels in the filter."""
    height, width = rgb.shape[:2]
    left, top, right, bottom = bounds
    render, halo = make_renderer(max(width, height))
    x0, x1 = max(0, left - halo), min(width, right + halo)
    for y in range(top, bottom, rows):
        last = min(y + rows, bottom)
        y0, y1 = max(0, y - halo), min(height, last + halo)
        block = rgb[y0:y1, x0:x1].astype(np.float32) / 65535
        corrected = render(block)[y-y0:last-y0, left-x0:right-x0]
        yield np.rint(np.clip(corrected, 0, 1) * 65535).astype(np.uint16)


def render_preview(source, make_renderer, max_edge=1500, *, crop=None):
    """Render at native scale before resizing, optionally within an oriented crop."""
    rgb, _, _, _ = _load(Path(source))
    h, w = rgb.shape[:2]
    bounds = (0, 0, w, h) if crop is None else crop
    left, top, right, bottom = bounds
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError(f"crop {bounds} exceeds scan dimensions {w} x {h}")
    pixels = np.empty((bottom-top, right-left, 3), dtype=np.uint16)
    pos = 0
    for strip in _render_strips(rgb, make_renderer, bounds):
        pixels[pos:pos+len(strip)] = strip
        pos += len(strip)
    return _limit_size(pixels, max_edge)


def render_tiff(source, target, make_renderer):
    """Render strips with real neighbour rows; atomically publish the complete TIFF."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError("输出 TIFF 不能覆盖输入文件")
    rgb, _, resolution, unit = _load(source)
    height, width = rgb.shape[:2]
    rows = min(256, height)
    strips = _render_strips(rgb, make_renderer, (0, 0, width, height), rows)

    with TemporaryDirectory(prefix=".filmdiag-", dir=target.parent) as staging:
        temporary = Path(staging) / "frame.tif"
        tifffile.imwrite(temporary, (strip.tobytes() for strip in strips), shape=rgb.shape,
                         dtype=np.uint16, rowsperstrip=rows,
                         photometric="rgb", metadata=None, iccprofile=_srgb(),
                         resolution=resolution, resolutionunit=unit)
        temporary.replace(target)

def render_jpeg(source, target, make_renderer):
    """Encode full-resolution sRGB strips as an 8-bit, high-quality JPEG."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError("输出 JPEG 不能覆盖输入文件")
    rgb, _, _, _ = _load(source)
    height, width = rgb.shape[:2]
    image = Image.new("RGB", (width, height))
    top = 0
    for strip in _render_strips(rgb, make_renderer, (0, 0, width, height)):
        pixels = np.rint(strip.astype(np.float32) / 257).astype(np.uint8)
        image.paste(Image.fromarray(pixels), (0, top))
        top += len(pixels)
    with TemporaryDirectory(prefix=".filmdiag-", dir=target.parent) as staging:
        temporary = Path(staging) / "frame.jpg"
        image.save(temporary, quality=95, subsampling=0, icc_profile=_srgb())
        temporary.replace(target)
