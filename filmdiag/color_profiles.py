"""Colour-manage scan samples at their original precision."""

import ctypes
from ctypes.util import find_library
import hashlib
import io
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import ImageCms


def srgb_profile():
    """Use a consistent creation date and recompute the v4 ICC profile ID."""
    data = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    data[24:36] = struct.pack(">6H", 2000, 1, 1, 0, 0, 0)
    stamp = bytearray(data)
    for start, length in ((44, 4), (64, 4), (84, 16)):
        stamp[start:start + length] = bytes(length)
    data[84:100] = hashlib.md5(stamp, usedforsecurity=False).digest()
    return bytes(data)


def _lcms():
    candidates = [Path(sys.prefix) / "Library/bin/lcms2.dll", find_library("lcms2")]
    for name in candidates:
        if not name:
            continue
        try:
            lib = ctypes.CDLL(str(name))
        except OSError:
            continue
        pointer, u32 = ctypes.c_void_p, ctypes.c_uint32
        signatures = {
            "cmsOpenProfileFromMem": (pointer, [pointer, u32]),
            "cmsCreateTransform": (pointer, [pointer, u32, pointer, u32, u32, u32]),
            "cmsDoTransform": (None, [pointer, pointer, pointer, u32]),
            "cmsDeleteTransform": (None, [pointer]),
            "cmsCloseProfile": (ctypes.c_int, [pointer]),
        }
        for function, (returns, arguments) in signatures.items():
            entry = getattr(lib, function)
            entry.restype, entry.argtypes = returns, arguments
        return lib
    return None


def _convert16(pixels, source_icc, target_icc):
    lib = _lcms()
    if lib is None:
        raise ValueError("该 ICC 需要可用的 LittleCMS 2 原生库进行 16 位转换")
    source = lib.cmsOpenProfileFromMem(source_icc, len(source_icc))
    target = lib.cmsOpenProfileFromMem(target_icc, len(target_icc))
    transform = None
    try:
        if not source or not target:
            raise ValueError("LittleCMS 无法打开嵌入的色彩配置")
        # lcms2.h TYPE_RGB_16, relative colorimetric intent, no LUT optimization.
        rgb16 = (4 << 16) | (3 << 3) | 2
        transform = lib.cmsCreateTransform(source, rgb16, target, rgb16, 1, 0x0100)
        if not transform:
            raise ValueError("LittleCMS 无法从该配置创建 RGB16 转换")
        result = np.empty(pixels.shape, dtype=np.uint16)
        for y in range(0, len(pixels), 256):
            block = np.ascontiguousarray(pixels[y:y + 256])
            lib.cmsDoTransform(transform, block.ctypes.data, result[y].ctypes.data,
                               block.shape[0] * block.shape[1])
        return result
    finally:
        if transform:
            lib.cmsDeleteTransform(transform)
        if target:
            lib.cmsCloseProfile(target)
        if source:
            lib.cmsCloseProfile(source)


def _same_profile(data, reference):
    # Creation time and ICC profile ID do not affect colour interpretation.
    def normalized(icc):
        return icc[:24] + icc[36:84] + icc[100:]
    return normalized(data) == normalized(reference)


def _working_scan(scan, destination):
    pixels = scan.pixels
    if pixels.dtype.itemsize == 1:
        pixels = pixels.astype(np.uint16) * 257
    else:
        pixels = pixels.astype(np.uint16, copy=False)
    icc = scan.icc_profile
    if icc is None:
        return pixels, None, "输入无 ICC；按已反转的 sRGB 正像解释"
    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        name = ImageCms.getProfileDescription(profile).strip()
        if profile.profile.xcolor_space.strip() != "RGB":
            raise ValueError("RGB 图像的 ICC 必须定义 RGB 输入色彩空间")
    except (OSError, TypeError) as exc:
        raise ValueError("嵌入 ICC 无法解析") from exc
    if _same_profile(icc, destination):
        return pixels, name, "源 ICC 与工作 sRGB 配置相同"
    # Exact ICC bytes from Nikon sRGB, RawTherapee RTv4_sRGB, NegPy sRGB
    # and other verified sRGB profiles with matching colour tags.
    checked = {
        "9d0774f002bc0238173d688dab55ecf2b093f8a257310e05b5887c6722c8798d",
        "17aebbdf8a88c39b07eb881dcd824eb1cf9828914d5e74a7324d7a31045e8871",
        "c56e1685d888f5edb92fe07f2750f387f8fe8e91b32ff8fb0b56bfbbb9458353",
        "3f49dec8a92e3ee314d7c2c0f990449cd7398a895626bbc5892c3ed9750f8671",
        "cf18263c705ded0418d18d1902d37f8fad0b127ca609048a63034e2b3c794584",
    }
    if hashlib.sha256(icc).hexdigest() in checked:
        return pixels, name, "已核验的 sRGB 编码"
    if _lcms() is None:
        raise ValueError("此 RGB ICC 需要 LittleCMS 2 做 16 位转换")
    return _convert16(pixels, icc, destination), name, "LittleCMS 2 RGB16 相对比色转换至 sRGB"
