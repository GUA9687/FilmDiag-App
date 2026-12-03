"""Discover the image files in a roll folder."""


IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}


def find_scans(roll, *, strict_stems=True):
    source = roll / "原图" if (roll / "原图").is_dir() else roll
    scans = sorted((p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                   key=lambda p: p.name.casefold())
    if not scans:
        raise ValueError(f"卷内没有 TIFF、JPEG 或 PNG 图像：{source}")
    if strict_stems and len({p.stem.casefold() for p in scans}) != len(scans):
        raise ValueError("卷内存在同名、不同扩展名的扫描，输出文件名会重复")
    return scans
