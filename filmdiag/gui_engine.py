"""Editable roll state shared by the desktop preview and native-size export."""

from dataclasses import asdict, dataclass
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np
from PIL import Image

from . import roll_core, roll_io
from .roll_cache import RollCache
from .scans import IMAGE_SUFFIXES, find_scans


@dataclass(frozen=True)
class FrameSettings:
    group: str = "auto"
    warmth: int = 40
    exposure: float = 0.0
    temperature: int = 0
    tint: int = 0
    contrast: int = 0
    saturation: int = 0

    def __post_init__(self):
        if self.group not in ("auto", "daylight", "indoor", "night"):
            raise ValueError("未知场景分组")
        for key, low, high in (("warmth", 0, 100), ("exposure", -3, 3),
                               ("temperature", -100, 100), ("tint", -100, 100),
                               ("contrast", -100, 100), ("saturation", -100, 100)):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{key} 超出范围 {low} ~ {high}")
            if key != "exposure" and value != int(value):
                raise ValueError(f"{key} 需要整数")


DEFAULT = FrameSettings()


def _manual_adjuster(settings):
    """Apply EV and white balance in linear RGB, then contrast and saturation."""
    if not any((settings.exposure, settings.temperature, settings.tint,
                settings.contrast, settings.saturation)):
        return lambda rgb: rgb
    # Temperature balances red against blue; positive tint reduces green.
    temp = settings.temperature / 100
    tint = settings.tint / 100
    gains = 2 ** (settings.exposure + np.array([.7 * temp + .25 * tint, -.5 * tint,
                                                -.7 * temp + .25 * tint]))
    codes = np.linspace(0, 1, 65536)[:, None]
    linear = np.where(codes <= .04045, codes / 12.92, ((codes + .055) / 1.055) ** 2.4)
    balanced = np.clip(linear * gains, 0, 1)
    table = np.where(balanced <= .0031308, 12.92 * balanced, 1.055 * balanced ** (1 / 2.4) - .055)
    table = ((table - .5) * 2 ** (settings.contrast / 100) + .5).astype(np.float32)
    channels = np.arange(3)
    luminance = np.array([.2126, .7152, .0722], dtype=np.float32)

    def adjust(rgb):
        indices = np.rint(np.clip(rgb, 0, 1) * 65535).astype(np.uint16)
        result = table[indices, channels]
        if settings.saturation:
            y = (result @ luminance)[..., None]
            result = y + (1 + settings.saturation / 100) * (result - y)
        return np.clip(result, 0, 1)

    return adjust


def _byte_preview(float_rgb):
    return np.ascontiguousarray(np.rint(np.clip(float_rgb, 0, 1) * 255), dtype=np.uint8)


def _resize_bytes(rgb, max_edge):
    preview = Image.fromarray(rgb)
    preview.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return np.ascontiguousarray(preview)


def _read_sidecar(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


@contextmanager
def _locked_sidecar(path):
    lock = path.with_suffix(".lock")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_TEMPORARY", 0)
    try:
        fd = os.open(lock, flags)
    except FileExistsError as exc:
        raise ValueError("另一窗口正在保存此卷，请稍后重试") from exc
    try:
        yield
    finally:
        os.close(fd)
        if not hasattr(os, "O_TEMPORARY"):
            lock.unlink(missing_ok=True)


class _ExportCancelled(Exception):
    pass


class RollSession:
    def __init__(self, scans):
        self.folder = scans[0].parent
        counts = Counter(p.name.casefold() for p in scans)
        self._paths = {p.name if counts[p.name.casefold()] == 1 else str(p): p for p in scans}
        self.frames = tuple(self._paths)
        self._config = roll_core.load_config()
        self._cache = RollCache(scans, self._config)
        self.cache_hit = False
        self._dimensions = {}
        self._settings = {}
        self._sidecars = {key: p.parent / ".filmdiag-settings.json" for key, p in self._paths.items()}
        self._saved_bytes = {p: _read_sidecar(p) for p in set(self._sidecars.values())}
        documents = {}
        for path, raw in self._saved_bytes.items():
            if raw is not None:
                try:
                    data = json.loads(raw)
                    if data["version"] != 1 or not isinstance(data["frames"], dict):
                        raise ValueError("格式或版本不兼容")
                    documents[path] = {n: FrameSettings(**s) for n, s in data["frames"].items()}
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"无法读取卷设置 {path}：{exc}") from exc
        for key, path in self._paths.items():
            self._settings[key] = documents.get(self._sidecars[key], {}).get(path.name, DEFAULT)
        self._undo, self._redo = [], []
        self._lock = RLock()
        self._thumbnail_sources = {}
        self._thumbnails = {}
        self._measurements = {}
        self._default_params = {}
        # Limits apply to a single open roll. Do not retain all full-size scans.
        self._group_measurement = lru_cache(maxsize=8)(self._measure_group)
        self._params = lru_cache(maxsize=32)(self._fit)
        self._source = lru_cache(maxsize=3)(self._read_small)
        self._base = lru_cache(maxsize=3)(self._render_small)
        self._native = lru_cache(maxsize=1)(roll_io.read_native)

    @classmethod
    def open(cls, folder, progress=None):
        if isinstance(folder, (str, os.PathLike)) and Path(folder).is_dir():
            scans = find_scans(Path(folder).resolve(strict=True), strict_stems=False)
        else:
            dropped = [folder] if isinstance(folder, (str, os.PathLike)) else folder
            scans = sorted({Path(p).resolve(strict=True) for p in dropped}, key=lambda p: str(p).casefold())
            if not scans or any(p.suffix.lower() not in IMAGE_SUFFIXES or not p.is_file() for p in scans):
                raise ValueError("请选择 TIFF、JPEG 或 PNG 扫描图片")
        session = cls(scans)
        cached = session._cache.load()
        if cached:
            session._common, records = cached
            session._has_cast = any(any(offset) for offset in session._common["offsets"])
            for name, record in zip(session.frames, records):
                (session._measurements[name], session._default_params[name],
                 session._dimensions[name], session._thumbnail_sources[name]) = record
            session.cache_hit = True
            if progress:
                progress(len(scans), len(scans), "已载入整卷分析缓存")
            return session

        config = session._config
        count = len(scans)
        for i, (name, scan) in enumerate(session._paths.items(), 1):
            session._dimensions[name] = roll_io.native_dimensions(scan)
            preview, nikon = roll_io.read_analysis(scan, config["analysis"]["downsample"])
            reduced = np.rint(preview * 65535).astype(np.uint16)
            session._thumbnail_sources[name] = roll_io._limit_size(reduced, 256)
            session._measurements[name] = roll_core.analyze_frame(preview, config, nikon_scan=nikon)
            if progress:
                progress(i, count * 2, f"整卷分析 · {scan.name}")
        del preview
        session._common = roll_core.estimate_roll(session._measurements.values(), config)
        session._has_cast = any(any(offset) for offset in session._common["offsets"])
        for i, (name, scan) in enumerate(session._paths.items(), 1):
            measurement = session._measurements[name]
            if session._has_cast:
                preview, _ = roll_io.read_analysis(scan, config["analysis"]["downsample"])
                measurement = roll_core.refine_neutrals(preview, measurement, session._common, config)
                session._measurements[name] = measurement
            session._default_params[name] = roll_core.fit_frame(measurement, session._common, config)
            if progress:
                progress(count + i, count * 2, f"校正曲线 · {scan.name}")
        session._cache.save(session._common,
                            ((session._measurements[n], session._default_params[n], session._dimensions[n],
                              session._thumbnail_sources[n]) for n in session.frames))
        return session

    def dimensions(self, name):
        return self._dimensions[name]

    def auto_group(self, name):
        return self._measurements[name]["group"]

    def thumbnail(self, name, max_edge=140):
        edit = self.settings(name)
        with self._lock:
            cached = self._thumbnails.get(name)
        if cached is None or cached[0] != edit:
            source = self._thumbnail_sources[name].astype(np.float32) / 65535
            render, _ = roll_core.make_renderer(self._params(name, edit.group, edit.warmth),
                                                max(source.shape[:2]), self._config)
            cached = (edit, _byte_preview(_manual_adjuster(edit)(render(source))))
            with self._lock:
                self._thumbnails[name] = cached
        return _resize_bytes(cached[1], max_edge)

    def settings(self, name):
        if name not in self._paths:
            raise KeyError(name)
        with self._lock:
            return self._settings.get(name, DEFAULT)

    def _measure_group(self, name, group):
        # Overrides are local edits. The roll-wide scanner cast remains fixed
        # so editing one frame cannot change previously edited/exported frames.
        if group == "auto" or group == self.auto_group(name):
            return self._measurements[name]
        cached = self._cache.group(name, group)
        if cached is not None:
            return cached
        preview, nikon = roll_io.read_analysis(self._paths[name], self._config["analysis"]["downsample"])
        measured = roll_core.analyze_frame(preview, self._config, group=group, nikon_scan=nikon)
        if self._has_cast:
            measured = roll_core.refine_neutrals(preview, measured, self._common, self._config)
        self._cache.remember_group(name, group, measured)
        return measured

    def _fit(self, name, group, warmth):
        if group in ("auto", self.auto_group(name)) and warmth == DEFAULT.warmth:
            return self._default_params[name]
        measured = self._group_measurement(name, group)
        config = self._config | {"curve": self._config["curve"] | {"warm_keep": warmth / 100}}
        return roll_core.fit_frame(measured, self._common, config)

    def _read_small(self, name, edge):
        return roll_io.read_preview(self._paths[name], max_edge=edge).astype(np.float32) / 65535

    def _render_small(self, name, edge, group, warmth):
        source = self._source(name, edge)
        render, _ = roll_core.make_renderer(self._params(name, group, warmth),
                                             max(source.shape[:2]), self._config)
        return render(source)

    def preview(self, name, max_edge=900, settings=None):
        edit = self.settings(name) if settings is None else settings
        source = self._source(name, max_edge)
        corrected = self._base(name, max_edge, edit.group, edit.warmth)
        return _byte_preview(source), _byte_preview(_manual_adjuster(edit)(corrected))

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    def _save(self, edits):
        updates = {}
        for name, edit in edits.items():
            updates.setdefault(self._sidecars[name], {})[self._paths[name].name] = edit
        # Stage every directory before changing any sidecar. Ordered locks prevent
        # concurrent roll windows from losing changes to overlapping file sets.
        with ExitStack() as stack:
            prepared = {}
            for path in sorted(updates):
                stack.enter_context(_locked_sidecar(path))
                old = self._saved_bytes[path]
                if _read_sidecar(path) != old:
                    raise ValueError("卷设置已由其他窗口修改，请重新打开此卷")
                doc = json.loads(old) if old is not None else {"version": 1, "frames": {}}
                for name, edit in updates[path].items():
                    if edit == DEFAULT:
                        doc["frames"].pop(name, None)
                    else:
                        doc["frames"][name] = asdict(edit)
                data = (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                work = Path(stack.enter_context(TemporaryDirectory(dir=path.parent, prefix=".filmdiag-")))
                new, backup = work / "settings.json", work / "previous.json"
                new.write_bytes(data)
                if old is not None:
                    backup.write_bytes(old)
                prepared[path] = new, backup, data
            published = []
            try:
                for path, (new, _, _) in prepared.items():
                    new.replace(path)
                    published.append(path)
            except OSError:
                for path in reversed(published):
                    backup = prepared[path][1]
                    if backup.is_file():
                        backup.replace(path)
                    else:
                        path.unlink()
                raise
            self._saved_bytes.update({path: record[2] for path, record in prepared.items()})
            self._settings.update(edits)

    def _change(self, edits):
        with self._lock:
            before = {name: self.settings(name) for name, edit in edits.items() if self.settings(name) != edit}
            after = {name: edits[name] for name in before}
            if before:
                self._save(after)
                self._undo.append((before, after))
                self._redo.clear()
            return tuple(before)

    def set_settings(self, name, settings):
        return self.apply_settings((name,), settings)

    def apply_settings(self, names, settings):
        if not isinstance(settings, FrameSettings):
            raise TypeError("需要 FrameSettings")
        return self._change({name: settings for name in names})

    def copy_settings(self, source, targets):
        with self._lock:
            setting = self.settings(source)
            return self._change({name: setting for name in targets})

    def undo(self):
        with self._lock:
            if not self._undo:
                return ()
            before, after = self._undo[-1]
            self._save(before)
            self._redo.append(self._undo.pop())
            return tuple(before)

    def redo(self):
        with self._lock:
            if not self._redo:
                return ()
            before, after = self._redo[-1]
            self._save(after)
            self._undo.append(self._redo.pop())
            return tuple(after)

    def _native_renderer(self, name, edit, cancelled=None):
        params = self._params(name, edit.group, edit.warmth)
        adjust = _manual_adjuster(edit)

        def renderer(edge):
            base, halo = roll_core.make_renderer(params, edge, self._config)

            def render_block(rgb):
                if cancelled and cancelled():
                    raise _ExportCancelled
                return adjust(base(rgb))

            return render_block, halo

        return renderer

    def native_preview(self, name, bounds, settings=None):
        edit = self.settings(name) if settings is None else settings
        return roll_io.native_pair(self._native(self._paths[name]), bounds,
                                   self._native_renderer(name, edit))

    def export(self, names, directory, fmt, progress=None, cancelled=None):
        directory = Path(directory).resolve()
        if any(directory == p.parent for p in self._paths.values()):
            raise ValueError("请选择原图目录以外的位置，以免成片被读回卷中")
        extension = {"tiff": ".tif", "jpeg": ".jpg"}[fmt.lower()]
        with self._lock:
            edits = {name: self.settings(name) for name in names}
        directory.mkdir(parents=True, exist_ok=True)
        outputs = []
        with TemporaryDirectory(prefix=".filmdiag-", dir=directory) as tmp:
            for index, (name, edit) in enumerate(edits.items(), 1):
                source = self._paths[name]
                if cancelled and cancelled():
                    break
                renderer = self._native_renderer(name, edit, cancelled)
                temporary = Path(tmp) / (source.stem + extension)
                try:
                    if fmt.lower() == "tiff":
                        roll_io.render_tiff(source, temporary, renderer)
                    else:
                        roll_io.render_jpeg(source, temporary, renderer)
                except _ExportCancelled:
                    break
                if cancelled and cancelled():
                    break
                target = _publish_unique(temporary, directory)
                outputs.append(target)
                if progress:
                    progress(index, len(edits), f"已导出 · {target.name}")
        return outputs


def _publish_unique(temporary, directory):
    """Name collisions (including a concurrent export) never replace a file."""
    target = directory / temporary.name
    index = 1
    while True:
        try:
            if os.name == "nt":
                temporary.rename(target)
            else:
                os.link(temporary, target)
            return target
        except FileExistsError:
            index += 1
            target = directory / f"{temporary.stem} ({index}){temporary.suffix}"
