from dataclasses import replace
import hashlib

import numpy as np
from PIL import Image
import pytest
import tifffile

from filmdiag import gui_engine, roll_core, roll_io
from filmdiag.gui_engine import DEFAULT, RollSession


@pytest.fixture
def roll(tmp_path):
    scans = tmp_path / "胶卷" / "原图"
    scans.mkdir(parents=True)
    y, x = np.indices((275, 374))
    rgb = np.stack([x * 168, y * 198 + 1000, x * 75 + y * 125], axis=-1).astype(np.uint16)
    tifffile.imwrite(scans / "IMG01.tiff", rgb, photometric="rgb")
    Image.fromarray((rgb >> 8).astype(np.uint8)).save(scans / "IMG02.png")
    return scans


def test_gui_editor_history_and_sidecar(roll):
    progress = []
    session = RollSession.open(roll.parent, lambda *event: progress.append(event))
    assert progress[-1][:2] == (4, 4)
    first, second = session.frames
    assert max(session.thumbnail(first, 64).shape[:2]) <= 64
    manual = replace(DEFAULT, group="indoor", warmth=72, exposure=.5, saturation=16)
    assert session.set_settings(first, manual) == (first,)
    assert session.copy_settings(first, [second, first]) == (second,)
    assert session.settings(second) == manual
    assert session.undo() == (second,) and session.settings(second) == DEFAULT
    assert session.undo() == (first,) and session.settings(first) == DEFAULT
    assert session.redo() == (first,)
    assert RollSession.open(roll).settings(first) == manual
    assert session.apply_settings([first, second], replace(manual, contrast=10)) == (first, second)
    assert not session.can_redo
    session.undo()
    assert session.settings(first) == manual and session.settings(second) == DEFAULT


def test_preview_and_native_export_share_core_and_edits(roll, tmp_path):
    session = RollSession.open(roll)
    name = session.frames[0]
    original = hashlib.sha256((roll / name).read_bytes()).digest()
    out = tmp_path / "成片"
    with pytest.raises(ValueError, match="原图目录"):
        session.export([name], roll, "jpeg")
    # At neutral controls the output must be bit-identical to the v2 renderer.
    config = roll_core.load_config()
    measurements = []
    for frame in session.frames:
        preview, nikon = roll_io.read_analysis(roll / frame)
        measurements.append(roll_core.analyze_frame(preview, config, nikon_scan=nikon))
    common = roll_core.estimate_roll(measurements, config)
    params = roll_core.fit_frame(measurements[0], common, config)
    expected = roll_io.render_preview(roll / name, lambda edge: roll_core.make_renderer(params, edge, config))
    base, = session.export([name], out, "tiff")
    np.testing.assert_array_equal(tifffile.imread(base), expected)
    edit = replace(DEFAULT, group="indoor", warmth=0, temperature=14, tint=12,
                   exposure=.6, contrast=-20, saturation=34)
    _, small = session.preview(name, max_edge=800, settings=edit)
    assert session.settings(name) == DEFAULT
    session.set_settings(name, edit)
    target, = session.export([name], out, "tiff")
    assert target != base and target.name == "IMG01 (2).tif"
    with tifffile.TiffFile(target) as tif:
        frame = tif.pages[0]
        assert frame.shape == (275, 374, 3) and frame.dtype == np.uint16 and frame.tags[34675].value
        assert np.max(np.abs(frame.asarray().astype(float) / 257 - small)) < 1.1
    jpg, = session.export([name], out, "jpeg")
    with Image.open(jpg) as image:
        assert image.size == (374, 275) and image.info["icc_profile"]
        assert np.mean(np.abs(np.asarray(image).astype(float) - small)) < 2
    assert not np.array_equal(tifffile.imread(target), expected)
    np.testing.assert_array_equal(tifffile.imread(base), expected)
    assert hashlib.sha256((roll / name).read_bytes()).digest() == original
    assert not list(out.glob("*.negpy"))


def test_concurrent_edits_and_failed_render_preserve_prior_files(roll, tmp_path, monkeypatch):
    one, two = RollSession.open(roll), RollSession.open(roll)
    first, second = one.frames
    one.set_settings(first, replace(DEFAULT, warmth=0))
    with pytest.raises(ValueError, match="其他窗口"):
        two.set_settings(second, replace(DEFAULT, warmth=100))
    assert not two.can_undo and two.settings(second) == DEFAULT
    out = tmp_path / "导出"
    out.mkdir()
    previous = out / "IMG01.tif"
    previous.write_bytes(b"existing")

    def fail(source, target, renderer):
        target.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(gui_engine.roll_io, "render_tiff", fail)
    with pytest.raises(OSError, match="disk full"):
        one.export([first], out, "tiff")
    assert list(out.iterdir()) == [previous] and previous.read_bytes() == b"existing"

def test_cached_open_and_visible_pixels(roll, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    one = RollSession.open(roll)
    two = RollSession.open([roll / n for n in reversed(one.frames)])
    assert not one.cache_hit and two.cache_hit and two.frames == one.frames
    name = two.frames[0]
    two.set_settings(name, replace(DEFAULT, exposure=.3, temperature=10))
    out = tmp_path / "output"
    written = []
    def progress(_, total, message):
        written.append(message)
    files = two.export(two.frames, out, "tiff", progress=progress, cancelled=lambda: bool(written))
    assert len(files) == 1 and list(out.iterdir()) == files
    assert two.dimensions(name) == (374, 275)
    _, result = two.native_preview(name, (39, 46, 179, 233))
    expected = tifffile.imread(files[0])[46:233, 39:179].astype(np.uint32)
    np.testing.assert_array_equal(result, (expected + 128) // 257)
    (roll / name).touch()
    assert not RollSession.open(roll).cache_hit
