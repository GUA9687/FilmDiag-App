import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageCms
import tifffile
import pytest

from filmdiag import roll_cli


@pytest.mark.parametrize("negpy", [False, True], ids=["default", "negpy"])
def test_run_preserves_scans_and_exports_srgb16(tmp_path, negpy):
    roll = tmp_path / "小卷"
    roll.mkdir()
    ramp = np.linspace(0, 65535, 512, dtype=np.uint16)
    rgb = np.broadcast_to(ramp[None, :, None], (256, 512, 3)).copy()
    rgb[..., 2] = np.rint(rgb[..., 2] * .54).astype(np.uint16)
    tifffile.imwrite(roll / "IMG01.tiff", rgb, photometric="rgb")
    for name in ("IMG02.jpg", "Image29.png"):
        Image.fromarray((rgb >> 8).astype("uint8")).save(roll / name)
    sources = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in roll.iterdir()}

    subprocess.run([sys.executable, "-m", "filmdiag", "run", str(roll),
                    "--group", "01=室内", "IMG02=日光", "--group", "Image29=夜景",
                    *(["--negpy"] if negpy else [])], check=True)

    output = roll.with_name("小卷_FilmDiag")
    html = (output / "compare.html").read_text(encoding="utf-8")
    groups = {"IMG01": "indoor", "IMG02": "daylight", "Image29": "night"}
    for path, before in sources.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == before
        assert path.name in html
        preset = output / (path.stem + ".negpy")
        assert preset.exists() == negpy
        if negpy:
            edit = json.loads(preset.read_text(encoding="utf-8"))
            assert edit["process_mode"] == "Transparency" and edit["positive_source"] and edit["source_color"]
            assert edit["source_encoding"] == "auto"
            assert not edit["auto_exposure"] and not edit["auto_normalize_contrast"]
            assert edit["cast_removal_strength"] == edit["chroma_denoise"] == edit["sharpen"] == 0
        params = json.loads((output / (path.stem + ".json")).read_text(encoding="utf-8"))
        assert params["group"] == groups[path.stem]
        assert ("no_warm_curves" in params) == (groups[path.stem] == "indoor")
        assert ("warm_72_curves" in params) == (groups[path.stem] == "indoor")
        if groups[path.stem] == "indoor":
            assert params["warm_keep"] == 0.40
            assert params["curves"] != params["warm_72_curves"] != params["no_warm_curves"]
        with tifffile.TiffFile(output / (path.stem + ".tif")) as tif:
            page = tif.pages[0]
            assert page.shape == rgb.shape and page.dtype == np.uint16
            profile = ImageCms.ImageCmsProfile(io.BytesIO(page.tags[34675].value))
            assert "srgb" in ImageCms.getProfileDescription(profile).lower()
    for link in (output / "previews").glob("*.jpg"):
        with Image.open(link) as preview:
            preview.verify()
    previews = output / "previews"
    alternates = list(previews.glob("*-no-warm.jpg"))
    assert len(alternates) == 1
    alternate = alternates[0]
    with Image.open(alternate) as alt, Image.open(previews / alternate.name.replace("no-warm", "new")) as default:
        assert not np.array_equal(np.asarray(alt), np.asarray(default))
    assert len(list(previews.glob("*-warm-72.jpg"))) == 1
    assert len(list(previews.glob("*.jpg"))) == len(sources) * 2 + 2
    indoor_table = html.split('id="IMG01"', 1)[1].split("</table>", 1)[0]
    assert indoor_table.count("<td>") == 3 and "-source.jpg" in indoor_table
    assert indoor_table.index("默认（40%）") < indoor_table.index(">0%<") < indoor_table.index(">72%<")



def test_publish_failure_retains_the_completed_roll(tmp_path, monkeypatch):
    stage = tmp_path / "staging"
    stage.mkdir()
    page = stage / "compare.html"
    page.write_text("complete")
    output = tmp_path / "roll_FilmDiag"
    waits = []

    def locked(path, target):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "rename", locked)
    monkeypatch.setattr(roll_cli.time, "sleep", waits.append)
    with pytest.raises(RuntimeError) as failure:
        roll_cli._publish_roll(stage, output)
    assert len(waits) == 4 and str(page) in str(failure.value)
    assert page.read_text() == "complete" and not output.exists()
    output.mkdir()
    existing = output / "compare.html"
    existing.write_text("previous")
    with pytest.raises(RuntimeError):
        roll_cli._publish_roll(stage, output)
    assert len(waits) == 4 and existing.read_text() == "previous" and page.is_file()
