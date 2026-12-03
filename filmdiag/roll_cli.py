"""Run the two passes of the roll correction on a folder of positive scans."""

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

from . import roll_core, roll_io
from .roll_compare import WARM_ALTERNATIVES, write_compare
from .scans import find_scans


GROUPS = {"日光": "daylight", "室内": "indoor", "夜景": "night"}


def parse_groups(assignments, scans):
    by_name = {key.casefold(): p for p in scans for key in (p.name, p.stem)}
    by_number = {}
    for scan in scans:
        match = re.fullmatch(r"IMG(\d+)", scan.stem, re.IGNORECASE)
        if match:
            by_number.setdefault(int(match[1]), []).append(scan)
    result = {}
    for assignment in assignments:
        name, _, group = assignment.rpartition("=")
        if group not in GROUPS or not name:
            raise ValueError(f"分组应写成 帧号=日光、帧号=室内 或 帧号=夜景：{assignment}")
        scan = by_name.get(name.casefold())
        if scan is None and (match := re.fullmatch(r"[Pp]?(\d+)", name)):
            candidates = by_number.get(int(match[1]), [])
            if len(candidates) == 1:
                scan = candidates[0]
        if scan is None:
            raise ValueError(f"无法匹配唯一帧，请使用卷内的文件名：{name}")
        if scan in result and result[scan] != GROUPS[group]:
            raise ValueError(f"同一帧指定了不同分组：{scan.name}")
        result[scan] = GROUPS[group]
    return result


def _publish_roll(stage, output):
    """Keep a complete roll recoverable if a reader temporarily locks the directory."""
    for attempt in range(5):
        try:
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"目标已存在：{output}")
            stage.rename(output)
            return output / "compare.html"
        except OSError as exc:
            if (isinstance(exc, PermissionError) and attempt < 4
                    and not (output.exists() or output.is_symlink())):
                time.sleep(0.5 * (attempt + 1))
                continue
            raise RuntimeError(f"无法发布到 {output}（{exc}）。"
                               f"完整结果已保留在 {stage / 'compare.html'}") from exc


def run_roll(roll, assignments=(), *, negpy=False):
    roll = Path(roll).resolve(strict=True)
    scans = find_scans(roll)
    overrides = parse_groups(assignments, scans)
    output = roll.with_name(roll.name + "_FilmDiag")
    if output.exists() or output.is_symlink():
        raise ValueError(f"输出目录已存在。如需重跑，请先将已有结果改名：{output}")

    config = roll_core.load_config()
    if negpy:
        edit = dict(process_mode="Transparency", positive_source=True, source_color=True,
                    source_encoding="auto", cast_removal_strength=0.0, sharpen=0.0,
                    chroma_denoise=0.0, auto_exposure=False, auto_normalize_contrast=False,
                    use_cast_average=False, use_luma_average=False, use_color_average=False)
        negpy_preset = json.dumps(edit, indent=2) + "\n"
    measurements = []
    for index, scan in enumerate(scans, 1):
        print(f"分析 {index}/{len(scans)}  {scan.name}", flush=True)
        preview, nikon_scan = roll_io.read_analysis(scan, config["analysis"]["downsample"])
        measurement = roll_core.analyze_frame(preview, config, group=overrides.get(scan),
                                              nikon_scan=nikon_scan)
        measurements.append(measurement)
    del preview
    common = roll_core.estimate_roll(measurements, config)
    # Publish the complete folder only after the last preview and JSON are written.
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        frames = []
        for index, (scan, measurement) in enumerate(zip(scans, measurements), 1):
            print(f"渲染 {index}/{len(scans)}  {scan.name}", flush=True)
            if any(any(offset) for offset in common["offsets"]):
                preview, _ = roll_io.read_analysis(scan, config["analysis"]["downsample"])
                measurement = roll_core.refine_neutrals(preview, measurement, common, config)
                del preview
            params = roll_core.fit_frame(measurement, common, config)
            if params["group"] == "indoor":
                params["warm_keep"] = config["curve"]["warm_keep"]
                for _, field, keep in WARM_ALTERNATIVES:
                    variant = config | {"curve": config["curve"] | {"warm_keep": keep}}
                    params[field] = roll_core.fit_frame(measurement, common, variant)["curves"]
            params["source"] = scan.name
            target = stage / (scan.stem + ".tif")
            roll_io.render_tiff(scan, target, lambda edge: roll_core.make_renderer(params, edge, config))
            (stage / (scan.stem + ".json")).write_text(
                json.dumps(params, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            if negpy:
                target.with_suffix(".negpy").write_text(negpy_preset, encoding="utf-8")
            frames.append((scan, target))
        print("生成对比预览", flush=True)
        write_compare(stage, roll.name, frames, config)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return _publish_roll(stage, output)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m filmdiag run", description="整卷正像扫描校正")
    parser.add_argument("roll", type=Path, metavar="卷文件夹", help="直接含扫描图，或含「原图」子目录")
    parser.add_argument("--group", action="extend", nargs="+", default=[], metavar="帧号=组",
                        help="手动指定日光、室内或夜景，例如 --group 1=室内")
    parser.add_argument("--negpy", action="store_true", help="同时为每张 TIFF 写入 NegPy 正像中性预设")
    args = parser.parse_args(argv)
    try:
        page = run_roll(args.roll, args.group, negpy=args.negpy)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"filmdiag run: {exc}\n")
    print(page)
