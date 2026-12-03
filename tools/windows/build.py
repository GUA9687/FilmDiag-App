"""Build the Windows x64 folder and portable ZIP with the current interpreter."""

import argparse
from importlib.metadata import distribution
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import pefile


ROOT = Path(__file__).resolve().parents[2]


def native_binaries(directory):
    """Find tiffcp's exact dependency chain within the same libtiff build."""
    found = {}
    pending = ["tiffcp.exe", "lcms2.dll"]
    while pending:
        name = pending.pop()
        if name.lower() in found:
            continue
        binary = directory / name
        if not binary.is_file():
            raise SystemExit(f"Missing native dependency: {binary}")
        found[name.lower()] = binary
        with pefile.PE(str(binary), fast_load=True) as pe:
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
            for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", ()):
                dependency = entry.dll.decode("ascii")
                # Exclude Win32 system libraries. DLLs shared with the helper
                # must be next to it even if Python bundles another version.
                if not dependency.lower().startswith("api-ms-win-") and (directory / dependency).is_file():
                    pending.append(dependency)
    return list(found.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path,
                        help="Directory containing x64 libtiff tiffcp.exe, lcms2.dll and codec DLLs")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Build this package on Windows x64")
    tiffcp = shutil.which("tiffcp")
    native = args.native_dir or (Path(tiffcp).parent if tiffcp else None)
    if native is None:
        parser.error("Pass --native-dir, or add the libtiff binary directory to PATH")
    libraries = native_binaries(native.resolve())
    dist = ROOT / "dist"
    work = ROOT / "build" / "windows"
    work.mkdir(parents=True, exist_ok=True)
    # Pillow can import Tk for Image.show(); the desktop editor uses Qt exclusively.
    flags = ["--exclude-module", "tkinter", "--exclude-module", "_tkinter"]
    for path in libraries:
        flags.extend(["--add-data", f"{path};Library/bin"])
    # skimage imports these names through its lazy API and reads __init__.pyi
    # at runtime. Keep this explicit so the bundle is independent of site-packages.
    flags += ["--hidden-import", "skimage.color.colorconv",
              "--hidden-import", "skimage.color.delta_e"]
    # scikit-image ships large test and example images; none are UI assets.
    import skimage
    skimage_root = Path(skimage.__file__).parent
    for stub in skimage_root.rglob("__init__.pyi"):
        relative = stub.parent.relative_to(skimage_root)
        flags.extend(["--add-data", f"{stub};{Path('skimage') / relative}"])
    for config in (ROOT / "filmdiag").glob("*.toml"):
        flags.extend(["--add-data", f"{config};filmdiag"])
    packages = ["PySide6_Essentials", "shiboken6", "numpy", "scipy",
                "scikit-image", "Pillow", "tifffile", "packaging", "lazy-loader", "PyInstaller"]
    if find_spec("typing_extensions") is not None:
        packages.append("typing_extensions")
    for package in packages:
        dist_info = distribution(package)
        for file in dist_info.files or ():
            if ".dist-info/" not in file.as_posix():
                continue
            if any(key in file.name.lower() for key in ("license", "copying", "notice")):
                flags.extend(["--add-data", f"{dist_info.locate_file(file)};licenses/{package}"])
    flags.extend(["--add-data", f"{ROOT / 'LICENSE'};licenses/FilmDiag"])
    # Python and Qt must load the newest VC runtime shipped with PySide.
    # A developer's global Conda or MinGW PATH can silently substitute an older DLL.
    import PySide6
    qt = Path(PySide6.__file__).parent
    for pattern in ("MSVCP140*.dll", "VCRUNTIME140*.dll"):
        for runtime in qt.glob(pattern):
            flags.extend(["--add-binary", f"{runtime};."])
    build_env = os.environ.copy()
    windows = Path(os.environ["SystemRoot"])
    build_env["PATH"] = os.pathsep.join(map(str, [qt, Path(sys.executable).parent,
                                                  Path(sys.base_prefix), windows / "System32", windows]))
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir",
                    "--windowed", "--name", "FilmDiag", "--paths", str(ROOT),
                    "--distpath", str(dist), "--workpath", str(work),
                    "--specpath", str(work), *flags, str(Path(__file__).with_name("launch.py"))],
                   cwd=ROOT, env=build_env, check=True)
    archive_distribution(dist)


def archive_distribution(dist):
    bundle = dist / "FilmDiag"
    shutil.copy2(Path(__file__).with_name("THIRD-PARTY.txt"), bundle)
    shutil.copy2(Path(sys.base_prefix) / "LICENSE.txt", bundle / "Python-LICENSE.txt")
    archive = dist / "FilmDiag-Windows-x64.zip"
    staged = archive.with_suffix(".zip.tmp")
    with ZipFile(staged, "w", ZIP_DEFLATED, compresslevel=5) as target:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                target.write(path, path.relative_to(dist))
    os.replace(staged, archive)
    print(archive)


if __name__ == "__main__":
    main()
