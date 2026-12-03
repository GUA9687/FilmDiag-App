"""Windows GUI entry point for the onedir distribution."""

import os
from pathlib import Path
import sys

# tiffcp loads the matching codec DLLs from its own directory. _lcms also
# looks here via sys.prefix, which PyInstaller points at _internal.
native = Path(sys._MEIPASS) / "Library" / "bin"
os.environ["PATH"] = str(native) + os.pathsep + os.environ.get("PATH", "")

from filmdiag.gui import main

if __name__ == "__main__":
    sys.exit(main())
