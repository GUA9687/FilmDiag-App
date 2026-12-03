"""Launch the desktop editor or process a roll from the command line."""

import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["run"]:
        from .roll_cli import main as run
        return run(args[1:])
    if args[:1] in (["-h"], ["--help"]):
        print("python -m filmdiag gui [卷文件夹]\npython -m filmdiag run <卷文件夹> [--negpy] [--group 帧号=组 ...]")
        return 0
    from .gui import main as gui
    return gui(args[1:] if args[:1] == ["gui"] else args)


if __name__ == "__main__":
    sys.exit(main())
