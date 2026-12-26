"""Command line: converts Substance 3D Painter projects to TextureCraft projects."""

import argparse
import sys
import time
from pathlib import Path

import spp2tcraft
import spp_offline


def convert(spp, output, with_painter):
    if not with_painter:
        return spp_offline.convert_file(spp, output)
    with spp2tcraft.opened_copy(spp) as folder:
        return spp2tcraft.convert_opened(folder, spp2tcraft.read_project(folder), spp.stem, output)


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="+", type=Path, metavar="project.spp")
    parser.add_argument("-o", "--output", type=Path, help="output folder (default: beside each project)")
    parser.add_argument("--with-painter", nargs="?", type=Path, const=spp2tcraft.PAINTER, metavar="PATH", help="let Painter compute the layers; PATH is its program")
    args = parser.parse_args()

    failed = 0
    process = None
    try:
        if args.with_painter:
            process = spp2tcraft.start_painter(args.with_painter)
        for spp in args.projects:
            output = (args.output or spp.parent) / f"{spp.stem}.tcraft"
            print(spp.name, flush=True)
            started = time.monotonic()
            try:
                warnings = convert(spp, output, args.with_painter).warnings
            except Exception as error:  # one broken project must not stop the others
                failed += 1
                print(f"FAILED: {type(error).__name__}: {error}", file=sys.stderr)
                continue
            for warning in warnings:
                print(f"Warning: {warning}")
            print(f"Done in {time.monotonic() - started:.0f} s: {output}")
    except spp2tcraft.ConversionError as error:
        sys.exit(f"Error: {error}")
    finally:
        if process:
            process.terminate()
            process.wait()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
