"""Command line: converts Substance 3D Painter projects, smart materials and brushes to TextureCraft."""

import argparse
import sys
import time
from pathlib import Path

import spp2tcraft
import spp_offline
import spp_presets


def convert(spp, folder, with_painter):
    """(the file made of a project or of a preset, the warnings)"""
    folder.mkdir(parents=True, exist_ok=True)
    if spp.suffix.lower() == ".sppr":
        output = folder / f"{spp.stem}.tcmat"
        return output, spp_presets.convert_brushes(spp, output, folder / f"{spp.stem} brushes")
    if spp.suffix.lower() == ".spsm":
        output = folder / f"{spp.stem}.tcmat"
        return output, spp_presets.convert_material(spp, output)
    output = folder / f"{spp.stem}.tcraft"
    return output, convert_project(spp, output, with_painter).warnings


def convert_project(spp, output, with_painter):
    if not with_painter:
        return spp_offline.convert_file(spp, output)
    with spp2tcraft.opened_copy(spp) as folder:
        return spp2tcraft.convert_opened(folder, spp2tcraft.read_project(folder), spp.stem, output)


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="+", type=Path, metavar="file", help=".spp project, .spsm smart material or .sppr brush")
    parser.add_argument("-o", "--output", type=Path, help="output folder (default: beside each file)")
    parser.add_argument("--with-painter", nargs="?", type=Path, const=spp2tcraft.PAINTER, metavar="PATH", help="let Painter compute the layers; PATH is its program")
    args = parser.parse_args()

    failed = 0
    process = None
    try:
        if args.with_painter:
            process = spp2tcraft.start_painter(args.with_painter)
        for spp in args.projects:
            print(spp.name, flush=True)
            started = time.monotonic()
            try:
                output, warnings = convert(spp, args.output or spp.parent, args.with_painter)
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
