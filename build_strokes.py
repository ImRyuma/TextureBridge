"""Builds strokes.c, patterns.c and pixels.c, the fast versions of the slow parts of spp_brush.py, spp_fxmap.py and spp_graph.py: strokes.dll or strokes.so beside them. Needs a C compiler:
Visual Studio (its Build Tools are enough) on Windows, cc elsewhere."""
import os
import platform
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    sources = [str(HERE / name) for name in ("strokes.c", "patterns.c", "pixels.c", "gpu.c")]
    if os.name != "nt":
        target = HERE / "strokes.so"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-ffp-contract=off", "-fvisibility=hidden", "-shared", "-fPIC", *sources, "-o", str(target), "-lm"], check=True)
        return target
    target = HERE / "strokes.dll"
    finder = Path(os.environ["ProgramFiles(x86)"], "Microsoft Visual Studio", "Installer", "vswhere.exe")
    studio = subprocess.run([str(finder), "-latest", "-products", "*", "-property", "installationPath"], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
    machine = "arm64" if platform.machine().upper() == "ARM64" else "x64"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        script = Path(folder, "build.bat")
        script.write_text(f'@call "{studio}\\VC\\Auxiliary\\Build\\vcvarsall.bat" {machine} >nul\n@cl /nologo /std:c11 /O2 /fp:precise /W3 /MT /LD {" ".join(f'"{source}"' for source in sources)} /Fe"{target}" /link /noimplib /noexp\n', "utf-8")
        subprocess.run(["cmd", "/c", str(script)], check=True, cwd=folder)
    return target


if __name__ == "__main__":
    print(build())
