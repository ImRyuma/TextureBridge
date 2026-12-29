"""TextureBridge, the desktop app over spp2tcraft and sbsar2tc: shows what becomes of each part, lets you choose, converts."""

import ctypes
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
from pathlib import Path

import imagecodecs
import numpy as np
import webview
from webview.dom import DOMEventHandler

import sbsar2tc
import spp2tcraft
import spp_offline
import spp_presets

IS_WINDOWS = sys.platform == "win32"
# pywebview has no Windows engine for native ARM programs
IS_QT = not IS_WINDOWS or sysconfig.get_platform() == "win-arm64"
TEXTURECRAFT = r"C:\Program Files\TextureCraft\texturecraft.exe" if IS_WINDOWS else "texturecraft"
LIBRARY = Path.home() / "Documents" / "TextureCraft" / "library"  # where TextureCraft's shelf looks
PRESETS = {".sppr": "brush", ".spsm": "layers"}  # of Painter, which are read without it
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
SETTINGS = Path(os.environ["APPDATA"] if IS_WINDOWS else os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "TextureBridge" / "settings.json"


def free_path(path):
    """`path`, or the first "name (2)" that does not exist: nothing is ever overwritten."""
    number, free = 2, path
    while free.exists():
        free = path.with_name(f"{path.stem} ({number}){path.suffix}")
        number += 1
    return free


def answered(method):
    """Give the page {"error": ...} instead of an exception, and run one Painter job at a time."""

    def call(self, *args):
        with self._lock:
            self._cancelled = False
            try:
                return method(self, *args)
            except Exception as error:  # shown to the user, whatever it is
                self._close_project()
                return {"error": "CANCELLED" if self._cancelled else str(error) or type(error).__name__}

    return call


class Api:
    """What the page can call. Names with an underscore are hidden from it."""

    def __init__(self):
        self._lock = threading.Lock()
        self._closed = False
        self._window = self._painter = self._opened = self._folder = self._source = None
        self._graphs = []
        self._cancelled = False

    def _tell(self, function, *args):
        if not self._closed:  # with Qt, a call to a closed window never returns
            self._window.evaluate_js(f"{function}({', '.join(map(json.dumps, args))})")

    def _close_project(self):
        opened, self._opened, self._source = self._opened, None, None
        if opened:
            try:
                opened.__exit__(None, None, None)
            except Exception:  # Painter was closed by hand: there is nothing left to close
                pass

    def _settings(self, **changes):
        settings = json.loads(SETTINGS.read_text("utf-8")) if SETTINGS.exists() else {}
        if changes:
            settings |= changes
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps(settings), "utf-8")
        return settings

    def _painter_path(self):
        """Where Painter is; asks for it, once, when it is not in its usual folder."""
        for path in (Path(self._settings().get("painter", "")), spp2tcraft.PAINTER):
            if path.is_file():
                return path
        self._tell("step", "LOCATE")
        chosen = (self._window.create_file_dialog(webview.FileDialog.OPEN) or [None])[0]
        if chosen and "Painter" in Path(chosen).name:
            self._settings(painter=chosen)
            return Path(chosen)
        return spp2tcraft.PAINTER

    def _open(self, manager, source):
        self._close_project()
        if not spp2tcraft.painter_answers() or not self._painter:
            self._tell("step", "PAINTER")
            self._painter = spp2tcraft.start_painter(self._painter_path()) or self._painter
        self._tell("step", "OPENING")
        self._folder = manager.__enter__()
        self._opened, self._source = manager, source

    @answered
    def open(self, name):
        path = Path(name)
        if path.suffix.lower() == ".spp":
            self._tell("step", "READING")
            project, found = spp_offline.read_file(path), path.stat()
            about = {**project[0]["versions"], "modified": found.st_mtime * 1000, "size": found.st_size, "isDirectx": project[0]["is_directx"], "hasTiles": bool(project[0]["uv_tiles"])}
            return {"kind": "project", "name": path.stem, "folder": str(path.parent), "about": about, "sets": spp2tcraft.forecast(project)}
        if path.suffix.lower() == ".sbsar":
            if self._source != "plane" or not spp2tcraft.painter_answers():
                self._open(sbsar2tc.opened_plane(), "plane")
            self._tell("step", "READING")
            self._graphs = sbsar2tc.inspect(self._folder, path)
            return {"kind": "substance", "name": path.stem, "folder": str(LIBRARY), "graphs": self._graphs}
        if path.suffix.lower() in PRESETS:
            self._graphs = [{"name": path.stem, "source": str(path), "kind": PRESETS[path.suffix.lower()], "target": "tcmat", "inputs": [], "presets": [], "parameters": [], "twin": None}]
            return {"kind": "substance", "name": path.stem, "folder": str(LIBRARY), "graphs": self._graphs}
        raise spp2tcraft.ConversionError("UNKNOWN_FILE")

    @answered
    def convert_project(self, source, options):
        path = Path(source)
        if options["painter"]:
            # A conversion hides layers and effects of the copy, so each one starts from a fresh copy
            self._open(spp2tcraft.opened_copy(path), path)
            project = spp2tcraft.read_project(self._folder)
        done = 0

        def progress(line):
            nonlocal done
            if self._cancelled:
                raise spp2tcraft.ConversionError("CANCELLED")
            self._tell("progress", done, line.strip())
            done += line.startswith("  ")

        choices = spp2tcraft.Choices(
            texture_sets=set(options["sets"]),
            skipped_layers={int(uid) for uid in options["skipped"]},
            frozen={int(uid) for uid in options["frozen"]},
            mesh_maps=options["meshMaps"],
            mesh_map_size=int(options["meshMapSize"]),
        )
        output = free_path(Path(options["folder"]) / f"{path.stem}.tcraft")
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        if options["painter"]:
            converter = spp2tcraft.convert_opened(self._folder, project, path.stem, output, choices, progress)
        else:
            converter = spp_offline.convert_file(path, output, choices, progress)
        return {
            "output": str(output),
            "warnings": converter.warnings,
            "results": {str(uid): result for uid, result in converter.results.items()},
            "seconds": round(time.monotonic() - started),
        }

    @answered
    def preset(self, index, preset):
        return sbsar2tc.call(self._folder, f"tool.preset_parameters({self._graphs[index]['id']!r}, {preset!r})")

    @answered
    def convert_graph(self, index, values, preset, size, folder):
        graph = self._graphs[index]
        output = free_path(Path(folder) / f"{graph['name']}.{'tcmat' if graph['target'] == 'tcmat' else 'tcmask'}")
        output.parent.mkdir(parents=True, exist_ok=True)
        if graph["kind"] in PRESETS.values():
            source = Path(graph["source"])
            try:
                if graph["kind"] == "layers":
                    return {"output": str(output), "warnings": spp_presets.convert_material(source, output, int(size))}
                loose = LIBRARY.parent / "brushes" if output.parent == LIBRARY else output.parent / f"{source.stem} brushes"
                return {"output": str(output), "warnings": spp_presets.convert_brushes(source, output, loose)}
            except spp2tcraft.ConversionError as error:
                return {"error": str(error)}
        try:
            sbsar2tc.convert(self._folder, graph, values, preset or None, int(size), output)
        except spp2tcraft.ConversionError as error:  # an answer about this graph, the archive stays open
            return {"error": str(error)}
        return {"output": str(output)}

    def languages(self):
        strings = {path.stem: json.loads(path.read_text("utf-8")) for path in sorted((HERE / "lang").glob("*.json"))}
        return {"all": strings, "saved": self._settings().get("language")}

    def save_language(self, code):
        self._settings(language=code)

    def page_ready(self):
        if sys.argv[1:] == ["--self-test"]:  # for the builds: the window, the page and the libraries work
            pixels = np.zeros((16, 16, 3), np.uint8)
            for codec in ("png", "jpeg", "jpeg2k", "lz4"):  # those of the project files
                getattr(imagecodecs, f"{codec}_decode")(getattr(imagecodecs, f"{codec}_encode")(pixels))
            page = self._window.evaluate_js("document.getElementById('choose').textContent + ' | ' + navigator.userAgent")
            Path("self-test.txt").write_text(f"{sysconfig.get_platform()} | {page}\n", "utf-8")
            self._window.destroy()
        elif len(sys.argv) > 1:
            self._tell("openFile", os.path.abspath(sys.argv[1]))

    def cancel(self):
        self._cancelled = True
        if self._painter:  # it can take minutes to compute one map, and does not listen meanwhile
            self._painter.terminate()
            self._painter.wait()

    def choose_file(self):
        types = ("Substance (*.spp;*.sbsar;*.spsm;*.sppr)",)
        return (self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=types) or [None])[0]

    def choose_folder(self, current):
        return (self._window.create_file_dialog(webview.FileDialog.FOLDER, directory=current) or [None])[0]

    def reveal(self, path):
        if IS_WINDOWS:
            subprocess.Popen(f'explorer /select,"{path}"')
        else:
            subprocess.Popen(["xdg-open", str(Path(path).parent)])

    def open_in_texturecraft(self, path):
        program = shutil.which(TEXTURECRAFT)
        if program:
            subprocess.Popen([program, path])
        else:
            self.reveal(path)

    def _dropped(self, event):
        files = event["dataTransfer"]["files"]
        if files and files[0].get("pywebviewFullPath"):
            path = files[0]["pywebviewFullPath"]
            self._tell("openFile", path.lstrip("/") if IS_QT and IS_WINDOWS else path)  # Qt gives /C:/...

    def _quit(self):
        self._closed = True
        self.cancel()
        if self._lock.acquire(timeout=30):  # lets a cancelled conversion delete its unfinished file
            self._close_project()


def style_title_bar(window):
    """Give the Windows title bar the colors of the page, whose own header already shows the name."""
    for attribute, color in ((35, 0x171512), (36, 0x171512), (34, 0x332D2A)):  # caption, its text, border, as 0xBBGGRR; Windows 11 only
        ctypes.windll.dwmapi.DwmSetWindowAttribute(window.native.Handle.ToInt32(), attribute, ctypes.byref(ctypes.c_int(color)), 4)


def main():
    if IS_WINDOWS:  # else the taskbar shows Python when the app runs from source
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ImRyuma.TextureBridge")
    api = Api()
    window = webview.create_window("TextureBridge", str(HERE / "ui.html"), js_api=api, width=1280, height=820, min_size=(980, 620), background_color="#0d0f11")
    api._window = window

    def loaded():
        window.dom.document.events.dragover += DOMEventHandler(lambda _: None, prevent_default=True)
        window.dom.document.events.drop += DOMEventHandler(api._dropped, prevent_default=True)

    window.events.loaded += loaded
    if IS_WINDOWS and not IS_QT:
        window.events.before_show += lambda: style_title_bar(window)
    webview.start(gui="qt" if IS_QT else None, icon=str(HERE / "app.ico"))
    api._quit()
    os._exit(0)  # with Qt, a call from the page that was still running would keep the program alive


if __name__ == "__main__":
    multiprocessing.freeze_support()  # the program is started again for each process of spp_apart.py
    main()
