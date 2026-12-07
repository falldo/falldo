# Build from the repository root with PyInstaller in the receiver environment.
from importlib.metadata import distribution
from pathlib import Path
from PyInstaller.utils.hooks import collect_all
import sys

viewer = Path(SPECPATH)
assets = [(str(file), "pc-viewer") for pattern in ("*.js", "*.html", "*.css", "*.json")
          for file in viewer.glob(pattern)]
assets.extend([(str(viewer / "vendor"), "pc-viewer/vendor"),
               (str(viewer / "THIRD_PARTY.md"), "licenses"),
               (str(viewer.parent / "LICENSE"), "licenses/project"),
               (str(Path(sys.base_prefix) / "LICENSE.txt"), "licenses/python")])
for name in ("numpy", "pillow", "pyinstaller", "pywebview", "pythonnet", "clr_loader", "bottle", "proxy_tools", "cffi", "pycparser", "typing_extensions"):
    dist = distribution(name)
    for item in dist.files or ():
        if any(word in item.name.lower() for word in ("license", "copying", "notice")):
            assets.append((str(dist.locate_file(item)), "licenses/" + name + "/" + str(item.parent)))

web_data, web_binaries, web_imports = collect_all("webview")
analysis = Analysis([str(viewer / "desktop.py")], pathex=[str(viewer), str(viewer.parent / "tools")],
                    datas=assets + web_data, binaries=web_binaries, hiddenimports=web_imports,
                    excludes=["tkinter", "pytest", "matplotlib", "scipy", "torch", "open3d"])
exe = EXE(PYZ(analysis.pure), analysis.scripts, analysis.binaries, analysis.datas, [],
          name="RoomScan", console=False, upx=False)
