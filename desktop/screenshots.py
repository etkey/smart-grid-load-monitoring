"""Render every tab of the desktop app off-screen and save screenshots (used in the report).

Report recipe: logical window 1150 x 720 at 2x scale (2300 x 1440 px), no plot toolbars, so the text is
still readable when a screenshot is printed 15 cm wide.
Usage: python desktop/screenshots.py [output_folder]
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "2")
os.environ["SG_SCREENSHOT"] = "1"
sys.path.insert(0, os.path.dirname(__file__))
import main as appmod  # noqa: E402

app = appmod.make_app()
win = appmod.MainWindow(); win.resize(1150, 720); win.statusBar().hide(); win.show()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else appmod.c.OUT / "app_screenshots"
out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    win.export(tmp)                     # so that the Export tab shows a real list of saved files
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i); app.processEvents()
        name = f"{i + 1:02d}_" + win.tabs.tabText(i).lower().replace(" ", "_").replace("-", "_")
        win.grab().save(str(out / f"{name}.png"))
        print("saved", out / f"{name}.png")
