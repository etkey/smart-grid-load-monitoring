"""Render every tab of the desktop app off-screen and save screenshots (used in the report)."""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(__file__))
from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QApplication
import main as appmod

QLocale.setDefault(QLocale.c())
app = QApplication(sys.argv)
win = appmod.MainWindow(); win.resize(1400, 900); win.show()
out = appmod.c.OUT / "app_screenshots"; out.mkdir(exist_ok=True)
for i in range(win.tabs.count()):
    win.tabs.setCurrentIndex(i); app.processEvents()
    name = f"{i + 1:02d}_" + win.tabs.tabText(i).lower().replace(" ", "_").replace("-", "_")
    win.grab().save(str(out / f"{name}.png"))
    print("saved", name)
