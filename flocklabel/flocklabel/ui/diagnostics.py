"""Log file, crash/exception capture and a freeze recorder.

Everything goes to one log file:
macOS ``~/Library/Logs/FlockLabel/flocklabel.log``, elsewhere ``~/.flocklabel/flocklabel.log``.

The freeze recorder: a timer on the main (window) thread checks in every
second. If it has not checked in for ``FREEZE_SECONDS``, Python's
``faulthandler`` writes the stack of every thread to the log, showing exactly
which line the window is stuck on. The app keeps running.
"""

from __future__ import annotations

import faulthandler
import logging
import platform
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QTimer

FREEZE_SECONDS = 10
log = logging.getLogger("flocklabel")
_log_file = None


def log_path() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "FlockLabel" / "flocklabel.log"
    return Path.home() / ".flocklabel" / "flocklabel.log"


def setup() -> Path:
    """Start logging, record uncaught exceptions and enable the freeze recorder."""
    global _log_file
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 5_000_000:          # keep the log small
        path.replace(path.with_suffix(".old.log"))
    logging.basicConfig(filename=str(path), level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    _log_file = open(path, "a", buffering=1)                         # noqa: SIM115 (kept open for faulthandler)
    faulthandler.enable(file=_log_file, all_threads=True)           # hard crashes
    from flocklabel import __version__
    log.info("---- FlockLabel %s started | Python %s | %s %s", __version__, platform.python_version(),
             platform.system(), platform.mac_ver()[0] or platform.release())
    try:
        import cv2
        import PySide6
        log.info("PySide6 %s | OpenCV %s", PySide6.__version__, cv2.__version__)
    except Exception:  # pragma: no cover
        pass

    def excepthook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("Uncaught exception\n%s", text)
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = excepthook
    return path


def start_freeze_recorder(parent) -> QTimer:
    """Must be called on the main thread after the QApplication exists."""
    def beat():
        if _log_file is not None:
            faulthandler.dump_traceback_later(FREEZE_SECONDS, repeat=False, file=_log_file, exit=False)

    timer = QTimer(parent)
    timer.timeout.connect(beat)
    timer.start(1000)
    beat()
    return timer
