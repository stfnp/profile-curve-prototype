#!/usr/bin/env python3
"""
crashlog.py -- turn a crash into something a tester can send back.

Frozen with console=False there is no stderr to print to: an unhandled
exception closes the window and leaves nothing behind, so the only report you
get is "it vanished". This writes the traceback to a file and says where.

The file goes next to the executable, because that is the one place a tester
can find without being talked through it. If that folder cannot be written to
-- unpacked somewhere read-only -- it falls back to the temp directory, and
the message box says which one it used either way.

An exception raised inside a Qt slot does reach sys.excepthook and does NOT
bring the event loop down, so the editor usually survives one. That is worth
having: a solver corner that throws should not cost the tester their profile.
But it means a fault on something repetitive, a paint event say, would throw
on every frame, so after a few reports the dialog stops appearing and the
file just keeps growing.

One limit, measured rather than assumed: the message box only holds the
screen once the event loop is running. A fault BEFORE that -- while the
window is still being built -- writes its file as usual, but the box flashes
and goes, because a modal dialog outside a running loop returns at once. That
case needs no dialog to be noticed: the application simply never opened, and
the file is sitting next to it to be sent.
"""

import datetime
import sys
import tempfile
import traceback
from pathlib import Path

LOG_NAME = "ProfileEditor-crash.txt"
MAX_DIALOGS = 3           # after this it keeps logging, quietly

_shown = 0
_inside = False           # a crash reporter that crashes helps nobody


def home():
    """The folder the application was started from."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


def write(text):
    """Append a report somewhere writable; returns where, or None."""
    for folder in (home(), Path(tempfile.gettempdir())):
        try:
            path = Path(folder) / LOG_NAME
            with open(path, "a", encoding="utf-8") as out:
                out.write(text)
            return path
        except OSError:
            continue
    return None


def describe(kind, value, tb):
    """The whole report, header and traceback, as one string."""
    when = datetime.datetime.now().isoformat(timespec="seconds")
    how = "frozen" if getattr(sys, "frozen", False) else "from source"
    return (f"\n{'=' * 72}\n"
            f"{when}   {how}   python {sys.version.split()[0]}   {sys.platform}\n"
            f"{'=' * 72}\n"
            + "".join(traceback.format_exception(kind, value, tb)))


def _dialog(kind, value, path):
    """Say so, if there is still a Qt application to say it with."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    if QApplication.instance() is None:
        return
    box = QMessageBox()
    box.setIcon(QMessageBox.Critical)
    box.setWindowTitle("Profile editor -- something went wrong")
    box.setText(f"The editor hit a problem it did not expect.\n\n"
                f"{kind.__name__}: {value}")
    box.setInformativeText(
        f"A report was saved to:\n{path}\n\nPlease send that file along with "
        "what you were doing at the time.\n\nThe editor will try to carry on, "
        "but save anything you care about."
        if path is not None else
        "No report could be written to disk.")
    box.exec()


def install(show=_dialog):
    """Make unhandled exceptions leave a trace. Call once, before the app runs.

    `show` is injectable so a test can see what the user would be told
    without a modal dialog blocking it.
    """
    previous = sys.excepthook

    def hook(kind, value, tb):
        global _shown, _inside
        if issubclass(kind, KeyboardInterrupt):
            previous(kind, value, tb)
            return
        if _inside:                       # thrown while reporting a throw
            previous(kind, value, tb)
            return
        _inside = True
        try:
            path = write(describe(kind, value, tb))
            previous(kind, value, tb)     # and to stderr, where there is one
            if _shown < MAX_DIALOGS:
                _shown += 1
                try:
                    show(kind, value, path)
                except Exception:
                    pass
        finally:
            _inside = False

    sys.excepthook = hook
    return hook
