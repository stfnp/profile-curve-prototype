# Profile editor

A prototype for designing bow limb profiles as a chain of constrained
segments. The solver marches along the chain working out the shape that
satisfies them.

A segment has three unknowns -- a length and a curvature at each end -- and
its **type is whatever supplies the ones you do not**. Say one thing about it
and the other two have to come from somewhere, so it is a straight **line**.
Say two and one is left over, so the curvature is constant: an **arc**. Say
three and nothing is left, so the curvature is free to vary: a **spiral**.

So the type is not a separate choice. There is one "+ segment" action, and
adding or removing a constraint is what moves a segment between the three.
The type is shown in the table and the panel so you can see what you have.
Adding says more about a shape that already exists, so it never moves;
removing frees something up, so it can.

Constraints are written as `quantity = value [reference]`, where the
reference is always an earlier node by index -- node 0 being the datum the
whole profile hangs off, and node *i* being where segment *i* begins. Because
an index is a position rather than an identity, inserting and deleting
renumber the stored ones.

Deleting a segment merges its two nodes into one -- the node it ended at
goes, the node it began at stays -- so every reference above that point drops
by one, and the merge is just the first step of the same shift. Values are
left alone, which keeps the relationship a constraint states even though the
shape moves.

Adding a segment in the middle is done by **splitting** one, which is the
only form of it that always works. Inserting asks a chain to absorb a segment
it was not built around and usually it cannot; a split asks nothing, because
both halves are handed the geometry the solver has just worked out. The two
halves divide the original's constraints by which end they talk about -- the
second half ends where the original ended, so what it says about that end is
carried across word for word, while the first half keeps the start-side
intent and has the rest measured off the curve. The cut is G2, so a join
survives on both sides of it. Afterwards the profile is checked against where
it was and the split is refused if anything moved.

The editor draws every constraint on the canvas the way a technical drawing
would, and most of them can be dragged.

Where a segment carries three plain numbers -- a spiral, usually -- the end
of it has two gestures rather than one. A point in the plane asks for two
numbers and leaves the third over; spent on an arbitrary constraint it goes
into the direction the curve leaves by, which then swings about as the node
is dragged and takes the whole downstream profile with it. So the third is
spent on holding that direction instead: dragging the node moves it and
nothing pivots. Turning it is a gesture of its own, on a small lever at the
node, which holds the node still and moves the direction -- the same three
numbers divided the other way.

| file | what it holds |
| --- | --- |
| `profile.py` | the solver: one segment at a time, in (L, dtheta, A) |
| `constraints.py` | the declarative layer, and `measure()` |
| `shaping.py` | the inverse: moving a point on the curve by changing values |
| `model.py` | the document — edits, transactional commits, undo/redo |
| `dimensions.py` | the drawing-style annotations on the canvas |
| `inspector.py` | the per-segment constraint form |
| `editor.py` | the Qt shell, and the entry point |
| `crashlog.py` | turns a crash into a file a tester can send back |

## Running it

Needs Python 3 with **numpy**, **scipy** and **PySide6**:

```
pip install PySide6-Essentials numpy scipy
python editor.py
```

It opens on an empty canvas. Two flags: `--demo` loads a small profile that
covers all three segment types and every quantity there is, and `--shot
out.png` renders once and exits, which is handy for screenshots.

Install `PySide6-Essentials` rather than the full `PySide6`: the editor only
uses QtCore, QtGui and QtWidgets, and the full package adds Qt WebEngine —
over 200 MB that never gets loaded.

## Building a Windows bundle

For handing to someone who does not have Python. Build in a **clean virtual
environment**, not in a working one: PyInstaller ships whatever it can reach,
so anything installed for something else ends up in the bundle.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install PySide6-Essentials numpy scipy pyinstaller
.venv\Scripts\pyinstaller.exe --noconfirm --clean ProfileEditor.spec
```

The result is `dist/ProfileEditor/` — an executable with one `_internal`
folder beside it. Zip the whole folder; that is what a tester unpacks and
runs. Roughly 200 MB unpacked, 80 MB zipped, and it opens in about three
seconds. Most of the weight is scipy and Qt.

`ProfileEditor.spec` is the build description, and the comments in it explain
the choices — one folder rather than one file, no UPX, and the short list of
excluded modules.

### Why a folder and not a single .exe

PyInstaller can pack the whole thing into one file instead, which is a nicer
thing to send — one attachment, nothing to unpack. It was tried and dropped.
Same code, both launching and rendering a profile, three runs each:

| | folder | single file |
| --- | --- | --- |
| startup | 2.7 – 3.5 s | 8.3 – 13.3 s |
| to send | 80 MB zipped | 79 MB as-is |

The difference is structural rather than fixable: a one-file build is an
archive with a launcher on the front, so every run unpacks all 200 MB into a
temporary directory before the editor can begin. The folder did that once, on
disk, for good. The one-file runs also got steadily slower as the unpacking
piled up, and a one-file build that is killed rather than closed leaves its
unpacked directory behind in `%TEMP%`.

It is also the shape antivirus scanners like least: a small executable that
writes a pile of DLLs into `%TEMP%` and runs them is what a dropper does too.

### Before giving it to anyone

- **It is not signed.** Windows SmartScreen will warn about an unrecognised
  application, and PyInstaller's launcher is a known antivirus false
  positive. Signing it is the fix; nothing else really is.
- **Crashes leave a file.** An unhandled exception writes
  `ProfileEditor-crash.txt` next to the executable and tells the user so.
  That file is what to ask for when something goes wrong. It lands beside
  the real executable in both builds, not inside the single-file build's
  temporary unpack directory. If that folder cannot be written to, it falls
  back to the temp directory and says which it used.
- **A fault during use does not close the editor.** It reports and carries
  on, so a solver corner that throws does not cost the tester their work.
  After a few reports the dialog stops appearing and it just keeps writing
  to the file, so a fault on every repaint cannot bury them in message
  boxes.
