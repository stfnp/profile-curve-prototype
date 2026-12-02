# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build for the profile editor.

    .venv/Scripts/pyinstaller.exe ProfileEditor.spec

One FOLDER, not one file. A one-file build unpacks itself into a temporary
directory on every launch, which with Qt, numpy and scipy inside costs several
seconds each time and is a well-known source of antivirus false positives. The
folder starts straight away, can be patched a file at a time between rounds of
testing, and you can see what actually went in.

Build it in the clean .venv next to this file, not in a working environment.
PyInstaller ships whatever it can reach, so a stray package installed for
something else ends up in the bundle. That venv has PySide6-ESSENTIALS rather
than the full PySide6, which is what keeps Qt WebEngine -- 200 MB that this
app never touches -- out of it.
"""

# Things nothing here imports. The list is short on purpose: PyInstaller only
# collects what it can reach from editor.py, so most of what is installed is
# excluded already by not being imported. These are the ones that get pulled
# in anyway, by a hook or by a stdlib module that imports them lazily.
EXCLUDES = [
    "tkinter",          # stdlib, and a whole GUI toolkit we do not use
    "matplotlib",       # gone from the source, but make sure it stays gone
    "PIL",
    "pandas",
    "pytest",
    "IPython",
    "PyQt5",            # another binding for the same Qt, sometimes probed for
    "PyQt6",
]

a = Analysis(
    ["editor.py"],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ProfileEditor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # UPX-packed binaries trip antivirus more than they save
    console=False,      # a windowed app: no console flashing up behind it
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ProfileEditor",
)
