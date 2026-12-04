# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller's description of the standalone `autogpt-shim`: one folder
that holds the shim, the packages it needs and a Python to run them.

scripts/build_standalone.py runs this, in an environment that holds what
goes into the build and nothing else (requirements.txt beside this file).

On Windows the folder holds a second program, `autogpt-tray`: the tray
program (autogpt_local_executor/tray). It is a windowed one, which Windows
gives no console, where `autogpt-shim` is a console program: one file
can't be both. They share everything else in the folder. The other builds
have no tray program, since their OS has no tray written yet, and a
program that only said so would be one more thing in the download to
wonder about.
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

HERE = Path(SPECPATH)  # noqa: F821  (PyInstaller gives a spec its folder)
ON_LINUX = sys.platform.startswith("linux")
ON_MACOS = sys.platform == "darwin"
ON_WINDOWS = sys.platform == "win32"

# Symbol tables are no use to a release, and are a third of the folder.
# Not on Windows, which has no `strip`.
STRIP = not ON_WINDOWS

# What the analysis can't see the need for. The consent dialog and the look
# for a keychain are scripts kept as text (packaged.SCRIPTS), and keyring
# finds its backends by their entry points.
hidden = [
    "tkinter",
    "tkinter.messagebox",
    "keyring.backends.chainer",
    "keyring.backends.fail",
    "keyring.backends.null",
]
if ON_LINUX:
    hidden += ["keyring.backends.SecretService", "keyring.backends.libsecret", "secretstorage"]
if ON_MACOS:
    # The frameworks computer use, recording and `doctor` call
    # (requirements.in).
    hidden += ["keyring.backends.macOS", "AppKit", "ApplicationServices", "Quartz"]
if ON_WINDOWS:
    hidden += ["keyring.backends.Windows", "win32ctypes.core"]
    # Velopack's package, which the installed app loads by name and only
    # where Setup installed it (tray/setup.py), and the compiled module
    # inside it.
    hidden += ["velopack", "velopack.velopack"]

# Tcl and Tk, for the consent dialog. The Python uv downloads keeps them as
# libraries of their own beside it, which `_tkinter` names without saying
# where they are, so PyInstaller's search for what a file links to doesn't
# find them. (On Windows they sit beside `_tkinter`, where it does.)
tcl_and_tk = []
if not ON_WINDOWS:
    pattern = "libtcl*.dylib" if ON_MACOS else "libtcl*.so*"
    tcl_and_tk = [(str(found), ".") for found in sorted(Path(sys.base_prefix, "lib").glob(pattern))]


def analysed(script):
    """What the program that runs `script` is made of."""
    return Analysis(  # noqa: F821
        [str(HERE / script)],
        pathex=[],
        binaries=tcl_and_tk,
        # The autostart templates and the tray's icons, and the metadata the
        # shim reads its version and keyring its backends from.
        datas=(
            collect_data_files("autogpt_local_executor")
            + copy_metadata("autogpt-local-executor")
            + copy_metadata("keyring")
        ),
        hiddenimports=hidden,
        hookspath=[],
        hooksconfig={},
        runtime_hooks=[],
        # Build tools, which the environment holds for PyInstaller and cffi's
        # build-time modules name. Nothing imports them when the shim runs. Nor
        # cua-driver's Python package, which the build's environment doesn't
        # hold to begin with: the shim runs the driver's program, which
        # scripts/build_standalone.py copies in after this (add_driver), and
        # never loads the library the package wraps.
        excludes=["setuptools", "pkg_resources", "_distutils_hack", "pip", "wheel", "cua_driver"],
        noarchive=False,
        optimize=0,
    )


analysis = analysed("entry.py")

if ON_LINUX:
    # Only what the build's own environment holds goes in. PyInstaller also
    # collects the libraries those files link to from the machine it runs
    # on (libgcc_s), built for that machine's C library: on a computer with
    # an older one the copy wouldn't load, where the computer's own does.
    inside = tuple(
        os.path.realpath(prefix) + os.sep for prefix in {sys.prefix, sys.base_prefix}
    )
    kept = []
    for destination, source, kind in analysis.binaries:
        if os.path.realpath(source).startswith(inside):
            kept.append((destination, source, kind))
        else:
            print(f"autogpt-shim.spec: leaving out {source}; the computer's own is used")
    analysis.binaries = kept

archive = PYZ(analysis.pure)  # noqa: F821

executable = EXE(  # noqa: F821
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="autogpt-shim",
    debug=False,
    bootloader_ignore_signals=False,
    strip=STRIP,
    # No UPX: a packed program is what antivirus engines flag first.
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    # This machine's architecture. Naming it makes PyInstaller keep only
    # that half of a macOS file built for both.
    target_arch=os.environ.get("AUTOGPT_SHIM_MACOS_ARCH") or None,
    # macOS: signed ad hoc, which an Apple Silicon Mac needs to run it at
    # all. A Developer ID signature is a later step (docs/RELEASE_RUNBOOK.md).
    codesign_identity=None,
    entitlements_file=None,
)

programs, files = [executable], [analysis.binaries, analysis.datas]
if ON_WINDOWS:
    tray = analysed("tray_entry.py")
    programs.append(
        EXE(  # noqa: F821
            PYZ(tray.pure),  # noqa: F821
            tray.scripts,
            [],
            exclude_binaries=True,
            name="autogpt-tray",
            debug=False,
            bootloader_ignore_signals=False,
            strip=STRIP,
            upx=False,
            # Windowed: no console of its own, however it is started.
            console=False,
            disable_windowed_traceback=False,
            # What Explorer and Task Manager show for the file: the tray's
            # own picture for a connection that is up.
            icon=str(HERE.parent.parent / "autogpt_local_executor" / "tray" / "icons" / "connected.ico"),
        )
    )
    files += [tray.binaries, tray.datas]

COLLECT(  # noqa: F821
    *programs,
    *files,
    strip=STRIP,
    upx=False,
    name="autogpt-shim",
)
