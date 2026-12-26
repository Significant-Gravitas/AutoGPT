#!/usr/bin/env python3
"""Prove the Windows Setup that scripts/pack_windows_setup.py made, on the
Windows machine that made it.

    python scripts/check_windows_setup.py dist/autogpt-shim-windows-x86_64.zip --setup dist/setup

It opens Setup as a person's download would be opened, in the account it
runs as, and then does what a person's computer does over the weeks after:

- Setup, run with `--silent`, installs for the account with no
  administrator. Every file it installed is then the package's byte for
  byte, and every file of the package is the build's byte for byte (below).
  cua-driver's programs still carry their maker's signature, the app is in
  Windows' list of installed apps and in the Start menu, and nothing is on
  the desktop.
- The first start says that the app is here (one window of the app's
  own, which is read and answered here without a mouse) and turns start
  at login on. A later start says nothing. A newer version that is
  fetched while that window is up waits until it is answered.
- That window is read as a screen reader reads it, through UI Automation
  (scripts/windows_desktop.py): it is a dialog by the app's name, every
  line the app says it asks is there as text and every button as a
  button, in the order they are read, and nothing else is; the keyboard
  is on the first button, Tab moves it, and a button pressed through the
  screen reader answers the window. Then it is shown again for each
  thing it can have to say (a computer that is signed in, the switches
  off, the computer's own settings, start at login that could not be
  set, a settings file that names another AutoGPT), at each scaling of
  the display that this machine's display takes, and light and dark.
  Each is a picture too, into --pictures: nobody is at this machine, and
  the pictures are what a person looks at.
- Where the check itself runs as an administrator because every program
  of its account does, as on a build machine, the app it starts does
  too, and its first window must warn of that, under the sign-in and
  before the list; a later start says nothing of it. The window's cases
  are then shown by an app started as a person starts one who is no
  administrator at that moment (windows_desktop.start_as_a_person),
  which must warn of nothing: that is the window most people see. The
  window with the warning is a picture at each scaling as well.
- A start of Velopack's own does its work where the app's log can't be
  opened: the install's, which leaves its note of a first start.
- A look for a newer version that can't succeed is one line in the app's
  log and nothing a person sees: no network, a release with no Windows
  files, a package that is not the one its feed describes, a package that
  can't be written, an update of Velopack's already under way.
- The app updates itself from a folder laid out as a release on GitHub is:
  from one version to the next while nothing is using the computer, which
  its own daemon says when the app asks it, with its pause and its
  start-at-login entry as they were; when it is two releases behind; held
  back while its daemon says the computer is in use, or was within the
  five minutes the app asks for, and put in place once the daemon says it
  wasn't; held back while another program of the app is open from the
  install, which is left running; never by itself while a daemon runs
  that the app did not start, at its start or later; at its next start,
  for a version that was fetched before the app ended; and held back
  while the app is looking for a newer version, at an address that takes
  the connection and gives no answer, then put in place once that look
  is over.
- The name of Velopack's start for a removal, given with no version,
  removes nothing.
- Windows' own way of removing the app leaves no folder, no entry in the
  list of installed apps or in the Start menu, no start-at-login entry and
  no process. It ends the sign-in of an address the app was started for,
  though the config file that named the address is gone: AutoGPT is asked
  to revoke it, and it is deleted from the keychain. The state of each
  address the app was started for goes with it, and the state of an
  address it was never started for stays, with its pause.

All the while no console window may appear, and no window of the app's or
of Velopack's but the first start's dialog: the desktop is looked at twenty
times a second, from a thread, for as long as the check runs (Watch).

What is on the computer is held to the build in two steps (check_files):

- What Setup installed, to the package beside Setup: every file byte for
  byte, whatever the package holds. That is the package an installed app
  updates from.
- What the package holds, to the build's `.zip`: every file byte for byte.
  Where scripts/pack_windows_setup.py was told how to sign, which it notes
  in the folder it worked in, that goes for every file but the programs
  and libraries the packer signed (SIGNED_KINDS): those that carried no
  valid signature in the build. They are no longer the build's bytes.
  Each must carry a signature Windows calls valid, made by the signer
  that is expected: Setup's own, and the one whose thumbprint the run was
  given to expect (SIGNER), where it was given one, which is for a
  certificate that lasts and not for Artifact Signing's. A program that carried
  a valid signature in the build already, as cua-driver's do, is one the
  packer leaves alone, and is still the build's byte for byte. How many
  files are in each of the two groups is held as well (Signed, check_files).

Windows is asked about two programs of the build either way: cua-driver's,
which carries its maker's signature, and the tray program, which carries
none. So the question itself is put, and read, at every build, with who
signed the first.

The later versions are made here, from the same build with one file added
that says which it is, under versions that are above the one being checked
and are no release's (`<next patch>-check.<n>`). They go nowhere.

A daemon is stood in for by what a daemon says of itself and by what it
answers (autogpt_local_executor/local_state.py). One that the app did not
start: this script holds the daemon's lock and writes the state a daemon
writes, as one started from a terminal would. And the app's own, for the
one update whose daemon has to say no and then yes: a stand-in program is
put where the app's `autogpt-shim.exe` is, so that the app starts it as
its daemon, and it answers the app by the state this script gives it
(StandIn). Its yes is a daemon's: a last word that says it stopped
because nothing was using the computer, and names the ask. What the real
daemon answers is held by its own tests, which run on Windows too; here
the real one is asked once, paused, and stops. The stand-in also starts a
program that goes on running and leaves it, as a daemon leaves an app that
computer use opened for a person: it must still be running once the app
has ended for the update and the new version is in.

The keychain is stood in for as well, by a file in the check's folder
(KEYRING): this account's Credential Manager is neither read nor written.

The install is a real one, in the account's own profile and registry,
where a person's is. So the check is run only on an account that doesn't
have the app, and removes what it installed whatever happens. What was
there before it under a name Setup uses is put back as it was: Velopack's
log of an earlier install, and a Start menu entry of the app's name. The
app's own folders (its state, its logs, its config) are in a folder of
the check's.

Windows only.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import check_standalone as build_check
import pack_windows_setup as pack
import windows_desktop as desktop
from build_standalone import DRIVER, DRIVER_FOLDER, NAME, RELEASE_TAG, ROOT, TRAY
from check_standalone import (
    NO_PLATFORM,
    RUN_ENTRY,
    console_windows,
    ends,
    expect,
    failures,
    hostile_environment,
    read_json,
    run,
    sha256,
    starts_at_login,
    unpack,
    until,
)

# Where Windows keeps its list of installed apps for an account.
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall" + "\\" + pack.PACK_ID
# The file Velopack keeps in an install that says which version it is.
MANIFEST = "sq.version"
# A dialog, as Windows names the kind of window, and the message a button
# in one sends its window when it is pressed (WM_COMMAND, with the
# button's number).
DIALOG = "#32770"
COMMAND = 0x0111
# The numbers the first start's window gives its buttons, the first of
# which is also the only one of a computer that is signed in
# (FIRST_BUTTON_ID in autogpt_local_executor/tray/windows.py).
SIGN_IN_BUTTON, NOT_NOW_BUTTON = 100, 101
# What makes a start the first one, in the environment: Setup's own word
# to the app it starts (FIRST_RUN_VARIABLE in tray/hooks.py).
FIRST_RUN = "VELOPACK_FIRSTRUN"
# The app's own pictures for its first window, in the install
# (PICTURES in tray/first_window.py).
WINDOW_PICTURES = ("logo-on-light.png", "logo-on-dark.png")
# An address for the settings file of one case of the first window: not
# ANOTHER_PLATFORM, which the app is never started for.
A_THIRD_PLATFORM = "https://a-third-address.autogpt.example.test"
# The display sizes the pictures are taken at, the first this machine's
# display takes: room for the window at 150%, and at 200% (which Windows
# allows only a display with 1200 lines or more).
ROOMY, TALL = (1920, 1080), (1600, 1200)
# What the tray program's menu holds, as its own folder says it.
UPDATE_ENTRY = "An update is ready: install now"
# What the app calls itself in its own dialogs (NAME in
# autogpt_local_executor/tray/model.py). In the Start menu and in the list
# of installed apps it is listed by Setup's title (pack.TITLE).
APP_SAYS = "AutoGPT"
# What the app says where it runs as an administrator, and what it adds
# where the person's own account started it so this once
# (ADMINISTRATOR_WARNING and ADMINISTRATOR_AS_YOURSELF in tray/model.py).
AS_ADMINISTRATOR = (
    f"Warning: you are running this as an administrator, so {APP_SAYS} will run as an "
    "administrator on this computer, and so will anything a chat does on it."
)
AS_YOURSELF = (
    f"To run it as yourself instead, choose {APP_SAYS}'s icon by the clock, then Quit, and open "
    f"{pack.TITLE} from the Start menu."
)
# Windows' answer for a process that was started as an administrator by
# an account that also runs programs as the person (TokenElevationTypeFull).
STARTED_SO_THIS_ONCE = 2
# An address the app is never started for. A daemon for it is another
# program's, with a state folder of its own beside the app's.
ANOTHER_PLATFORM = "https://another-address.autogpt.example.test"
# A release that this repository will never have: its files answer 404, as
# a release's do whose Windows build failed.
NO_SUCH_RELEASE = (
    "https://github.com/Significant-Gravitas/AutoGPT/releases/download/"
    "no-such-release-for-the-setup-check/"
)
# Nothing listens here: a computer with no network.
NO_NETWORK = "https://127.0.0.1:9/"
# How long anything is waited for before the check says it never came.
PATIENCE = 120.0
# How long the app asks its daemon to have been left alone, and how long
# after a no it asks again (model.HELD_SECONDS and updates.ASK_AGAIN_SECONDS
# in autogpt_local_executor/tray; tests/test_windows_setup.py holds them to
# each other).
QUIET_SECONDS = 300.0
ASK_AGAIN_SECONDS = 60.0
# The files a daemon is asked through, and answers in (local_state.py), and
# the reason its last word gives when it stopped for an ask to stop if
# nothing is using the computer (local_state.IDLE).
STOP, STOP_IF_IDLE, NOT_IDLE = "stop", "stop-if-idle", "not-idle"
STOPPED_IDLE = "idle"
# And what a daemon ends with then (supervise.IDLE_STOP): its yes as well,
# for an asker whose last word of it could not be written.
IDLE_STOP = 79
# Where the app writes down the sign-ins that its removal ends (tray/hooks.py).
SIGN_INS = "sign-ins.json"
# The option that runs this script as the stand-in for the app's own daemon.
STAND_IN_OPTION = "--stand-in-daemon"
# In the stand-in's folder: that it is to start a program and leave it
# running, and which process that is, once it has.
LEAVES_ONE_RUNNING = "leaves-one-running"
LEFT_RUNNING = "left-running.txt"
# How long such a program runs if nothing ends it: longer than the check
# needs it, and not for ever on an account the check was stopped on.
LEFT_RUNS_SECONDS = 900
# What Velopack's packer puts into a package's folder of the app beside the
# build's files: its note of the version (MANIFEST), the updater and the
# starter. Setup puts the last two beside the app's folder, the updater as
# Update.exe and the starter under the app's title.
UPDATER_IN_PACKAGE, UPDATER = "Squirrel.exe", "Update.exe"
STARTER_IN_PACKAGE, STARTER = f"{pack.TITLE}_ExecutionStub.exe", f"{pack.TITLE}.exe"
# The files the packer signs when it is told how: every program and library
# in the folder it packs, by these endings in any case, that doesn't already
# carry a signature Windows trusts (Velopack 1.2.161, `vpk pack`).
SIGNED_KINDS = (".exe", ".dll", ".node")
# What Windows says of a signature it accepts (Get-AuthenticodeSignature).
VALID = "Valid"
# How many files Windows is asked about in one command, whose length has a
# limit.
SIGNATURES_AT_ONCE = 40
# The setting that names the signer to expect of a signed build: the
# thumbprint of the certificate the files are signed with, as Windows shows
# it (40 hex digits). A plain value, which anyone can read off a signed
# file, and no secret. With none given, the files the packer signed are
# held to Setup's signer.
#
# For a certificate that lasts: one of a signing command's (the packer's
# --signParams or --signTemplate). Artifact Signing signs with a
# certificate that is made anew about every day and is good for three, so
# no thumbprint stays its signer's: one that was right when it was set
# would fail this check, and with it the release's downloads, a release
# later. A run that is given both is stopped at once, and told to leave
# this unset (signer_to_expect).
SIGNER = "AUTOGPT_SHIM_WINDOWS_SIGNER_THUMBPRINT"
# The packer's option for Artifact Signing, as its note of how Setup was
# packed names it (pack.SIGNING).
SHORT_LIVED_SIGNER = "--azureTrustedSignFile"
_THUMBPRINT = re.compile(r"[0-9A-F]{40}")


def local_app_data() -> Path:
    return Path(os.environ["LOCALAPPDATA"])


def install_root() -> Path:
    """Where Setup installs the app: Velopack takes no other place."""
    return local_app_data() / pack.PACK_ID


def velopack_log() -> Path:
    """Velopack's own log of what Setup and the updater did."""
    return local_app_data() / "velopack" / f"velopack_{pack.PACK_ID}.log"


def start_menu_entry() -> Path:
    return (
        Path(os.environ["APPDATA"])
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / f"{pack.TITLE}.lnk"
    )


def desktop_entries() -> list[Path]:
    desktops = [Path(os.environ["USERPROFILE"]) / "Desktop"]
    desktops.append(Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "Desktop")
    return [entry for desktop in desktops for entry in desktop.glob(f"{pack.TITLE}*.lnk")]


def listed() -> dict[str, str]:
    """The app's entry in Windows' list of installed apps, or nothing."""
    import winreg

    held: dict[str, str] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            for index in range(64):
                try:
                    name, value, _kind = winreg.EnumValue(key, index)
                except OSError:
                    break
                held[name] = str(value)
    except OSError:
        return {}
    return held


def kept_at_login() -> tuple[Any, int] | None:
    """What the account's sign-in runs under the tray program's name, and
    which kind of value that is in the registry (plain text, or text with
    %variables% in it for Windows to fill in): kept before the check, to
    put the entry back as. None with no entry there.

    Both in one read, and the value as the registry holds it: made into
    text, one of another kind (bytes, a number) could not be put back as
    what it was. OSError where the entry may be there and can't be read:
    taken for none, the check deleted it at its end."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, build_check.RUN_KEY) as key:
            value, kind = winreg.QueryValueEx(key, RUN_ENTRY)
    except FileNotFoundError:
        return None
    return value, int(kind)


def set_starts_at_login(value: Any, kind: int | None = None) -> None:
    """Put the account's entry back as the check found it: what it held,
    as the kind of value it was (`kind`, from kept_at_login). Written as
    plain text whatever it had been, an entry with %variables% in it came
    back as one Windows no longer fills in."""
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, build_check.RUN_KEY) as key:
        if value is None:
            with contextlib.suppress(OSError):
                winreg.DeleteValue(key, RUN_ENTRY)
        else:
            winreg.SetValueEx(key, RUN_ENTRY, 0, winreg.REG_SZ if kind is None else kind, value)


def as_found(what: str, step: Callable[[], object]) -> None:
    """One step of leaving the account as the check found it. A step that
    can't be made is said, and the steps after it are still made: the
    uninstaller not ending in its time raised out of the clean-up, and
    the Start menu's entry, what starts at login and Velopack's log were
    then left as the check had changed them."""
    try:
        step()
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"note  could not {what}: {exc}", flush=True)


def installed_version(root: Path) -> str | None:
    """The version of the app in `root`, as Velopack keeps it."""
    try:
        text = (root / "current" / MANIFEST).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = re.search(r"<version>([^<]+)</version>", text)
    return found.group(1) if found else None


def later_version(version: str, number: int) -> str:
    """A version above `version` that is no release's: the next patch, as
    the check's own build number `number`."""
    major, minor, patch = (int(part) for part in version.split("-")[0].split(".")[:3])
    return f"{major}.{minor}.{patch + 1}-check.{number}"


def files_of(folder: Path) -> dict[str, str]:
    """Every file under `folder`, by its path, with its SHA-256."""
    return {
        path.relative_to(folder).as_posix(): sha256(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def differences(build: dict[str, str], installed: dict[str, str]) -> list[str]:
    """How the install differs from the build: files missing, files that
    are not the build's bytes, and files the build doesn't have, but for
    Velopack's own note of the version."""
    found = [f"{path} is missing" for path in sorted(build.keys() - installed.keys())]
    found += [
        f"{path} is not the build's"
        for path in sorted(build.keys() & installed.keys())
        if build[path] != installed[path]
    ]
    found += [f"{path} was added" for path in sorted(installed.keys() - build.keys() - {MANIFEST})]
    return found


def unpack_package(package: Path, into: Path) -> Path:
    """The app's folder out of a package: the files Setup and the updater
    put on a computer."""
    with zipfile.ZipFile(package) as bundle:
        bundle.extractall(into)
    return into / "lib" / "app"


def as_installed(package: dict[str, str]) -> dict[str, str]:
    """Where Setup puts each file of a package's folder of the app, from
    the install's folder down: the updater and the starter beside the
    app's folder, under the names they run by, and every other file in
    it."""
    beside = {UPDATER_IN_PACKAGE: UPDATER, STARTER_IN_PACKAGE: STARTER}
    return {beside.get(path, f"current/{path}"): digest for path, digest in package.items()}


def installed_files(root: Path) -> dict[str, str]:
    """What is in an install of what a package holds: every file of the
    app's folder, and the updater and the starter beside it. By its path
    from the install's folder down, with its SHA-256."""
    held = {f"current/{path}": digest for path, digest in files_of(root / "current").items()}
    for name in (UPDATER, STARTER):
        if (root / name).is_file():
            held[name] = sha256(root / name)
    return held


def unlike_the_package(package: dict[str, str], installed: dict[str, str]) -> list[str]:
    """How an install differs from the package it was made from: files
    missing, files that are not the package's bytes, and files the package
    doesn't have."""
    wanted = as_installed(package)
    found = [f"{path} is missing" for path in sorted(wanted.keys() - installed.keys())]
    found += [
        f"{path} is not the package's"
        for path in sorted(wanted.keys() & installed.keys())
        if wanted[path] != installed[path]
    ]
    found += [f"{path} was added" for path in sorted(installed.keys() - wanted.keys())]
    return found


def set_to_sign(path: str) -> bool:
    """Whether the packer, told how to sign, signs the file `path` where
    it carries no signature Windows trusts yet."""
    return path.lower().endswith(SIGNED_KINDS)


class Signature(NamedTuple):
    """What Windows says of the signature a file carries: its word for it
    ("Valid" for one it accepts, "NotSigned" for a file with none, another
    word for one it doesn't accept, nothing where it gave no answer), and
    who signed, as the thumbprint of the certificate in capitals, or
    nothing where Windows names nobody."""

    status: str = ""
    signer: str = ""


@dataclass(frozen=True)
class Signed:
    """What a package is held to whose packer was told how to sign.

    Its programs and libraries (set_to_sign) are in two groups, by what
    Windows says of each in the build, before the packer had it:

    - `already`: the build's that carried a valid signature there. The
      packer leaves such a file alone, so it is still the build's byte for
      byte, as a file of any other kind is.
    - Every other one, and the two programs Velopack adds: signed by the
      packer. `said` is what Windows says of each in the package, which
      must be that its signature is valid, and that `signer` made it."""

    already: frozenset[str]
    said: dict[str, Signature]
    # The thumbprint to expect. None where there is none to go by: Setup
    # names no signer, and the run was given none.
    signer: str | None

    def not_as_signed(self, path: str) -> str | None:
        """What is wrong with the signature of the package's file at
        `path`, which the packer was to sign, or None for one that is
        valid and the expected signer's."""
        said = self.said.get(path, Signature())
        if said.status != VALID:
            return "carries no valid signature"
        if self.signer is None or said.signer != self.signer:
            whose = said.signer or "a signer Windows does not name"
            return f"is signed by {whose}, not by {self.signer or 'a signer that is known'}"
        return None


def unlike_the_build(
    build: dict[str, str], package: dict[str, str], signed: Signed | None = None
) -> list[str]:
    """How a package's folder of the app differs from the build it was
    made from: files missing, files that are not the build's bytes, and
    files the build doesn't have, but for Velopack's own three.

    `signed` is for a package whose packer was told how to sign. The
    programs and libraries the packer then signs are not the build's
    bytes, which a signature changes: each is held to a valid signature by
    the expected signer (Signed), and so are the two programs Velopack
    adds. One that carried a valid signature in the build is not among
    them, and is the build's byte for byte, as every other file is, and as
    all of them are with nothing signed."""
    own = {MANIFEST, UPDATER_IN_PACKAGE, STARTER_IN_PACKAGE}
    found = [f"{path} is missing" for path in sorted(build.keys() - package.keys())]
    for path in sorted(build.keys() & package.keys()):
        if signed is not None and set_to_sign(path) and path not in signed.already:
            wrong = signed.not_as_signed(path)
            if wrong is not None:
                found.append(f"{path} was to be signed, and {wrong}")
        elif build[path] != package[path]:
            carried = signed is not None and path in signed.already
            found.append(
                f"{path} carried a valid signature in the build, and is not the build's"
                if carried
                else f"{path} is not the build's"
            )
    found += [f"{path} was added" for path in sorted(package.keys() - build.keys() - own)]
    if signed is not None:
        for path in sorted((package.keys() - build.keys()) & own):
            wrong = signed.not_as_signed(path) if set_to_sign(path) else None
            if wrong is not None:
                found.append(f"{path}, which Velopack adds, {wrong}")
    return found


_POWERSHELL_QUOTE = re.compile("(['\u2018\u2019\u201a\u201b])")


def signatures_command(files: list[Path]) -> str:
    """The PowerShell that prints, for each of `files` by its number in
    the list, what Windows says of the signature it carries and the
    thumbprint of the certificate that signed it."""
    asks = []
    for number, file in enumerate(files):
        # Single quotes: the path is PowerShell text, with any quote
        # doubled, the curved ones among them, which Windows PowerShell
        # takes for quotes too.
        quoted = _POWERSHELL_QUOTE.sub(r"\1\1", str(file))
        asks.append(
            f"$s = Get-AuthenticodeSignature -LiteralPath '{quoted}'; "
            f'"{number}|$($s.Status)|$($s.SignerCertificate.Thumbprint)"'
        )
    return "; ".join(asks)


def feed_lists(feed: Any, package: Path, version: str) -> bool:
    """Whether `feed` lists one package and no more: the whole package of
    `version`, by `package`'s name, its SHA-256 and its size in bytes.

    The size as well. The installed app takes no entry without a size
    above zero (updates.unlike_ours), and the updates this check makes
    come from feeds it packs itself: a release's own feed that gave the
    size as 0 passed here, and no installed app would have taken it."""
    assets = feed.get("Assets") if isinstance(feed, dict) else None
    if not isinstance(assets, list) or len(assets) != 1 or not isinstance(assets[0], dict):
        return False
    listed, size = assets[0], assets[0].get("Size")
    return (
        listed.get("Version") == version
        and listed.get("Type") == "Full"
        and listed.get("FileName") == package.name
        and str(listed.get("SHA256", "")).lower() == sha256(package)
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size == package.stat().st_size > 0
    )


# The PowerShell that compiles the stand-in's C# into a program. The two
# paths are given to it in its environment (build_environment), and are no
# part of its text: written into it between quotes, a temporary folder
# with an apostrophe in its name broke the command off, and Windows
# PowerShell takes the curved ones (O’Neil) for quotes as well. And the
# source is read as the UTF-8 it is written as: with no byte-order mark,
# Windows PowerShell reads a file in the account's own code page, and a
# path in it with a letter outside ASCII was compiled in as another.
BUILD_FROM, BUILD_INTO = "AUTOGPT_CHECK_STAND_IN_SOURCE", "AUTOGPT_CHECK_STAND_IN_PROGRAM"
BUILD_COMMAND = (
    f"Add-Type -TypeDefinition (Get-Content -Raw -Encoding UTF8 -LiteralPath $env:{BUILD_FROM}) "
    f"-OutputAssembly $env:{BUILD_INTO} -OutputType WindowsApplication"
)


# The PowerShell that lists the programs running from the install's
# folder, which it is given in its environment for the same reason.
RUNNING_UNDER = "AUTOGPT_CHECK_INSTALL_ROOT"
RUNNING_COMMAND = (
    "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
    f"$_.ExecutablePath.StartsWith($env:{RUNNING_UNDER}, 'OrdinalIgnoreCase') }} | "
    'ForEach-Object { "$($_.Name) $($_.ProcessId)" }'
)


def build_environment(source: Path, program: Path) -> dict[str, str]:
    """The environment BUILD_COMMAND is run in: this one, with the C# it
    reads and the program it makes."""
    return dict(os.environ, **{BUILD_FROM: str(source), BUILD_INTO: str(program)})


def read_signatures(printed: str, count: int) -> list[Signature]:
    """What signatures_command printed for `count` files, in their order.
    Nothing for a file it gave no line for, and no signer where the line
    names none or names something that is no thumbprint."""
    said = [Signature()] * count
    for line in printed.splitlines():
        number, _bar, rest = line.strip().partition("|")
        status, bar, signer = rest.partition("|")
        if bar and number.isdigit() and int(number) < count:
            signer = signer.strip().upper()
            said[int(number)] = Signature(status, signer if _THUMBPRINT.fullmatch(signer) else "")
    return said


def signatures_of(files: list[Path]) -> list[Signature]:
    """What Windows says of the signature each of `files` carries, in
    their order (Signature)."""
    said: list[Signature] = []
    for start in range(0, len(files), SIGNATURES_AT_ONCE):
        some = files[start : start + SIGNATURES_AT_ONCE]
        asked = run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", signatures_command(some)],
            env=dict(os.environ),
            cwd=some[0].parent,
            # No console window, which the check would take for the app's.
            no_window=True,
        )
        said += read_signatures(asked.stdout, len(some))
    return said


def signer_to_expect(given: str | None, signing: Sequence[str] = ()) -> str | None:
    """The thumbprint the run was given to expect of a signed build's
    files (SIGNER), in capitals and with no spaces, as Windows prints one;
    None where it was given none. One that is no thumbprint stops the
    check: it would be expected of no file, or of every file in vain.

    So does one given for a build that Artifact Signing signed (`signing`,
    the options the packer was given): that certificate is another one
    about every day, and a thumbprint that holds today fails the release
    after it. Said at the first build, and not found out then."""
    if given is None or not given.strip():
        return None
    thumbprint = "".join(given.split()).upper()
    if not _THUMBPRINT.fullmatch(thumbprint):
        raise SystemExit(
            f"{SIGNER} is not a certificate's thumbprint: 40 hex digits, as Windows shows "
            "one for the certificate that signs."
        )
    if SHORT_LIVED_SIGNER in signing:
        raise SystemExit(
            f"{SIGNER} is set, and this build is signed through Artifact Signing "
            f"({SHORT_LIVED_SIGNER}), whose certificate is made anew about every day: no "
            "thumbprint stays its signer's, and one that is right today fails the next "
            "release. Leave it unset. The signed files are then held to Setup's own signer."
        )
    return thumbprint


def signing_of(work: Path) -> list[str]:
    """Which signing options the packer was given for the Setup under
    check: what scripts/pack_windows_setup.py noted in `work`, the folder
    it worked in. None of them where it left no note, which is said."""
    noted = pack.signing_noted(work)
    if noted is None:
        print(
            f"note  {work} has no note of how Setup was packed ({pack.SIGNING_NOTE}): "
            "its files are taken as not signed",
            flush=True,
        )
        return []
    return noted


def check_files(
    build: Path,
    package: Path,
    root: Path,
    setup: Path,
    signing: list[str],
    scratch: Path,
    signatures: Callable[[list[Path]], list[Signature]] = signatures_of,
    signer: str | None = None,
) -> None:
    """What Setup installed in `root`, held to the build in two steps: to
    the package, byte for byte; and the package to the build, byte for
    byte but for what the packer signed, where `signing` names the options
    it was given for that. `signatures` asks Windows about signatures, and
    `signer` is the thumbprint the run was given to expect of what the
    packer signed, if it was given one (signer_to_expect)."""
    packed = unpack_package(package, scratch / "package")
    in_build, in_package = files_of(build), files_of(packed)
    differ = unlike_the_package(in_package, installed_files(root))
    expect(
        not differ,
        f"every file Setup installed is the package's byte for byte: the app's files in "
        f"{root.name}\\current, with {UPDATER} and {STARTER} beside it, and no other "
        f"({differ[:8]})",
    )
    # Asked whatever was signed: what the answers are read from is then
    # known to give both, for the day a package's files are held to them.
    with_one, with_none = build / DRIVER_FOLDER / f"{DRIVER}.exe", build / f"{TRAY}.exe"
    told = signatures([with_one, with_none])
    expect(
        len(told) == 2 and told[0].status == VALID and told[1].status != VALID,
        f"Windows tells a program that carries a valid signature from one that carries "
        f"none: the build's {with_one.name} and its {with_none.name} "
        f"({[one.status for one in told]})",
    )
    expect(
        len(told) == 2 and bool(told[0].signer) and not told[1].signer,
        f"and names who signed the first, by a certificate's thumbprint, and nobody for the "
        f"second ({[one.signer for one in told]})",
    )
    if not signing:
        if signer is not None:
            print(
                f"note  the run was given a signer to expect ({signer}), and nothing was to "
                "be signed: no file is held to it",
                flush=True,
            )
        differ = unlike_the_build(in_build, in_package)
        expect(
            not differ,
            f"nothing was to be signed: every file of the build is in the package byte for "
            f"byte, and no other but Velopack's own three ({differ[:8]})",
        )
        differ = differences(in_build, files_of(root / "current"))
        expect(
            not differ,
            f"so every file of the build is in the install byte for byte, and no other but "
            f"{MANIFEST} ({differ[:8]})",
        )
        return
    # The package's programs and libraries, in two groups by what Windows
    # says of each in the build, before the packer had it.
    kinds = sorted(path for path in in_package if set_to_sign(path))
    from_the_build = [path for path in kinds if path in in_build]
    before = dict(zip(from_the_build, signatures([build / path for path in from_the_build])))
    already = frozenset(path for path, said in before.items() if said.status == VALID)
    by_the_packer = [path for path in kinds if path not in already]
    after = dict(zip(kinds, signatures([packed / path for path in kinds])))
    told = signatures([setup])
    of_setup = told[0] if len(told) == 1 else Signature()
    # Who is to have signed: the one the run was given, or else Setup's.
    wanted = signer or of_setup.signer or None
    expect(
        of_setup.status == VALID and wanted is not None and of_setup.signer == wanted,
        f"{setup.name} itself carries a signature Windows calls valid, by "
        f"{wanted or 'a signer Windows names'} ({of_setup.status!r}, by {of_setup.signer!r})",
    )
    differ = unlike_the_build(in_build, in_package, Signed(already, after, wanted))
    expect(
        not differ,
        f"packed with {', '.join(signing)}: every file of the build is in the package byte "
        f"for byte but the programs and libraries the packer signed, each of which carries "
        f"a signature Windows calls valid, by {wanted or 'the signer of Setup'}, and no "
        f"other but Velopack's own three ({differ[:8]})",
    )
    # How many are in each group, held to what is known of the build: its
    # own two programs and the two Velopack adds carry no signature until
    # the packer signs them, and the driver's program carries its maker's.
    ours = [f"{TRAY}.exe", f"{NAME}.exe", UPDATER_IN_PACKAGE, STARTER_IN_PACKAGE]
    drivers = with_one.relative_to(build).as_posix()
    expect(
        all(path in by_the_packer for path in ours)
        and drivers in already
        and len(by_the_packer) + len(already) == len(kinds),
        f"of the package's {len(kinds)} programs and libraries, {len(by_the_packer)} were "
        f"the packer's to sign, the app's two programs, the updater and the starter among "
        f"them, and {len(already)} carried a valid signature in the build and are left as "
        f"they were, the driver's program among them "
        f"({sorted(set(ours) - set(by_the_packer))}, {drivers in already})",
    )


def remove_installed_entry() -> bool:
    """Take the app out of Windows' list of installed apps. Whether it
    was there."""
    import winreg

    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
    except OSError:
        return False
    return True


def left_by_setup(*, listed_now: bool, shortcut_now: bool, shortcut_before: bool) -> list[str]:
    """What of Setup's is still on the account once the uninstaller has
    run, or could not be run, and is the check's to take away: the entry
    in the list of installed apps, which the check runs only without, and
    a Start menu entry that was not there before it."""
    left = ["the entry in the list of installed apps"] if listed_now else []
    if shortcut_now and not shortcut_before:
        left.append("the Start menu's entry")
    return left


def read_shortcut(entry: Path) -> bytes | None:
    """What the Start menu's entry of the app's name holds, or None with
    none there: kept before the check installs anything. OSError for one
    that is there and can't be read: taken for none, Setup wrote its own
    over it, and there was nothing to put back."""
    try:
        return entry.read_bytes()
    except FileNotFoundError:
        return None


def put_shortcut_back(entry: Path, before: bytes | None) -> str | None:
    """Leave the Start menu's entry of the app's name as it was before the
    check: `before` is what it held then, or None for none. What was done
    about it, or None where it is as it was.

    One that was there before is somebody else's, of the same name. Setup
    writes its own over it, and the uninstaller then removes that: either
    way it is put back as it was, byte for byte, whatever is there now. One
    that was not there before is Setup's, and is taken away where the
    uninstaller left it."""
    now = read_shortcut(entry)
    if now == before:
        return None
    if before is None:
        entry.unlink()
        return "took away the Start menu's entry, which the uninstaller left"
    # In one step, so that a check that is stopped here leaves the whole
    # of it or what was there.
    temp = entry.with_name(f"{entry.name}.check-{os.getpid()}")
    temp.write_bytes(before)
    os.replace(temp, entry)
    was = "which Setup and the uninstaller took away" if now is None else "which Setup wrote over"
    return f"put back the Start menu's entry that was there before the check, {was}"


# ── The windows on this desktop ──────────────────────────────────────────────

_user32 = ctypes.WinDLL("user32", use_last_error=True) if sys.platform == "win32" else None
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None


def program_of(pid: int) -> str:
    """The file process `pid` runs, or nothing where that can't be asked."""
    assert _kernel32 is not None
    _kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = _kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return ""
    try:
        size = ctypes.c_ulong(32768)
        name = ctypes.create_unicode_buffer(size.value)
        asked = _kernel32.QueryFullProcessImageNameW(
            ctypes.c_void_p(handle), 0, name, ctypes.byref(size)
        )
        return name.value if asked else ""
    finally:
        _kernel32.CloseHandle(ctypes.c_void_p(handle))


def is_this_python(program: str) -> bool:
    """Whether `program`, a running process's file, is the Python this
    script runs with."""
    return bool(program) and os.path.normcase(program) == os.path.normcase(sys.executable)


def visible_windows() -> dict[int, tuple[int, str, str]]:
    """Every window there is to see on this desktop, by its handle: the
    process it belongs to, the kind of window it is and its title."""
    assert _user32 is not None
    found: dict[int, tuple[int, str, str]] = {}

    def look(window: int, _unused: int) -> bool:
        if not _user32.IsWindowVisible(ctypes.c_void_p(window)):
            return True
        kind = ctypes.create_unicode_buffer(256)
        _user32.GetClassNameW(ctypes.c_void_p(window), kind, 256)
        title = ctypes.create_unicode_buffer(256)
        _user32.GetWindowTextW(ctypes.c_void_p(window), title, 256)
        pid = ctypes.c_ulong()
        _user32.GetWindowThreadProcessId(ctypes.c_void_p(window), ctypes.byref(pid))
        found[window] = (int(pid.value), kind.value, title.value)
        return True

    each = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    if not _user32.EnumWindows(each(look), None):
        # No answer, which must not read as "none".
        raise ctypes.WinError(ctypes.get_last_error())
    return found


def dialogs_of(pid: int) -> list[int]:
    """The dialogs process `pid` is showing."""
    return [
        window
        for window, (owner, kind, _title) in visible_windows().items()
        if owner == pid and kind == DIALOG
    ]


def press(window: int, button: int) -> None:
    """Press a dialog's button, as a click on it does: the button's own
    word to its window."""
    assert _user32 is not None
    _user32.PostMessageW(ctypes.c_void_p(window), COMMAND, button, 0)


class Watch:
    """Looks at the desktop many times a second for as long as the check
    runs, from a thread of its own, and keeps what appeared: every console
    window, and every window of a program of the app's or of Setup's.
    `expected` holds the windows that are meant to be there, each by its
    handle and its process (the first start's dialog, and no other window
    of the program that shows it), and `allowed` the processes whose every
    window is: a helper the check starts for the window it holds open.

    As often as the build check's own watch looks (check_standalone's
    ConsoleWatch, LOOK_EVERY): a window that a program shows for a moment
    (a console that an update's helper is given, say) is closed again
    before a look that comes a fifth of a second later. And it says where
    it could not look (`failed`): it then proves nothing."""

    def __init__(
        self,
        ours: Callable[[str], bool],
        *,
        windows: Callable[[], dict[int, tuple[int, str, str]]] = visible_windows,
        consoles: Callable[[], dict[int, str]] = console_windows,
        program: Callable[[int], str] = program_of,
        every: float = build_check.LOOK_EVERY,
    ) -> None:
        self._ours = ours
        self._windows, self._consoles, self._program = windows, consoles, program
        self._every = every
        self._known = set(windows())
        self._consoles_before = set(consoles())
        self.consoles: dict[int, str] = {}
        # Each window of the app's as it appeared: its handle, its process,
        # the kind of window, its title and the program's name.
        self.windows: list[tuple[int, int, str, str, str]] = []
        self.allowed: set[int] = set()
        self.expected: set[tuple[int, int]] = set()
        # What kept it from looking, if anything did: it then proves nothing.
        self.failed: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="watches-the-desktop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._every):
                self.look()
            # Once more, for what came between the last look and the end.
            self.look()
        except Exception as exc:
            self.failed = exc

    def look(self) -> None:
        for window, kind in self._consoles().items():
            if window not in self._consoles_before:
                self.consoles[window] = kind
        present = self._windows()
        # A handle whose window has gone is Windows' to give to the next
        # window: kept as known, a window of the app's that was given the
        # handle of one that had closed was never looked at.
        self._known &= present.keys()
        for window, (pid, kind, title) in present.items():
            if window in self._known:
                continue
            self._known.add(window)
            program = self._program(pid)
            if self._ours(program):
                self.windows.append((window, pid, kind, title, Path(program).name))

    def expect_one_dialog(
        self, pid: int, dialogs: Callable[[int], list[int]] | None = None
    ) -> bool:
        """The one dialog process `pid` is showing is meant to be there:
        that window, and no other of that process. With every window of
        the process let through, a second one that it showed for a moment
        went unseen.

        Whether there was exactly one. With two up in the look that says
        which is meant, neither is: let through together, the second
        could close again before anything counted the dialogs."""
        found = (dialogs or dialogs_of)(pid)
        if len(found) != 1:
            return False
        self.expected.add((found[0], pid))
        return True

    def unexpected(self) -> list[str]:
        """The windows of the app's that nothing in the check accounts for."""
        return sorted(
            f"{program}: {kind} {title!r}"
            for window, pid, kind, title, program in self.windows
            if pid not in self.allowed and (window, pid) not in self.expected
        )

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(15)


# ── The app, started and asked without a mouse ───────────────────────────────


class App:
    """The installed app, in the check's own folders."""

    def __init__(
        self,
        root: Path,
        env: dict[str, str],
        scratch: Path,
        watch: Watch,
        *,
        administrator: bool = False,
    ) -> None:
        self.root = root
        # Whether the check runs as an administrator, and with it every
        # program it starts as it is.
        self.administrator = administrator
        self.current = root / "current"
        self.tray = self.current / f"{TRAY}.exe"
        self.shim = self.current / f"{NAME}.exe"
        self.env = env
        self.own = scratch / "own"
        self.says = self.own / "tray" / "status.json"
        self.logs = Path(env["LOCALAPPDATA"]) / "autogpt-local-executor" / "logs"
        self.work = scratch / "work"
        # A place to look that holds no release: where the app is started
        # with nothing to find. (Left to itself, a build made for a release
        # would look at the newest release on GitHub, whatever that is on
        # the day the check runs.)
        self.nowhere = scratch / "a-release-with-no-files"
        self.nowhere.mkdir()
        self.watch = watch
        self.platform = ["--platform-url", NO_PLATFORM]
        self._read_to = 0

    def environment(self, source: str | None) -> dict[str, str]:
        return dict(self.env, AUTOGPT_SHIM_UPDATE_SOURCE=source or str(self.nowhere))

    def new_audit_log(self) -> None:
        """Take the daemon's audit log away, so that the next daemon
        starts a new one. The check's keyring keeps nothing, the audit
        log's key among it: a daemon that found a log signed with a key
        it can't get back would stop, and the tray would say that a
        setting keeps AutoGPT from starting."""
        with contextlib.suppress(OSError):
            (self.logs / "audit.log").unlink()

    def start(
        self,
        source: str | None,
        *,
        first: bool = False,
        settings: dict[str, str] | None = None,
        options: Sequence[str] | None = None,
        as_a_person: bool = False,
    ) -> subprocess.Popen[bytes] | desktop.Started:
        """Start the tray program as a person's sign-in starts it, looking
        for updates at `source`. With `first`, as Setup starts it once it
        has installed it: told that this start is the first. `settings`
        are the computer's own, in the environment, and `options` go in
        the place of the ones that name the check's platform.

        `as_a_person` where the check runs as an administrator: the app
        is started without that, as most people's is."""
        self.new_audit_log()
        env = self.environment(source)
        if first:
            env[FIRST_RUN] = "true"
        env.update(settings or {})
        command = [str(self.tray), *(self.platform if options is None else options)]
        if as_a_person and self.administrator:
            return desktop.start_as_a_person(
                subprocess.list2cmdline(command), env=env, cwd=self.work
            )
        return subprocess.Popen(command, env=env, cwd=self.work, stdin=subprocess.DEVNULL)

    def said(self) -> dict[str, Any]:
        return read_json(self.says)

    def menu(self) -> list[str]:
        return [str(row.get("label")) for row in self.said().get("menu", [])]

    def pid(self) -> int | None:
        pid = self.said().get("pid")
        return pid if isinstance(pid, int) else None

    def settled(self, pid: int | None = None) -> bool:
        """Wait until a tray program (process `pid`, where that is known)
        has started, run the daemon and said what that found."""

        def there() -> bool:
            said = self.said()
            mine = pid is None or said.get("pid") == pid
            return mine and "Not signed in." in str(said.get("tooltip"))

        return until(there, PATIENCE)

    def quit(self) -> bool:
        """Ask the tray program that runs to quit, and wait until nothing
        of the app runs."""
        asked = ends([str(self.tray), "--quit"], env=self.env, cwd=self.work, seconds=90)
        return asked == 0 and self.nothing_runs()

    def running(self) -> list[str] | None:
        """The programs of the install that are running, or None when
        Windows couldn't be asked. (Asked from a folder that is still
        there once the install is gone, and with no console window, which
        the check would take for the app's.)"""
        asked = run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", RUNNING_COMMAND],
            env=dict(os.environ, **{RUNNING_UNDER: f"{self.root}\\"}),
            cwd=self.work,
            no_window=True,
        )
        if asked.returncode != 0:
            print(f"note  the running programs could not be listed: {asked.stderr[-300:]!r}")
            return None
        return sorted(line.strip() for line in asked.stdout.splitlines() if line.strip())

    def nothing_runs(self, seconds: float = 30) -> bool:
        return until(lambda: self.running() == [], seconds)

    def new_log_lines(self) -> list[str]:
        """What the tray program wrote to its log since this was last
        asked."""
        try:
            text = (self.logs / "tray.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        new, self._read_to = text[self._read_to :], len(text)
        return new.splitlines()

    def logged(self, wanted: str, seconds: float = PATIENCE) -> str | None:
        """Wait for a line in the log that holds `wanted`, and return it."""
        found: list[str] = []

        def there() -> bool:
            found.extend(line for line in self.new_log_lines() if wanted in line)
            return bool(found)

        return found[0] if until(there, seconds) else None

    def state_folder(self) -> Path | None:
        """The folder the daemon for the check's platform keeps its state
        in, which the first start made."""
        folders = sorted(path for path in (self.own / "state").glob("*") if path.is_dir())
        return folders[0] if len(folders) == 1 else None

    def shim_command(self, *command: str) -> subprocess.CompletedProcess[str]:
        return run(
            [str(self.shim), *self.platform, *command], env=self.env, cwd=self.work, no_window=True
        )


def state_of(
    pid: int,
    run: str,
    *,
    busy: bool = False,
    phase: str = "connected",
    why: str | None = None,
    answered: str | None = None,
) -> dict[str, Any]:
    """What a daemon that is process `pid` writes of itself, in the run of
    it that calls itself `run`: signed in, and connected unless `phase`
    says otherwise. `answered` is for its last word: the ask it stopped
    for."""
    now = time.time()
    held = {
        "v": 1,
        "pid": pid,
        "run": run,
        "written_at": now,
        "busy": busy,
        "phase": phase,
        "since": now - 600,
        "why": why,
        "signed_in": True,
        "computer_use": True,
        "commands": True,
        "computer_use_problem": None,
        "last_work_at": None,
    }
    if answered is not None:
        held["answered"] = answered
    return held


def write_state(folder: Path, held: dict[str, Any]) -> None:
    """Put a daemon's state in its folder, in one step."""
    temp = folder / f"status.json.check-{os.getpid()}"
    temp.write_bytes(json.dumps(held).encode("utf-8"))
    for _try in range(10):
        try:
            os.replace(temp, folder / "status.json")
            return
        except PermissionError:
            # The tray program is reading it this instant.
            time.sleep(0.02)


def a_run() -> str:
    """A name for one run of a daemon, as a daemon makes one up for itself
    when it starts: no other run has it."""
    return os.urandom(8).hex()


def take_the_daemons_lock(folder: Path) -> Any:
    """Hold the lock a daemon holds for as long as it runs (Windows)."""
    import msvcrt

    lock = open(folder / "lock", "r+b")  # noqa: SIM115  (held until let go)
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    return lock


def let_go_of_the_lock(lock: Any) -> None:
    import msvcrt

    with contextlib.suppress(OSError):
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    lock.close()


class InUse:
    """Stands in for a daemon the app did not start, as one from a
    terminal is: holds the lock a daemon holds, and writes the state a
    daemon writes, twice a second, as one that is connected. With a
    request under way unless `busy` says not, and `free()` says the
    request ended and none has come for a long while."""

    def __init__(self, folder: Path, *, busy: bool = True) -> None:
        self.folder = folder
        self._busy = busy
        self._run_name = a_run()
        self._lock = take_the_daemons_lock(folder)
        self._stop = threading.Event()
        self._write()
        self._thread = threading.Thread(target=self._run, name="says-in-use", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            self._write()

    def _write(self) -> None:
        write_state(self.folder, state_of(os.getpid(), self._run_name, busy=self._busy))

    def free(self) -> None:
        self._busy = False
        self._write()

    def asked_of_it(self) -> list[str]:
        """What a program asked of this daemon, by the files it is asked
        through."""
        return [name for name in (STOP, STOP_IF_IDLE) if (self.folder / name).exists()]

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(5)
        for name in ("status.json", STOP, STOP_IF_IDLE, NOT_IDLE):
            with contextlib.suppress(OSError):
                (self.folder / name).unlink()
        let_go_of_the_lock(self._lock)


# ── The app's own daemon, stood in for ───────────────────────────────────────


def answer_as_a_daemon(
    folder: Path,
    pid: int,
    run: str,
    given: dict[str, Any],
    *,
    clock: Callable[[], float] = time.time,
) -> tuple[str, float | None, str | None] | None:
    """Do, once, what the daemon that is process `pid`, in its run `run`,
    does about what is asked of it in `folder` (local_state.py), by the
    state the check gives it: `busy`, and `ended_ago`, how long ago its
    last request ended (None for none yet).

    The answer, the seconds asked for and the ask's own name. Asked to
    stop: ("stop", None, None). Asked to stop if nothing has been using
    the computer for so many seconds: "stops" where that is so, by the
    rule the daemon has, and "no" where it isn't, which it says in the
    file the app reads its no from, by the ask's name. None with nothing
    asked, with an ask for another process or another run of this one, or
    with an ask whose asker has stopped waiting."""
    try:
        if int((folder / STOP).read_bytes()) == pid:
            (folder / STOP).unlink()
            return "stop", None, None
    except (OSError, ValueError):
        pass
    try:
        asked = json.loads((folder / STOP_IF_IDLE).read_bytes())
        if int(asked["pid"]) != pid or asked["run"] != run:
            return None
        (folder / STOP_IF_IDLE).unlink()
        quiet, by, name = float(asked["quiet"]), float(asked["by"]), str(asked["id"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if clock() > by:
        return None
    ended = given.get("ended_ago")
    if not given.get("busy") and (ended is None or float(ended) >= quiet):
        return "stops", quiet, name
    temp = folder / f"{NOT_IDLE}.check-{os.getpid()}"
    temp.write_bytes(name.encode("ascii"))
    os.replace(temp, folder / NOT_IDLE)
    return "no", quiet, name


def stand_in_daemon(control: Path, pid: int) -> int:
    """The app's own daemon, stood in for: what the stand-in program that
    the app started (process `pid`, StandIn) runs, until it is asked to
    stop. It holds the daemon's lock, writes the state a connected daemon
    writes, and answers what the app asks of it by the state the check
    keeps in `control`. Each ask it took is written down there. Its last
    word says why it stopped, as a daemon's does: for an ask to stop if
    nothing is using the computer, by that ask's name, which is the yes
    the app goes by."""
    lock = None
    ends_with = 0
    try:
        folder = Path((control / "folder.txt").read_text(encoding="utf-8").strip())
        if sys.platform == "win32":
            lock = take_the_daemons_lock(folder)
        run = a_run()
        # A daemon that starts takes away an ask to stop if nothing is
        # using the computer that it finds: none can be for this run.
        for name in (STOP_IF_IDLE, NOT_IDLE):
            with contextlib.suppress(OSError):
                (folder / name).unlink()
        if (control / LEAVES_ONE_RUNNING).is_file():
            leave_one_running(control)
        (control / "up.txt").write_text(str(pid), encoding="ascii")
        last_word = state_of(pid, run, phase="stopped", why="stopped")
        while True:
            given = read_json(control / "given.json")
            if given.get("exit"):
                break
            write_state(folder, state_of(pid, run))
            answered = answer_as_a_daemon(folder, pid, run, given)
            if answered is not None:
                with (control / "asked.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"answer": answered[0], "quiet": answered[1]}) + "\n")
                if answered[0] == "stops":
                    last_word = state_of(
                        pid, run, phase="stopped", why=STOPPED_IDLE, answered=answered[2]
                    )
                    ends_with = IDLE_STOP
                if answered[0] != "no":
                    break
            time.sleep(0.2)
        write_state(folder, last_word)
    except Exception as exc:
        (control / "error.txt").write_text(repr(exc), encoding="utf-8", errors="backslashreplace")
        return 1
    finally:
        if lock is not None:
            let_go_of_the_lock(lock)
    return ends_with


def leave_one_running(control: Path) -> int:
    """Start a program that goes on running, and leave it: what a daemon
    does with an app that computer use opened for a person. It is this
    process's child, so it is in whatever the app put its daemon in. Which
    process it is, is written down in `control` and returned."""
    left = subprocess.Popen(
        [sys.executable, "-E", "-s", "-c", f"import time; time.sleep({LEFT_RUNS_SECONDS})"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    (control / LEFT_RUNNING).write_text(str(left.pid), encoding="ascii")
    return left.pid


# The stand-in program: started as the app starts its daemon, it runs this
# script as the daemon (stand_in_daemon), with no window, tells it which
# process the app started, and ends when it does, with what it ended with.
STAND_IN_PROGRAM = """\
using System;
using System.Diagnostics;

public static class StandIn
{
    public static int Main(string[] arguments)
    {
        var start = new ProcessStartInfo();
        start.FileName = @"{python}";
        start.Arguments = @"-E -s ""{script}"" {option} ""{control}"" "
            + Process.GetCurrentProcess().Id;
        start.WorkingDirectory = @"{control}";
        start.UseShellExecute = false;
        start.CreateNoWindow = true;
        using (var daemon = Process.Start(start))
        {
            daemon.WaitForExit();
            return daemon.ExitCode;
        }
    }
}
"""


def stand_in_source(python: str, script: str, control: str) -> str:
    """The stand-in program's source, for this Python, this script and
    the folder the check keeps the stand-in's state in."""
    said = STAND_IN_PROGRAM
    for name, value in (
        ("python", python),
        ("script", script),
        ("control", control),
        ("option", STAND_IN_OPTION),
    ):
        # Inside a C# string written with @, a quote is written twice.
        said = said.replace("{" + name + "}", value.replace('"', '""'))
    return said


class StandIn:
    """The check's hold on the stand-in for the app's own daemon: the
    program, which is put where the app's `autogpt-shim.exe` is and taken
    out again, and the state the daemon answers by."""

    def __init__(self, app: App, folder: Path, scratch: Path) -> None:
        self._app = app
        self.control = scratch / "stand-in"
        self.control.mkdir()
        (self.control / "folder.txt").write_text(str(folder), encoding="utf-8")
        self.program = self.control / "stand-in.exe"
        self._the_apps_own = self.control / "the-apps-own.exe"
        (self.control / LEAVES_ONE_RUNNING).write_bytes(b"")
        self.give(busy=True)

    def give(
        self, *, busy: bool = False, ended_ago: float | None = None, exit: bool = False
    ) -> None:
        """What the daemon knows of itself from here on: a request under
        way, or how long ago the last one ended. `exit` ends it."""
        held = {"busy": busy, "ended_ago": ended_ago, "exit": exit}
        temp = self.control / "given.json.new"
        temp.write_text(json.dumps(held), encoding="utf-8")
        os.replace(temp, self.control / "given.json")

    def build(self) -> str | None:
        """Make the program, with the compiler Windows PowerShell has. Why
        it couldn't be made, or None."""
        source = self.control / "stand-in.cs"
        source.write_text(
            stand_in_source(sys.executable, str(Path(__file__).resolve()), str(self.control)),
            encoding="utf-8",
        )
        made = run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                BUILD_COMMAND,
            ],
            env=build_environment(source, self.program),
            cwd=self.control,
            no_window=True,
        )
        if made.returncode != 0 or not self.program.is_file():
            return f"exit {made.returncode}: {(made.stderr or made.stdout)[-600:]!r}"
        return None

    def put_in(self) -> None:
        shutil.move(str(self._app.shim), str(self._the_apps_own))
        shutil.copy2(self.program, self._app.shim)

    def in_place(self) -> bool:
        return self._app.shim.is_file() and sha256(self._app.shim) == sha256(self.program)

    def take_out(self) -> None:
        """Put the app's own program back where the stand-in still is. An
        update that went in has brought its own."""
        if not self._the_apps_own.is_file():
            return
        if self.in_place() or not self._app.shim.exists():
            os.replace(self._the_apps_own, self._app.shim)
        else:
            self._the_apps_own.unlink()

    def up(self) -> bool:
        return (self.control / "up.txt").is_file()

    def left_running(self) -> int | None:
        """The process the daemon started and left, if it still runs: one
        of this Python's, which is what the daemon started."""
        try:
            pid = int((self.control / LEFT_RUNNING).read_text(encoding="ascii"))
        except (OSError, ValueError):
            return None
        return pid if is_this_python(program_of(pid)) else None

    def end_what_was_left(self) -> None:
        pid = self.left_running()
        if pid is not None:
            run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                env=dict(os.environ),
                cwd=self.control,
                no_window=True,
            )

    def asked(self) -> list[dict[str, Any]]:
        """Each ask the daemon took, with what it answered."""
        try:
            lines = (self.control / "asked.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(line) for line in lines if line.strip()]

    def error(self) -> str:
        try:
            return (self.control / "error.txt").read_text(encoding="utf-8")
        except OSError:
            return ""


# ── The keychain, stood in for ───────────────────────────────────────────────

# What the app loads in place of a keychain: keyring takes the backend its
# config file names, from the folder that file names. It keeps what it is
# given in one file beside itself, and writes down what it was asked to
# delete.
KEYRING_MODULE = "check_keyring"
KEYRING = """\
\"\"\"The keychain of scripts/check_windows_setup.py: a file in the check's
folder, so that the account's own keychain is neither read nor written.\"\"\"

import json
import os
from pathlib import Path

from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError

HERE = Path(__file__).resolve().parent


class FileKeyring(KeyringBackend):
    priority = 1

    def _held(self):
        try:
            return json.loads((HERE / "kept.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _keep(self, held):
        temp = HERE / ("kept.json.%d" % os.getpid())
        temp.write_text(json.dumps(held), encoding="utf-8")
        os.replace(temp, HERE / "kept.json")

    def get_password(self, service, username):
        return self._held().get(service, {}).get(username)

    def set_password(self, service, username, password):
        held = self._held()
        held.setdefault(service, {})[username] = password
        self._keep(held)

    def delete_password(self, service, username):
        with (HERE / "deleted.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps([service, username]) + "\\n")
        held = self._held()
        if username not in held.get(service, {}):
            raise PasswordDeleteError("none is kept under that name")
        del held[service][username]
        self._keep(held)
"""


class Keychain:
    """The check's hold on the stand-in keychain: where it is, the
    environment in which the app uses it, what it keeps and what it was
    asked to delete."""

    def __init__(self, scratch: Path, env: dict[str, str]) -> None:
        self.folder = scratch / "keychain"
        self.folder.mkdir()
        (self.folder / f"{KEYRING_MODULE}.py").write_text(KEYRING, encoding="utf-8")
        # Where keyring reads its config from on Windows.
        config = Path(env["LOCALAPPDATA"]) / "Python Keyring" / "keyringrc.cfg"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            f"[backend]\ndefault-keyring={KEYRING_MODULE}.FileKeyring\n"
            f"keyring-path={self.folder}\n",
            encoding="utf-8",
        )
        # Without the setting that names keyring's backend that keeps
        # nothing, which would be taken before the config file is read.
        self.env = {name: value for name, value in env.items() if name != "PYTHON_KEYRING_BACKEND"}

    def kept(self) -> dict[str, dict[str, str]]:
        held = read_json(self.folder / "kept.json")
        return {str(service): dict(names) for service, names in held.items()}

    def keep(self, service: str, name: str, value: str) -> None:
        held = self.kept()
        held.setdefault(service, {})[name] = value
        (self.folder / "kept.json").write_text(json.dumps(held), encoding="utf-8")

    def deleted(self) -> list[list[str]]:
        try:
            lines = (self.folder / "deleted.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(line) for line in lines if line.strip()]


def a_sign_in(revoke_url: str, client_id: str, access: str, refresh: str) -> str:
    """What the keychain holds for a sign-in, as far as its removal reads
    it (auth.py): the address and the client it was made with, and the two
    tokens."""
    return json.dumps(
        {
            "version": 1,
            "scope": {"revoke_url": revoke_url, "client_id": client_id},
            "access_token": access,
            "refresh_token": refresh,
        }
    )


class AutoGPT:
    """Stands in for the address AutoGPT is asked at to end a sign-in: a
    listener on this computer that answers every request with 200 and
    keeps what it was sent."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, dict[str, Any]]] = []
        asked = self.asked

        class Answers(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802  (http.server's name for it)
                sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    body = json.loads(sent)
                except ValueError:
                    body = {}
                asked.append((self.path, body if isinstance(body, dict) else {}))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *_given: Any) -> None:
                return None

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        self.address = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="stands-in-for-autogpt", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(5)


class NoAnswer:
    """Stands in for an address that takes a connection and never answers
    it: a look for a newer version there is under way for as long as the
    check holds the connection, as one is for the length of a download,
    and fails the moment the check lets go."""

    def __init__(self) -> None:
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.2)
        self.address = f"https://127.0.0.1:{self._listener.getsockname()[1]}/"
        self._held: list[socket.socket] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gives-no-answer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                connection, _from = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self._held.append(connection)

    def asked(self) -> int:
        """How many connections were made to it, each still held."""
        return len(self._held)

    def let_go(self) -> None:
        """Close what it holds and take no more: who waited has no answer."""
        self._stop.set()
        self._thread.join(5)
        for connection in self._held:
            with contextlib.suppress(OSError):
                connection.close()
        with contextlib.suppress(OSError):
            self._listener.close()


@contextlib.contextmanager
def held_alone(file: Path) -> Iterator[None]:
    """Hold `file` open with nothing else allowed to open it, as Velopack
    holds its lock while an update of its own is under way."""
    assert _kernel32 is not None
    _kernel32.CreateFileW.restype = ctypes.c_void_p
    generic_read_write, open_always, invalid = 0xC0000000, 4, ctypes.c_void_p(-1).value
    file.parent.mkdir(parents=True, exist_ok=True)
    handle = _kernel32.CreateFileW(str(file), generic_read_write, 0, None, open_always, 0, None)
    if handle in (None, invalid):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        _kernel32.CloseHandle(ctypes.c_void_p(handle))


# ── The versions the app updates to ──────────────────────────────────────────


class Releases:
    """Later versions of the same build, each packed as a release's files
    are: a folder that holds that version's package and feed, and no other
    version's."""

    def __init__(self, build: Path, version: str, vpk: Path, scratch: Path) -> None:
        self._build, self._version, self._vpk = build, version, vpk
        self._scratch = scratch / "releases"
        self.folders: dict[int, Path] = {}
        self.feeds: dict[int, Path] = {}

    def version(self, number: int) -> str:
        return later_version(self._version, number)

    def make(self, number: int) -> Path:
        """The folder of release `number`'s files."""
        folder = self._scratch / f"build-{number}" / NAME
        shutil.copytree(self._build, folder)
        # What tells this version's files from another's.
        (folder / "_internal" / "check-version.txt").write_text(f"{number}\n", encoding="ascii")
        feed = self._scratch / f"release-{number}"
        # Not signed, whatever this run's settings: these go nowhere, and
        # what an update puts in place is held to this folder byte for byte.
        pack.pack(self._vpk, folder, self.version(number), feed, signing=[])
        self.folders[number], self.feeds[number] = folder, feed
        return feed

    def with_a_package_that_is_not_the_feeds(self, number: int) -> Path:
        """A copy of release `number`'s files in which the package has the
        size its feed gives and other bytes."""
        copy = self._scratch / f"release-{number}-changed"
        shutil.copytree(self.feeds[number], copy)
        package = copy / pack.package_name(self.version(number))
        with package.open("r+b") as file:
            file.seek(package.stat().st_size // 2)
            byte = file.read(1)
            file.seek(-1, os.SEEK_CUR)
            file.write(bytes([byte[0] ^ 0xFF]))
        return copy


# ── The check ────────────────────────────────────────────────────────────────


# ── A window of the app's, as a screen reader and a person find it ──────────


class Looks:
    """How the check looks at a window of the app's: as a screen reader is
    told of it, and in pictures, which go into `folder` where one is
    given, each with a line that says what it shows."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
        self.taken: list[str] = []
        self.reader: desktop.ScreenReader | None = None
        self.why_not = ""
        try:
            self.reader = desktop.ScreenReader()
        except OSError as exc:
            self.why_not = str(exc)

    def read(
        self, window: int, dialog: dict[str, Any], where: str, *, focus: str | None = None
    ) -> None:
        """Hold what a screen reader is told of `window` to what the app
        says it asks there (`dialog`): a dialog by the app's name, with
        each line as text and each button as a button, in the order they
        are read, and nothing else in it: no picture that is read out and
        says nothing."""
        expect(
            self.reader is not None and bool(window),
            f"{where}: the window can be read as a screen reader reads it ({self.why_not})",
        )
        if self.reader is None or not window:
            return
        read = self.reader.read(window)
        told = "; ".join(f"{kind} {name!r}" for kind, name in read.holds)
        print(
            f"note  {where}, as a screen reader is told it: {read.called} {read.name!r}: "
            f"{told}. The keyboard is on {read.focus!r}.",
            flush=True,
        )
        expect(
            read.name == APP_SAYS and read.dialog,
            f"{where}: a screen reader is told of a dialog called {APP_SAYS} "
            f"({read.called} {read.name!r}, a dialog: {read.dialog})",
        )
        wanted = desktop.asked_in_order(dialog)
        expect(
            list(read.holds) == wanted,
            f"{where}: and of each line the app asks there as text, then of each button, in "
            f"the order they are read, and of nothing else ({list(read.holds)}, for {wanted})",
        )
        if focus is not None:
            expect(
                read.focus == focus,
                f"{where}: the keyboard is on {focus} when the window opens ({read.focus!r})",
            )

    def focus_is(self, window: int, name: str, where: str) -> None:
        if self.reader is None or not window:
            return
        found = self.reader.read(window).focus
        expect(found == name, f"{where}, the keyboard is on {name} ({found!r})")

    def press(self, window: int, name: str) -> bool:
        """Press a button by its name, as a screen reader does for a
        person."""
        return self.reader is not None and self.reader.press(window, name)

    def take(self, name: str, shows: str, window: int | None = None) -> None:
        if self.folder is None:
            return
        file = self.folder / f"{len(self.taken) + 1:02d}-{name}.png"
        try:
            taken = desktop.picture(file, window)
        except OSError as exc:
            taken = False
            print(f"note  no picture {file.name}: {exc}", flush=True)
        if taken:
            self.taken.append(file.name)
            print(f"note  picture {file.name}: {shows}", flush=True)


def window_scaling(window: int) -> tuple[int, int]:
    """The scaling a window is drawn for, in dots to the inch (96 at
    100%), and how wide it is inside, in the screen's own pixels."""
    assert _user32 is not None
    _user32.GetDpiForWindow.argtypes = [ctypes.c_void_p]
    _user32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    inside = (ctypes.c_long * 4)()
    _user32.GetClientRect(window, ctypes.byref(inside))
    return int(_user32.GetDpiForWindow(window)), int(inside[2])


def check_install(
    setup: Path,
    app: App,
    build: Path,
    package: Path,
    signing: list[str],
    scratch: Path,
    version: str,
    target: str,
    at_login: str | None,
    signer: str | None = None,
) -> bool:
    """Setup, run with no window of its own. Whether the app is there to
    go on with. `package` is the one beside Setup, `signing` names the
    options the packer was given to sign with, if any, and `signer` is the
    thumbprint the run was given to expect of what it signed."""
    root = app.root
    started = time.monotonic()
    code = ends([str(setup), "--silent"], env=app.env, cwd=app.work, seconds=300)
    took = time.monotonic() - started
    expect(code == 0, f"Setup --silent installs, with exit 0 (exit {code}, after {took:.1f} s)")
    expect(
        app.tray.is_file() and app.shim.is_file(),
        f"the install holds {TRAY}.exe and {NAME}.exe beside it, in {root.name}\\current",
    )
    if not app.tray.is_file():
        return False
    expect(
        root == local_app_data() / pack.PACK_ID and (root / "Update.exe").is_file(),
        f"it is installed for this account alone, in %LOCALAPPDATA%\\{pack.PACK_ID}",
    )
    expect(
        installed_version(root) == version,
        f"the install is version {version} (it says {installed_version(root)})",
    )
    check_files(build, package, root, setup, signing, scratch, signer=signer)
    build_check.check_driver_files(app.current, target, "windows")
    entry = listed()
    expect(
        entry.get("DisplayName") == pack.TITLE and entry.get("Publisher") == pack.AUTHORS,
        f"Windows' list of installed apps has it as {pack.TITLE}, by {pack.AUTHORS} "
        f"({entry.get('DisplayName')!r}, {entry.get('Publisher')!r})",
    )
    expect(
        str(root) in entry.get("UninstallString", ""),
        f"and removes it with the install's own updater ({entry.get('UninstallString')!r})",
    )
    expect(start_menu_entry().is_file(), f"the Start menu has {start_menu_entry().name}")
    expect(not desktop_entries(), f"nothing was put on the desktop ({desktop_entries()})")
    expect(
        app.nothing_runs(10),
        f"a Setup that was told to be silent starts nothing ({app.running()})",
    )
    expect(
        (app.own / "tray" / "first-start").is_file(),
        "the install left its note that the next start is the first",
    )
    expect(
        app.logged("Started for --veloapp-install", 10) is not None,
        "the app was started for the install's own moment, and said so in its log",
    )
    expect(
        starts_at_login() == at_login,
        f"an install alone sets nothing to start at login ({starts_at_login()!r})",
    )
    return True


def check_first_start(app: App, version: str, looks: Looks) -> None:
    """The first start, by a person, of an app a silent Setup installed."""
    where = "the first start"
    running = app.start(None)
    try:
        said: dict[str, Any] = {}

        def asked() -> bool:
            said.clear()
            said.update(app.said())
            return "dialog" in said and bool(dialogs_of(running.pid))

        expect(until(asked, PATIENCE), f"{where} shows one dialog ({said.get('dialog')})")
        expect(app.watch.expect_one_dialog(running.pid), f"{where}: and no second one with it")
        dialog = said.get("dialog") or {}
        expect(
            dialog.get("heading") == f"{APP_SAYS} is on this computer"
            and "by the clock" in str(dialog.get("text"))
            and f"Sign in to connect it to your {APP_SAYS} account." in str(dialog.get("text")),
            f"which says the app is here, where its icon is, and to sign in ({dialog})",
        )
        [window] = dialogs_of(running.pid) or [0]
        looks.read(window, dialog, where, focus="Sign in")
        looks.take("first-window-on-the-desktop", f"{where}: the whole screen")
        looks.take("first-window", f"{where}: the window", window)
        # The keyboard alone: Tab goes to the other button and back.
        desktop.key(desktop.TAB)
        looks.focus_is(window, "Not now", f"{where}: after Tab")
        looks.take("first-window-keyboard-on-not-now", f"{where}: after Tab", window)
        desktop.key(desktop.TAB, shift=True)
        looks.focus_is(window, "Sign in", f"{where}: after Shift+Tab")
        held = sorted(file.name for file in app.current.rglob("tray/pictures/*") if file.is_file())
        expect(
            held == sorted(WINDOW_PICTURES),
            f"the install holds the window's own pictures ({held})",
        )
        expect(
            f"In the Start menu it is {pack.TITLE}." in str(dialog.get("text"))
            and start_menu_entry().stem == pack.TITLE,
            f"and what the Start menu calls it, which is what the Start menu has "
            f"({start_menu_entry().name})",
        )
        expect(
            dialog.get("buttons") == ["Sign in", "Not now"],
            f"with the buttons Sign in and Not now ({dialog.get('buttons')})",
        )
        # Started by a check that runs as an administrator, the app does
        # too, and says so: under the sign-in and before the list. And
        # nothing of how to run it as oneself, which is not true of an
        # account whose every program runs as one.
        paragraphs = str(dialog.get("text")).split("\n\n")
        expect(
            (paragraphs[1:2] == [AS_ADMINISTRATOR]) is app.administrator
            and ("administrator" in str(dialog.get("text"))) is app.administrator
            and AS_YOURSELF not in str(dialog.get("text")),
            f"it warns that it runs as an administrator where it does, under the sign-in, and "
            f"not where it does not (it does: {app.administrator}; {paragraphs[:2]})",
        )
        # Computer use and commands are on once the computer is
        # connected, with nothing asked: the one window says so, and where
        # each is turned off, and the menu has both ticked.
        expect(
            "While Otto is working for you, AutoGPT can:\n"
            "See your screen and control the mouse and keyboard\n"
            "Read and change files in the folders you choose\n"
            "Run commands"
            in str(dialog.get("text"))
            and "To turn Computer use or Commands off, choose AutoGPT's icon by the clock."
            in str(dialog.get("text")),
            "and what AutoGPT can do on this computer, and where to turn it off",
        )
        switches = {
            row.get("label"): row.get("checked")
            for row in said.get("menu", [])
            if row.get("label") in ("Computer use", "Commands")
        }
        expect(
            switches == {"Computer use": True, "Commands": True},
            f"and the menu has computer use and commands ticked ({switches})",
        )
        wanted = subprocess.list2cmdline([str(app.tray), *app.platform])
        expect(
            starts_at_login() == wanted,
            f"{where} turns start at login on, for this program and its options "
            f"({starts_at_login()!r})",
        )
        expect(
            "now starts when you sign in to Windows" in str(dialog.get("text"))
            and "Start at login" in str(dialog.get("text")),
            "and the dialog says so, and where to turn it off",
        )
        expect(said.get("version") == version, f"the app says it is version {version}")
        expect(len(dialogs_of(running.pid)) == 1, "one dialog, and no second window")

        def closed() -> bool:
            # Pressed until it has closed: a press that arrives while the
            # dialog is still being put together is not taken.
            for window in dialogs_of(running.pid):
                press(window, NOT_NOW_BUTTON)
            return not dialogs_of(running.pid) and "dialog" not in app.said()

        expect(until(closed, 30), "Not now closes the dialog")
        expect(
            app.settled(running.pid) and running.poll() is None,
            f"and the app runs on, in the tray ({app.said().get('tooltip')!r})",
        )
        expect(
            app.said().get("shown") is True or not _taskbar(),
            "its icon is in the notification area",
        )
        ticked = [row for row in app.said().get("menu", []) if row.get("label") == "Start at login"]
        expect(
            bool(ticked) and ticked[0].get("checked") is True,
            f"the menu's Start at login is ticked ({ticked})",
        )
        expect(UPDATE_ENTRY not in app.menu(), "with no update fetched, the menu offers none")
        expect(not (app.own / "tray" / "first-start").exists(), "the note of a first start is gone")
    finally:
        expect(app.quit(), f"{where}'s app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def _taskbar() -> bool:
    assert _user32 is not None
    return bool(_user32.FindWindowW("Shell_TrayWnd", None))


def check_later_start(app: App) -> None:
    where = "a later start"
    running = app.start(None)
    try:
        expect(app.settled(running.pid), f"{where} comes up in the tray")
        time.sleep(3)
        expect(
            not dialogs_of(running.pid) and "dialog" not in app.said(),
            f"{where} shows no dialog",
        )
        expect(
            starts_at_login() is not None,
            f"{where} leaves start at login as it was",
        )
    finally:
        expect(app.quit(), f"{where}'s app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def check_the_first_window_in_each_case(app: App, looks: Looks, scratch: Path) -> None:
    """The first start's window again, for each thing it can have to say
    and on each display it can be on: read as a screen reader reads it,
    held to what the app says it asks, and photographed.

    Each is a first start of the installed app, made one as Setup makes
    it (FIRST_RUN). What the starts leave in the app's own folders and
    among what starts at login is put back afterwards as it was: the
    checks that follow go on from the one first start an install has."""
    folder = app.state_folder()
    expect(folder is not None, "the first window's cases: the app has its one state folder")
    if folder is None:
        return
    kept = scratch / "own-before-the-cases"
    shutil.copytree(app.own, kept)
    at_login = kept_at_login()
    plain: dict[str, Any] = {}

    def show(
        case: str,
        shows: str,
        holds: Callable[[dict[str, Any]], bool],
        says: str,
        *,
        settings: dict[str, str] | None = None,
        options: Sequence[str] | None = None,
        by_name: str | None = None,
        scaling: int | None = None,
        as_it_is: bool = False,
    ) -> dict[str, Any]:
        where = f"the first window, {shows}"
        running = app.start(
            None, first=True, settings=settings, options=options, as_a_person=not as_it_is
        )
        said: dict[str, Any] = {}
        try:

            def asked() -> bool:
                said.clear()
                said.update(app.said())
                mine = said.get("pid") == running.pid
                return mine and "dialog" in said and bool(dialogs_of(running.pid))

            expect(until(asked, PATIENCE), f"{where}: it is shown ({said.get('dialog')})")
            dialog = dict(said.get("dialog") or {})
            windows = dialogs_of(running.pid)
            if not dialog or len(windows) != 1:
                return {}
            expect(app.watch.expect_one_dialog(running.pid), f"{where}: and no second window")
            [window] = windows
            expect(holds(dialog), f"{where}: {says} ({dialog})")
            looks.read(window, dialog, where)
            if scaling is not None:
                drawn_for, inside = window_scaling(window)
                left, top, width, height = desktop.frame_of(window)
                room = desktop.room_for_windows()
                expect(
                    drawn_for == round(96 * scaling / 100) and inside == round(440 * scaling / 100),
                    f"{where}: it is drawn for {scaling}%, and is that much larger "
                    f"({drawn_for} dots to the inch, {inside} pixels wide inside)",
                )
                expect(
                    left >= room[0]
                    and top >= room[1]
                    and left + width <= room[2]
                    and top + height <= room[3],
                    f"{where}: all of it is on the screen, and none of it under the taskbar "
                    f"({width} by {height} at {left}, {top}, in {room})",
                )
            looks.take(f"first-window-{case}", where, window)
            buttons = list(dialog.get("buttons") or [])
            if by_name is not None:
                expect(
                    looks.press(window, by_name),
                    f"{where}: a screen reader finds {by_name} and presses it",
                )

            def closed() -> bool:
                if by_name is None:
                    for open_window in dialogs_of(running.pid):
                        press(open_window, SIGN_IN_BUTTON + len(buttons) - 1)
                return not dialogs_of(running.pid) and "dialog" not in app.said()

            expect(until(closed, 30), f"{where}: its last button closes it")
            expect(running.poll() is None, f"{where}: and the app runs on")
            return dialog
        finally:
            expect(app.quit(), f"{where}: the app quits when asked ({app.running()})")
            if running.poll() is None:
                running.kill()

    def text(dialog: dict[str, Any]) -> str:
        return str(dialog.get("text"))

    switches = folder / "tray.json"
    display = desktop.Display()
    try:
        plain.update(
            show(
                "as-setup-starts-it",
                "as Setup starts the app",
                lambda dialog: dialog.get("buttons") == ["Sign in", "Not now"]
                and "now starts when you sign in to Windows" in text(dialog)
                and "administrator" not in text(dialog),
                "it offers the sign-in, says that the app starts at login, and warns of nothing",
                by_name="Not now",
            )
        )
        warned: dict[str, Any] = {}
        if app.administrator:
            # The same, by an app that runs as an administrator, as the
            # check does: it says one thing more, and nothing differently.
            said = text(plain).split("\n\n")
            warned.update(
                show(
                    "as-an-administrator",
                    "of an app that runs as an administrator, as every program of this "
                    "account does",
                    lambda dialog: bool(plain)
                    and text(dialog).split("\n\n") == [said[0], AS_ADMINISTRATOR, *said[1:]]
                    and dialog.get("buttons") == plain.get("buttons"),
                    "it warns of that under the sign-in and before the list, and says the "
                    "rest as it does for anyone",
                    as_it_is=True,
                )
            )

        # A computer that was connected from a terminal before Setup was
        # opened: a daemon the app did not start says it is signed in.
        connected = InUse(folder, busy=False)
        try:
            show(
                "signed-in",
                "on a computer that is signed in",
                lambda dialog: dialog.get("buttons") == ["OK"]
                and f"This computer is signed in to {APP_SAYS}." in text(dialog)
                and "Sign in to connect" not in text(dialog),
                "it says so, and offers no sign-in",
                by_name="OK",
            )
        finally:
            connected.stop()

        switches.write_bytes(b'{"commands": false}')
        show(
            "commands-off",
            "with commands turned off in the menu before",
            lambda dialog: "Run commands" not in text(dialog)
            and "Commands are off. To turn Computer use or Commands on or off, choose "
            f"{APP_SAYS}'s icon by the clock."
            in text(dialog),
            "the list has no line for commands, and the note says they are off",
        )
        switches.write_bytes(b"not what the app wrote")
        show(
            "settings-not-read",
            "where what the app kept of the two switches can't be read",
            lambda dialog: "See your screen" not in text(dialog)
            and "Run commands" not in text(dialog)
            and "Computer use and commands are off. To turn Computer use or Commands on, "
            in text(dialog),
            "both are off, and the note says so and where to turn one on",
        )
        switches.unlink()
        show(
            "the-computers-own-settings",
            "where the computer's own settings turn computer use off",
            lambda dialog: "See your screen" not in text(dialog)
            and f"Computer use is off. To turn Commands off, choose {APP_SAYS}'s icon by the "
            "clock."
            in text(dialog),
            "the note says it is off, and names only the switch the menu can change",
            settings={"AUTOGPT_SHIM_ENABLE_COMPUTER_USE": "false"},
        )
        # Options longer than Windows runs at a sign-in: start at login
        # can't be turned on with them.
        long = [*app.platform, "--platform-oauth-url", f"{NO_PLATFORM}/{'a' * 250}"]
        show(
            "not-at-login",
            "where start at login could not be turned on",
            lambda dialog: "could not be set to start when you sign in to Windows" in text(dialog)
            and "now starts when you sign in" not in text(dialog),
            "it says so, and where to try again",
            options=long,
        )
        # A settings file that names another AutoGPT, as a computer has
        # that was pointed at one before: the window is the same.
        named = app.work / "another-autogpt.toml"
        named.write_text(f'platform_url = "{A_THIRD_PLATFORM}"\n', encoding="utf-8")
        show(
            "a-settings-file-for-another-autogpt",
            "started with a settings file that names another AutoGPT",
            lambda dialog: bool(plain) and dialog == plain,
            "it says what it says for any other",
            options=["--config", str(named)],
        )

        # Each scaling of the display, light and dark. At 100% and 150% on
        # a display with room for the window as it is; at 200% on the
        # tallest this machine has, where the window closes up to fit.
        sized = display.resize(*ROOMY)
        expect(
            sized, f"the display can be set to {ROOMY[0]} by {ROOMY[1]} ({sorted(display.sizes())})"
        )
        for percent, size in ((100, ROOMY), (150, ROOMY), (200, TALL)):
            if not display.resize(*size):
                expect(False, f"the display can be set to {size[0]} by {size[1]}")
                continue
            expect(display.scale(percent), f"the display's scaling can be set to {percent}%")
            for dark in (False, True):
                with desktop.apps_dark(dark):
                    shade = "dark" if dark else "light"
                    show(
                        f"{percent}-percent-{shade}",
                        f"on a display at {percent}%, {size[0]} by {size[1]}, with apps set to {shade}",
                        lambda dialog: bool(plain) and dialog == plain,
                        "it says the same",
                        scaling=percent,
                    )
                    if dark and percent == 100:
                        looks.take("desktop-dark", "the desktop with apps set to dark")
                    if app.administrator:
                        # The tallest the window gets: all of it is to be
                        # on the screen at each scaling too.
                        show(
                            f"{percent}-percent-{shade}-as-an-administrator",
                            f"of an app that runs as an administrator, on a display at "
                            f"{percent}%, {size[0]} by {size[1]}, with apps set to {shade}",
                            lambda dialog: bool(warned) and dialog == warned,
                            "it says the same",
                            scaling=percent,
                            as_it_is=True,
                        )
    finally:
        as_found("put the display back as it was", display.restore)
        # The app's own folders and what starts at login, as the one first
        # start of an install left them.
        shutil.rmtree(app.own, ignore_errors=True)
        shutil.copytree(kept, app.own)
        if at_login is not None:
            as_found("put back what starts at login", lambda: set_starts_at_login(*at_login))


def check_a_look_that_fails(app: App, what: str, source: str, expected: str, version: str) -> None:
    """Start the app with a place to look that can't give an update, and
    hold it to one line in its log and nothing else."""
    app.new_log_lines()
    running = app.start(source)
    try:
        expect(app.settled(running.pid), f"{what}: the app comes up")
        line = app.logged("Could not look for an update")
        expect(
            line is not None and expected.lower() in line.lower(),
            f"{what}: the look fails with one line in the log ({line!r})",
        )
        time.sleep(2)
        expect(
            running.poll() is None and not dialogs_of(running.pid),
            f"{what}: the app runs on, and shows nothing",
        )
        expect(
            UPDATE_ENTRY not in app.menu() and installed_version(app.root) == version,
            f"{what}: no update is offered, and the app is still version {version}",
        )
    finally:
        expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def restarted_as(app: App, was: int | None, version: str) -> bool:
    """Wait until the updater has put `version` in place and started the
    app again: another process than `was`, which says that version."""

    def there() -> bool:
        said = app.said()
        return said.get("pid") not in (None, was) and said.get("version") == version

    return until(there, PATIENCE)


def goes_in(app: App, running: subprocess.Popen[bytes], version: str) -> bool:
    """Wait for the app that runs to end for an update, and for the
    updater to start it again as `version`. Between the two, the daemon
    that is about to start is given a new audit log (App.new_audit_log)."""
    try:
        ended: int | None = running.wait(PATIENCE)
    except subprocess.TimeoutExpired:
        ended = None
    app.new_audit_log()
    return ended == 0 and restarted_as(app, running.pid, version)


def check_in_place(app: App, releases: Releases, number: int, what: str) -> None:
    """The app is version `number` now, whole."""
    version = releases.version(number)
    expect(
        installed_version(app.root) == version,
        f"{what}: the install is version {version} ({installed_version(app.root)})",
    )
    differ = differences(files_of(releases.folders[number]), files_of(app.current))
    expect(not differ, f"{what}: every file of that version is in place ({differ[:8]})")
    entry = listed()
    expect(
        entry.get("DisplayVersion", "").startswith(version.split("-")[0]),
        f"{what}: Windows' list of installed apps says the new version "
        f"({entry.get('DisplayVersion')!r})",
    )


def check_update_while_idle(app: App, releases: Releases, wanted_at_login: str) -> None:
    """From one version to the next, with the computer paused and nothing
    using it. The app's own daemon runs, paused: the app asks it to stop
    if nothing is using the computer, and it is the daemon that says so."""
    what = "an update while nothing uses the computer"
    paused = app.shim_command("pause")
    expect(paused.returncode == 0, f"{what}: the computer is paused first ({paused.stderr!r})")
    app.new_log_lines()
    running = app.start(str(releases.feeds[1]))
    expect(
        goes_in(app, running, releases.version(1)),
        f"{what}: the app fetches the next version, ends with 0 for the updater, and is "
        f"started again as that version (exit {running.poll()}, {app.said()})",
    )
    lines = app.new_log_lines()
    answered = [line for line in lines if "The daemon stopped for version" in line]
    expect(
        len(answered) == 1 and "nothing is using this computer" in answered[0],
        f"{what}: the app asked its daemon, which stopped because nothing was using the "
        f"computer ({answered or [line for line in lines if 'daemon' in line.lower()][-3:]})",
    )
    stopped = [
        log.name
        for log in sorted(app.logs.glob("shim.*.log"))
        if "Stopping, as was asked if nothing is using this computer"
        in log.read_text(encoding="utf-8", errors="replace")
    ]
    expect(bool(stopped), f"{what}: and the daemon's own log says it stopped for that ({stopped})")
    check_in_place(app, releases, 1, what)
    expect(
        starts_at_login() == wanted_at_login and app.tray.is_file(),
        f"{what}: start at login still starts the app ({starts_at_login()!r})",
    )
    expect(
        until(lambda: "Resume" in app.menu(), 30),
        f"{what}: the computer is still paused ({app.menu()})",
    )
    now = "Updated: this is version " + releases.version(1)
    expect(
        any(now in line for line in lines) or app.logged(now, 30) is not None,
        f"{what}: the app's log says which version it is now",
    )
    expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
    resumed = app.shim_command("resume")
    expect(resumed.returncode == 0, f"{what}: and is resumed ({resumed.stderr!r})")


def check_two_releases_behind(app: App, releases: Releases) -> None:
    """The newest release holds its own files and no earlier release's.
    The app is at release 1, release 2 was never offered to it, and the
    place it looks holds release 3 alone."""
    what = "two releases behind"
    held = sorted(path.name for path in releases.feeds[3].iterdir())
    expect(
        held == sorted([pack.SETUP, pack.package_name(releases.version(3)), pack.FEED]),
        f"{what}: the newest release holds its own Setup, package and feed, and no more ({held})",
    )
    feed = json.loads((releases.feeds[3] / pack.FEED).read_text(encoding="utf-8-sig"))
    names = [asset.get("FileName") for asset in feed.get("Assets", [])]
    expect(
        names == [pack.package_name(releases.version(3))],
        f"{what}: its feed lists the one whole package ({names})",
    )
    running = app.start(str(releases.feeds[3]))
    expect(
        goes_in(app, running, releases.version(3)),
        f"{what}: the app goes from release 1 to release 3 ({app.said()})",
    )
    check_in_place(app, releases, 3, what)
    expect(
        app.settled(),
        f"{what}: and is in the tray as before the update ({app.said().get('tooltip')!r})",
    )
    expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")


def check_update_the_daemon_decides(app: App, releases: Releases, scratch: Path) -> None:
    """Whether an update goes in is for the app's own daemon to say, each
    time the app asks: no while a request is under way, no while one ended
    less than the five minutes ago that the app asks for, and yes once it
    is longer ago.

    The daemon is stood in for (StandIn): what its file says is that
    nothing is using the computer, all the while, as a real daemon's does
    for the moment between a request's start and its next write, and for
    a request of the machine's own. So the app asks each time, and what
    holds the update is the daemon's answer and nothing the app read."""
    what = "an update the app's own daemon decides on"
    folder = app.state_folder()
    expect(folder is not None, f"{what}: the daemon's state folder is there")
    if folder is None:
        return
    daemon = StandIn(app, folder, scratch)
    failed = daemon.build()
    expect(failed is None, f"{what}: the stand-in for the app's daemon is made ({failed})")
    if failed is not None:
        return
    daemon.put_in()
    app.new_log_lines()
    running = app.start(str(releases.feeds[4]))
    try:
        expect(
            until(daemon.up, PATIENCE),
            f"{what}: the app starts the stand-in as its daemon ({daemon.error()!r})",
        )
        left = daemon.left_running()
        expect(
            left is not None,
            f"{what}: the daemon starts a program and leaves it running ({daemon.error()!r})",
        )
        expect(
            until(lambda: UPDATE_ENTRY in app.menu(), PATIENCE),
            f"{what}: the menu says an update is ready ({app.menu()})",
        )
        # A request is under way, by the daemon's own word.
        expect(
            until(lambda: len(daemon.asked()) >= 1, PATIENCE),
            f"{what}: the app asks its daemon whether anything is using the computer "
            f"({daemon.asked()})",
        )
        expect(
            daemon.asked()[:1] == [{"answer": "no", "quiet": QUIET_SECONDS}],
            f"{what}: for the five minutes it promises, and a daemon with a request under "
            f"way says no ({daemon.asked()})",
        )
        expect(
            app.logged("the daemon did not stop when asked to", 30) is not None,
            f"{what}: the app's log says that the version waits",
        )
        time.sleep(8)
        expect(
            running.poll() is None
            and installed_version(app.root) == releases.version(3)
            and UPDATE_ENTRY in app.menu()
            and daemon.in_place(),
            f"{what}: the update waits, and the daemon is left running "
            f"({installed_version(app.root)}, {app.menu()}, exit {running.poll()})",
        )
        expect(
            len(daemon.asked()) == 1,
            f"{what}: the app does not ask again at once ({daemon.asked()})",
        )
        # The request ended a minute short of the five ago.
        daemon.give(ended_ago=QUIET_SECONDS - 60)
        expect(
            until(lambda: len(daemon.asked()) >= 2, ASK_AGAIN_SECONDS + 45),
            f"{what}: about a minute later the app asks again ({daemon.asked()})",
        )
        expect(
            daemon.asked()[1:2] == [{"answer": "no", "quiet": QUIET_SECONDS}]
            and installed_version(app.root) == releases.version(3)
            and running.poll() is None,
            f"{what}: a request that ended four minutes ago still holds it "
            f"({daemon.asked()}, {installed_version(app.root)})",
        )
        # And now the whole five.
        daemon.give(ended_ago=QUIET_SECONDS + 1)
        expect(
            goes_in(app, running, releases.version(4)),
            f"{what}: once the five minutes are past, the daemon stops and the update goes "
            f"in ({daemon.asked()}, {app.said()})",
        )
        expect(
            [asked.get("answer") for asked in daemon.asked()] == ["no", "no", "stops"],
            f"{what}: the daemon was asked three times, and stopped the third "
            f"({daemon.asked()})",
        )
        check_in_place(app, releases, 4, what)
        expect(
            not daemon.in_place(),
            f"{what}: the new version brought its own {NAME}.exe",
        )
        # The app that held it has ended, and the one the updater started
        # is another process: Windows ends what a job holds within a
        # moment of the job's close, so this is long after.
        expect(
            left is not None and daemon.left_running() == left,
            f"{what}: what the daemon had left running is still running after the app "
            f"ended for the update, as an app opened on this computer for a person is "
            f"(process {left}: {program_of(left) if left is not None else ''!r})",
        )
    finally:
        daemon.end_what_was_left()
        daemon.give(exit=True)
        expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()
        daemon.take_out()


def check_update_at_the_next_start(app: App, releases: Releases) -> None:
    """A version that was fetched and could not go in: held while another
    program of the app is open from the install, and then, at a start,
    while a daemon runs that the app did not start. It goes in at the
    next start with neither."""
    what = "an update held by another program of the app"
    folder = app.state_folder()
    if folder is None:
        return
    # A program of the install that stays open: its consent dialog, which
    # waits for an answer nobody gives.
    holder = subprocess.Popen(
        [str(app.shim), "--packaged-helper", "consent-dialog", "The setup check", "Stays open."],
        env=app.env,
        cwd=app.work,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # A console program: with no console of the check's to share, it
        # would be given a window of its own.
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    app.watch.allowed.add(holder.pid)
    app.new_log_lines()
    running = app.start(str(releases.feeds[5]))
    try:
        expect(
            until(lambda: UPDATE_ENTRY in app.menu(), PATIENCE),
            f"{what}: the update is fetched and waits ({app.menu()})",
        )
        line = app.logged("still running from the app's folder", 90)
        expect(
            line is not None and f"{NAME}.exe (process {holder.pid})" in line,
            f"{what}: the app hands nothing over, and its log names the program ({line!r})",
        )
        expect(
            holder.poll() is None
            and running.poll() is None
            and installed_version(app.root) == releases.version(4)
            and UPDATE_ENTRY in app.menu(),
            f"{what}: the program is left running, and the update waits "
            f"(exit {holder.poll()}, {installed_version(app.root)}, {app.menu()})",
        )
        # The program is the check's to end, before the app is asked to
        # quit and nothing of the install may be left running.
        holder.kill()
        holder.wait()
        expect(app.quit(), f"{what}: the app quits with the update waiting ({app.running()})")
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait()
        if running.poll() is None:
            running.kill()
    expect(
        installed_version(app.root) == releases.version(4),
        f"{what}: quitting put nothing in place ({installed_version(app.root)})",
    )

    what = "an update that waits at a start, with a daemon the app did not start"
    in_use = InUse(folder, busy=False)
    app.new_log_lines()
    again = app.start(None)
    try:
        expect(
            until(
                lambda: app.said().get("pid") == again.pid and UPDATE_ENTRY in app.menu(),
                PATIENCE,
            ),
            f"{what}: the app comes up, and its menu says an update is ready ({app.said()})",
        )
        expect(
            app.logged("so it is not put in place now", 30) is not None,
            f"{what}: its log says why the version was not put in place at the start",
        )
        time.sleep(12)
        expect(
            again.poll() is None
            and installed_version(app.root) == releases.version(4)
            and UPDATE_ENTRY in app.menu(),
            f"{what}: twelve seconds on it still waits, though that daemon says nothing is "
            f"using the computer ({installed_version(app.root)}, exit {again.poll()})",
        )
        expect(
            not in_use.asked_of_it(),
            f"{what}: and the app asked nothing of that daemon ({in_use.asked_of_it()})",
        )
        expect(app.quit(), f"{what}: the app quits with the update waiting ({app.running()})")
    finally:
        in_use.stop()
        if again.poll() is None:
            again.kill()

    what = "an update fetched before the app ended"
    app.new_log_lines()
    again = app.start(None)
    try:
        first: int | None = again.wait(60)
    except subprocess.TimeoutExpired:
        first = None
    expect(
        first == 0,
        f"{what}: with nothing else running, the next start hands the update over and ends "
        f"at once (exit {first})",
    )
    app.new_audit_log()
    expect(
        restarted_as(app, again.pid, releases.version(5)),
        f"{what}: and the app comes up as the new version ({app.said()})",
    )
    expect(
        app.settled(),
        f"{what}: in the tray, as a start with nothing to put in place "
        f"({app.said().get('tooltip')!r})",
    )
    lines = app.new_log_lines()
    handed = [index for index, line in enumerate(lines) if "which was fetched earlier" in line]
    updated = [index for index, line in enumerate(lines) if "Updated: this is version" in line]
    expect(
        bool(handed) and bool(updated) and handed[0] < updated[0],
        f"{what}: the log says it was put in place at the start, then which version runs",
    )
    check_in_place(app, releases, 5, what)


def check_update_not_behind_a_look(app: App, releases: Releases) -> None:
    """A version that is ready is not put in place while the app is
    looking for a newer one. The look here is at an address that takes
    the connection and gives no answer (NoAnswer), so it is under way for
    as long as the check likes, as a look is for the whole of a download.

    The version is fetched first, with a daemon running that the app did
    not start, which holds it back. The app is then started to look at
    that address, and the daemon ends: nothing else holds the version."""
    what = "an update that is ready while the app looks for a newer one"
    folder = app.state_folder()
    if folder is None:
        return
    expect(app.quit(), f"{what}: the app the last update started quits ({app.running()})")
    in_use: InUse | None = InUse(folder, busy=False)
    no_answer: NoAnswer | None = None
    again: subprocess.Popen[bytes] | None = None
    running = app.start(str(releases.feeds[6]))
    try:
        expect(
            until(
                lambda: app.said().get("pid") == running.pid and UPDATE_ENTRY in app.menu(),
                PATIENCE,
            ),
            f"{what}: the next version is fetched, and waits while a daemon runs that the app "
            f"did not start ({app.menu()})",
        )
        expect(app.quit(), f"{what}: the app quits with the update waiting ({app.running()})")
        no_answer = NoAnswer()
        app.new_log_lines()
        again = app.start(no_answer.address)
        expect(
            until(
                lambda: app.said().get("pid") == again.pid and UPDATE_ENTRY in app.menu(),
                PATIENCE,
            ),
            f"{what}: the app comes up, and its menu says an update is ready ({app.said()})",
        )
        expect(
            until(lambda: no_answer.asked() >= 1, PATIENCE),
            f"{what}: the app's look is under way: it asked at {no_answer.address}, and has no "
            f"answer ({no_answer.asked()})",
        )
        # The daemon that held the version back ends: nothing is using the
        # computer, and nothing but the look is in the way.
        in_use.stop()
        in_use = None
        line = app.logged("the app is looking for a newer one right now", 30)
        expect(
            line is not None and f"Version {releases.version(6)} waits" in line,
            f"{what}: the app puts the version off, and its log says why ({line!r})",
        )
        time.sleep(8)
        said = app.said()
        expect(
            again.poll() is None
            and installed_version(app.root) == releases.version(5)
            and UPDATE_ENTRY in app.menu()
            and "Installing an update" not in str(said.get("tooltip")),
            f"{what}: eight seconds on nothing was handed over, and the app is in the tray as "
            f"before, with the update in its menu ({installed_version(app.root)}, "
            f"exit {again.poll()}, {said.get('tooltip')!r})",
        )
        expect(
            no_answer.asked() >= 1 and app.logged("could not be put in place", 1) is None,
            f"{what}: the look is still under way, and nothing was tried and failed",
        )
        no_answer.let_go()
        expect(
            app.logged("Could not look for an update", 60) is not None,
            f"{what}: the look ends with no answer, which is one line in the log",
        )
        expect(
            goes_in(app, again, releases.version(6)),
            f"{what}: about a minute after it was put off the app tries again, and the "
            f"version goes in (exit {again.poll()}, {app.said()})",
        )
        check_in_place(app, releases, 6, what)
        expect(
            app.settled(),
            f"{what}: and the app is in the tray as after any update "
            f"({app.said().get('tooltip')!r})",
        )
        expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
    finally:
        if no_answer is not None:
            no_answer.let_go()
        if in_use is not None:
            in_use.stop()
        for started in (running, again):
            if started is not None and started.poll() is None:
                started.kill()


def check_update_not_under_a_dialog(app: App, releases: Releases) -> None:
    """A first start whose Setup is from before the newest release: the
    newer version is fetched while the first start's dialog is up, and
    nothing is using the computer, since nobody has signed in. It waits
    for the dialog's answer.

    The first start is made one as an install makes it: by the app's own
    start for the install's moment, which leaves the note. That start is
    made with the app's log held by another program, which a start of
    Velopack's own has to get past: it does its work with nothing logged."""
    what = "a start of Velopack's own whose log can't be opened"
    note = app.own / "tray" / "first-start"
    expect(not note.exists(), f"{what}: before it, no start is noted as the first")
    with held_alone(app.logs / "tray.log"):
        try:
            (app.logs / "tray.log").open("ab").close()
            opened = True
        except OSError:
            opened = False
        expect(not opened, f"{what}: the app's log can't be opened while another program holds it")
        ended = ends(
            [str(app.tray), "--veloapp-install", releases.version(6)],
            env=app.env,
            cwd=app.work,
            seconds=60,
        )
    expect(
        ended == 0 and note.is_file(),
        f"{what}: the install's start still ends with 0, and leaves its note that the next "
        f"start is the first (exit {ended})",
    )

    what = "an update while the first start's dialog is up"
    app.new_log_lines()
    running = app.start(str(releases.feeds[7]))
    try:
        expect(
            until(lambda: "dialog" in app.said() and bool(dialogs_of(running.pid)), PATIENCE),
            f"{what}: the start is a first start, and shows its dialog "
            f"({(app.said().get('dialog') or {}).get('heading')!r})",
        )
        expect(app.watch.expect_one_dialog(running.pid), f"{what}: and no second one with it")
        expect(
            until(lambda: UPDATE_ENTRY in app.menu(), PATIENCE),
            f"{what}: the newer version is fetched meanwhile, and the menu says so "
            f"({app.menu()})",
        )
        expect(
            "Not signed in." in str(app.said().get("tooltip")),
            f"{what}: nobody has signed in, so no daemon runs and nothing is using the "
            f"computer ({app.said().get('tooltip')!r})",
        )
        time.sleep(10)
        expect(
            running.poll() is None
            and len(dialogs_of(running.pid)) == 1
            and "dialog" in app.said()
            and installed_version(app.root) == releases.version(6)
            and UPDATE_ENTRY in app.menu(),
            f"{what}: ten seconds on the dialog is still up, the app runs, and the version "
            f"waits ({installed_version(app.root)}, exit {running.poll()})",
        )

        def closed() -> bool:
            for window in dialogs_of(running.pid):
                press(window, NOT_NOW_BUTTON)
            return running.poll() is not None or not dialogs_of(running.pid)

        expect(until(closed, 30), f"{what}: Not now closes the dialog")
        expect(
            goes_in(app, running, releases.version(7)),
            f"{what}: with the dialog answered, the version goes in "
            f"(exit {running.poll()}, {app.said()})",
        )
        check_in_place(app, releases, 7, what)
        time.sleep(3)
        again = app.pid()
        expect(
            again is not None and not dialogs_of(again) and "dialog" not in app.said(),
            f"{what}: and the app the updater started shows no dialog",
        )
        expect(
            app.settled(),
            f"{what}: it is in the tray as after any update ({app.said().get('tooltip')!r})",
        )
    finally:
        if running.poll() is None:
            running.kill()


def check_a_removals_name_alone(app: App) -> None:
    """`autogpt-tray.exe --veloapp-uninstall`, as somebody might type it:
    not a start of Velopack's, which always gives a version after the
    name. Nothing is removed."""
    what = "the name of the removal's start, with no version"
    at_login = starts_at_login()
    kept = app.own / "tray" / SIGN_INS
    expect(
        at_login is not None and kept.is_file() and app.state_folder() is not None,
        f"{what}: before it, the app starts at login and has its own state ({at_login!r})",
    )
    app.new_log_lines()
    for given in (["--veloapp-uninstall"], ["--veloapp-uninstall", "now"]):
        ended = ends([str(app.tray), *given], env=app.env, cwd=app.work, seconds=60)
        expect(
            ended == 2,
            f"{what}: {' '.join(given)} is refused as an option the app does not know "
            f"(exit {ended})",
        )
    expect(
        starts_at_login() == at_login and kept.is_file() and app.state_folder() is not None,
        f"{what}: start at login, the list of sign-ins and the app's state are as they were "
        f"({starts_at_login()!r})",
    )
    expect(
        app.logged("Started for --veloapp-uninstall", 3) is None and app.tray.is_file(),
        f"{what}: and the app did not take it for a removal",
    )


def check_removal(app: App, keychain: Keychain, scratch: Path) -> None:
    """Windows' own way: the command its list of installed apps keeps,
    while the app is running. The app was last started with a config file
    that named another address, signed in there, and the file is gone by
    the time the app is removed."""
    what = "removing the app"
    expect(app.quit(), f"{what}: the app the last update started quits ({app.running()})")
    state = app.own / "state"
    autogpt = AutoGPT()
    config = scratch / "another-address.toml"
    config.write_text(f'platform_url = "{autogpt.address}"\n', encoding="utf-8")
    revoke_url = f"{autogpt.address}/api/oauth/revoke"
    app.new_audit_log()
    running = subprocess.Popen(
        [str(app.tray), "--config", str(config)],
        env=dict(keychain.env, AUTOGPT_SHIM_UPDATE_SOURCE=str(app.nowhere)),
        cwd=app.work,
        stdin=subprocess.DEVNULL,
    )
    try:
        expect(
            app.settled(running.pid),
            f"{what}: the app is started for another address, by a config file "
            f"({app.said().get('tooltip')!r})",
        )
        written = [
            one
            for one in _a_list(app.own / "tray" / SIGN_INS)
            if isinstance(one, dict) and one.get("revoke_url") == revoke_url
        ]
        expect(
            len(written) == 1
            and set(written[0]) == {"service", "entry", "revoke_url", "client_id", "state"},
            f"{what}: the app wrote down where that address's sign-in is kept, where it is "
            f"ended and which folder its state is in, and no more ({written})",
        )
        started_for = sorted(folder.name for folder in state.iterdir() if folder.is_dir())
        expect(
            len(started_for) == 2 and bool(written) and written[0].get("state") in started_for,
            f"{what}: the app has a state folder for each of the two addresses it was "
            f"started for, this start's among them ({started_for})",
        )
        # A daemon for another address, which this app was never started
        # for: paused, as `autogpt-shim pause` leaves it wherever it runs.
        paused = run(
            [str(app.shim), "--platform-url", ANOTHER_PLATFORM, "pause"],
            env=app.env,
            cwd=app.work,
            no_window=True,
        )
        theirs = [
            folder
            for folder in state.iterdir()
            if folder.is_dir() and folder.name not in started_for
        ]
        expect(
            paused.returncode == 0 and len(theirs) == 1 and (theirs[0] / "paused").is_file(),
            f"{what}: a daemon for another address is paused, and keeps that in a state "
            f"folder of its own ({paused.stderr!r}, {[folder.name for folder in theirs]})",
        )
        if written:
            keychain.keep(
                written[0]["service"],
                written[0]["entry"],
                a_sign_in(revoke_url, written[0]["client_id"], "the-check's-access", "its-refresh"),
            )
        config.unlink()
        command = listed().get("QuietUninstallString", "")
        expect(
            str(app.root / "Update.exe") in command and "--uninstall" in command,
            f"{what}: Windows is given the install's own command for it ({command!r})",
        )
        expect(
            bool(app.running()), f"{what}: the app is running when it is removed ({app.running()})"
        )
        expect(starts_at_login() is not None, f"{what}: and starts at login")
        if not command:
            return
        removed = subprocess.run(command, env=keychain.env, cwd=app.work, timeout=300, check=False)
        expect(removed.returncode == 0, f"{what}: the command ends with 0 ({removed.returncode})")
        expect(
            until(lambda: not app.root.exists(), 60),
            f"{what}: the install's folder is gone "
            f"({sorted(path.name for path in app.root.iterdir()) if app.root.exists() else []})",
        )
        expect(not listed(), f"{what}: it is out of Windows' list of installed apps ({listed()})")
        expect(not start_menu_entry().exists(), f"{what}: the Start menu's entry is gone")
        expect(
            starts_at_login() is None,
            f"{what}: nothing of it starts at login ({starts_at_login()!r})",
        )
        expect(app.nothing_runs(30), f"{what}: no program of it is left running ({app.running()})")
        expect(
            not (app.own / "tray").exists()
            and not [name for name in started_for if (state / name).exists()],
            f"{what}: the app's own state went with it: its own folder, and the state folder "
            f"of each address it was started for",
        )
        left = sorted(folder.name for folder in state.iterdir()) if state.is_dir() else []
        expect(
            len(theirs) == 1 and left == [theirs[0].name] and (theirs[0] / "paused").is_file(),
            f"{what}: the state folder of the address it was never started for is left, and "
            f"that daemon is still paused ({left})",
        )
        expect(
            (app.logs / "tray.log").is_file()
            and app.logged("Started for --veloapp-uninstall", 5) is not None,
            f"{what}: the logs are left, and say that the app was started for its removal",
        )
        what = "removing the app, with the config file that named its address gone"
        expect(not config.exists(), f"{what}: the file is gone")
        # The two are sent at the same time, and arrive in either order.
        sent = sorted(
            (path, str(body.get("token")), str(body.get("token_type_hint")))
            for path, body in autogpt.asked
        )
        expect(
            sent
            == [
                ("/api/oauth/revoke", "its-refresh", "refresh_token"),
                ("/api/oauth/revoke", "the-check's-access", "access_token"),
            ],
            f"{what}: AutoGPT is asked at that address to end the sign-in ({sent})",
        )
        if written:
            name = [written[0]["service"], written[0]["entry"]]
            expect(
                name in keychain.deleted()
                and written[0]["entry"] not in keychain.kept().get(written[0]["service"], {}),
                f"{what}: and the sign-in is deleted from the keychain "
                f"({keychain.deleted()}, {sorted(keychain.kept())})",
            )
    finally:
        autogpt.stop()
        if running.poll() is None:
            running.kill()


def _a_list(file: Path) -> list[Any]:
    try:
        held = json.loads(file.read_bytes())
    except (OSError, ValueError):
        return []
    return held if isinstance(held, list) else []


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help="the build Setup was made from")
    parser.add_argument("--setup", type=Path, required=True, help="the folder Setup is in")
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build" / "windows-setup",
        help="the folder scripts/pack_windows_setup.py worked in, which holds vpk",
    )
    parser.add_argument("--release", metavar="TAG", help="the release the build was made for")
    parser.add_argument("--build-number", type=int, default=0, metavar="N")
    parser.add_argument(
        "--pictures",
        type=Path,
        metavar="DIR",
        help="keep a picture of the first start's window here, for each thing it can have "
        "to say, at each scaling and light and dark",
    )
    parser.add_argument(
        "--keep-next",
        type=Path,
        metavar="DIR",
        help="keep the first later version's package and feed here, for trying an update "
        "by hand: point an installed app's update_source setting at the folder",
    )
    if sys.argv[1:2] == [STAND_IN_OPTION] and len(sys.argv) == 4:
        # Started by the stand-in program, as the app's own daemon.
        raise SystemExit(stand_in_daemon(Path(sys.argv[2]), int(sys.argv[3])))
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Setup is for Windows, and is checked on Windows.")
    # The check's own look at the screen is of its real pixels, at any
    # scaling of the display.
    desktop.see_real_pixels()
    administrator, kind = desktop.runs_as_an_administrator()
    if administrator and kind == STARTED_SO_THIS_ONCE:
        raise SystemExit(
            "This check was started as an administrator, by an account that runs programs "
            "as the person otherwise. Start it as yourself: the app it starts would say at "
            "each of its starts that it runs as an administrator, where the check expects "
            "a later start to say nothing."
        )
    if administrator:
        print(
            "note  every program of this account runs as an administrator, this check among "
            "them: the app is started as it is, where its first window must say so, and as "
            "a person starts it for that window's cases",
            flush=True,
        )
    if args.release is not None and not RELEASE_TAG.fullmatch(args.release):
        parser.error(f"{args.release!r} is not a release's tag as a build records one")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    archive: Path = args.archive.resolve()
    target = build_check.target_of(archive)
    version = (
        pack.version_of_release(args.release)
        if args.release is not None
        else pack.version_of_no_release(args.build_number)
    )
    setup = args.setup.resolve() / pack.SETUP
    held = sorted(path.name for path in args.setup.resolve().iterdir())
    wanted = sorted(
        name
        for file in (pack.SETUP, pack.package_name(version), pack.FEED)
        for name in (file, f"{file}.sha256")
    )
    expect(held == wanted, f"Setup's folder holds Setup, the package and the feed for {version}")
    megabytes = setup.stat().st_size / 1_000_000 if setup.is_file() else 0.0
    feed = json.loads((args.setup.resolve() / pack.FEED).read_text(encoding="utf-8-sig"))
    package = args.setup.resolve() / pack.package_name(version)
    expect(
        feed_lists(feed, package, version),
        f"the feed lists the one whole package, {package.name}, by its SHA-256 and its "
        f"size ({feed.get('Assets') if isinstance(feed, dict) else feed})",
    )
    signing = signing_of(args.work.resolve())
    signer = signer_to_expect(os.environ.get(SIGNER), signing)
    root = install_root()
    task = run(
        ["schtasks", "/Query", "/TN", build_check.AUTOSTART_TASK],
        env=dict(os.environ),
        cwd=archive.parent,
        no_window=True,
    )
    clear = not root.exists() and not listed() and task.returncode != 0
    expect(
        clear,
        f"this account doesn't have the app, nor the shim's autostart task: the check "
        f"installs the app and removes it, so it is run only where there is neither "
        f"({root}, {bool(listed())}, schtasks exit {task.returncode})",
    )
    if not clear or failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))

    try:
        at_login_kept, at_login_kind = kept_at_login() or (None, None)
    except OSError as exc:
        raise SystemExit(
            f"What this account starts at login could not be read ({exc}), so it could not "
            "be put back after the check. Nothing was installed."
        ) from exc
    # As starts_at_login gives it, for what the checks compare it with.
    at_login = None if at_login_kept is None else str(at_login_kept)
    # What is there before the check and is not the check's to take away:
    # Velopack's log of an earlier install on this account, and a Start
    # menu entry of the same name as the app's. Each is kept whole, to be
    # put back as it was.
    log_before = velopack_log().read_bytes() if velopack_log().is_file() else None
    try:
        shortcut_before = read_shortcut(start_menu_entry())
    except OSError as exc:
        raise SystemExit(
            f"The Start menu's entry {start_menu_entry()} is there and can't be read ({exc}), "
            "so it could not be put back after the check. Nothing was installed."
        ) from exc
    scratch = Path(tempfile.mkdtemp(prefix="autogpt-setup-check-")).resolve()
    if administrator:
        # The check's folder is made for its owner alone, and what an
        # administrator's program makes is the administrators' group's:
        # the app started as a person is to keep its own there as well.
        account = f"{os.environ.get('USERDOMAIN', '.')}\\{os.environ['USERNAME']}"
        granted = run(
            ["icacls", str(scratch), "/grant", f"{account}:(OI)(CI)F"],
            env=dict(os.environ),
            cwd=scratch,
            no_window=True,
        )
        expect(
            granted.returncode == 0,
            f"the check's own folder is the account's to write in, started as a person too "
            f"({granted.stdout.strip()} {granted.stderr.strip()})",
        )
    watch: Watch | None = None
    # The app's own folders are the check's: the folders its logs and its
    # config are in (LOCALAPPDATA, APPDATA) and a folder of the shim's own,
    # all in the scratch folder, and keyring's backend that keeps nothing,
    # so that this account's Credential Manager is neither read nor
    # written. The profile itself is the account's real one: Windows finds
    # the folder Setup installs into by it (a profile that is not there
    # stops Setup with "The system cannot find the path specified"), and
    # the install is to be where a person's is.
    _env, at_home, _work, marker = hostile_environment(scratch)
    env = dict(
        at_home,
        USERPROFILE=os.environ["USERPROFILE"],
        AUTOGPT_SHIM_FALLBACK_DIR=str(scratch / "own"),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    )
    env.pop("HOME", None)
    try:
        # A keychain of the check's own, for the one start that signs in.
        keychain = Keychain(scratch, env)
        build = unpack(archive, scratch / "unpacked")
        vpk = args.work.resolve() / "vpk-tool" / "vpk.exe"
        if not vpk.is_file():
            vpk = pack.fetch_vpk(scratch / "vpk")
        releases = Releases(build, version, vpk, scratch)
        for number in range(1, 8):
            releases.make(number)
        if args.keep_next is not None:
            kept = args.keep_next.resolve()
            kept.mkdir(parents=True, exist_ok=True)
            for name in (pack.package_name(releases.version(1)), pack.FEED):
                shutil.copy2(releases.feeds[1] / name, kept / name)

        # A console window is seen here when a program gets one: without
        # that, seeing none below would prove nothing.
        before = set(console_windows())
        with_a_console = subprocess.Popen(
            ["cmd.exe", "/c", "ping -n 8 127.0.0.1 >nul"],
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
        seen = until(lambda: bool(set(console_windows()) - before), 15)
        with_a_console.kill()
        with_a_console.wait()
        expect(seen, "this desktop shows a console window when a program is given one")
        until(lambda: set(console_windows()) <= before, 15)

        def ours(program: str) -> bool:
            inside = os.path.normcase(program).startswith(os.path.normcase(str(root)) + os.sep)
            return inside or os.path.normcase(program) == os.path.normcase(str(setup))

        watch = Watch(ours)
        app = App(root, env, scratch, watch, administrator=administrator)
        if check_install(
            setup, app, build, package, signing, scratch, version, target, at_login, signer
        ):
            looks = Looks(args.pictures.resolve() if args.pictures is not None else None)
            check_first_start(app, version, looks)
            check_later_start(app)
            check_the_first_window_in_each_case(app, looks, scratch)
            wanted_at_login = subprocess.list2cmdline([str(app.tray), *app.platform])
            changed = releases.with_a_package_that_is_not_the_feeds(1)
            check_a_look_that_fails(app, "no network", NO_NETWORK, "Network error", version)
            check_a_look_that_fails(
                app, "a release with no Windows files", NO_SUCH_RELEASE, "404", version
            )
            check_a_look_that_fails(
                app,
                "a package that is not the one its feed describes",
                str(changed),
                "Checksum did not match",
                version,
            )
            expect(
                not list((root / "packages").glob("*check*.nupkg")),
                "the package that didn't match was not kept as one to put in place",
            )
            # A folder where the package would be written to: the write
            # fails, as it does on a full disk.
            in_the_way = (
                root
                / "packages"
                / (pack.package_name(releases.version(1)).removesuffix(".nupkg") + ".partial")
            )
            with contextlib.suppress(OSError):
                # What the fetch before this one left there.
                in_the_way.unlink()
            in_the_way.mkdir()
            check_a_look_that_fails(
                app, "a package that can't be written", str(releases.feeds[1]), "IO error", version
            )
            in_the_way.rmdir()
            with held_alone(root / "packages" / ".velopack_lock"):
                check_a_look_that_fails(
                    app,
                    "an update of Velopack's already under way",
                    str(releases.feeds[1]),
                    "",
                    version,
                )
            check_update_while_idle(app, releases, wanted_at_login)
            check_two_releases_behind(app, releases)
            check_update_the_daemon_decides(app, releases, scratch)
            check_update_at_the_next_start(app, releases)
            check_update_not_behind_a_look(app, releases)
            check_update_not_under_a_dialog(app, releases)
            check_a_removals_name_alone(app)
            check_removal(app, keychain, scratch)
        watch.stop()
        expect(
            watch.failed is None,
            f"the desktop's windows could be listed all the while ({watch.failed!r})",
        )
        expect(
            not watch.consoles,
            f"no console window appeared from Setup to the removal "
            f"({sorted(watch.consoles.values())})",
        )
        expect(
            not watch.unexpected(),
            f"no window of the app's or of Velopack's appeared but the first start's dialog "
            f"({watch.unexpected()})",
        )
        expect(not marker.exists(), "nothing of this machine's Python settings was read")
        if failures:
            for log in [*sorted((scratch / "home").rglob("*.log")), velopack_log()]:
                if log.is_file():
                    text = log.read_text(encoding="utf-8", errors="replace")
                    print(f"--- {log.name}\n{text[-6000:]}", flush=True)
    finally:
        if watch is not None:
            watch.stop()
        # Whatever happened, the account is left as it was found.
        updater = root / "Update.exe"
        if updater.is_file():
            uninstall = [str(updater), "--uninstall", "--silent"]
            as_found(
                "run the uninstaller to its end",
                lambda: subprocess.run(uninstall, env=env, timeout=300, check=False),
            )
            until(lambda: not root.exists(), 60)
        shutil.rmtree(root, ignore_errors=True)
        # Where Setup left its entries with no updater that could take
        # them away again (a Setup that stopped part way), or the updater
        # didn't: the check takes them away itself.
        for left in left_by_setup(
            listed_now=bool(listed()),
            shortcut_now=start_menu_entry().exists(),
            shortcut_before=shortcut_before is not None,
        ):
            print(f"note  taking away what the uninstaller left: {left}", flush=True)
        if listed():
            remove_installed_entry()
        # The Start menu's entry of the app's name: as it was before the
        # check, byte for byte, or gone if there was none.
        try:
            done = put_shortcut_back(start_menu_entry(), shortcut_before)
        except OSError as exc:
            done = f"could not leave the Start menu's entry as it was: {exc}"
        if done is not None:
            print(f"note  {done}", flush=True)
        as_found(
            "put back what this account starts at login",
            lambda: set_starts_at_login(at_login_kept, at_login_kind),
        )
        # Velopack's log: as it was before the check, or gone if there
        # was none.
        with contextlib.suppress(OSError):
            if log_before is None:
                velopack_log().unlink()
            else:
                velopack_log().write_bytes(log_before)
        shutil.rmtree(scratch, ignore_errors=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"### {pack.SETUP}\n\n{megabytes:.1f} MB, version {version}\n\n")
    if failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))
    print(f"\n{pack.SETUP}: every check passed ({megabytes:.1f} MB, version {version})")


if __name__ == "__main__":
    main()
