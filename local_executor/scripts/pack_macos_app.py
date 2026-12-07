#!/usr/bin/env python3
"""Make the Mac's installer out of the app that was checked.

    python scripts/pack_macos_app.py dist/AutoGPT-macos-arm64.zip --out dist/mac-setup

writes three files into `dist/mac-setup`, which must be empty or not there:

- `AutoGPTLocalPC-osx-arm64-Setup.pkg`: the one file a person downloads
  and opens. macOS's own Installer puts `AutoGPT.app` into the account's
  Applications folder (`~/Applications`), with no administrator, and
  opens it.
- `AutoGPTLocalPC-<version>-osx-arm64-full.nupkg`: the same app as a
  package, which an installed app fetches to update itself.
- `releases.osx-arm64.json`: the feed, which names that package, its size
  and its SHA-256. An installed app reads it to learn whether there is a
  newer version, and checks the package it fetched against it.

Velopack makes the package and the feed (https://velopack.io, MIT), as it
does for Windows (scripts/pack_windows_setup.py): `vpk pack` takes the
app as scripts/build_standalone.py made it, puts its updater among the
app's programs (`Contents/MacOS/UpdateMac`) and a note of the version
beside it, and packs that. The installer holds the same app, with the
updater in it.

The installer is made here, with the two tools of macOS that vpk's own
installer is made with (`pkgbuild`, `productbuild`), and not by vpk. vpk's
installs for every account of the Mac unless a person chooses otherwise:
into `/Applications`, as the administrator, whose files the app's own
account can't replace. The updater puts a newer app where the old one is
with the rights of the account the app runs as, and is told to ask
nothing, so an app installed that way would never be updated. This one
installs for the account that opens it, and offers nothing else
(DOMAINS). Run again over an app that is running, it has that app quit
first (PREINSTALL). It opens the app only once macOS's Installer is done
with it (POSTINSTALL), so that macOS has nothing to ask.

`vpk` is a .NET tool, so this needs `dotnet` on PATH (a GitHub macOS
runner has it). The tool is fetched and checked as for Windows.

--release <tag> is for a build that was made for that platform release:
its version is the release's. Without it the version is `0.0.1-dev.<n>`,
which is lower than any release's.

Nothing is signed unless the environment says how (SIGNING): an identity
is a setting of the job, and none is kept in the repository.

macOS only, on Apple silicon: the app is made for no other Mac.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from build_standalone import MAC_APP, MAC_APP_PROGRAM, MAC_BUNDLE_ID, RELEASE_TAG, ROOT
from pack_windows_setup import (
    AUTHORS,
    PACK_ID,
    dotnet_environment,
    fetch_vpk,
    run,
    sha256,
    version_of_no_release,
    version_of_release,
)

# The app's name, as macOS shows it: vpk names the app's folder in the
# package after this title, and the installed app must be `AutoGPT.app`,
# since the entry that starts it at login names the app by its path
# (tray/macos.py).
TITLE = "AutoGPT"
# The processor the app is for, as Velopack names it, and the channel: an
# installed app looks for `releases.<channel>.json` (CHANNELS in
# tray/updates.py, which a test holds to this). Named for the processor,
# as Windows' is, so that every OS's files stand side by side on a release.
RUNTIME = "osx-arm64"
CHANNEL = "osx-arm64"
# Velopack's updater, which vpk puts among the app's programs, and its note
# of the version, in the app's resources.
UPDATER = Path("Contents", "MacOS", "UpdateMac")
VERSION_NOTE = Path("Contents", "Resources", "sq.version")

SETUP = f"{PACK_ID}-{CHANNEL}-Setup.pkg"
FEED = f"releases.{CHANNEL}.json"
# What vpk calls the app as a download that is not installed: a zip of the
# app with the updater in it. Not kept: it is what the installer is made
# from.
PORTABLE = f"{PACK_ID}-{CHANNEL}-Portable.zip"
# What macOS's Installer knows this installer's one part by, and keeps a
# receipt under: the app's identifier, and what it is.
COMPONENT = f"{MAC_BUNDLE_ID}.pkg"
# Where the Installer puts the app, under the folder it installs for: the
# account's home, so `~/Applications`.
INSTALL_LOCATION = "/Applications"
# For whom the Installer may install: the account that opened it, and
# nobody else. Not the whole Mac, which takes an administrator and leaves
# an app its own account can't update, and not a folder of a person's
# choosing, which the entry that starts the app at login would then name.
DOMAINS = (
    '<domains enable_anywhere="false" enable_currentUserHome="true" enable_localSystem="false"/>'
)
# How long what runs from an app has to stop once it was asked to, before
# the Installer's script ends it: as long as the app's own watcher gives a
# connection (STOP_GRACE_SECONDS in tray/macos.py, which a test holds this
# to), in looks half a second apart.
STOP_GRACE_SECONDS = 20
STOP_LOOKS = STOP_GRACE_SECONDS * 2
# What the Installer runs before it puts the app in place, as the account
# it installs for: an app that runs from where this one goes is asked to
# quit, as its menu's Quit does, and what still runs from it afterwards is
# asked to stop, and ended if it has not stopped in time. The Installer
# would otherwise change the files under a running app, which would run on
# from a mix of two versions, and the app it opens afterwards would find
# one running and end.
#
# What runs from the app is told by the file each process's program is
# (`ps`, as tray/macos.py asks it), held to the app's folder as it is
# written and as it resolves, letter for letter: never as a pattern, which
# a home folder's name with a bracket or a star in it is a broken or a wide
# one. Where the processes can't be listed, or something still runs from
# the app at the end, the script ends with 1 and the Installer changes
# nothing: "could not tell" is never "nothing runs". `$2` is where the
# Installer installs to.
PREINSTALL = f"""#!/bin/sh
app="$2/{MAC_APP}"
[ -d "$app" ] || exit 0
real=$(cd "$app" 2>/dev/null && pwd -P) || real="$app"

running() {{
    listed=$(/bin/ps -axo pid=,comm=) || return 1
    while read -r pid program; do
        case "$pid" in
            "" | *[!0-9]*) continue ;;
        esac
        case "$program" in
            "$app"/* | "$real"/*) echo "$pid" ;;
        esac
    done <<LISTED
$listed
LISTED
}}

if [ -x "$app/Contents/MacOS/{MAC_APP_PROGRAM}" ]; then
    "$app/Contents/MacOS/{MAC_APP_PROGRAM}" --quit >/dev/null 2>&1
fi
left=$(running) || exit 1
if [ -n "$left" ]; then
    kill $left 2>/dev/null
    looks={STOP_LOOKS}
    while [ -n "$left" ] && [ "$looks" -gt 0 ]; do
        /bin/sleep 0.5
        looks=$((looks - 1))
        left=$(running) || exit 1
    done
fi
if [ -n "$left" ]; then
    kill -KILL $left 2>/dev/null
    /bin/sleep 1
    left=$(running) || exit 1
fi
[ -z "$left" ] || exit 1
exit 0
"""
# What macOS's Installer writes when an install has ended, after all it does
# to what it installed (`Successfully wrote install history` in
# /var/log/install.log), and how long the script that opens the app waits
# for that: OPEN_LOOKS looks a quarter of a second apart, and then
# OPEN_AFTER_SECONDS more.
INSTALL_HISTORY = "/Library/Receipts/InstallHistory.plist"
OPEN_LOOKS = 40
OPEN_AFTER_SECONDS = 2
# What the Installer runs once the app is in place, as the account it
# installed for: an earlier install's fetched packages are taken away (a
# version fetched for that one must not go in over this one), and the app
# is opened, as a person would open it next. `$2` is where it installed to,
# and the account's home is that without the folder the app goes into
# (INSTALL_LOCATION): not `$HOME`, which is whatever the Installer's
# script was started with. Where `$2` is anything else, nothing is deleted.
#
# The app is opened only once the Installer has ended the install, and
# never by this script while it runs. From the moment an app has been
# opened, macOS asks its person before another program changes anything
# of it (App Management). The Installer is not done with the app when its
# scripts end: it then marks the app as touched and writes its receipt.
# With the app opened from here, that was a change to an opened app, and
# macOS asked "Installer.app would like to modify apps on your Mac", with
# Don't Allow as the button Return presses, on top of the app's own first
# window (SECRT-4000). So a part of this script that is left running
# waits until the Installer has written its history, which is the last it
# does, and opens the app a moment after. It holds none of the script's
# output open, or the Installer would wait for it. Where the history is
# never written, the app is opened when the looks have run out.
POSTINSTALL = f"""#!/bin/sh
home="${{2%{INSTALL_LOCATION}}}"
if [ -n "$home" ] && [ "$home" != "$2" ]; then
    rm -rf "$home/Library/Caches/velopack/{PACK_ID}"
fi
history={INSTALL_HISTORY}
was=$(/usr/bin/stat -f %m "$history" 2>/dev/null)
(
    looks={OPEN_LOOKS}
    while [ "$looks" -gt 0 ] && [ "$(/usr/bin/stat -f %m "$history" 2>/dev/null)" = "$was" ]; do
        /bin/sleep 0.25
        looks=$((looks - 1))
    done
    /bin/sleep {OPEN_AFTER_SECONDS}
    /usr/bin/open "$2/{MAC_APP}"
) </dev/null >/dev/null 2>&1 &
exit 0
"""

# How the files are signed, when the job's environment says: the identity
# vpk signs the app with (`codesign`), and the one the installer is signed
# with (`productbuild --sign`). With neither set, nothing is signed.
SIGN_APP = "AUTOGPT_SHIM_MAC_SIGN_APP_IDENTITY"
SIGN_INSTALLER = "AUTOGPT_SHIM_MAC_SIGN_INSTALLER_IDENTITY"
SIGNING = {SIGN_APP: "--signAppIdentity"}


def package_name(version: str) -> str:
    """The update package's file, as vpk names it."""
    return f"{PACK_ID}-{version}-{CHANNEL}-full.nupkg"


def signing_options(environ: dict[str, str] | None = None) -> list[str]:
    """The options that tell vpk how to sign the app, from the settings
    that are set (SIGNING), or none."""
    environ = dict(os.environ) if environ is None else environ
    options: list[str] = []
    for setting, option in SIGNING.items():
        if environ.get(setting, "").strip():
            # Each program of the app as the build signed it, and only what
            # vpk adds signed by vpk: signed all through, the driver would
            # lose its maker's signature.
            options += [option, environ[setting].strip(), "--signDisableDeep"]
    return options


def installer_identity(environ: dict[str, str] | None = None) -> str | None:
    """The identity the installer is signed with, or None for one that is
    not signed."""
    environ = dict(os.environ) if environ is None else environ
    return environ.get(SIGN_INSTALLER, "").strip() or None


def pack_command(vpk: Path, app: Path, version: str, out: Path, signing: list[str]) -> list[str]:
    """`vpk pack`, for the app at `app` as `version`."""
    return [
        str(vpk),
        # Plain lines, as a build's log takes them, and no look for a newer vpk.
        "--legacyConsole",
        "--skip-updates",
        "pack",
        *("--packId", PACK_ID),
        *("--packVersion", version),
        *("--packDir", str(app)),
        *("--mainExe", MAC_APP_PROGRAM),
        *("--packTitle", TITLE),
        *("--packAuthors", AUTHORS),
        *("--runtime", RUNTIME),
        *("--channel", CHANNEL),
        # Whole packages only, as for Windows: a release holds its own
        # files and no earlier release's.
        *("--delta", "None"),
        # vpk's own installer is not the one a person gets (the top of
        # this file). vpk makes one of the two or the other download, so
        # it makes the zip, which the installer here is made from.
        "--noInst",
        *("--outputDir", str(out)),
        *signing,
    ]


def unpack(archive: Path, into: Path) -> Path:
    """The app out of the file a build made, as a Mac unpacks it: the
    bytes that were checked, with the links inside an app kept."""
    into.mkdir(parents=True)
    subprocess.run(["/usr/bin/ditto", "-x", "-k", str(archive), str(into)], check=True)
    app = into / MAC_APP
    if not (app / "Contents" / "MacOS" / MAC_APP_PROGRAM).is_file():
        raise SystemExit(f"{archive.name} holds no {MAC_APP} with its program in it")
    return app


def pack(
    vpk: Path, app: Path, version: str, out: Path, signing: list[str] | None = None
) -> dict[str, Path]:
    """Have vpk make the package, the feed and the zip of the app for
    `version` in `out`, and return the three by what they are."""
    if out.exists() and any(out.iterdir()):
        # vpk reads the releases a folder already holds, and asks at a
        # terminal what to do about one of the same version.
        raise SystemExit(f"{out} is not empty. Give --out a folder that is, or one not there.")
    out.mkdir(parents=True, exist_ok=True)
    _dotnet, env = dotnet_environment()
    # Told what is on its command line and nothing else (pack_windows_setup).
    env = {name: value for name, value in env.items() if not name.upper().startswith("VPK_")}
    signing = signing_options() if signing is None else signing
    run(pack_command(vpk, app, version, out, signing), env=env)
    made = {"package": out / package_name(version), "feed": out / FEED, "portable": out / PORTABLE}
    for what, file in made.items():
        if not file.is_file():
            raise SystemExit(f"vpk left no {file.name} (the {what})")
    return made


def packed_app(portable: Path, into: Path) -> Path:
    """The app as vpk packed it, out of its zip: with the updater among its
    programs, and the note of its version."""
    into.mkdir(parents=True)
    subprocess.run(["/usr/bin/ditto", "-x", "-k", str(portable), str(into)], check=True)
    app = into / MAC_APP
    for held in (Path("Contents", "MacOS", MAC_APP_PROGRAM), UPDATER, VERSION_NOTE):
        if not (app / held).is_file():
            raise SystemExit(f"What vpk packed holds no {MAC_APP}/{held}")
    return app


def distribution(synthesized: str) -> str:
    """What the installer is told to offer: `synthesized`, as `productbuild
    --synthesize` writes it for the one part, with the app's name for its
    title (its windows say "Install AutoGPT") and the account's own home
    as the only place it installs for (DOMAINS)."""
    opening = synthesized.find("<installer-gui-script")
    after = synthesized.find(">", opening) + 1
    if opening < 0 or after <= 0:
        raise SystemExit("productbuild wrote no <installer-gui-script> to add a title to")
    added = f"\n    <title>{escape(TITLE)}</title>\n    {DOMAINS}"
    return synthesized[:after] + added + synthesized[after:]


def not_relocatable(analysed: bytes) -> bytes:
    """What `pkgbuild --analyze` says of the app, with the app kept where
    the installer puts it: macOS's Installer otherwise looks for a copy of
    the same app anywhere on the Mac and installs over that one, in
    whatever folder it is."""
    parts = plistlib.loads(analysed)
    if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
        raise SystemExit("pkgbuild found something else than the one app to install")
    parts[0]["BundleIsRelocatable"] = False
    return plistlib.dumps(parts)


def make_installer(app: Path, version: str, out: Path, work: Path, identity: str | None) -> Path:
    """The installer for the app at `app`, as `out`: one part, which puts
    the app into the Applications folder of the account that opens it and
    then opens the app."""
    payload, scripts, parts = work / "payload", work / "scripts", work / "parts"
    for folder in (payload, scripts, parts):
        folder.mkdir(parents=True)
    # With the links inside the app, and each file's mode.
    subprocess.run(["/usr/bin/ditto", str(app), str(payload / MAC_APP)], check=True)
    for name, text in (("preinstall", PREINSTALL), ("postinstall", POSTINSTALL)):
        script = scripts / name
        script.write_text(text, encoding="utf-8", newline="\n")
        script.chmod(0o755)
    component = work / "component.plist"
    env = dict(os.environ)
    run(["/usr/bin/pkgbuild", "--analyze", "--root", str(payload), str(component)], env=env)
    component.write_bytes(not_relocatable(component.read_bytes()))
    part = parts / "app.pkg"
    run(
        [
            "/usr/bin/pkgbuild",
            *("--root", str(payload)),
            *("--component-plist", str(component)),
            *("--scripts", str(scripts)),
            *("--identifier", COMPONENT),
            *("--version", version.split("-")[0]),
            *("--install-location", INSTALL_LOCATION),
            str(part),
        ],
        env=env,
    )
    described = work / "distribution.xml"
    run(
        ["/usr/bin/productbuild", "--synthesize", "--package", str(part), str(described)],
        env=env,
    )
    described.write_text(distribution(described.read_text(encoding="utf-8")), encoding="utf-8")
    command = [
        "/usr/bin/productbuild",
        *("--distribution", str(described)),
        *("--package-path", str(parts)),
    ]
    if identity is not None:
        command += ["--sign", identity]
    run([*command, str(out)], env=env)
    if not out.is_file():
        raise SystemExit(f"productbuild left no {out.name}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help="the checked app, AutoGPT-macos-arm64.zip")
    parser.add_argument("--out", type=Path, required=True, help="where the three files go")
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build" / "mac-setup",
        help="a folder for vpk and the unpacked app (emptied first)",
    )
    parser.add_argument(
        "--release",
        metavar="TAG",
        help="the platform release the build was made for, whose version the app takes",
    )
    parser.add_argument(
        "--build-number",
        type=int,
        default=0,
        metavar="N",
        help="for a build that is for no release: the N of its version, 0.0.1-dev.N",
    )
    parser.add_argument(
        "--version",
        metavar="VERSION",
        help="the version to pack the app as, in place of the release's or the build's: for "
        "a check that makes a later version of the same app",
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("The Mac's installer is made on a Mac.")
    if args.release is not None and not RELEASE_TAG.fullmatch(args.release):
        parser.error(f"{args.release!r} is not a release's tag as a build records one")
    version = args.version or (
        version_of_release(args.release)
        if args.release is not None
        else version_of_no_release(args.build_number)
    )
    work: Path = args.work.resolve()
    marker = work / ".autogpt-mac-setup"
    if work.exists():
        if any(work.iterdir()) and not marker.is_file():
            raise SystemExit(
                f"{work} holds files this script didn't put there, so it is not emptied. "
                "Give --work an empty folder, or an earlier run's."
            )
        shutil.rmtree(work)
    work.mkdir(parents=True)
    marker.write_text("scripts/pack_macos_app.py made this folder.\n", encoding="utf-8")
    out: Path = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Give --out a folder that is, or one not there.")

    app = unpack(args.archive.resolve(), work / "unpacked")
    signing = signing_options()
    by_vpk = pack(fetch_vpk(work), app, version, work / "vpk", signing)
    installed = packed_app(by_vpk["portable"], work / "packed")
    out.mkdir(parents=True, exist_ok=True)
    made = {
        "setup": make_installer(
            installed, version, out / SETUP, work / "installer", installer_identity()
        ),
        "package": Path(shutil.copy2(by_vpk["package"], out / by_vpk["package"].name)),
        "feed": Path(shutil.copy2(by_vpk["feed"], out / FEED)),
    }
    signed = "signed as the job's settings say" if signing or installer_identity() else "not signed"
    print(f"\n{TITLE} {version} for a Mac ({RUNTIME}), {signed}:")
    for file in made.values():
        megabytes = file.stat().st_size / 1_000_000
        Path(f"{file}.sha256").write_text(
            f"{sha256(file)}  {file.name}\n", encoding="utf-8", newline="\n"
        )
        print(f"  {file.name}: {megabytes:.1f} MB, sha256 {sha256(file)}", flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as report:
            report.write(f"### {TITLE} {version} for a Mac\n\nThe files are {signed}.\n\n")
            for file in made.values():
                megabytes = file.stat().st_size / 1_000_000
                report.write(f"- `{file.name}`: {megabytes:.1f} MB, sha256 `{sha256(file)}`\n")
            report.write("\n")


if __name__ == "__main__":
    main()
