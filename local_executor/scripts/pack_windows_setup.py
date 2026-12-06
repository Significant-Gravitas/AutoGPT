#!/usr/bin/env python3
"""Make the Windows Setup out of a standalone build that was checked.

    python scripts/pack_windows_setup.py dist/autogpt-shim-windows-x86_64.zip --out dist/setup

writes three files into `dist/setup`, which must be empty or not there:

- `AutoGPTLocalPC-win-x64-Setup.exe`: the one file a person downloads and
  opens. It installs the app for their account, with no administrator, in
  `%LOCALAPPDATA%\\AutoGPTLocalPC`, and starts it.
- `AutoGPTLocalPC-<version>-win-x64-full.nupkg`: the same build as a
  package, which an installed app fetches to update itself.
- `releases.win-x64.json`: the feed, which names that package, its size and
  its SHA-256. An installed app reads it to learn whether there is a newer
  version, and checks the package it fetched against it.

Velopack makes them (https://velopack.io, MIT): `vpk pack` takes the
build's folder as it is, so every file a person gets is a file
scripts/check_standalone.py ran. The main program is the tray program,
`autogpt-tray.exe`: a windowed one, since Velopack starts the main program
again after an update and a console program would come back in a terminal
window. `autogpt-shim.exe` stays beside it.

`vpk` is a .NET tool, so this needs `dotnet` on PATH (a GitHub Windows
runner has it). The tool is fetched from nuget.org by the version
packaging/standalone/vpk.txt pins and checked against the SHA-256 beside it
before `dotnet` is given it, from a folder that holds nothing else.

--release <tag> is for a build that was made for that platform release:
its version is the release's (version_of_release). Without it the version
is `0.0.1-dev.<n>` (version_of_no_release), which is lower than any
release's, so that an app a release installed is never offered it.

The files are not signed unless the environment says how (SIGNING): a
certificate is a setting of the job, and none is kept in the repository.
Which of vpk's signing options a run was given is written down in the
folder it worked in (SIGNING_NOTE), their names alone:
scripts/check_windows_setup.py reads it, to know which files of the
package are still the build's byte for byte.

A build for a release that would not be signed, where the job says that
the repository is set up to sign (SIGNING_SET_UP), is not made: this
script stops before it runs anything, and says where to start the run
instead (unsigned_release).

Windows only: Linux keeps the command, and the Mac's app is made by
scripts/build_standalone.py, with no installer yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

from build_standalone import NAME, RELEASE_TAG, ROOT, STANDALONE, TRAY

# What Windows knows the app by: the folder it is installed in
# (%LOCALAPPDATA%\<id>), its entry in the list of installed apps, and the
# names of the files below. Every install is found by it, so it never
# changes: an app under a new id would be a second app beside the first,
# which no update would reach. A plain name with no spaces or dots, and not
# AutoGPT alone, which the desktop app may take
# (tests/test_windows_setup.py holds it).
PACK_ID = "AutoGPTLocalPC"
# What a person reads in the Start menu, in the list of installed apps and
# on Setup's own windows: vpk makes all three, and the small starter
# program beside the app's folder, from this one title. The name Windows
# lists the app by wherever it stands among other programs, which the entry
# that starts it at login has too (LISTED_AS in tray/model.py, RUN_NAME in
# tray/windows.py; tests/test_windows_setup.py holds the three to each
# other). Not AutoGPT alone, which the app's own dialogs and its tooltip
# say: AutoGPT's desktop app is another program of this project, on some of
# the same computers, with that name for its own shortcut. Setup would
# write over that shortcut, and the list of installed apps would show two
# things with one name.
TITLE = "AutoGPT Local PC"
# The publisher the list of installed apps shows.
AUTHORS = "Significant Gravitas"
# The processor the build is for, as Velopack names it, and the channel: an
# installed app looks for `releases.<channel>.json`. Named for the
# processor, so that a build for another one has a feed and file names of
# its own on the same release.
RUNTIME = "win-x64"
CHANNEL = "win-x64"
# One entry in the Start menu, to start the app again from, and none on the
# desktop.
SHORTCUTS = "StartMenuRoot"
# The program Setup starts, and starts again after an update.
MAIN_PROGRAM = f"{TRAY}.exe"
# The icon of Setup and of the entry in the list of installed apps: the
# tray's own picture for a connection that is up.
ICON = ROOT / "autogpt_local_executor" / "tray" / "icons" / "connected.ico"

SETUP = f"{PACK_ID}-{CHANNEL}-Setup.exe"
FEED = f"releases.{CHANNEL}.json"

# The pin of `vpk`: one line, `vpk==<version> --hash=sha256:<hex>`.
VPK_PIN = STANDALONE / "vpk.txt"
_VPK_LINE = re.compile(r"vpk==(\d+\.\d+\.\d+) --hash=sha256:([0-9a-f]{64})")
# Where nuget.org serves a version of a package from, by its lowercase id.
NUGET = "https://api.nuget.org/v3-flatcontainer/vpk/{version}/vpk.{version}.nupkg"

# A platform release's tag, and the version in it: `autogpt-platform-`,
# any words, then `v<major>.<minor>.<patch>` with nothing after it.
# (The first job of local-executor-release.yml holds a tag to the same form
# before anything is built; tests/test_windows_setup.py holds the two to
# each other.)
_RELEASE_VERSION = re.compile(
    r"autogpt-platform-(?:[a-z0-9]+-)*v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))"
)

# How the files are signed, when the job's environment says: each of these
# settings goes to `vpk pack` as the option beside it. With none set, the
# files are not signed. (vpk leaves a file alone that already carries a
# signature Windows trusts, as cua-driver's programs do.)
SIGNING = {
    # Arguments for signtool.exe, as after `signtool sign`.
    "AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS": "--signParams",
    # A whole signing command, with {{file}} where the file's path goes.
    "AUTOGPT_SHIM_WINDOWS_SIGN_TEMPLATE": "--signTemplate",
    # The path of a metadata.json for Azure Trusted Signing.
    "AUTOGPT_SHIM_WINDOWS_TRUSTED_SIGNING_FILE": "--azureTrustedSignFile",
}
# Where a run writes down which of those options it gave vpk, in the folder
# it worked in: a list of their names, and never what a setting held.
SIGNING_NOTE = "signing-options.json"
# Whether the repository is set up to sign at all, as the job says it: the
# word `true` where one of its signing variables is set, and nothing of what
# any of them holds. Every build may be told this much. The settings
# themselves go only to a build that may sign, and a build for a release
# that is told `true` here and handed none of them must not be made.
SIGNING_SET_UP = "AUTOGPT_SHIM_WINDOWS_SIGNING_SET_UP"
# The repository's default branch, as the job names it: where a run by hand
# is started to be handed the signing settings.
DEFAULT_BRANCH = "AUTOGPT_SHIM_DEFAULT_BRANCH"


def version_of_release(tag: str) -> str:
    """The version of the app built for the platform release `tag`:
    `autogpt-platform-beta-v0.12.1` gives `0.12.1`. A tag that gives none
    stops the build, since Setup can't be made without one and an update
    is offered by version alone."""
    found = _RELEASE_VERSION.fullmatch(tag)
    if found is None:
        raise SystemExit(
            f"The tag {tag} gives no version for the Windows app. A platform release's tag "
            "ends in v<major>.<minor>.<patch>, as autogpt-platform-beta-v0.12.1 does, and "
            "the app's version is that number: an installed app takes a release for newer "
            "by it alone."
        )
    return found[1]


def version_of_no_release(number: int = 0) -> str:
    """The version of a build that is for no release (a pull request's, a
    developer's): `0.0.1-dev.<number>`. It can't be taken for a release's,
    and it is lower than every release's, so an app a release installed is
    never offered it: a version with a `-` after it is below the same one
    without, and vpk packs nothing below 0.0.1, which is therefore the
    lowest a release can be. A later build of the kind, by a higher
    number, is newer than an earlier one."""
    if number < 0:
        raise SystemExit(f"{number} is not a build's number: it starts at 0")
    return f"0.0.1-dev.{number}"


def package_name(version: str) -> str:
    """The update package's file, as vpk names it."""
    return f"{PACK_ID}-{version}-{CHANNEL}-full.nupkg"


def vpk_pin() -> tuple[str, str]:
    """The version of `vpk` the build uses and the SHA-256 of its file on
    nuget.org."""
    lines = [
        line.strip()
        for line in VPK_PIN.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    found = _VPK_LINE.fullmatch(lines[0]) if len(lines) == 1 else None
    if found is None:
        raise SystemExit(
            f"{VPK_PIN.name} must hold one line, `vpk==<version> --hash=sha256:<64 hex digits>`"
        )
    return found[1], found[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str], *, env: dict[str, str], shown: list[str] | None = None) -> None:
    """Run `command`, said in the log as `shown` where that is given: a
    command can hold what signs a build. One that fails is said the same
    way, and ends the script: left to raise, the error named the command
    as it was run, password and all, in the build's log."""
    said = " ".join(shown or command)
    print("+", said, flush=True)
    done = subprocess.run(command, check=False, env=env, stdin=subprocess.DEVNULL)
    if done.returncode:
        raise SystemExit(f"It ended with {done.returncode}: {said}")


def dotnet_environment() -> tuple[str, dict[str, str]]:
    """`dotnet`, and the environment its tools run in: vpk's own starter
    looks for .NET where DOTNET_ROOT says, and only in its default place
    without it."""
    dotnet = shutil.which("dotnet")
    if dotnet is None:
        raise SystemExit("dotnet is not on PATH. vpk, which makes Setup, is a .NET tool.")
    env = dict(os.environ)
    env.setdefault("DOTNET_ROOT", str(Path(dotnet).resolve().parent))
    env.update(DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1")
    return dotnet, env


def fetch_vpk(work: Path) -> Path:
    """Fetch the pinned vpk, check it, and have dotnet install it from the
    folder that holds it and from nowhere else. The tool's program."""
    version, pinned = vpk_pin()
    feed = work / "vpk-package"
    feed.mkdir(parents=True)
    package = feed / f"vpk.{version}.nupkg"
    address = NUGET.format(version=version)
    print(f"Fetching {address}", flush=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(address, timeout=120) as answer, package.open("wb") as file:  # noqa: S310
                shutil.copyfileobj(answer, file)
            break
        except OSError as exc:
            if attempt == 2:
                raise SystemExit(f"Could not fetch {address}: {exc}") from exc
            print(f"  failed ({exc}); trying again", flush=True)
    actual = sha256(package)
    if actual != pinned:
        package.unlink()
        raise SystemExit(
            f"vpk {version} from nuget.org is not the file {VPK_PIN.name} pins (it pins "
            f"{pinned}, and the file's SHA-256 is {actual}). Nothing of it was run."
        )
    # Only this folder: with the machine's own sources left in, dotnet could
    # take the tool from one of them.
    config = work / "NuGet.config"
    # The folder's name as XML takes it: one with an & or a quote in it
    # (C:\Builds\R&D) made a file dotnet could not read.
    config.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<configuration>\n  <packageSources>\n'
        f'    <clear />\n    <add key="pinned" value={quoteattr(str(feed))} />\n'
        "  </packageSources>\n</configuration>\n",
        encoding="utf-8",
    )
    dotnet, env = dotnet_environment()
    tool = work / "vpk-tool"
    run(
        [dotnet, "tool", "install", "vpk", "--version", version]
        + ["--tool-path", str(tool), "--configfile", str(config)],
        env=env,
    )
    program = tool / ("vpk.exe" if sys.platform == "win32" else "vpk")
    if not program.is_file():
        raise SystemExit(f"dotnet left no {program}")
    return program


def unpack(archive: Path, into: Path) -> Path:
    """The build's folder out of its archive: the bytes that were checked."""
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(into)
    folder = into / NAME
    for program in (MAIN_PROGRAM, f"{NAME}.exe"):
        if not (folder / program).is_file():
            raise SystemExit(f"{archive.name} holds no {NAME}/{program}")
    return folder


def signing_options(environ: dict[str, str] | None = None) -> list[str]:
    """The options that tell vpk how to sign, from the settings that are
    set (SIGNING), or none."""
    environ = dict(os.environ) if environ is None else environ
    options: list[str] = []
    for setting, option in SIGNING.items():
        if environ.get(setting, "").strip():
            options += [option, environ[setting].strip()]
    return options


def unsigned_release(
    release: str | None, signing: list[str], environ: dict[str, str] | None = None
) -> str | None:
    """Why this build is not to be made, or None for one that is: it is
    for the platform release `release`, it was given nothing to sign with
    (`signing`, from signing_options), and the job says that the
    repository is set up to sign (SIGNING_SET_UP).

    The build workflow hands the signing settings to a run that a
    published release started, or that was started by hand on the default
    branch, and to no other. A run started by hand on another branch, for
    a release, is handed none: its Setup, package and feed would be
    attached to the release unsigned, and once the feed is on a release
    every later run keeps the three that are there
    (scripts/attach_release_downloads.py). So it stops here, at the step
    that would make them.

    A build that is for no release is never signed, and one in a
    repository with nothing set up to sign with is made unsigned, as
    before."""
    environ = dict(os.environ) if environ is None else environ
    set_up = environ.get(SIGNING_SET_UP, "").strip().lower() == "true"
    if release is None or signing or not set_up:
        return None
    branch = environ.get(DEFAULT_BRANCH, "").strip()
    named = f"the default branch ({branch})" if branch else "the default branch"
    return (
        f"The Windows app for the release {release} would not be signed, and this "
        "repository is set up to sign it.\n\n"
        "The signing settings are handed only to a run that the release's publication "
        f"started, or that was started by hand on {named}. This run was handed none. "
        "Its Setup, package and feed would be attached to the release unsigned, and every "
        "later run for that release keeps the three it finds there.\n\n"
        f"Nothing was made. Start the run again on {named}:\n\n"
        f"    gh workflow run local-executor-release.yml --ref {branch or '<default branch>'} "
        f"-f tag={release}\n\n"
        "(A run that was started there and still stops here has a signing variable that is "
        "set and holds nothing but spaces.)"
    )


def note_signing(work: Path, signing: list[str]) -> None:
    """Write down, in `work`, which signing options vpk is given: the
    names in `signing` (signing_options), without what follows each."""
    (work / SIGNING_NOTE).write_text(json.dumps(signing[::2]) + "\n", encoding="utf-8")


def signing_noted(work: Path) -> list[str] | None:
    """Which signing options the run that worked in `work` gave vpk: none
    of them for files that were not signed. None where no run left its
    note there."""
    try:
        noted = json.loads((work / SIGNING_NOTE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(noted, list) or not all(isinstance(option, str) for option in noted):
        return None
    return noted


def pack_command(vpk: Path, folder: Path, version: str, out: Path, signing: list[str]) -> list[str]:
    """`vpk pack`, for the build in `folder` as `version`."""
    return [
        str(vpk),
        # Plain lines, as a build's log takes them, and no look for a newer vpk.
        "--legacyConsole",
        "--skip-updates",
        "pack",
        *("--packId", PACK_ID),
        *("--packVersion", version),
        *("--packDir", str(folder)),
        *("--mainExe", MAIN_PROGRAM),
        *("--packTitle", TITLE),
        *("--packAuthors", AUTHORS),
        *("--icon", str(ICON)),
        *("--runtime", RUNTIME),
        *("--channel", CHANNEL),
        *("--shortcuts", SHORTCUTS),
        # Whole packages only. A release holds its own files and no earlier
        # release's, and a delta is made against the release before it: a
        # computer two releases behind would be given a delta for a package
        # it doesn't have.
        *("--delta", "None"),
        # No second download that runs without being installed: the .zip of
        # the build is that already.
        "--noPortable",
        *("--outputDir", str(out)),
        *signing,
    ]


def pack(
    vpk: Path, folder: Path, version: str, out: Path, signing: list[str] | None = None
) -> dict[str, Path]:
    """Make Setup, the package and the feed for `version` in `out`, and
    return the three by what they are. Signed as `signing` says, which is
    what the environment says (signing_options) where none is given."""
    if out.exists() and any(out.iterdir()):
        # vpk reads the releases a folder already holds, and asks at a
        # terminal what to do about one of the same version.
        raise SystemExit(f"{out} is not empty. Give --out a folder that is, or one not there.")
    out.mkdir(parents=True, exist_ok=True)
    _dotnet, env = dotnet_environment()
    # vpk takes each of its options from a variable named for it as well
    # (VPK_SIGN_PARAMS, VPK_SHORTCUTS, VPK_EXCLUDE): one left in the shell
    # that builds would change what is packed, or sign files this run
    # notes as unsigned. It is told what is on its command line and
    # nothing else.
    env = {name: value for name, value in env.items() if not name.upper().startswith("VPK_")}
    signing = signing_options() if signing is None else signing
    command = pack_command(vpk, folder, version, out, signing)
    # A signing setting can hold a password: not into the log.
    hidden = [
        ("********" if index and command[index - 1] in signing[::2] else part)
        for index, part in enumerate(command)
    ]
    run(command, env=env, shown=hidden)
    made = {"setup": out / SETUP, "package": out / package_name(version), "feed": out / FEED}
    for what, file in made.items():
        if not file.is_file():
            raise SystemExit(f"vpk left no {file.name} (the {what})")
    # What vpk writes besides, for programs this release has none of: a list
    # for its own upload command and a feed in an older form.
    for extra in sorted(out.iterdir()):
        if extra not in made.values():
            extra.unlink()
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help=f"the checked build, {NAME}-windows-x86_64.zip")
    parser.add_argument("--out", type=Path, required=True, help="where the three files go")
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build" / "windows-setup",
        help="a folder for vpk and the unpacked build (emptied first)",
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
    args = parser.parse_args()
    if args.release is not None and not RELEASE_TAG.fullmatch(args.release):
        parser.error(f"{args.release!r} is not a release's tag as a build records one")
    version = (
        version_of_release(args.release)
        if args.release is not None
        else version_of_no_release(args.build_number)
    )
    signing = signing_options()
    # Before anything is fetched, unpacked or run.
    refused = unsigned_release(args.release, signing)
    if refused is not None:
        raise SystemExit(refused)
    work: Path = args.work.resolve()
    marker = work / ".autogpt-windows-setup"
    if work.exists():
        if any(work.iterdir()) and not marker.is_file():
            raise SystemExit(
                f"{work} holds files this script didn't put there, so it is not emptied. "
                "Give --work an empty folder, or an earlier run's."
            )
        shutil.rmtree(work)
    work.mkdir(parents=True)
    marker.write_text("scripts/pack_windows_setup.py made this folder.\n", encoding="utf-8")

    folder = unpack(args.archive.resolve(), work / "unpacked")
    note_signing(work, signing)
    made = pack(fetch_vpk(work), folder, version, args.out.resolve(), signing)
    signed = f"signed as {', '.join(signing[::2])} says" if signing else "not signed"
    print(f"\n{TITLE} {version} for Windows ({RUNTIME}), {signed}:")
    for file in made.values():
        megabytes = file.stat().st_size / 1_000_000
        # As `sha256sum` writes a line, with "\n" on Windows too.
        Path(f"{file}.sha256").write_text(
            f"{sha256(file)}  {file.name}\n", encoding="utf-8", newline="\n"
        )
        print(f"  {file.name}: {megabytes:.1f} MB, sha256 {sha256(file)}", flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as report:
            report.write(f"### {TITLE} {version} for Windows\n\n")
            report.write(f"The files are {signed}.\n\n")
            for file in made.values():
                megabytes = file.stat().st_size / 1_000_000
                report.write(f"- `{file.name}`: {megabytes:.1f} MB, sha256 `{sha256(file)}`\n")
            report.write("\n")


if __name__ == "__main__":
    main()
