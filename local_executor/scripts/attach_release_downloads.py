#!/usr/bin/env python3
"""Attach the standalone downloads to a release that exists.

    python scripts/attach_release_downloads.py <tag> --from dist --repository <owner>/<name>

The release workflow runs it once the five builds are made and run
(.github/workflows/local-executor-release.yml). `dist` holds the five
archives, the Windows app's three files (Setup, the package an installed
app updates from, and the feed that names the package:
scripts/pack_windows_setup.py) and `autogpt-shim-SHA256SUMS`, the list of
all eight's checksums, and nothing else.

They go up in three steps: the archives, Setup and the package; then the
feed; then the list. Each is read first by what uses the files before it:
an installed Windows app reads the feed and then fetches the package the
feed names, and the install scripts read the list and then fetch an
archive. So a release that has the feed has its package, and one that has
the list has everything.

An installed app never reads the list. From the moment the feed is on a
release, computers can have updated to the package it names, and an app
takes a release for newer by its version alone: a second package under the
same version would never reach them. So what a second run for the same
release does goes by what the release holds:

- The list: the release has its downloads. It is left as it is and nothing
  is attached, so that a download is never replaced under someone who is
  installing it.
- The feed and no list: the Windows app's files that are there are final.
  Setup, the package and the feed are fetched from the release and held to
  each other (published), none of them is replaced, and this run's own
  three are not attached. The archives are attached, in the place of any a
  run left, and then a list that gives the release's own three files by
  their SHA-256 and this run's archives by theirs. Where the release's
  three can't be held to each other, the run stops and replaces nothing.
- Neither: what is there is what a run that failed left behind, and nothing
  reads it yet. Its files are replaced by this run's.

It reaches GitHub through `gh` alone, and changes nothing of a release but
the files attached to it: not its title, its notes, or whether it is the
latest.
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
import tempfile
from pathlib import Path

from build_standalone import NAME, RELEASE_TAG, TARGETS, archive_name
from pack_windows_setup import FEED, SETUP, package_name, version_of_release

# The list of the archives' checksums, as `sha256sum` writes one. Its name
# says whose it is: a platform release has other files on its page.
SUMS = f"{NAME}-SHA256SUMS"
_LINE = re.compile(r"([0-9a-f]{64})  (\S+)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# What a run says where it stops before anything went onto the release.
UNTOUCHED = "Nothing was attached, and nothing on the release was replaced."


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def windows_app(tag: str) -> list[str]:
    """The Windows app's files for the release `tag`: Setup, whose name is
    the same for every release, the package, which is named for the
    release's version, and the feed."""
    return [SETUP, package_name(version_of_release(tag)), FEED]


def downloads(folder: Path, tag: str) -> tuple[list[Path], Path]:
    """What goes onto the release from `folder`: the five archives, in the
    order the build lists its targets, then Setup and the package; and the
    feed, which goes up after them. Stops unless the folder holds exactly
    these and the list of their checksums, and each is the file the list
    says it is."""
    setup, package, feed = windows_app(tag)
    wanted = [*(archive_name(target) for target in TARGETS), setup, package, feed]
    found = sorted(path.name for path in folder.iterdir())
    if found != sorted([*wanted, SUMS]):
        raise SystemExit(
            f"{folder} does not hold exactly the five archives, {setup}, {package}, "
            f"{feed} and {SUMS}. It holds: {', '.join(found) or 'nothing'}."
        )
    listed: dict[str, str] = {}
    for line in (folder / SUMS).read_text(encoding="ascii").splitlines():
        match = _LINE.fullmatch(line)
        if match is None or match[2] in listed:
            raise SystemExit(
                f"{SUMS} has a line that is not one SHA-256, two spaces and one "
                f"file's name: {line!r}"
            )
        listed[match[2]] = match[1]
    if sorted(listed) != sorted(wanted):
        raise SystemExit(
            f"{SUMS} does not list exactly the five archives and the Windows app's "
            f"three files: {sorted(listed)}"
        )
    for name in wanted:
        actual = sha256(folder / name)
        if actual != listed[name]:
            raise SystemExit(
                f"{name} is not the file {SUMS} lists (it lists {listed[name]}, and the "
                f"file's SHA-256 is {actual}). Nothing was attached."
            )
    return [folder / name for name in wanted if name != feed], folder / feed


def gh(*arguments: str) -> subprocess.CompletedProcess[str]:
    program = shutil.which("gh")
    if program is None:
        raise SystemExit("gh is not on PATH.")
    print("+ gh", " ".join(arguments), flush=True)
    return subprocess.run(
        [program, *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        check=False,
    )


def attached(tag: str, repository: str) -> list[str]:
    """The names of the files the release has. Stops where there is no
    such release, or it is still a draft."""
    seen = gh("release", "view", tag, "--repo", repository, "--json", "assets,isDraft")
    if seen.returncode != 0:
        raise SystemExit(
            f"{repository} has no release {tag} that can be read, so there is nothing to "
            "attach to. The downloads go onto a release that exists."
        )
    release = json.loads(seen.stdout)
    if release.get("isDraft"):
        raise SystemExit(
            f"The release {tag} is still a draft, whose files can't be downloaded. "
            "Publish it, then run this again."
        )
    return [asset["name"] for asset in release.get("assets") or []]


def upload(tag: str, repository: str, files: list[Path]) -> None:
    """Attach `files`, in the place of any of the same name."""
    sent = gh(
        "release", "upload", tag, *(str(file) for file in files), "--repo", repository, "--clobber"
    )
    if sent.returncode != 0:
        names = ", ".join(file.name for file in files)
        raise SystemExit(
            f"Could not attach {names} to the release {tag}. The release has no {SUMS} "
            "from this run, so the install scripts take nothing from it. Run this again."
        )


def fetch(tag: str, repository: str, names: list[str], into: Path) -> None:
    """Fetch the release's own files `names` into `into`, an empty folder,
    as the release holds them."""
    patterns = [part for name in names for part in ("--pattern", name)]
    got = gh("release", "download", tag, *patterns, "--dir", str(into), "--repo", repository)
    held = sorted(path.name for path in into.iterdir())
    if got.returncode != 0 or held != sorted(names):
        raise SystemExit(
            f"Could not fetch {', '.join(names)} from the release {tag} (it gave: "
            f"{', '.join(held) or 'nothing'}). The release has its feed, so those files are "
            f"kept as they are, and the list needs their checksums. {UNTOUCHED} Run this "
            "again."
        )


def named_by(feed: Path, tag: str) -> tuple[str, int]:
    """The SHA-256 and the size that `feed`, fetched from the release,
    gives for the release's package. Stops unless it lists that one
    package, whole and under the release's version, as the feed
    scripts/pack_windows_setup.py makes does."""
    version = version_of_release(tag)
    try:
        held = json.loads(feed.read_text(encoding="utf-8-sig"))
    except ValueError:
        held = None
    assets = held.get("Assets") if isinstance(held, dict) else None
    entry = assets[0] if isinstance(assets, list) and len(assets) == 1 else None
    entry = entry if isinstance(entry, dict) else {}
    digest, size = entry.get("SHA256"), entry.get("Size")
    if (
        entry.get("Version") != version
        or entry.get("Type") != "Full"
        or entry.get("FileName") != package_name(version)
        or not isinstance(digest, str)
        or not _SHA256.fullmatch(digest.lower())
        or type(size) is not int
    ):
        raise SystemExit(
            f"The release {tag} has a {feed.name} that does not list the one whole package "
            f"{package_name(version)}, version {version}, with its SHA-256 and its size. An "
            f"installed app may have read it, so it is not replaced. {UNTOUCHED}"
        )
    return digest.lower(), size


def published(tag: str, repository: str, there: list[str], into: Path) -> dict[str, str]:
    """For a release that has its feed: Setup, the package and the feed as
    the release holds them, fetched into `into`, each by its name with its
    SHA-256. Computers can have installed them, so they are what the
    release keeps.

    Stops where the three can't be held to each other, with nothing
    changed: Setup or the package is not on the release, or the package is
    not the file the feed gives the SHA-256 and the size of."""
    setup, package, feed = windows_app(tag)
    gone = [name for name in (setup, package) if name not in there]
    if gone:
        raise SystemExit(
            f"The release {tag} has its {feed} and not {' or '.join(gone)}. An installed app "
            "may have updated from that feed, so no Setup or package of this run's, which "
            f"may be another build under the same version, is put beside it. {UNTOUCHED}"
        )
    fetch(tag, repository, [setup, package, feed], into)
    digest, size = named_by(into / feed, tag)
    actual, bytes_there = sha256(into / package), (into / package).stat().st_size
    if (actual, bytes_there) != (digest, size):
        raise SystemExit(
            f"The release {tag} has a {package} that is not the file its {feed} names (the "
            f"feed gives SHA-256 {digest} and {size} bytes, and the file has {actual} and "
            f"{bytes_there}). An installed app may have read that feed, so neither is "
            f"replaced. {UNTOUCHED}"
        )
    return {name: sha256(into / name) for name in (setup, package, feed)}


def list_with(folder: Path, kept: dict[str, str]) -> str:
    """This run's list of checksums, line for line, with the SHA-256 of
    each file the release keeps (`kept`) in the place of this run's."""
    lines = []
    for line in (folder / SUMS).read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        lines.append(f"{kept.get(name, digest)}  {name}\n")
    return "".join(lines)


def attach_beside(
    tag: str, repository: str, folder: Path, files: list[Path], there: list[str]
) -> None:
    """For a release that has its feed and no list: attach this run's
    archives and a list of checksums, and leave Setup, the package and the
    feed as the release holds them."""
    kept_names = windows_app(tag)
    archives = [file for file in files if file.name not in kept_names]
    with tempfile.TemporaryDirectory(prefix="autogpt-attach-") as scratch:
        fetched = Path(scratch) / "release"
        fetched.mkdir()
        kept = published(tag, repository, there, fetched)
        ours = all(sha256(folder / name) == digest for name, digest in kept.items())
        print(
            f"The release {tag} has its {kept_names[2]} already, which an installed app may "
            f"have updated from. {', '.join(kept_names)} are kept as they are, and "
            + (
                "are this run's own files."
                if ours
                else "this run's own three, another build under the same version, are not attached."
            )
        )
        left = sorted(set(there) & {file.name for file in archives})
        if left:
            print(f"Replacing what a run that did not finish left on {tag}: {', '.join(left)}.")
        upload(tag, repository, archives)
        # Last, as in a first run. It gives each file the release now holds.
        listed = Path(scratch) / "list"
        listed.mkdir()
        (listed / SUMS).write_text(list_with(folder, kept), encoding="ascii", newline="\n")
        upload(tag, repository, [listed / SUMS])
    print(
        f"Attached to {tag}: {', '.join(file.name for file in archives)}, then {SUMS}, which "
        f"lists the release's own {', '.join(kept_names)}."
    )


def attach(tag: str, repository: str, folder: Path) -> str:
    """Attach the downloads in `folder` to the release, the list of
    checksums last. Returns what was attached: "nothing", for a release
    that has its list; "the rest", for one that has its feed, whose
    Windows files are kept; "everything" otherwise."""
    if not RELEASE_TAG.fullmatch(tag):
        raise SystemExit(f"{tag!r} is not a release's tag.")
    files, feed = downloads(folder, tag)
    there = attached(tag, repository)
    if SUMS in there:
        print(
            f"The release {tag} has its {SUMS} already, and with it its downloads. "
            "Nothing was attached, and what is there was not replaced."
        )
        return "nothing"
    if feed.name in there:
        attach_beside(tag, repository, folder, files, there)
        return "the rest"
    left = sorted(set(there) & {file.name for file in files})
    if left:
        print(f"Replacing what a run that did not finish left on {tag}: {', '.join(left)}.")
    upload(tag, repository, files)
    # After the package: an installed Windows app reads the feed first, and
    # fetches the package it names.
    upload(tag, repository, [feed])
    # Last: the install scripts read it first, and take it to mean that
    # every archive is there.
    upload(tag, repository, [folder / SUMS])
    print(
        f"Attached to {tag}: {', '.join(file.name for file in files)}, then {feed.name}, "
        f"then {SUMS}."
    )
    return "everything"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("tag", help="the tag of the release to attach to")
    parser.add_argument(
        "--from",
        dest="folder",
        type=Path,
        required=True,
        help=f"the folder with the five archives, the Windows app's files and {SUMS}",
    )
    parser.add_argument(
        "--repository",
        default=os.environ.get("GITHUB_REPOSITORY"),
        help="the repository, as <owner>/<name> (default: $GITHUB_REPOSITORY)",
    )
    arguments = parser.parse_args()
    if not arguments.repository:
        parser.error("name the repository with --repository")
    if not arguments.folder.is_dir():
        parser.error(f"{arguments.folder} is not a folder")
    did = attach(arguments.tag, arguments.repository, arguments.folder)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        said = {
            "everything": f"Attached the downloads and `{SUMS}` to `{arguments.tag}`.",
            "the rest": (
                f"`{arguments.tag}` had its Windows feed already, so Setup, the package and "
                f"the feed were kept as they are. Attached the archives and `{SUMS}`."
            ),
            "nothing": f"`{arguments.tag}` had its `{SUMS}` already. Nothing was attached.",
        }
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"{said[did]}\n\n")


if __name__ == "__main__":
    sys.exit(main())
