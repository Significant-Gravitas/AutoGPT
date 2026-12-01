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
the list has everything. That order also makes a second run for the same
release safe:

- A release that has the list already has its downloads. It is left as it
  is and nothing is attached, so that a download is never replaced under
  someone who is installing it, and a version an app has updated to is
  never built a second time under the same number.
- A release with files and no list is what a run that failed left behind.
  Its files are replaced by this run's.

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
from pathlib import Path

from build_standalone import NAME, RELEASE_TAG, TARGETS, archive_name
from pack_windows_setup import FEED, SETUP, package_name, version_of_release

# The list of the archives' checksums, as `sha256sum` writes one. Its name
# says whose it is: a platform release has other files on its page.
SUMS = f"{NAME}-SHA256SUMS"
_LINE = re.compile(r"([0-9a-f]{64})  (\S+)")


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


def attach(tag: str, repository: str, folder: Path) -> bool:
    """Attach the downloads in `folder` to the release, the list of
    checksums last. Returns whether anything was attached."""
    if not RELEASE_TAG.fullmatch(tag):
        raise SystemExit(f"{tag!r} is not a release's tag.")
    files, feed = downloads(folder, tag)
    there = attached(tag, repository)
    if SUMS in there:
        print(
            f"The release {tag} has its {SUMS} already, and with it its downloads. "
            "Nothing was attached, and what is there was not replaced."
        )
        return False
    left = sorted(set(there) & {file.name for file in (*files, feed)})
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
    return True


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
        with open(summary, "a", encoding="utf-8") as file:
            if did:
                file.write(f"Attached the downloads and `{SUMS}` to `{arguments.tag}`.\n\n")
            else:
                file.write(f"`{arguments.tag}` had its `{SUMS}` already. Nothing was attached.\n\n")


if __name__ == "__main__":
    sys.exit(main())
