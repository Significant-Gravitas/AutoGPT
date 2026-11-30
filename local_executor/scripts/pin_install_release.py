#!/usr/bin/env python3
"""Point the platform's install scripts at a release of the Local PC executor.

    python scripts/pin_install_release.py 0.0.1
    python scripts/pin_install_release.py 0.0.1 --sums SHA256SUMS
    python scripts/pin_install_release.py --check

The setup card's one command runs install.sh or install.ps1 from the
frontend's public/local-pc/ folder. Each installs one release: the version
it names, checked against that release's SHA256SUMS, which it carries.
This writes those lines into both scripts, from the SHA256SUMS the release
workflow attached to the GitHub release (or from a file, with --sums). A
SHA256SUMS that is not exactly the five archives of that version is
refused, and the scripts are left as they were.

--check changes nothing. It fetches the SHA256SUMS of the release the
scripts name and fails unless both scripts hold it, line for line, so a
pin edited by hand or a release that is not there is caught in CI.
"""

from __future__ import annotations

import argparse
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT.parent / "autogpt_platform" / "frontend" / "public" / "local-pc"
INSTALL_SH = SCRIPTS / "install.sh"
INSTALL_PS1 = SCRIPTS / "install.ps1"

NAME = "autogpt-shim"
# Where the release workflow attaches the archives: under this address, in
# a folder named for the release's tag.
RELEASES = "https://github.com/Significant-Gravitas/AutoGPT/releases/download"
TAG_PREFIX = "local-executor-v"
# The builds a release holds (TARGETS in build_standalone.py), in the order
# the scripts list them.
TARGETS = ("linux-x86_64", "linux-aarch64", "macos-arm64", "macos-x86_64", "windows-x86_64")

# A version as a tag and a file's name carry it. Both scripts hold it in
# single quotes, which none of these characters can end.
_VERSION = re.compile(r"[0-9][0-9A-Za-z.]*")
_SUM = re.compile(r"([0-9a-f]{64})  (\S+)")

# The lines each script keeps its pinned release in.
_SHELL_PINS = re.compile(
    r"^SHIM_VERSION='(?P<version>[^'\n]*)'\n"
    r"SHIM_RELEASES='(?P<releases>[^'\n]*)'\n"
    r"SHIM_SHA256SUMS='\n(?P<sums>(?:[^'\n]*\n)*)'\n",
    re.MULTILINE,
)
_POWERSHELL_PINS = re.compile(
    r"^    \$ShimVersion = '(?P<version>[^'\n]*)'\n"
    r"    \$ShimReleases = '(?P<releases>[^'\n]*)'\n"
    r"    \$ShimSha256Sums = @\(\n(?P<sums>(?:        '[^'\n]*'\n)*)    \)\n",
    re.MULTILINE,
)


def archive_names(version: str) -> list[str]:
    """The five archives of a release, by the names its builds give them."""
    return [
        f"{NAME}-{version}-{target}{'.zip' if target.startswith('windows-') else '.tar.gz'}"
        for target in TARGETS
    ]


def sums_address(version: str, releases: str = RELEASES) -> str:
    return f"{releases}/{TAG_PREFIX}{version}/SHA256SUMS"


def read_sums(text: str, version: str) -> list[str]:
    """The lines of a release's SHA256SUMS, as `sha256sum` writes them and
    in the scripts' order. Stops unless they are exactly the five archives
    of `version`, each named once with a SHA-256."""
    if not _VERSION.fullmatch(version):
        raise SystemExit(f"{version!r} is not a version as a release's tag names it, like 0.0.1.")
    found: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _SUM.fullmatch(line)
        if match is None:
            raise SystemExit(
                f"SHA256SUMS has a line that is not a SHA-256, two spaces and a file's name: {line!r}"
            )
        digest, name = match.groups()
        if name in found:
            raise SystemExit(f"SHA256SUMS names {name} twice.")
        found[name] = digest
    wanted = archive_names(version)
    missing = [name for name in wanted if name not in found]
    extra = sorted(set(found) - set(wanted))
    if missing or extra:
        raise SystemExit(
            f"SHA256SUMS does not name exactly the five archives of {version}. "
            f"Missing: {', '.join(missing) or 'none'}. Not of that release: "
            f"{', '.join(extra) or 'none'}."
        )
    return [f"{found[name]}  {name}" for name in wanted]


def fetch_sums(version: str) -> str:
    """The SHA256SUMS attached to the release of `version`."""
    address = sums_address(version)
    try:
        with urllib.request.urlopen(address, timeout=60) as answer:  # noqa: S310 (an https address)
            return answer.read().decode("ascii")
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError) as exc:
        raise SystemExit(
            f"Could not fetch {address}: {exc}. Is {TAG_PREFIX}{version} released? "
            "Give its SHA256SUMS with --sums FILE to pin without the network."
        ) from exc


def _pattern(powershell: bool) -> re.Pattern[str]:
    return _POWERSHELL_PINS if powershell else _SHELL_PINS


def with_pins(
    script: str,
    *,
    powershell: bool,
    version: str,
    sums: Sequence[str],
    releases: str = RELEASES,
) -> str:
    """`script`'s text with its pinned release replaced. An empty version
    and no sums is a script that pins nothing."""
    for value in (version, releases, *sums):
        if "'" in value or "\n" in value:
            raise SystemExit(f"{value!r} cannot be written inside single quotes.")
    if powershell:
        lines = "".join(f"        '{line}'\n" for line in sums)
        block = (
            f"    $ShimVersion = '{version}'\n"
            f"    $ShimReleases = '{releases}'\n"
            f"    $ShimSha256Sums = @(\n{lines}    )\n"
        )
    else:
        lines = "".join(f"{line}\n" for line in sums)
        block = (
            f"SHIM_VERSION='{version}'\n"
            f"SHIM_RELEASES='{releases}'\n"
            f"SHIM_SHA256SUMS='\n{lines}'\n"
        )
    changed, count = _pattern(powershell).subn(lambda _found: block, script)
    if count != 1:
        raise SystemExit(
            "The script does not hold its pinned release in the lines this tool writes "
            f"(found {count} such blocks)."
        )
    return changed


def pinned(script: str, *, powershell: bool) -> tuple[str, str, list[str]]:
    """The version, the releases address and the SHA256SUMS lines `script`
    holds."""
    found = list(_pattern(powershell).finditer(script))
    if len(found) != 1:
        raise SystemExit(
            "The script does not hold its pinned release in the lines this tool writes "
            f"(found {len(found)} such blocks)."
        )
    lines = [line.strip().strip("'") for line in found[0]["sums"].splitlines()]
    return found[0]["version"], found[0]["releases"], [line for line in lines if line]


def _read(path: Path) -> tuple[str, str]:
    """A script's text with `\\n` line ends, and the line end the file has:
    a Windows checkout may give install.ps1 its own."""
    raw = path.read_bytes().decode("ascii")
    newline = "\r\n" if "\r\n" in raw else "\n"
    return raw.replace("\r\n", "\n"), newline


def pin(version: str, sums: Sequence[str]) -> None:
    """Write the release into both scripts, or into neither."""
    written = {}
    for path in (INSTALL_SH, INSTALL_PS1):
        text, newline = _read(path)
        changed = with_pins(text, powershell=path.suffix == ".ps1", version=version, sums=sums)
        written[path] = changed.replace("\n", newline).encode("ascii")
    for path, content in written.items():
        path.write_bytes(content)


def check(version: str | None) -> None:
    """Stop unless both scripts pin one release, `version` if given, with
    the SHA256SUMS that release has."""
    held = {
        path.name: pinned(_read(path)[0], powershell=path.suffix == ".ps1")
        for path in (INSTALL_SH, INSTALL_PS1)
    }
    if held["install.sh"] != held["install.ps1"]:
        raise SystemExit("install.sh and install.ps1 do not pin the same release.")
    named, releases, sums = held["install.sh"]
    if not named:
        raise SystemExit(
            "The install scripts pin no release yet, so the setup card's command installs "
            "nothing. Once a release is out: python scripts/pin_install_release.py <version>"
        )
    if version is not None and named != version:
        raise SystemExit(f"The install scripts pin {named}, not {version}.")
    if releases != RELEASES:
        raise SystemExit(f"The install scripts fetch from {releases}, not from {RELEASES}.")
    if sums != read_sums(fetch_sums(named), named):
        raise SystemExit(
            f"The install scripts' checksums are not the SHA256SUMS of {TAG_PREFIX}{named}. "
            f"Write them again: python scripts/pin_install_release.py {named}"
        )
    print(f"Both install scripts pin {named}, with the SHA256SUMS of its release.")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("version", nargs="?", help="the release to pin, as in 0.0.1")
    parser.add_argument("--sums", type=Path, help="that release's SHA256SUMS, as a file")
    parser.add_argument(
        "--check", action="store_true", help="change nothing: check what the scripts pin"
    )
    arguments = parser.parse_args()
    if arguments.check:
        if arguments.sums:
            parser.error("--check fetches the release's own SHA256SUMS, so --sums has no use")
        check(arguments.version)
        return
    if not arguments.version:
        parser.error("name the release to pin, as in 0.0.1")
    version = arguments.version.removeprefix(TAG_PREFIX)
    if arguments.sums:
        text = arguments.sums.read_text(encoding="ascii")
    else:
        text = fetch_sums(version)
    pin(version, read_sums(text, version))
    print(f"install.sh and install.ps1 now pin {version}:")
    for line in read_sums(text, version):
        print(f"  {line}")
    print(
        "Commit both and open a pull request. Its `install script (pinned release)` job "
        "installs the release with the setup card's command."
    )


if __name__ == "__main__":
    main()
