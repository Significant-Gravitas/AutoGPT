#!/usr/bin/env python3
"""Build the standalone `autogpt-shim`: a download that runs on a computer
with no Python.

    python scripts/build_standalone.py --out dist

writes `dist/autogpt-shim-<version>-<target>.tar.gz` (`.zip` on Windows) for
the machine it runs on, and a `.sha256` file beside it. The archive holds
one folder, `autogpt-shim/`, with the program and everything it runs on.
scripts/check_standalone.py proves a build.

It needs uv on PATH and nothing else. uv makes the build's environment: a
Python it downloads and checks itself, the packages
packaging/standalone/requirements.txt pins by hash, and this package. Then
PyInstaller, inside that environment, puts them in the folder
(packaging/standalone/autogpt-shim.spec). Nothing that goes into the folder
is taken from the machine the build runs on.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STANDALONE = ROOT / "packaging" / "standalone"
# Licence texts of packages whose wheels ship none (add_licences).
NOTICES = STANDALONE / "notices"
NAME = "autogpt-shim"
# In the --work folder, which is emptied before a build: the sign that an
# earlier build made it.
WORK_MARKER = ".autogpt-shim-build"

# The Python inside the build, as uv names it. uv checks the download
# against a hash built into that uv release (packaging/standalone/tools.txt).
PYTHON = "3.12.13"

# Each build, by the name its archive carries: the platform uv picks the
# packages' files for, and what PyInstaller is told the architecture is.
# The platform is the oldest the build runs on (glibc 2.28: Debian 10,
# Ubuntu 18.10, RHEL 8), not the build machine's own, which is newer.
TARGETS: dict[str, dict[str, str]] = {
    "linux-x86_64": {"platform": "x86_64-manylinux_2_28"},
    "linux-aarch64": {"platform": "aarch64-manylinux_2_28"},
    "macos-arm64": {"platform": "aarch64-apple-darwin", "macos_arch": "arm64"},
    "macos-x86_64": {"platform": "x86_64-apple-darwin", "macos_arch": "x86_64"},
    "windows-x86_64": {"platform": "x86_64-pc-windows-msvc"},
}


def this_target() -> str:
    """The target for the machine this runs on."""
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if sys.platform == "darwin":
        name = f"macos-{'arm64' if machine == 'aarch64' else machine}"
    elif sys.platform == "win32":
        name = f"windows-{machine}"
    else:
        name = f"linux-{machine}"
    if name not in TARGETS:
        raise SystemExit(
            f"No standalone build is made for {name}. It is made for: {sorted(TARGETS)}"
        )
    return name


def run(*command: str | os.PathLike[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, env=env)


def environment_python(environment: Path) -> Path:
    if sys.platform == "win32":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def make_environment(work: Path, target: str) -> Path:
    """The environment the build is made from, and its Python."""
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit(
            "uv is not on PATH. Install the one packaging/standalone/tools.txt pins: "
            "python -m pip install --require-hashes -r packaging/standalone/tools.txt"
        )
    environment = work / "environment"
    # --no-config: a uv.toml of the person's own must not reach a release.
    run(uv, "venv", "--no-config", "--managed-python", "--python", PYTHON, environment)
    python = environment_python(environment)
    run(
        uv,
        "pip",
        "install",
        "--no-config",
        "--python",
        python,
        "--python-platform",
        TARGETS[target]["platform"],
        "--require-hashes",
        "--only-binary",
        ":all:",
        "--link-mode",
        "copy",
        "-r",
        STANDALONE / "requirements.txt",
    )
    # The package itself, built by the hatchling the line above installed.
    run(
        uv,
        "pip",
        "install",
        "--no-config",
        "--python",
        python,
        "--no-deps",
        "--no-build-isolation",
        "--link-mode",
        "copy",
        ROOT,
    )
    return python


def build(python: Path, work: Path, target: str) -> Path:
    """Run PyInstaller in the build's environment and return the folder."""
    env = dict(os.environ)
    env.pop("AUTOGPT_SHIM_MACOS_ARCH", None)
    if "macos_arch" in TARGETS[target]:
        env["AUTOGPT_SHIM_MACOS_ARCH"] = TARGETS[target]["macos_arch"]
    run(
        python,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--distpath",
        work / "dist",
        "--workpath",
        work / "pyinstaller",
        STANDALONE / "autogpt-shim.spec",
        env=env,
    )
    folder = work / "dist" / NAME
    if not folder.is_dir():
        raise SystemExit(f"PyInstaller left no {folder}")
    return folder


# What the build's environment reports about itself, run by its Python: the
# shim's version, and the licence files of every package that goes into the
# build (the package's requirements, followed through, plus the macOS
# frameworks' and Python's own).
_DESCRIBE = r"""
import json, sys, sysconfig
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

wanted = ["autogpt-local-executor", *sys.argv[1:]]
seen = {}
while wanted:
    name = canonicalize_name(wanted.pop())
    if name in seen:
        continue
    try:
        found = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        continue
    seen[name] = found
    for line in found.requires or []:
        requirement = Requirement(line)
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
            wanted.append(requirement.name)

licences = {}
for name, found in sorted(seen.items()):
    files = [
        str(found.locate_file(file))
        for file in found.files or []
        if ".dist-info" in file.parts[0]
        and any(word in file.name.upper() for word in ("LICEN", "COPYING", "NOTICE", "AUTHORS"))
    ]
    licences[f"{name}-{found.version}"] = files
# Beside the standard library, or on Windows at the top of the install.
python = [Path(sysconfig.get_path("stdlib"), "LICENSE.txt"), Path(sys.base_prefix, "LICENSE.txt")]
licences["python-" + sys.version.split()[0]] = [str(file) for file in python if file.is_file()][:1]
print(json.dumps({"version": seen["autogpt-local-executor"].version, "licences": licences}))
"""

# The packages requirements.in adds to the build on macOS.
MACOS_FRAMEWORKS = (
    "pyobjc-framework-ApplicationServices",
    "pyobjc-framework-Cocoa",
    "pyobjc-framework-Quartz",
)


def describe(python: Path) -> dict:
    import json

    extra = MACOS_FRAMEWORKS if sys.platform == "darwin" else ()
    answer = subprocess.run(
        [str(python), "-I", "-c", _DESCRIBE, *extra], check=True, capture_output=True, text=True
    )
    return json.loads(answer.stdout)


def add_licences(folder: Path, licences: dict[str, list[str]]) -> None:
    """Put each package's licence files in the folder, as their licences ask
    of a copy handed on in this form.

    A package whose wheel ships none (two of pyobjc's) has its licence
    text, from its source release, under packaging/standalone/notices/, by
    its name and version: a new version needs the text looked at again.
    With neither, the build stops, since the download would hand the
    package on without the notice its licence requires."""
    target = folder / "licenses"
    shutil.copy2(ROOT.parent / "LICENSE", folder / "LICENSE")
    missing = []
    for package, files in sorted(licences.items()):
        if package.startswith("autogpt-local-executor-"):
            continue
        files = files or [str(kept) for kept in sorted((NOTICES / package).glob("*"))]
        if not files:
            missing.append(package)
            continue
        (target / package).mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copy2(file, target / package / Path(file).name)
    if missing:
        raise SystemExit(
            f"No licence text for {', '.join(missing)}: the wheel ships none, and "
            f"{NOTICES.relative_to(ROOT)} has none under that name and version. Add the "
            "licence file from the package's source release there."
        )


def archive(folder: Path, out: Path, version: str, target: str) -> Path:
    """Pack the folder as `autogpt-shim/` in one archive, with its links
    and its files' modes kept."""
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{NAME}-{version}-{target}"
    if target.startswith("windows-"):
        packed = out / f"{stem}.zip"
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    bundle.write(path, Path(NAME, path.relative_to(folder)).as_posix())
        return packed
    packed = out / f"{stem}.tar.gz"

    def owned_by_nobody(member: tarfile.TarInfo) -> tarfile.TarInfo:
        member.uid = member.gid = 0
        member.uname = member.gname = ""
        if member.isfile() or member.isdir():
            # Readable by everyone, as a download unpacked by another
            # account must be; a program keeps its execute bits.
            executable = member.isdir() or bool(member.mode & stat.S_IXUSR)
            member.mode = 0o755 if executable else 0o644
        return member

    with tarfile.open(packed, "w:gz", compresslevel=9) as bundle:
        bundle.add(folder, arcname=NAME, filter=owned_by_nobody)
    return packed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="where the archive goes")
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build" / "standalone",
        help="a folder for the build's environment and PyInstaller's files (emptied first)",
    )
    args = parser.parse_args()
    target = this_target()
    work: Path = args.work.resolve()
    if work.exists():
        # Emptied only when it is an earlier build's, or holds nothing: a
        # mistaken `--work .` must not take a folder of the person's with it.
        if any(work.iterdir()) and not (work / WORK_MARKER).is_file():
            raise SystemExit(
                f"{work} holds files this script didn't put there, so it is not emptied. "
                "Give --work an empty folder, or an earlier build's."
            )
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / WORK_MARKER).write_text(
        "scripts/build_standalone.py made this folder.\n", encoding="utf-8"
    )

    python = make_environment(work, target)
    folder = build(python, work, target)
    described = describe(python)
    add_licences(folder, described["licences"])
    packed = archive(folder, args.out.resolve(), described["version"], target)
    digest = sha256(packed)
    # As `sha256sum` writes it, and reads it back with --check.
    # (With "\n" on Windows too: the release reads the line in a POSIX shell.)
    Path(f"{packed}.sha256").write_text(
        f"{digest}  {packed.name}\n", encoding="utf-8", newline="\n"
    )
    megabytes = packed.stat().st_size / 1_000_000
    print(f"\n{packed}\n  {megabytes:.1f} MB, sha256 {digest}", flush=True)


if __name__ == "__main__":
    main()
