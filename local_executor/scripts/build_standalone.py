#!/usr/bin/env python3
"""Build the standalone `autogpt-shim`: a download that runs on a computer
with no Python.

    python scripts/build_standalone.py --out dist

writes `dist/autogpt-shim-<target>.tar.gz` (`.zip` on Windows) for the
machine it runs on, and a `.sha256` file beside it. The archive holds one
folder, `autogpt-shim/`, with the program and everything it runs on,
computer use's driver included. scripts/check_standalone.py proves a build.

The archive's name has no version in it, so that a release's download has
the same address every week. --release <tag> records, inside the build, the
release it is made for: `autogpt-shim --version` then names that release
after the version, which stays the same from one release to the next.

It needs uv on PATH. On Linux PyInstaller also runs `objdump` and `objcopy`
(the binutils package) and `ldd` (which comes with the C library): a bare
container image may lack the first two. uv makes the build's environment: a
Python it downloads and checks itself, the packages
packaging/standalone/requirements.txt pins by hash, and this package. Then
PyInstaller, inside that environment, puts them in the folder
(packaging/standalone/autogpt-shim.spec). cua-driver's programs are copied
in beside them as their wheel holds them, a wheel that
packaging/standalone/driver.txt pins by hash too. Nothing that goes into
the folder is taken from the machine the build runs on.

On a Mac with Apple silicon the same build is also made into the app,
`AutoGPT.app`, and written beside the archive as `AutoGPT-macos-arm64.zip`
(app_archive_name), packed with `ditto`, which keeps an app's links and
its programs' modes. The archive itself is what it was: the command-line
download, with no app in it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import platform
import re
import shutil
import stat
import struct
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

# Computer use's driver, which the shim runs as a program of its own. It
# looks for it at `cua_driver/bin/` in each folder Python imports from
# (computer_use/driver.py, bundled_binary), which in a build is the folder
# PyInstaller keeps everything but the program in.
DRIVER = "cua-driver"
DRIVER_FOLDER = Path("_internal", "cua_driver", "bin")

# The tray program: a second, windowed program in the folder of a build
# whose OS has a tray written for it (packaging/standalone/autogpt-shim.spec,
# TRAY_NAME in autogpt_local_executor/packaged.py).
TRAY = "autogpt-tray"


def _of_the_package(name: str) -> str:
    """A name the package gives one of its own things, read from
    autogpt_local_executor/packaged.py by its file, so that it is written
    down once. Not by importing the package: this script runs on a Python
    that may hold nothing the package needs, and that file needs nothing."""
    file = ROOT / "autogpt_local_executor" / "packaged.py"
    found = importlib.util.spec_from_file_location("autogpt_shim_packaged", file)
    if found is None or found.loader is None:
        raise SystemExit(f"{file} can't be read as a module")
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return str(getattr(module, name))


# The Mac's app, which a build for Apple silicon is also made into: the
# app's folder, its own program inside it, and what macOS knows the app by,
# for good. The last two are the package's own names for them.
MAC_APP = "AutoGPT.app"
MAC_APP_PROGRAM = _of_the_package("MAC_APP_PROGRAM")
MAC_BUNDLE_ID = _of_the_package("MAC_BUNDLE_ID")
# How the build's description is told to make the app: with which version,
# and by which identifier (packaging/standalone/autogpt-shim.spec).
MAC_APP_VERSION = "AUTOGPT_SHIM_MAC_APP_VERSION"
MAC_APP_BUNDLE_ID = "AUTOGPT_SHIM_MAC_BUNDLE_ID"
# A platform release's tag, and the version in it, as the Windows app's
# packer reads one (_RELEASE_VERSION in scripts/pack_windows_setup.py, which
# a test holds this to): the app has one version on both.
RELEASE_VERSION = re.compile(
    r"autogpt-platform-(?:[a-z0-9]+-)*v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))"
)
# The version of an app made for no release: below every release's.
NO_RELEASE_VERSION = "0.0.1"

# Where a build made with --release keeps the release's tag: one line of
# text beside the packages, which the shim reads for `--version` and
# `doctor` (RELEASE_FILE in autogpt_local_executor/packaged.py). A build
# made without --release has no such file.
RELEASE_FILE = Path("_internal", "autogpt-shim-release.txt")
# A release's tag as it may be recorded: a plain name, which can be printed
# and put in an address as it is.
RELEASE_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# The Python inside the build, as uv names it. uv checks the download
# against a hash built into that uv release (packaging/standalone/tools.txt).
PYTHON = "3.12.13"

# Each build, by the name its archive carries: the platform uv picks the
# packages' files for, and what PyInstaller is told the architecture is.
# The platform is the oldest the build runs on (glibc 2.28: Debian 10,
# Ubuntu 18.10, RHEL 8), not the build machine's own, which is newer.
# `driver` is the platform the driver's wheel is picked for where that
# differs: on Linux cua-driver needs glibc 2.31 (Debian 11, Ubuntu 20.04,
# RHEL 9). On an older one the shim runs, and reports that the driver
# doesn't start.
TARGETS: dict[str, dict[str, str]] = {
    "linux-x86_64": {"platform": "x86_64-manylinux_2_28", "driver": "x86_64-manylinux_2_31"},
    "linux-aarch64": {"platform": "aarch64-manylinux_2_28", "driver": "aarch64-manylinux_2_31"},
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


def has_tray(target: str) -> bool:
    """Whether the build for `target` holds the tray program: Windows' does,
    and no other yet."""
    return target.startswith("windows-")


def has_app(target: str) -> bool:
    """Whether the build for `target` is also made into the Mac's app: for
    Apple silicon, and no other."""
    return target == "macos-arm64"


def app_archive_name(target: str) -> str:
    """The name of the file that holds the app made for `target`, the same
    for every version."""
    return f"{Path(MAC_APP).stem}-{target}.zip"


def app_version(release: str | None) -> str:
    """The version the Mac's app says it is: the release's, where the build
    is made for a platform release, and otherwise one below every
    release's. Three numbers, as macOS wants an app's version."""
    found = RELEASE_VERSION.fullmatch(release) if release else None
    return found[1] if found else NO_RELEASE_VERSION


def own_environment() -> dict[str, str]:
    """The environment the build's commands run in: this one, without
    Python's own settings (PYTHONHOME, PYTHONPATH and the rest). The
    build's Python is started by uv, to build this package, and by
    PyInstaller, for its own helpers, and each start reads the environment
    it is given: a setting of the shell the build is run in would mislead
    it, or reach a release."""
    return {
        name: value for name, value in os.environ.items() if not name.upper().startswith("PYTHON")
    }


def run(*command: str | os.PathLike[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run(
        [str(part) for part in command],
        check=True,
        env=own_environment() if env is None else env,
    )


def environment_python(environment: Path) -> Path:
    if sys.platform == "win32":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def find_uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit(
            "uv is not on PATH. Install the one packaging/standalone/tools.txt pins: "
            "python -m pip install --require-hashes -r packaging/standalone/tools.txt"
        )
    return uv


def make_environment(work: Path, target: str) -> Path:
    """The environment the build is made from, and its Python."""
    uv = find_uv()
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


def fetch_driver(python: Path, work: Path, target: str) -> Path:
    """Unpack the driver's wheel into a folder of its own, outside the
    build's environment, and return the folder: PyInstaller never sees the
    package, and only add_driver takes anything from it."""
    unpacked = work / "driver"
    run(
        find_uv(),
        "pip",
        "install",
        "--no-config",
        "--python",
        python,
        "--python-platform",
        TARGETS[target].get("driver", TARGETS[target]["platform"]),
        "--target",
        unpacked,
        "--require-hashes",
        "--only-binary",
        ":all:",
        "--no-deps",
        "--link-mode",
        "copy",
        "-r",
        STANDALONE / "driver.txt",
    )
    return unpacked


def build(python: Path, work: Path, target: str, release: str | None = None) -> Path:
    """Run PyInstaller in the build's environment and return the folder.
    Where the build is also made into the Mac's app (has_app), that is
    left beside the folder, as `AutoGPT.app`."""
    env = own_environment()
    env.pop("AUTOGPT_SHIM_MACOS_ARCH", None)
    env.pop(MAC_APP_VERSION, None)
    env.pop(MAC_APP_BUNDLE_ID, None)
    if "macos_arch" in TARGETS[target]:
        env["AUTOGPT_SHIM_MACOS_ARCH"] = TARGETS[target]["macos_arch"]
    if has_app(target):
        env[MAC_APP_VERSION] = app_version(release)
        env[MAC_APP_BUNDLE_ID] = MAC_BUNDLE_ID
        # An app that PyInstaller could not sign stops the build: it only
        # warns otherwise, and an Apple silicon Mac runs nothing unsigned.
        env["PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR"] = "1"
    # -I, as describe() runs it: nothing of the folder the build is run in
    # is imported either. The environment's packages are still found, since
    # its pyvenv.cfg is what names them.
    run(
        python,
        "-I",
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
    if has_tray(target) and not (folder / f"{TRAY}.exe").is_file():
        raise SystemExit(f"PyInstaller left no {TRAY}.exe in {folder}")
    if has_app(target):
        programs = work / "dist" / MAC_APP / "Contents" / "MacOS"
        for name in (MAC_APP_PROGRAM, NAME):
            if not (programs / name).is_file():
                raise SystemExit(f"PyInstaller left no {name} in {programs}")
    return folder


# What the build's environment reports about itself, run by its Python: the
# shim's version, and the licence files of every package that goes into the
# build (the package's requirements, followed through, plus the macOS
# frameworks' and Python's own). A name given as `only:<name>` is a package
# of which the build holds a part and nothing of what the package itself
# needs: its own licence files, and no other's.
_DESCRIBE = r"""
import json, sys, sysconfig
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

alone = [name[len("only:"):] for name in sys.argv[1:] if name.startswith("only:")]
wanted = ["autogpt-local-executor", *(name for name in sys.argv[1:] if not name.startswith("only:"))]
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
for name in alone:
    # Not there, the build stops: its text can't be left out unnoticed.
    seen.setdefault(canonicalize_name(name), metadata.distribution(name))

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
# And on Windows: what the app that Setup installs updates itself with.
WINDOWS_PACKAGES = ("velopack",)
# The same in the Mac's app, and in the app alone: the command-line folder
# of the same build holds nothing of it, nor its licence.
MAC_APP_PACKAGES = ("velopack",)
# What makes the build, of which each program holds a part: PyInstaller's
# bootloader is the start of every program it writes, and its loader and
# run-time hooks are inside. It is under the GPL, version 2 or later, with
# an exception written for this (COPYING.txt, "Bootloader Exception":
# "unlimited permission to link or embed compiled bootloader and related
# files into combinations with other programs, and to distribute those
# combinations without any restriction coming from the use of those
# files"), and the run-time hooks under Apache 2.0, whose text is in the
# same file. So the exception asks nothing of the download; the text goes
# with it all the same, as every other part's does. Nothing of what
# PyInstaller needs to run goes into a build, so only its own text.
BUILD_TOOLS = ("pyinstaller",)


def without_the_apps_own(licences: dict[str, list[str]], target: str) -> dict[str, list[str]]:
    """`licences` without those of the packages that only the Mac's app
    holds (MAC_APP_PACKAGES), for the command-line folder of a build that
    is also made into the app. A licence's name is its package's, then the
    version."""
    if not has_app(target):
        return licences
    return {
        name: files
        for name, files in licences.items()
        if name.rsplit("-", 1)[0] not in MAC_APP_PACKAGES
    }


def describe(python: Path, target: str) -> dict:
    import json

    extra: tuple[str, ...] = ()
    if sys.platform == "darwin":
        extra = MACOS_FRAMEWORKS + (MAC_APP_PACKAGES if has_app(target) else ())
    elif sys.platform == "win32":
        extra = WINDOWS_PACKAGES
    extra += tuple(f"only:{tool}" for tool in BUILD_TOOLS)
    answer = subprocess.run(
        [str(python), "-I", "-c", _DESCRIBE, *extra], check=True, capture_output=True, text=True
    )
    return json.loads(answer.stdout)


# A macOS file built for several architectures: a list of them, each with
# where its program starts in the file and how long it is.
_UNIVERSAL = 0xCAFEBABE
# A 64-bit program for one architecture, as its first four bytes read.
_ONE_ARCHITECTURE = bytes.fromhex("cffaedfe")
_MACOS_CPU = {"x86_64": 0x01000007, "arm64": 0x0100000C}


def thin(program: bytes, arch: str) -> bytes:
    """The program for one architecture out of a macOS file built for
    several, as `lipo -thin` gives it: that part of the file, unchanged.
    Each part carries its own signature, which stays valid.

    A file that is already for that architecture alone comes back as it
    is; one for another architecture stops the build."""
    wanted = _MACOS_CPU[arch]
    if program[:4] == _ONE_ARCHITECTURE:
        (cpu,) = struct.unpack_from("<I", program, 4)
        if cpu != wanted:
            raise SystemExit(f"The driver's program is for cpu {cpu:#x}, not {arch}")
        return program
    magic, count = struct.unpack_from(">II", program)
    if magic != _UNIVERSAL or not 0 < count <= 8:
        raise SystemExit("The driver's program is not a macOS program this build can read")
    for index in range(count):
        cpu, _subtype, offset, size, _align = struct.unpack_from(">IIIII", program, 8 + 20 * index)
        if cpu != wanted:
            continue
        part = program[offset : offset + size]
        if len(part) != size or part[:4] != _ONE_ARCHITECTURE:
            raise SystemExit(f"The driver's program for {arch} is not whole in its file")
        return part
    raise SystemExit(f"The driver's program has no part for {arch}")


def add_driver(
    folder: Path, unpacked: Path, target: str, *, into: Path = DRIVER_FOLDER
) -> tuple[str, list[Path]]:
    """Put cua-driver's programs, from its unpacked wheel, in the folder,
    where the shim looks for them (`into`, inside the folder). Returns the
    wheel's name and version (`cua-driver-0.38.0`, as its licence text is
    kept under) and the programs.

    Only the programs (on Windows the driver and its accessibility helper,
    which it starts by name from its own folder). The rest of the wheel is
    a library for Python programs that load the driver into their own
    process, as large as the programs again; the shim only ever starts the
    program.

    They go in after PyInstaller has run, byte for byte as the wheel holds
    them, which uv checked against driver.txt's hash. Collected by
    PyInstaller they would be stripped and, on macOS, signed again ad hoc,
    which would replace the signature their maker gave them (a Developer ID
    on macOS, Authenticode on Windows). On macOS the wheel's program is
    built for both architectures, and the build keeps the one it is for
    (thin)."""
    (described,) = unpacked.glob("cua_driver-*.dist-info")
    wheel = described.name.removesuffix(".dist-info").replace("cua_driver-", f"{DRIVER}-")
    programs = unpacked / "cua_driver" / "bin"
    found = sorted(path for path in programs.iterdir() if path.is_file())
    if DRIVER not in {path.stem for path in found}:
        raise SystemExit(f"{programs} holds no {DRIVER}: {[path.name for path in found]}")
    into = folder / into
    into.mkdir(parents=True)
    added = []
    for path in found:
        data = path.read_bytes()
        if "macos_arch" in TARGETS[target]:
            data = thin(data, TARGETS[target]["macos_arch"])
        copy = into / path.name
        copy.write_bytes(data)
        # pip and uv can leave a wheel's program without its execute bit.
        copy.chmod(0o755)
        added.append(copy)
    return wheel, added


def licence_name(file: Path, taken: set[str]) -> str:
    """The name a licence file gets in the download: its own, or, when
    another file of the same package has that name already, the folders
    above it joined on (`licenses/vendor/LICENSE` becomes
    `licenses-vendor-LICENSE`), so that neither notice replaces the other."""
    name = file.name
    if name in taken:
        described = [index for index, part in enumerate(file.parts) if part.endswith(".dist-info")]
        name = "-".join(file.parts[described[-1] + 1 :]) if described else name
    if name in taken:
        raise SystemExit(f"Two licence files of one package would both be named {name}: {file}")
    taken.add(name)
    return name


def add_licences(folder: Path, licences: dict[str, list[str]]) -> None:
    """Put each package's licence files in the folder, as their licences ask
    of a copy handed on in this form.

    A package whose wheel ships none (cua-driver, two of pyobjc's) has its
    licence text, from its source release, under packaging/standalone/notices/, by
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
        taken: set[str] = set()
        for file in files:
            shutil.copy2(file, target / package / licence_name(Path(file), taken))
    if missing:
        raise SystemExit(
            f"No licence text for {', '.join(missing)}: the wheel ships none, and "
            f"{NOTICES.relative_to(ROOT)} has none under that name and version. Add the "
            "licence file from the package's source release there."
        )


def archive_name(target: str) -> str:
    """The name of the archive for `target`, the same for every version."""
    return f"{NAME}-{target}{'.zip' if target.startswith('windows-') else '.tar.gz'}"


def add_release(folder: Path, release: str, *, at: Path = RELEASE_FILE) -> None:
    """Record the release this build is made for, where the shim reads it
    (`at`, inside the folder)."""
    if not RELEASE_TAG.fullmatch(release):
        raise SystemExit(
            f"{release!r} is not a release's tag as a build records one: letters, digits, "
            "`.`, `-` and `_`, starting with a letter or a digit."
        )
    (folder / at).write_text(f"{release}\n", encoding="ascii", newline="\n")


# Inside the Mac's app, as PyInstaller lays one out: the folder Python
# imports from, where the shim looks for the driver (DRIVER_FOLDER, in the
# folder build), and the one that holds everything that is not a program
# or a library.
APP_IMPORTS = Path("Contents", "Frameworks")
APP_FILES = Path("Contents", "Resources")
APP_DRIVER_FOLDER = APP_IMPORTS / "cua_driver" / "bin"


def finish_app(
    app: Path,
    unpacked: Path,
    target: str,
    licences: dict[str, list[str]],
    release: str | None,
) -> None:
    """Put into the Mac's app what the build adds to the folder after
    PyInstaller has run (the driver's programs, the licences, the
    release's tag), and sign the app again: PyInstaller signed it as it
    was, and what is added since is not under that signature.

    Each goes where macOS wants it in an app. A program goes among the
    libraries, where the shim looks for the driver. A file that is neither
    program nor library goes into the app's resources, and the release's
    tag is linked from where the shim reads it: a plain file among the
    libraries has its signature kept in a place a download doesn't carry.

    Signed ad hoc, as PyInstaller signs it, which an Apple silicon Mac
    needs to run it at all. Not `--deep`: that would sign the driver's
    program again and replace the signature its maker gave it. What the
    app holds was signed already, by PyInstaller or by its maker, and the
    app's own signature takes each as it is."""
    add_driver(app, unpacked, target, into=APP_DRIVER_FOLDER)
    add_licences(app / APP_FILES, licences)
    if release is not None:
        add_release(app / APP_FILES, release, at=Path(RELEASE_FILE.name))
        (app / APP_IMPORTS / RELEASE_FILE.name).symlink_to(
            Path("..", APP_FILES.name, RELEASE_FILE.name)
        )
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--deep", "--strict", app)


def archive_app(app: Path, out: Path, target: str) -> Path:
    """Pack the app, as `AutoGPT.app`, into one file with `ditto`, which
    keeps the links inside an app and the modes of its programs, and
    unpacks it with them (`ditto -x -k`)."""
    out.mkdir(parents=True, exist_ok=True)
    packed = out / app_archive_name(target)
    packed.unlink(missing_ok=True)
    run("ditto", "-c", "-k", "--keepParent", app, packed)
    return packed


def archive(folder: Path, out: Path, target: str) -> Path:
    """Pack the folder as `autogpt-shim/` in one archive, with its links
    and its files' modes kept."""
    out.mkdir(parents=True, exist_ok=True)
    if target.startswith("windows-"):
        packed = out / archive_name(target)
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    bundle.write(path, Path(NAME, path.relative_to(folder)).as_posix())
        return packed
    packed = out / archive_name(target)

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
    parser.add_argument(
        "--release",
        metavar="TAG",
        help="the release this build is made for, which `autogpt-shim --version` then names",
    )
    args = parser.parse_args()
    if args.release is not None and not RELEASE_TAG.fullmatch(args.release):
        # Before the minutes a build takes.
        parser.error(
            f"{args.release!r} is not a release's tag as a build records one: letters, "
            "digits, `.`, `-` and `_`, starting with a letter or a digit"
        )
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
    folder = build(python, work, target, args.release)
    described = describe(python, target)
    unpacked = fetch_driver(python, work, target)
    driver, programs = add_driver(folder, unpacked, target)
    for added in programs:
        megabytes = added.stat().st_size / 1_000_000
        print(f"{driver}: {added.name}, {megabytes:.1f} MB", flush=True)
    # Its wheel ships no licence file: the text comes from notices/.
    licences = {**described["licences"], driver: []}
    add_licences(folder, without_the_apps_own(licences, target))
    if args.release is not None:
        add_release(folder, args.release)
    packed = archive(folder, args.out.resolve(), target)
    if has_app(target):
        app = work / "dist" / MAC_APP
        finish_app(app, unpacked, target, licences, args.release)
        packed_app = archive_app(app, args.out.resolve(), target)
        megabytes = packed_app.stat().st_size / 1_000_000
        print(
            f"\n{packed_app}\n  {MAC_APP} {app_version(args.release)}, {megabytes:.1f} MB, "
            f"sha256 {sha256(packed_app)}",
            flush=True,
        )
    digest = sha256(packed)
    # As `sha256sum` writes it, and reads it back with --check.
    # (With "\n" on Windows too: the release reads the line in a POSIX shell.)
    Path(f"{packed}.sha256").write_text(
        f"{digest}  {packed.name}\n", encoding="utf-8", newline="\n"
    )
    megabytes = packed.stat().st_size / 1_000_000
    made_for = f", for the release {args.release}" if args.release else ""
    print(
        f"\n{packed}\n  {NAME} {described['version']}{made_for}\n"
        f"  {megabytes:.1f} MB, sha256 {digest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
