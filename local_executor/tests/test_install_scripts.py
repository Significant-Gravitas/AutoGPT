"""The one-command install: install.sh and install.ps1.

The platform's setup card shows one command per operating system, and each
runs a script the deployment serves from the frontend's public/local-pc/
folder. The script downloads one release of the companion for the computer
(a folder with the program, its own Python and cua-driver), checks it
against a SHA-256 the script carries, runs it once, and puts it in place.

Three things are checked here, none of which touches the network:

- The two scripts pin the same release, and scripts/pin_install_release.py
  writes the lines they read.
- What install.sh does, on a computer of stand-ins: the release is a tiny
  real archive whose program is a shell script, curl is a stand-in that
  hands it out, and the programs the script asks about the computer
  (uname, ldd) are stand-ins too. The shell, tar and the checksum are real.
- The docs give the commands the scripts take.

scripts/prove_install_script.py runs both scripts for real, with a real
build, on each operating system, in CI.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT.parent / "autogpt_platform" / "frontend"
SCRIPTS = FRONTEND / "public" / "local-pc"
INSTALL_SH = SCRIPTS / "install.sh"
INSTALL_PS1 = SCRIPTS / "install.ps1"

if not SCRIPTS.is_dir() and not os.environ.get("GITHUB_ACTIONS"):
    # The package on its own, outside the repository the scripts are in.
    pytest.skip("the install scripts are in the AutoGPT repository", allow_module_level=True)

COMPANION = "autogpt-local-executor"
FAILED = "AutoGPT Local PC install failed:"
RELEASES = "https://github.com/Significant-Gravitas/AutoGPT/releases/download"
MANUAL_INSTALL = "blob/dev/local_executor/README.md#with-pipx"
PROFILE_MARK = "# Added by the AutoGPT Local PC installer"
PROFILE_LINE = f'export PATH="$HOME/.local/bin:$PATH" {PROFILE_MARK}'
# What the script says before the line that puts the folder on PATH in the
# terminal it was run in, where a new terminal would have it and that one
# does not.
IN_THIS_TERMINAL = "Or go on in this terminal, after running this line in it:\n"
# What the tests' own release is called.
VERSION = "9.9.9"


def _script(name: str) -> ModuleType:
    """One of the package's scripts, as a module."""
    folder = str(ROOT / "scripts")
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The scripts import one another by name, as they do when they are run.
    sys.path.insert(0, folder)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    return module


pins = _script("pin_install_release")
build_script = _script("build_standalone")


def _text(script: Path) -> str:
    # A Windows checkout gives install.ps1 its own line endings.
    return script.read_bytes().decode("ascii").replace("\r\n", "\n")


def _pinned(script: Path) -> tuple[str, str, list[str]]:
    return pins.pinned(_text(script), powershell=script.suffix == ".ps1")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _a_release(version: str = VERSION) -> list[str]:
    """SHA256SUMS lines as a release of `version` would have them."""
    return [
        f"{hashlib.sha256(name.encode()).hexdigest()}  {name}"
        for name in pins.archive_names(version)
    ]


# ── The two scripts agree ────────────────────────────────────────────────────


def test_the_two_scripts_pin_the_same_release() -> None:
    assert _pinned(INSTALL_SH) == _pinned(INSTALL_PS1)
    _version, releases, _sums = _pinned(INSTALL_SH)
    assert releases == RELEASES == pins.RELEASES


def test_the_scripts_pin_one_whole_release_or_none() -> None:
    """A version with the five lines of its release's SHA256SUMS, or no
    version and no line: then the scripts say there is nothing to install."""
    version, _releases, sums = _pinned(INSTALL_SH)

    if not version:
        assert sums == []
    else:
        assert sums == pins.read_sums("\n".join(sums), version)


def test_the_builds_the_scripts_know_are_the_ones_a_release_holds() -> None:
    assert pins.TARGETS == tuple(build_script.TARGETS)
    assert pins.NAME == build_script.NAME
    assert pins.archive_names("1.2.3") == [
        "autogpt-shim-1.2.3-linux-x86_64.tar.gz",
        "autogpt-shim-1.2.3-linux-aarch64.tar.gz",
        "autogpt-shim-1.2.3-macos-arm64.tar.gz",
        "autogpt-shim-1.2.3-macos-x86_64.tar.gz",
        "autogpt-shim-1.2.3-windows-x86_64.zip",
    ]
    assert "$target = 'windows-x86_64'" in _text(INSTALL_PS1)


def test_the_scripts_look_for_the_driver_where_a_build_keeps_it() -> None:
    """An install without its driver is damaged, and the scripts put it in
    place again. Were the build to keep the driver elsewhere, every run
    would take the install for a damaged one."""
    held = (build_script.DRIVER_FOLDER / build_script.DRIVER).as_posix()

    assert f"DRIVER='{held}'" in _text(INSTALL_SH)
    in_windows = held.replace("/", "\\") + ".exe"
    assert f"$Driver = '{in_windows}'" in _text(INSTALL_PS1)


def test_the_shim_looks_for_its_link_where_install_sh_puts_it() -> None:
    """`autogpt-shim install` names the link in the autostart entry, so
    that the service follows an update. Straight after a first install the
    link's folder is on no PATH yet, and the shim finds the link by where
    this script keeps it: the two hold the place in common by this test."""
    from autogpt_local_executor import install as shim_install

    script = _text(INSTALL_SH)
    assert shim_install.INSTALLER_LINK == (".local", "bin", "autogpt-shim")
    assert "    bin_dir=$HOME/.local/bin\n    link=$bin_dir/autogpt-shim\n" in script


@pytest.mark.parametrize("script", [INSTALL_SH, INSTALL_PS1], ids=lambda script: script.name)
def test_the_scripts_are_plain_ascii(script: Path) -> None:
    """`irm` reads a file served without a charset as Latin-1 in Windows
    PowerShell and as UTF-8 in PowerShell 7. ASCII is the same in both."""
    raw = script.read_bytes()
    assert raw.isascii()
    if script.suffix == ".sh":
        assert b"\r" not in raw, "sh reads a carriage return as part of the command"


def test_a_download_cut_short_runs_nothing() -> None:
    """`curl ... | sh` runs each line as it arrives. All the work is in
    functions, called from the script's last line."""
    lines = _text(INSTALL_SH).rstrip("\n").splitlines()
    assert lines[-1] == 'main "$@"'
    # PowerShell reads the whole script before it runs any, and install.ps1
    # is one block: without its last brace it doesn't parse.
    powershell = [line for line in _text(INSTALL_PS1).splitlines() if not line.startswith("#")]
    assert [line for line in powershell if line.strip()][0] == "& {"
    assert powershell[-1] == "}"


def test_install_ps1_keeps_to_what_a_pasted_command_may_do() -> None:
    """It runs in the person's own window: `exit` would close it. And under
    the Restricted execution policy PowerShell 7 can't load Expand-Archive."""
    code = "\n".join(
        line for line in _text(INSTALL_PS1).splitlines() if not line.lstrip().startswith("#")
    )

    assert not re.search(r"(?im)^\s*exit\b", code)
    assert "Expand-Archive" not in code
    assert "[IO.Compression.ZipFile]::ExtractToDirectory" in code


@pytest.mark.parametrize("script", [INSTALL_SH, INSTALL_PS1], ids=lambda script: script.name)
def test_the_scripts_install_a_download_and_build_nothing(script: Path) -> None:
    """They fetched uv, which fetched a Python and built the package from
    the repository's archive. Now the release is the build."""
    text = _text(script)

    assert not re.search(r"\buv\b|UV_|astral|pipx install|COMPANION_SPEC|CompanionSpec", text)
    for gone in ("AUTOGPT_SHIM_INSTALL_COMPUTER_USE", "AUTOGPT_SHIM_INSTALL_SPEC", "computer-use"):
        assert gone not in text, gone
    assert "AUTOGPT_SHIM_INSTALL_ARCHIVE" in text


# ── The tool that writes the pins ────────────────────────────────────────────


@pytest.mark.parametrize("script", [INSTALL_SH, INSTALL_PS1], ids=lambda script: script.name)
def test_the_tool_writes_the_lines_the_scripts_read(script: Path) -> None:
    powershell = script.suffix == ".ps1"
    sums = _a_release()

    written = pins.with_pins(_text(script), powershell=powershell, version=VERSION, sums=sums)

    assert pins.pinned(written, powershell=powershell) == (VERSION, RELEASES, sums)
    # Nothing else in the script changes: taking the pin out again gives
    # the script as it is with its own pin taken out.
    unpinned = pins.with_pins(written, powershell=powershell, version="", sums=[])
    assert unpinned == pins.with_pins(_text(script), powershell=powershell, version="", sums=[])
    assert pins.pinned(unpinned, powershell=powershell) == ("", RELEASES, [])


def test_the_tool_orders_the_sums_as_the_scripts_list_them() -> None:
    shuffled = "\n".join(reversed(_a_release())) + "\n\n"

    assert pins.read_sums(shuffled, VERSION) == _a_release()


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda lines: lines[:-1], "Missing: autogpt-shim-9.9.9-windows-x86_64.zip"),
        (lambda lines: [*lines, f"{'0' * 64}  notes.txt"], "Not of that release: notes.txt"),
        (lambda lines: [*lines, lines[0]], "twice"),
        (lambda lines: [line.replace("9.9.9", "9.9.8") for line in lines], "Missing"),
        (lambda lines: [lines[0].replace("  ", " "), *lines[1:]], "is not a SHA-256"),
        (lambda lines: [lines[0][:60] + "  x", *lines[1:]], "is not a SHA-256"),
        (lambda lines: [lines[0].upper(), *lines[1:]], "is not a SHA-256"),
        (lambda lines: [], "Missing"),
    ],
)
def test_the_tool_refuses_sums_that_are_not_that_releases_five_archives(change, why: str) -> None:
    with pytest.raises(SystemExit) as refused:
        pins.read_sums("\n".join(change(_a_release())), VERSION)

    assert why in str(refused.value)


@pytest.mark.parametrize("version", ["", "v1.0", "1.0'; rm -rf ~; '", "1.0 beta", "../1.0", "1-0"])
def test_the_tool_refuses_a_version_no_release_is_named_by(version: str) -> None:
    """The version goes into both scripts inside single quotes."""
    with pytest.raises(SystemExit):
        pins.read_sums("\n".join(_a_release()), version)


@pytest.fixture
def copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Copies of the two scripts for the tool to write to."""
    shell, powershell = tmp_path / "install.sh", tmp_path / "install.ps1"
    shutil.copyfile(INSTALL_SH, shell)
    shutil.copyfile(INSTALL_PS1, powershell)
    monkeypatch.setattr(pins, "INSTALL_SH", shell)
    monkeypatch.setattr(pins, "INSTALL_PS1", powershell)
    return shell, powershell


def test_the_tool_pins_both_scripts_and_its_check_passes(
    copies: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    sums = _a_release()
    monkeypatch.setattr(pins, "fetch_sums", lambda version: "\n".join(sums) + "\n")

    pins.pin(VERSION, sums)

    for copy in copies:
        assert _pinned(copy) == (VERSION, RELEASES, sums)
        assert copy.read_bytes().isascii()
    pins.check(None)
    pins.check(VERSION)
    assert f"pin {VERSION}" in capsys.readouterr().out


def test_the_tool_keeps_the_line_ends_a_windows_checkout_gave_install_ps1(
    copies: tuple[Path, Path],
) -> None:
    _shell, powershell = copies
    powershell.write_bytes(_text(INSTALL_PS1).replace("\n", "\r\n").encode("ascii"))

    pins.pin(VERSION, _a_release())

    written = powershell.read_bytes()
    assert b"\r\n" in written and b"\n" not in written.replace(b"\r\n", b"")
    assert _pinned(powershell) == (VERSION, RELEASES, _a_release())


def test_the_tools_check_fails_while_nothing_is_pinned(copies: tuple[Path, Path]) -> None:
    """The CI job that runs the setup card's command as it is fails with
    it, which is what keeps the scripts from merging before a release."""
    for copy in copies:
        powershell = copy.suffix == ".ps1"
        text = pins.with_pins(_text(copy), powershell=powershell, version="", sums=[])
        copy.write_bytes(text.encode("ascii"))

    with pytest.raises(SystemExit) as refused:
        pins.check(None)

    assert "pin no release yet" in str(refused.value)


def test_the_tools_check_catches_a_pin_that_is_not_the_releases(
    copies: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sums = _a_release()
    pins.pin(VERSION, sums)
    monkeypatch.setattr(pins, "fetch_sums", lambda version: "\n".join(_a_release()) + "\n")
    pins.check(VERSION)

    # A checksum edited by hand in one script.
    shell, _powershell = copies
    shell.write_bytes(shell.read_bytes().replace(sums[2][:8].encode(), b"deadbeef"))
    with pytest.raises(SystemExit) as refused:
        pins.check(VERSION)
    assert "do not pin the same release" in str(refused.value)

    # The same wrong checksum in both.
    wrong = [*sums[:2], "deadbeef" + sums[2][8:], *sums[3:]]
    pins.pin(VERSION, wrong)
    with pytest.raises(SystemExit) as refused:
        pins.check(VERSION)
    assert "are not the SHA256SUMS" in str(refused.value)

    with pytest.raises(SystemExit) as refused:
        pins.check("9.9.8")
    assert "pin 9.9.9, not 9.9.8" in str(refused.value)


# ── The docs give the commands the scripts take ──────────────────────────────

_MAIN_REPOSITORY = "github.com/Significant-Gravitas/AutoGPT"
# The release a deployment pins, by its tag, or one commit by its full ID.
# The tag is written with a placeholder or with a version as the pin tool
# takes one.
_PIPX_SOURCE = re.compile(
    rf"git\+https://{re.escape(_MAIN_REPOSITORY)}\.git"
    rf"@({re.escape(pins.TAG_PREFIX)}(?:<version>|{pins._VERSION.pattern})|<commit>|[0-9a-f]{{40}})"
    r"#subdirectory=local_executor"
)
_DOCUMENTS = [
    "README.md",
    "AGENTS.md",
    "packaging/README.md",
    *sorted(f"docs/{path.name}" for path in (ROOT / "docs").glob("*.md")),
]
_UNIX_COMMAND = (
    "curl --proto '=https' --tlsv1.2 -fsSL '<your AutoGPT address>/local-pc/install.sh' | sh"
)
# For an address on this computer itself over plain HTTP, which curl can't
# be held to HTTPS for: it follows no redirect.
_LOOPBACK_COMMAND = "curl -fsSL --max-redirs 0 '<your AutoGPT address>/local-pc/install.sh' | sh"
_WINDOWS_COMMAND = "irm -MaximumRedirection 0 '<your AutoGPT address>/local-pc/install.ps1' | iex"


@pytest.mark.parametrize("document", _DOCUMENTS)
def test_a_pipx_install_from_the_main_repository_names_a_release_or_a_commit(
    document: str,
) -> None:
    """A branch's name, or no revision, installs whatever is newest that
    day, which may speak another protocol than the person's deployment."""
    for line in (ROOT / document).read_text(encoding="utf-8").splitlines():
        if "pipx install" in line and _MAIN_REPOSITORY in line and "--editable" not in line:
            assert _PIPX_SOURCE.search(line), (document, line.strip())


@pytest.mark.parametrize(
    ("revision", "named"),
    [
        ("@local-executor-v<version>", True),
        ("@local-executor-v1.2.3", True),
        ("@local-executor-v0.0.1", True),
        ("@local-executor-v1.2.3rc1", True),
        ("@<commit>", True),
        (f"@{'0123456789abcdef' * 2}01234567", True),
        # A branch, a tag of another kind, a short commit, or nothing.
        ("@dev", False),
        ("@master", False),
        ("@local-executor-v", False),
        ("@local-executor-vnext", False),
        ("@v1.2.3", False),
        ("@0123abc", False),
        ("", False),
    ],
)
def test_a_release_is_named_by_its_tag_with_a_version_or_the_placeholder(
    revision: str, named: bool
) -> None:
    """The docs may give the tag of a release that is out, as well as the
    placeholder for whichever one a deployment pins."""
    source = f"git+https://{_MAIN_REPOSITORY}.git{revision}#subdirectory=local_executor"

    assert bool(_PIPX_SOURCE.search(f'pipx install "{source}"')) is named


def test_the_readme_gives_both_commands_and_the_manual_way() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    install = readme[readme.index("## Install") : readme.index("### Which platform")]

    # As the card shows them on HTTPS: curl held to HTTPS, redirects
    # included, and irm following none.
    assert _UNIX_COMMAND in install
    assert _WINDOWS_COMMAND in install
    assert _UNIX_COMMAND in _text(INSTALL_SH)
    assert _WINDOWS_COMMAND in _text(INSTALL_PS1)
    # And as the card shows curl's for an address on this computer over
    # plain HTTP, with such an address in the README's.
    assert _LOOPBACK_COMMAND.replace("<your AutoGPT address>", "http://localhost:3000") in install
    assert _LOOPBACK_COMMAND in _text(INSTALL_SH)
    assert not re.search(
        r"curl -fsSL '", readme + _text(INSTALL_SH)
    ), "a curl command for the script that neither holds curl to HTTPS nor stops it at a redirect"
    assert _PIPX_SOURCE.search(install)
    # The scripts send a person here when they can't install.
    assert "### With pipx" in install
    for script in (INSTALL_SH, INSTALL_PS1):
        assert MANUAL_INSTALL in _text(script)
    assert "## Install (alpha)" in readme


def test_the_setup_card_the_proof_and_the_readme_give_one_command() -> None:
    card = next(FRONTEND.glob("src/app/**/LocalExecutorSetup/helpers.ts")).read_text(
        encoding="utf-8"
    )
    proof = _script("prove_install_script")
    address = "<your AutoGPT address>"

    # The proof's address is on this computer over plain HTTP, for which
    # the card leaves curl's two HTTPS options out and has it follow no
    # redirect.
    assert proof.card_command(address, powershell=False) == _LOOPBACK_COMMAND
    assert proof.card_command(address, powershell=True) == _WINDOWS_COMMAND
    assert "\"curl --proto '=https' --tlsv1.2 -fsSL\"" in card
    assert '"curl -fsSL --max-redirs 0"' in card
    assert '"curl -fsSL"' not in card
    assert "`${curl} ${shellArgument(script)} | sh`" in card
    assert "`irm -MaximumRedirection 0 ${shellArgument(powerShellScript)} | iex`" in card


def _matches(path: str, pattern: str) -> bool:
    """Whether a workflow's path filter takes `path`, as GitHub reads the
    pattern: `*` stops at a `/`, and `**` does not."""
    parts = re.split(r"(\*\*|\*)", pattern)
    spelled = "".join({"**": ".*", "*": "[^/]*"}.get(part, re.escape(part)) for part in parts)
    return re.fullmatch(spelled, path) is not None


def test_a_change_to_the_setup_card_alone_runs_these_tests() -> None:
    """They hold the card's command to the scripts, the proof and the
    README, so the workflow that runs them starts for the card's files as
    it does for the others."""
    repository = ROOT.parent
    workflow = (repository / ".github" / "workflows" / "local-executor-ci.yml").read_text(
        encoding="utf-8"
    )
    filters = re.findall(r"^    paths:\n((?:      .*\n)+)", workflow, re.MULTILINE)
    # One for a push and one for a pull request, which name the same paths.
    on_push, on_pull_request = (
        re.findall(r'^      - "([^"]+)"', listed, re.M) for listed in filters
    )
    assert on_push == on_pull_request

    card = sorted(FRONTEND.glob("src/app/**/LocalExecutorSetup/*.ts*"))
    assert {"helpers.ts", "LocalExecutorSetup.tsx"} <= {path.name for path in card}
    for changed in (*card, INSTALL_SH, INSTALL_PS1, Path(__file__).resolve()):
        named = changed.relative_to(repository).as_posix()
        assert any(_matches(named, pattern) for pattern in on_push), named
    assert not any(_matches("autogpt_platform/frontend/package.json", each) for each in on_push)


def _anchors(markdown: str) -> set[str]:
    """The anchors GitHub gives a document's headings: the heading in
    lower case, without its punctuation, with a hyphen for each space."""
    anchors: set[str] = set()
    fenced = False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = None if fenced else re.match(r"#{1,6}\s+(.+?)\s*$", line)
        if heading:
            kept = re.sub(r"[^\w\- ]", "", heading.group(1).lower())
            anchors.add(kept.replace(" ", "-"))
    return anchors


def test_every_link_to_the_readmes_pipx_section_names_a_heading_it_has() -> None:
    """The scripts, the setup card and the backend's hint send a person to
    one section of the README, by its address. A heading renamed there
    would leave each of them pointing at the top of the page."""
    readme = ROOT / "README.md"
    anchors = _anchors(readme.read_text(encoding="utf-8"))
    section = MANUAL_INSTALL.rsplit("#", 1)[1]
    assert section in anchors, sorted(anchors)

    # Each file that carries the address. The backend's hint holds it in
    # two pieces.
    carriers = [
        INSTALL_SH,
        INSTALL_PS1,
        ROOT / "scripts" / "prove_install_script.py",
        Path(__file__),
        next(FRONTEND.glob("src/app/**/LocalExecutorSetup/LocalExecutorSetup.tsx")),
        FRONTEND.parent / "backend" / "backend" / "copilot" / "tools" / "local_pc_errors.py",
    ]
    for carrier in carriers:
        # As one string, where the source splits the address over two.
        joined = re.sub(r'"\s*\n\s*"', "", carrier.read_text(encoding="utf-8"))
        named = re.findall(r"local_executor/README\.md#([\w-]+)", joined)
        assert named, f"{carrier.name} no longer links to the README"
        assert set(named) == {section}, (carrier.name, named)
        whole = re.findall(r"https://[^\s\"'`<>)]*README\.md#[\w-]+", joined)
        assert set(whole) <= {f"https://{_MAIN_REPOSITORY}/{MANUAL_INSTALL}"}, (carrier.name, whole)

    # The package's own documents link to the README's sections by a path
    # from where they are.
    for document in _DOCUMENTS:
        here = ROOT / document
        links = re.findall(r"\]\(([^)#\s]*)#([\w-]+)\)", here.read_text(encoding="utf-8"))
        for target, anchor in links:
            linked = (here.parent / target).resolve() if target else here
            if linked == readme:
                assert anchor in anchors, (document, anchor)


@pytest.mark.parametrize("document", _DOCUMENTS)
def test_the_docs_name_no_option_the_scripts_no_longer_take(document: str) -> None:
    """Computer use is in every download, so there is nothing to ask the
    installer for, and no source to name another build by."""
    text = (ROOT / document).read_text(encoding="utf-8")

    for gone in (
        "AUTOGPT_SHIM_INSTALL_COMPUTER_USE",
        "AUTOGPT_SHIM_INSTALL_SPEC",
        "| sh -s -- --computer-use",
        "--no-computer-use",
        "COMPANION_SPEC",
        "CompanionSpec",
        "COMPANION_PACKAGES_AS_OF",
    ):
        assert gone not in text, gone


def test_the_readme_names_the_setting_the_scripts_read() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "AUTOGPT_SHIM_INSTALL_ARCHIVE" in readme
    assert "scripts/pin_install_release.py" in (ROOT / "docs" / "RELEASE_RUNBOOK.md").read_text(
        encoding="utf-8"
    )


def test_the_installers_settings_are_none_of_the_shims() -> None:
    """They share the shim's AUTOGPT_SHIM_ prefix. One that was also a
    setting of the shim would configure it, in the shell it was set in."""
    from autogpt_local_executor.config import ShimConfig

    assert not [field for field in ShimConfig.model_fields if field.startswith("install_")]


# ── install.sh, on a computer of stand-ins ───────────────────────────────────

posix = pytest.mark.skipif(sys.platform == "win32", reason="install.sh is for macOS and Linux")

# The program inside the tests' builds. Run from a working folder, it
# writes down what that folder says of the run that made it.
_STAND_IN_SHIM = """#!/bin/sh
here=$(dirname "$0")
if [ -n "${STAND_IN_LOG:-}" ] && [ -f "$here/../../pid" ]; then
    cat "$here/../../pid" > "$STAND_IN_LOG.owner"
fi
echo "autogpt-shim VERSION (LABEL)"
"""

# Records how it was called, one line a call with \\x1f after each argument,
# and hands out the file of that name from the release's folder.
_STAND_IN_CURL = r"""{ printf '%s\037' "$@"; printf '\n'; } >> "$STAND_IN_LOG.curl"
while [ $# -gt 1 ]; do if [ "$1" = -o ]; then to=$2; fi; shift; done
[ -f "$STAND_IN_RELEASE/$(basename "$1")" ] || exit 22
cp "$STAND_IN_RELEASE/$(basename "$1")" "$to"
"""


def _archive(
    folder: Path,
    label: str = "one",
    *,
    version: str = VERSION,
    target: str = "linux-x86_64",
    name: str | None = None,
    program: str | None = _STAND_IN_SHIM,
    driver: bool = True,
) -> Path:
    """A build as build_standalone.py packs one: `autogpt-shim/` with the
    program and the driver. `label` is what tells two builds apart."""
    source = folder / f"source-{label}" / "autogpt-shim"
    (source / "_internal" / "cua_driver" / "bin").mkdir(parents=True)
    (source / "LICENSE").write_text(f"The licence, in build {label}.\n", encoding="utf-8")
    if program is not None:
        text = program.replace("VERSION", version).replace("LABEL", label)
        (source / "autogpt-shim").write_text(text, encoding="utf-8")
        (source / "autogpt-shim").chmod(0o755)
    if driver:
        held = source / "_internal" / "cua_driver" / "bin" / "cua-driver"
        held.write_text("#!/bin/sh\necho cua-driver\n", encoding="utf-8")
        held.chmod(0o755)
    archive = folder / (name or f"autogpt-shim-{version}-{target}.tar.gz")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as packed:
        packed.add(source, arcname="autogpt-shim")
    return archive


class Computer:
    """A home folder to run install.sh in."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.home = folder / "home"
        self.data = folder / "data"
        self.stand_ins = folder / "stand-ins"
        self.release = folder / "release"
        self.log = folder / "log"
        for made in (self.home, self.stand_ins, self.release):
            made.mkdir()
        # None of the PATH of whoever runs the tests: an autogpt-shim on it
        # (CI installs the package) is one the script would find.
        self.path = os.pathsep.join([str(self.stand_ins), "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
        self.runs_on("Linux", "x86_64")
        self.stand_in("curl", _STAND_IN_CURL)
        self.process = 0
        # How long a run of the script may take, in seconds.
        self.patience = 120.0

    @property
    def base(self) -> Path:
        return self.data / COMPANION

    @property
    def commands(self) -> Path:
        return self.home / ".local" / "bin"

    @property
    def link(self) -> Path:
        return self.commands / "autogpt-shim"

    def stand_in(self, name: str, script: str, *, folder: Path | None = None) -> Path:
        program = (folder or self.stand_ins) / name
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
        program.chmod(0o755)
        return program

    def runs_on(
        self,
        system: str,
        processor: str,
        *,
        libc: str = "GNU libc",
        kind: str = "GNU/Linux",
        bits: int = 64,
    ) -> None:
        self.stand_in(
            "uname",
            f'case "$1" in -s) echo {system} ;; -m) echo {processor} ;; -o) echo {kind} ;; esac',
        )
        self.stand_in("ldd", f"echo 'ldd ({libc}) 2.39'")
        self.stand_in("getconf", f"echo {bits}")
        self.stand_in("sysctl", "echo 0")

    def build(self, archive: Path, *, version: str = VERSION, data: Path | None = None) -> Path:
        """Where the build in `archive` is installed."""
        name = f"{version}-{_sha256(archive)[:12]}"
        return (data or self.data) / COMPANION / "standalone" / name

    def pinning(self, *archives: Path, version: str = VERSION, text: str | None = None) -> Path:
        """install.sh pinning these archives as its release, which the
        stand-in curl hands out."""
        sums = [f"{_sha256(archive)}  {archive.name}" for archive in archives]
        script = pins.with_pins(
            text or _text(INSTALL_SH), powershell=False, version=version, sums=sums
        )
        for archive in archives:
            if archive.parent != self.release:
                shutil.copyfile(archive, self.release / archive.name)
        changed = self.folder / f"install-{len(list(self.folder.glob('install-*')))}.sh"
        changed.write_bytes(script.encode("ascii"))
        return changed

    def install(
        self, *options: str, script: Path = INSTALL_SH, **settings: str | None
    ) -> subprocess.CompletedProcess[str]:
        env: dict[str, str | None] = {
            "PATH": self.path,
            "HOME": str(self.home),
            "XDG_DATA_HOME": str(self.data),
            "SHELL": "/bin/bash",
            "STAND_IN_LOG": str(self.log),
            "STAND_IN_RELEASE": str(self.release),
            **settings,
        }
        shell = (env.pop("RUN_WITH", None) or "/bin/sh").split()
        process = subprocess.Popen(
            [*shell, str(script), *options],
            env={name: value for name, value in env.items() if value is not None},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            # A group of its own, so that it can be ended with whatever it
            # started.
            start_new_session=True,
        )
        self.process = process.pid
        try:
            out, err = process.communicate(timeout=self.patience)
        except subprocess.TimeoutExpired:
            # Left running, it would go on writing into this test's folders
            # while the next tests run. communicate() returns once every
            # program that held its pipes has gone.
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        return subprocess.CompletedProcess(process.args, process.returncode, out, err)

    def installed(self, archive: Path, **settings: str | None) -> subprocess.CompletedProcess[str]:
        """Install the build in `archive` from the file itself."""
        run = self.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=str(archive), **settings)
        assert run.returncode == 0, run.stdout + run.stderr
        return run

    def curl_calls(self) -> list[list[str]]:
        log = Path(f"{self.log}.curl")
        if not log.exists():
            return []
        return [line.split("\x1f")[:-1] for line in log.read_text(encoding="utf-8").splitlines()]

    def asked_for(self) -> list[str]:
        """The addresses curl was asked for."""
        return [call[-1] for call in self.curl_calls()]

    def builds(self, data: Path | None = None) -> list[str]:
        folder = (data or self.data) / COMPANION / "standalone"
        return sorted(path.name for path in folder.iterdir()) if folder.is_dir() else []

    def working_folders(self) -> list[str]:
        """What is in the installer's own folder, apart from its builds."""
        if not self.base.exists():
            return []
        return sorted(
            path.relative_to(self.base).as_posix()
            for path in self.base.rglob("*")
            if path.relative_to(self.base).parts[0] != "standalone"
        )

    def says(self) -> str:
        """What `autogpt-shim` answers, as the command."""
        answered = subprocess.run(
            [str(self.link), "--version"], capture_output=True, text=True, check=False
        )
        return answered.stdout.strip()


@pytest.fixture
def computer(tmp_path: Path) -> Computer:
    return Computer(tmp_path)


@posix
def test_a_run_that_outlasts_the_tests_patience_is_ended_with_what_it_started(
    computer: Computer,
) -> None:
    """A run left going would write into the test's folders, and hold the
    test's pipes, long after the test had failed."""
    # A download that never ends.
    computer.stand_in("curl", "exec sleep 600")
    computer.patience = 3.0
    began = time.monotonic()

    with pytest.raises(subprocess.TimeoutExpired):
        computer.install(script=computer.pinning(_archive(computer.release)))

    # The run's pipes were read to their end, which comes only once the
    # download that held them has gone as well. Left alone it had ten
    # minutes to go.
    assert time.monotonic() - began < 60
    # The installer itself is gone, and collected.
    with pytest.raises(ProcessLookupError):
        os.kill(computer.process, 0)


def _refused(run: subprocess.CompletedProcess[str], why: str) -> None:
    assert run.returncode == 1, run.stdout + run.stderr
    said = [line for line in run.stderr.splitlines() if line.startswith(FAILED)]
    # One sentence, which says what to do.
    assert len(said) == 1, run.stderr
    assert why in said[0], said[0]


_SHELLS = ["/bin/sh"] + (["bash --posix"] if shutil.which("bash") else [])


def _real(program: str) -> str:
    """The computer's own program of that name, for a stand-in to hand on to."""
    found = shutil.which(program, path="/usr/bin:/bin")
    assert found, program
    return found


@posix
@pytest.mark.parametrize("shell", _SHELLS)
def test_it_installs_the_release_it_pins(computer: Computer, shell: str) -> None:
    archive = _archive(computer.release)
    build = computer.build(archive)

    run = computer.install(script=computer.pinning(archive), RUN_WITH=shell)

    assert run.returncode == 0, run.stdout + run.stderr
    # One download, held to HTTPS, of this computer's build of that release.
    (call,) = computer.curl_calls()
    assert call[:7] == ["-fsSL", "--proto", "=https", "--tlsv1.2", "--retry", "3", "-o"]
    assert call[-1] == f"{RELEASES}/local-executor-v{VERSION}/{archive.name}"
    # In a folder of that build's own, with the command a link to it.
    assert os.readlink(computer.link) == str(build / "autogpt-shim" / "autogpt-shim")
    assert computer.builds() == [build.name]
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert (build / "autogpt-shim" / "_internal" / "cua_driver" / "bin" / "cua-driver").is_file()
    assert f"Downloading the Local PC executor {VERSION} (linux-x86_64)..." in run.stdout
    assert f"Installed autogpt-shim {VERSION} (one):\n  {computer.link}\n" in run.stdout
    assert "go back to AutoGPT" in run.stdout
    # A first install: there is no executor to restart, and nothing was
    # installed from a file.
    assert "restart" not in run.stdout
    assert "SHA-256" not in run.stdout
    assert computer.working_folders() == []


@posix
@pytest.mark.parametrize(
    ("system", "processor", "apple_silicon", "target"),
    [
        ("Darwin", "arm64", False, "macos-arm64"),
        ("Darwin", "x86_64", False, "macos-x86_64"),
        # A terminal under Rosetta, on an Apple silicon Mac.
        ("Darwin", "x86_64", True, "macos-arm64"),
        ("Linux", "x86_64", False, "linux-x86_64"),
        ("Linux", "amd64", False, "linux-x86_64"),
        ("Linux", "aarch64", False, "linux-aarch64"),
        ("Linux", "arm64", False, "linux-aarch64"),
    ],
)
def test_it_downloads_the_build_for_the_computer(
    computer: Computer, system: str, processor: str, apple_silicon: bool, target: str
) -> None:
    computer.runs_on(system, processor)
    if apple_silicon:
        computer.stand_in("sysctl", "echo 1")
    wanted = f"autogpt-shim-{VERSION}-{target}.tar.gz"
    script = pins.with_pins(_text(INSTALL_SH), powershell=False, version=VERSION, sums=_a_release())
    pinned = computer.folder / "install-pinned.sh"
    pinned.write_bytes(script.encode("ascii"))

    # The release's folder is empty, so the stand-in curl downloads nothing.
    run = computer.install(script=pinned)

    _refused(run, "could not download")
    assert computer.asked_for() == [f"{RELEASES}/local-executor-v{VERSION}/{wanted}"]
    assert "Check that this computer can reach github.com" in run.stderr
    assert computer.working_folders() == []
    assert not computer.link.exists()


@posix
@pytest.mark.parametrize(
    ("system", "processor", "settings", "why"),
    [
        ("Linux", "riscv64", {}, "no build for Linux on riscv64"),
        ("Linux", "i686", {}, "no build for Linux on i686"),
        ("FreeBSD", "x86_64", {}, "no build for FreeBSD on x86_64"),
        # The builds are made for glibc.
        (
            "Linux",
            "x86_64",
            {"libc": "musl libc (x86_64)"},
            "no build for Linux with the musl C library on x86_64",
        ),
        (
            "Linux",
            "aarch64",
            {"libc": "musl libc (aarch64)"},
            "no build for Linux with the musl C library on aarch64",
        ),
        ("Linux", "aarch64", {"kind": "Android"}, "no build for Linux on aarch64"),
        # A 32-bit system under a 64-bit kernel.
        ("Linux", "x86_64", {"bits": 32}, "no build for Linux on x86_64"),
        ("MINGW64_NT-10.0-26100", "x86_64", {}, "On Windows, run the PowerShell command"),
        ("CYGWIN_NT-10.0", "x86_64", {}, "On Windows, run the PowerShell command"),
    ],
)
def test_a_computer_with_no_build_is_told_the_manual_way(
    computer: Computer, system: str, processor: str, settings: dict, why: str
) -> None:
    computer.runs_on(system, processor, **settings)

    run = computer.install(script=computer.pinning(_archive(computer.release)))

    _refused(run, why)
    if "no build" in why:
        assert "with pipx instead" in run.stderr
        assert MANUAL_INSTALL in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()


def _unpinned(computer: Computer) -> Path:
    """install.sh as it is before any release is pinned."""
    script = pins.with_pins(_text(INSTALL_SH), powershell=False, version="", sums=[])
    unpinned = computer.folder / "install-unpinned.sh"
    unpinned.write_bytes(script.encode("ascii"))
    return unpinned


@posix
def test_with_no_release_pinned_it_says_there_is_nothing_to_install_yet(
    computer: Computer,
) -> None:
    run = computer.install(script=_unpinned(computer))

    _refused(run, "this AutoGPT has no release of the Local PC executor to install yet")
    assert "Tell whoever runs your AutoGPT" in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()


@posix
def test_a_release_with_no_checksum_for_the_computer_is_refused(computer: Computer) -> None:
    """Nothing is downloaded that the script has no checksum to hold it to."""
    other = _archive(computer.folder / "other", target="macos-arm64")

    run = computer.install(script=computer.pinning(other))

    _refused(run, f"pins no checksum for autogpt-shim-{VERSION}-linux-x86_64.tar.gz")
    assert "nothing was installed" in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
@pytest.mark.parametrize("option", ["--bogus", "--computer-use", "--no-computer-use", "-h", ""])
def test_it_takes_no_option(computer: Computer, option: str) -> None:
    """--computer-use went with the packages it added: every download has
    the driver. A word the script doesn't know is never passed over."""
    archive = _archive(computer.release)

    run = computer.install(option, script=computer.pinning(archive))

    _refused(run, f'"{option}" is not an option of this installer, which has none')
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
def test_without_a_home_folder_it_installs_nothing(computer: Computer) -> None:
    run = computer.install(script=computer.pinning(_archive(computer.release)), HOME=None)

    _refused(run, "HOME is not set")
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
def test_a_data_folder_that_is_not_absolute_is_not_used(computer: Computer) -> None:
    """As the XDG specification says of XDG_DATA_HOME."""
    archive = _archive(computer.release)

    computer.installed(archive, XDG_DATA_HOME="relative/folder")

    theirs = computer.home / ".local" / "share"
    assert os.readlink(computer.link).startswith(f"{theirs}/{COMPANION}/standalone/")
    assert computer.builds(theirs) == [computer.build(archive).name]
    assert not (Path.cwd() / "relative").exists()


def _only(computer: Computer, *programs: str) -> str:
    """A PATH that has the stand-ins and `programs`, and nothing else."""
    folder = computer.stand_ins.with_name("only")
    folder.mkdir()
    for name in programs:
        found = shutil.which(name, path="/usr/bin:/bin:/usr/sbin:/sbin")
        assert found, name
        (folder / name).symlink_to(found)
    return os.pathsep.join([str(computer.stand_ins), str(folder)])


# The program this computer checks a download with.
_CHECKSUM = "sha256sum" if shutil.which("sha256sum", path="/usr/bin:/bin") else "shasum"
# What the script runs before it downloads.
_BEFORE_DOWNLOAD = ("mkdir", "rm", "mktemp", "cut", _CHECKSUM)


@posix
def test_a_computer_with_neither_curl_nor_wget_is_told_so(computer: Computer) -> None:
    (computer.stand_ins / "curl").unlink()
    archive = _archive(computer.release)

    run = computer.install(
        script=computer.pinning(archive), PATH=_only(computer, *_BEFORE_DOWNLOAD)
    )

    _refused(run, "neither curl nor wget")
    assert computer.working_folders() == []
    assert not computer.link.exists()


@posix
def test_wget_downloads_where_there_is_no_curl(computer: Computer) -> None:
    (computer.stand_ins / "curl").unlink()
    asked = computer.folder / "asked"
    computer.stand_in("wget", f'echo "$*" > "{asked}"\nexit 4')
    archive = _archive(computer.release)

    run = computer.install(
        script=computer.pinning(archive), PATH=_only(computer, *_BEFORE_DOWNLOAD)
    )

    _refused(run, "could not download")
    quiet, to, destination, address = asked.read_text(encoding="utf-8").split()
    assert (quiet, to) == ("-q", "-O")
    assert Path(destination).parent.parent == computer.base
    assert address == f"{RELEASES}/local-executor-v{VERSION}/{archive.name}"


@posix
def test_a_computer_with_nothing_to_check_a_download_with_downloads_nothing(
    computer: Computer,
) -> None:
    archive = _archive(computer.release)

    run = computer.install(
        script=computer.pinning(archive), PATH=_only(computer, "mkdir", "rm", "mktemp", "cut")
    )

    _refused(run, "no sha256sum, shasum or openssl to check the download with")
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
def test_a_download_that_fails_its_checksum_is_refused_and_removed(computer: Computer) -> None:
    archive = _archive(computer.folder / "expected")
    script = computer.pinning(archive)
    # What comes down under that name is something else.
    served = computer.release / archive.name
    served.write_bytes(b"not the build\n")

    run = computer.install(script=script)

    _refused(run, "the download does not match its pinned checksum")
    assert f"expected {_sha256(archive)}, got {_sha256(served)}" in run.stderr
    assert "it was removed and nothing was installed" in run.stderr
    assert computer.working_folders() == []
    assert computer.builds() == []
    assert not computer.link.exists()


@posix
@pytest.mark.parametrize(
    ("build", "why"),
    [
        ({"program": None}, "no autogpt-shim/autogpt-shim inside"),
        ({"driver": False}, "no autogpt-shim/_internal/cua_driver/bin/cua-driver inside"),
    ],
)
def test_a_download_that_is_not_a_whole_build_is_refused(
    computer: Computer, build: dict, why: str
) -> None:
    archive = _archive(computer.release, **build)

    run = computer.install(script=computer.pinning(archive))

    _refused(run, why)
    assert "nothing was installed" in run.stderr
    assert computer.working_folders() == []
    assert computer.builds() == []
    assert not computer.link.exists()


_DOES_NOT_START = "#!/bin/sh\necho 'GLIBC_2.28 not found' >&2\nexit 127\n"


@posix
def test_a_build_that_does_not_start_here_leaves_the_computer_as_it_was(
    computer: Computer,
) -> None:
    """A C library older than the build needs, say. The build is run from
    where it was unpacked, before anything that is installed is touched."""
    before = _archive(computer.folder / "before", "before")
    computer.installed(before)
    link = os.readlink(computer.link)
    archive = _archive(computer.release, "newer", program=_DOES_NOT_START)

    run = computer.install(script=computer.pinning(archive))

    _refused(run, "does not start on this computer")
    assert "GLIBC_2.28 not found" in run.stderr
    assert "nothing that was here has changed" in run.stderr
    assert MANUAL_INSTALL in run.stderr
    assert os.readlink(computer.link) == link
    assert computer.says() == f"autogpt-shim {VERSION} (before)"
    assert computer.builds() == [computer.build(before).name]
    assert computer.working_folders() == []


@posix
def test_a_second_run_downloads_nothing_and_changes_nothing(computer: Computer) -> None:
    archive = _archive(computer.release)
    script = computer.pinning(archive)
    assert computer.install(script=script).returncode == 0
    link = computer.link.lstat()
    folder = (computer.build(archive) / "autogpt-shim").stat()

    run = computer.install(script=script)

    assert run.returncode == 0, run.stdout + run.stderr
    assert len(computer.curl_calls()) == 1
    assert f"autogpt-shim {VERSION} (one) is already installed:\n  {computer.link}\n" in run.stdout
    assert "Downloading" not in run.stdout
    assert "restart" not in run.stdout
    assert "go back to AutoGPT" in run.stdout
    after = computer.link.lstat()
    assert (after.st_ino, after.st_mtime_ns) == (link.st_ino, link.st_mtime_ns)
    unpacked = (computer.build(archive) / "autogpt-shim").stat()
    assert (unpacked.st_ino, unpacked.st_mtime_ns) == (folder.st_ino, folder.st_mtime_ns)
    assert computer.working_folders() == []


@posix
def test_an_update_moves_the_command_and_keeps_the_build_it_named(computer: Computer) -> None:
    """A shim that is running keeps the folder it was started from, whole.
    The build before that one has no shim left to run from it."""
    first, second, third = (
        _archive(computer.folder / label, label) for label in ("first", "second", "third")
    )

    computer.installed(first)
    run = computer.installed(second)

    assert computer.says() == f"autogpt-shim {VERSION} (second)"
    assert computer.builds() == sorted([computer.build(first).name, computer.build(second).name])
    assert "If the executor is running, restart it to use this install." in run.stdout
    # The earlier build still runs, from its own folder.
    kept = computer.build(first) / "autogpt-shim" / "autogpt-shim"
    assert subprocess.run([str(kept), "--version"], capture_output=True, text=True).stdout == (
        f"autogpt-shim {VERSION} (first)\n"
    )

    computer.installed(third)

    assert computer.says() == f"autogpt-shim {VERSION} (third)"
    assert computer.builds() == sorted([computer.build(second).name, computer.build(third).name])
    assert computer.working_folders() == []
    assert sorted(path.name for path in computer.commands.iterdir()) == ["autogpt-shim"]


@posix
def test_a_build_another_run_moved_the_command_to_is_not_removed(computer: Computer) -> None:
    """Two updates to different builds that overlap. Each keeps its own
    build and the one the command named when it started, and the other's
    is neither. So the command is read again before a build is removed,
    and the one it names then stays."""
    first, second, third = (
        _archive(computer.folder / label, label) for label in ("first", "second", "third")
    )
    computer.installed(first)
    theirs = computer.build(third)
    # The other run puts its build in place and moves the command to it,
    # straight after this run has moved the command to its own.
    mv = _real("mv")
    computer.stand_in(
        "mv",
        f'{mv} "$@" || exit\n'
        'if [ "$1" = -f ]; then\n'
        f'    mkdir -p "{theirs}" && tar -xzf "{third}" -C "{theirs}" &&\n'
        f'        ln -s "{theirs}/autogpt-shim/autogpt-shim" "{computer.link}.theirs" &&\n'
        f'        {mv} -f "{computer.link}.theirs" "{computer.link}"\n'
        "fi",
    )

    computer.installed(second)

    assert os.readlink(computer.link) == str(theirs / "autogpt-shim" / "autogpt-shim")
    assert computer.says() == f"autogpt-shim {VERSION} (third)"
    assert computer.builds() == sorted(
        build.name for build in (computer.build(first), computer.build(second), theirs)
    )
    assert sorted(path.name for path in computer.commands.iterdir()) == ["autogpt-shim"]


@posix
def test_going_back_to_a_build_that_is_still_there_unpacks_nothing(computer: Computer) -> None:
    first, second = (_archive(computer.folder / label, label) for label in ("first", "second"))
    computer.installed(first)
    computer.installed(second)
    folder = (computer.build(first) / "autogpt-shim").stat()

    run = computer.installed(first)

    assert computer.says() == f"autogpt-shim {VERSION} (first)"
    assert (computer.build(first) / "autogpt-shim").stat().st_ino == folder.st_ino
    assert "Installing the build" not in run.stdout
    assert f"Installed autogpt-shim {VERSION} (first):" in run.stdout
    assert "restart it to use this install" in run.stdout
    assert computer.builds() == sorted([computer.build(first).name, computer.build(second).name])


@posix
@pytest.mark.parametrize("damage", ["no driver", "does not start", "no program"])
def test_an_install_that_is_damaged_is_put_in_place_again(computer: Computer, damage: str) -> None:
    """What `doctor` and the shim's errors send a person back for: the
    driver comes inside every download, so one without it is damaged."""
    archive = _archive(computer.release)
    script = computer.pinning(archive)
    assert computer.install(script=script).returncode == 0
    held = computer.build(archive) / "autogpt-shim"
    if damage == "no driver":
        (held / "_internal" / "cua_driver" / "bin" / "cua-driver").unlink()
    elif damage == "does not start":
        (held / "autogpt-shim").write_text(_DOES_NOT_START, encoding="utf-8")
    else:
        (held / "autogpt-shim").unlink()

    run = computer.install(script=script)

    assert run.returncode == 0, run.stdout + run.stderr
    assert len(computer.curl_calls()) == 2
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert (held / "_internal" / "cua_driver" / "bin" / "cua-driver").is_file()
    assert f"Installed autogpt-shim {VERSION} (one):" in run.stdout
    assert "restart it to use this install" in run.stdout
    assert computer.builds() == [computer.build(archive).name]
    assert computer.working_folders() == []


@posix
def test_a_build_another_run_put_in_place_meanwhile_is_used_and_left_alone(
    computer: Computer,
) -> None:
    """Two first runs at once each download the build. The one that comes
    second must not move its copy over the one the first is running."""
    archive = _archive(computer.release)
    script = computer.pinning(archive)
    build = computer.build(archive)
    # The other run's copy lands while this one is downloading its own.
    computer.stand_in(
        "curl",
        _STAND_IN_CURL
        + f'mkdir -p "{build}" && tar -xzf "$to" -C "{build}" && touch "{build}/autogpt-shim/theirs"',
    )

    run = computer.install(script=script)

    assert run.returncode == 0, run.stdout + run.stderr
    assert (build / "autogpt-shim" / "theirs").is_file()
    assert not (build / "autogpt-shim" / "autogpt-shim" / "autogpt-shim").exists()
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert computer.working_folders() == []


@posix
def test_a_build_folder_a_killed_run_left_empty_is_filled(computer: Computer) -> None:
    archive = _archive(computer.release)
    computer.build(archive).mkdir(parents=True)

    computer.installed(archive)

    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert computer.builds() == [computer.build(archive).name]


@posix
def test_a_copy_that_lands_in_a_build_folder_found_empty_is_not_moved_away(
    computer: Computer,
) -> None:
    """Two first runs of one build at the same instant. One finds the
    build's folder made and still empty, and the other's copy lands in it
    before the first one's next step. Nothing was there to be damaged when
    it looked, so it takes nothing out, and that copy stays in place."""
    archive = _archive(computer.folder / "dist")
    build = computer.build(archive)
    build.mkdir(parents=True)
    # The other run's copy lands as this one makes its first move.
    landed = computer.folder / "landed"
    computer.stand_in(
        "mv",
        f'if [ ! -e "{landed}" ]; then\n'
        f'    : > "{landed}"\n'
        f'    tar -xzf "{archive}" -C "{build}" && : > "{build}/autogpt-shim/theirs"\n'
        "fi\n"
        f'exec {_real("mv")} "$@"',
    )

    computer.installed(archive)

    assert landed.exists()
    assert (build / "autogpt-shim" / "theirs").is_file()
    assert (build / "autogpt-shim" / "autogpt-shim").is_file()
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert computer.working_folders() == []


def _theirs(computer: Computer, kind: str) -> None:
    """Something at ~/.local/bin/autogpt-shim that this installer didn't make."""
    computer.commands.mkdir(parents=True)
    elsewhere = computer.folder / "pipx" / "venvs" / COMPANION / "bin" / "autogpt-shim"
    if kind == "a file":
        computer.link.write_text("#!/bin/sh\necho theirs\n", encoding="utf-8")
    elif kind == "a folder":
        computer.link.mkdir()
    else:
        if kind == "a link to another install":
            elsewhere.parent.mkdir(parents=True)
            elsewhere.write_text("#!/bin/sh\necho theirs\n", encoding="utf-8")
        computer.link.symlink_to(elsewhere)


@posix
@pytest.mark.parametrize(
    "kind", ["a file", "a folder", "a link to another install", "a link to nothing"]
)
def test_a_command_this_installer_did_not_make_is_never_replaced(
    computer: Computer, kind: str
) -> None:
    """pipx and uv put their `autogpt-shim` in the same folder. The script
    stops before it downloads, and says what to remove."""
    _theirs(computer, kind)
    before = computer.link.lstat()
    archive = _archive(computer.release)

    run = computer.install(script=computer.pinning(archive))

    _refused(run, "is not an install this command made")
    assert str(computer.link) in run.stderr
    assert f"pipx uninstall {COMPANION}" in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    after = computer.link.lstat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)


@posix
def test_a_command_made_under_another_data_folder_is_this_installers_too(
    computer: Computer,
) -> None:
    """XDG_DATA_HOME set, or unset, since the last run."""
    first, second = (_archive(computer.folder / label, label) for label in ("first", "second"))
    computer.installed(first)
    elsewhere = computer.folder / "other-data"

    run = computer.installed(second, XDG_DATA_HOME=str(elsewhere))

    assert computer.says() == f"autogpt-shim {VERSION} (second)"
    assert os.readlink(computer.link).startswith(f"{elsewhere}/{COMPANION}/standalone/")
    assert "restart it to use this install" in run.stdout
    # The other folder's builds are not this run's to remove.
    assert computer.builds() == [computer.build(first).name]


# ── A build that is not released ─────────────────────────────────────────────


@posix
def test_a_build_from_a_file_is_installed_in_place_of_the_pinned_one(computer: Computer) -> None:
    pinned = _archive(computer.release, "pinned")
    mine = _archive(computer.folder / "dist", "mine", version="0.0.1.dev0")

    run = computer.install(script=computer.pinning(pinned), AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine))

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.curl_calls() == []
    assert computer.says() == "autogpt-shim 0.0.1.dev0 (mine)"
    assert computer.builds() == [f"0.0.1.dev0-{_sha256(mine)[:12]}"]
    assert f"Installing the build in {mine}..." in run.stdout
    assert f"It is the build in {mine} (SHA-256 {_sha256(mine)})." in run.stdout


@posix
def test_a_build_from_a_file_needs_no_release_to_be_pinned(computer: Computer) -> None:
    mine = _archive(computer.folder / "dist", "mine")

    run = computer.install(script=_unpinned(computer), AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine))

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.says() == f"autogpt-shim {VERSION} (mine)"


@posix
@pytest.mark.parametrize(
    "name",
    [
        # Another computer's build.
        f"autogpt-shim-{VERSION}-linux-aarch64.tar.gz",
        f"autogpt-shim-{VERSION}-macos-arm64.tar.gz",
        f"autogpt-shim-{VERSION}-windows-x86_64.zip",
        # Not as build_standalone.py names one.
        "build.tar.gz",
        "autogpt-shim-linux-x86_64.tar.gz",
        "autogpt-shim--linux-x86_64.tar.gz",
        f"autogpt-shim-{VERSION}-linux-x86_64.tar.gz.sha256",
        f"autogpt-shim-{VERSION}-linux-x86_64.tgz",
        "autogpt-shim-9 9-linux-x86_64.tar.gz",
        "autogpt-shim-$(id)-linux-x86_64.tar.gz",
    ],
)
def test_a_file_that_is_not_named_as_this_computers_build_is_refused(
    computer: Computer, name: str
) -> None:
    mine = _archive(computer.folder / "dist", name=name)

    run = computer.install(script=_unpinned(computer), AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine))

    _refused(run, "a build for this computer is named autogpt-shim-<version>-linux-x86_64.tar.gz")
    assert f'names "{name}"' in run.stderr
    assert not computer.base.exists()
    assert not computer.link.exists()


@posix
@pytest.mark.parametrize(
    "named",
    [
        "{folder}/dist/autogpt-shim-9.9.9-linux-x86_64.tar.gz",
        "{folder}",
        # A file on this computer only, never an address.
        "https://example.com/autogpt-shim-9.9.9-linux-x86_64.tar.gz",
        "file://{folder}/there/autogpt-shim-9.9.9-linux-x86_64.tar.gz",
    ],
)
def test_a_build_that_is_not_a_file_on_this_computer_is_refused(
    computer: Computer, named: str
) -> None:
    _archive(computer.folder / "there")
    named = named.format(folder=computer.folder)

    run = computer.install(script=_unpinned(computer), AUTOGPT_SHIM_INSTALL_ARCHIVE=named)

    _refused(run, "which is not a file on this computer")
    assert f'AUTOGPT_SHIM_INSTALL_ARCHIVE is "{named}"' in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()


# ── The working folder of a run ──────────────────────────────────────────────


def _working_folder(folder: Path, *, minutes: float = 0, record: str | None = None) -> Path:
    """A run's working folder holding a download, last changed `minutes`
    ago, with `record` as what it says of the process that made it."""
    folder.mkdir(parents=True)
    (folder / "build.tar.gz").write_text("a download", encoding="utf-8")
    if record is not None:
        (folder / "pid").write_text(record, encoding="utf-8")
    then = time.time() - minutes * 60
    os.utime(folder, (then, then))
    return folder


def _ended_process() -> int:
    """The ID of a process that has run and gone."""
    process = subprocess.Popen(["/bin/sh", "-c", "exit 0"])
    process.wait()
    return process.pid


_THREE_DAYS = 60 * 24 * 3


@posix
def test_a_run_records_its_process_in_its_working_folder(computer: Computer) -> None:
    archive = _archive(computer.folder / "dist")

    computer.installed(archive)

    # What the folder said while the build was run from it.
    recorded = Path(f"{computer.log}.owner").read_text(encoding="utf-8").strip()
    assert int(recorded) == computer.process


@posix
@pytest.mark.parametrize("minutes", [0, 90, _THREE_DAYS])
def test_a_working_folder_whose_run_is_alive_is_left_however_old(
    computer: Computer, minutes: int
) -> None:
    """A folder's age doesn't show that its run has stopped: the download
    alone can pass an hour on a slow line."""
    theirs = _working_folder(
        computer.base / ".install.AbCdEf", minutes=minutes, record=f"{os.getpid()}\n"
    )

    computer.installed(_archive(computer.folder / "dist"))

    assert (theirs / "build.tar.gz").read_text(encoding="utf-8") == "a download"
    # Its own it still removes.
    assert computer.working_folders() == [
        ".install.AbCdEf",
        ".install.AbCdEf/build.tar.gz",
        ".install.AbCdEf/pid",
    ]


@posix
@pytest.mark.parametrize("minutes", [0, 5, _THREE_DAYS])
def test_a_working_folder_whose_run_has_ended_is_removed_however_fresh(
    computer: Computer, minutes: int
) -> None:
    for name in (".install.AbCdEf", ".install.GhIjKl"):
        _working_folder(computer.base / name, minutes=minutes, record=f"{_ended_process()}\n")

    computer.installed(_archive(computer.folder / "dist"))

    assert computer.working_folders() == []


@posix
def test_a_working_folder_of_a_process_this_account_may_not_signal_is_left(
    computer: Computer,
) -> None:
    """Asked about another account's process, `kill -0` fails as it does
    for one that is gone. Process 1 is always there, and is root's."""
    _working_folder(computer.base / ".install.AbCdEf", minutes=_THREE_DAYS, record="1\n")

    computer.installed(_archive(computer.folder / "dist"))

    assert ".install.AbCdEf/build.tar.gz" in computer.working_folders()


# What a folder holds when its run was killed before it could say whose it
# was, or says nothing that is a process's ID.
_NO_RECORD = [None, "", "\n", "not a number\n", "0\n", "-1\n", "12 34\n", "1e3\n", "9" * 20]


@posix
@pytest.mark.parametrize("minutes", [0, 5, 45])
@pytest.mark.parametrize("record", _NO_RECORD)
def test_a_working_folder_that_names_no_process_is_left_while_it_is_fresh(
    computer: Computer, minutes: int, record: str | None
) -> None:
    theirs = _working_folder(computer.base / ".install.AbCdEf", minutes=minutes, record=record)

    computer.installed(_archive(computer.folder / "dist"))

    assert (theirs / "build.tar.gz").read_text(encoding="utf-8") == "a download"


@posix
@pytest.mark.parametrize("minutes", [90, _THREE_DAYS])
@pytest.mark.parametrize("record", _NO_RECORD)
def test_a_working_folder_that_names_no_process_is_removed_once_it_is_old(
    computer: Computer, minutes: int, record: str | None
) -> None:
    _working_folder(computer.base / ".install.AbCdEf", minutes=minutes, record=record)
    _working_folder(computer.base / ".install.GhIjKl", minutes=minutes, record=record)

    computer.installed(_archive(computer.folder / "dist"))

    assert computer.working_folders() == []


# ── Making `autogpt-shim` a command ──────────────────────────────────────────


@posix
def test_a_new_terminal_gets_the_command_through_the_shells_profile(computer: Computer) -> None:
    profile = computer.home / ".bashrc"
    profile.write_text("alias ll='ls -l'", encoding="utf-8")

    run = computer.installed(_archive(computer.folder / "dist"))

    # On a line of its own, though the file's last line had no end.
    assert profile.read_text(encoding="utf-8") == f"alias ll='ls -l'\n{PROFILE_LINE}\n"
    assert (
        f"Open a new terminal for the next step: {computer.commands} was just added to your "
        f"PATH in {profile}, and this terminal does not have it yet."
    ) in run.stdout
    # In a shell that reads that profile, the command is found.
    found = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", f'. "{profile}"; command -v autogpt-shim'],
        env={"HOME": str(computer.home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert found.stdout.strip() == str(computer.link)


@posix
@pytest.mark.parametrize("runs", [1, 2])
def test_the_line_it_prints_makes_the_command_work_in_the_terminal_it_ran_in(
    computer: Computer, runs: int
) -> None:
    """A new terminal's shell may read another file than the profile the
    line went into: a login bash that has a .bash_profile passes .bashrc
    over. The line itself works in the terminal the person is in, whether
    this run added it to the profile or an earlier one did."""
    archive = _archive(computer.folder / "dist")
    for _run in range(runs):
        run = computer.installed(archive)

    assert f'{IN_THIS_TERMINAL}  export PATH="$HOME/.local/bin:$PATH"\n' in run.stdout
    printed = run.stdout.split(IN_THIS_TERMINAL, 1)[1].splitlines()[0].strip()
    # Run as it is printed, in a shell that reads no profile at all.
    found = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", f"{printed}; command -v autogpt-shim"],
        env={"HOME": str(computer.home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert found.stdout.strip() == str(computer.link), found.stderr


@posix
def test_a_second_run_adds_nothing_to_the_profile(computer: Computer) -> None:
    archive = _archive(computer.folder / "dist")
    computer.installed(archive)
    profile = computer.home / ".bashrc"

    run = computer.installed(archive)

    assert profile.read_text(encoding="utf-8") == f"{PROFILE_LINE}\n"
    assert (
        f"Open a new terminal for the next step: {profile} already adds {computer.commands} "
        "to your PATH, and this terminal does not have it yet."
    ) in run.stdout


_FISH_LINE = (
    'contains -- "$HOME/.local/bin" $PATH; or set -gx PATH "$HOME/.local/bin" $PATH '
    f"{PROFILE_MARK}"
)


@posix
@pytest.mark.parametrize(
    ("shell", "system", "there", "settings", "profile", "line"),
    [
        ("/bin/bash", "Linux", [], {}, ".bashrc", PROFILE_LINE),
        ("/usr/bin/zsh", "Linux", [], {}, ".zshrc", PROFILE_LINE),
        ("/bin/zsh", "Darwin", [], {}, ".zshrc", PROFILE_LINE),
        ("/bin/zsh", "Darwin", [], {"ZDOTDIR": "{home}/zsh"}, "zsh/.zshrc", PROFILE_LINE),
        # A terminal's bash is a login shell on macOS, which reads the first
        # of these that is there, and never .bashrc.
        ("/bin/bash", "Darwin", [], {}, ".bash_profile", PROFILE_LINE),
        ("/bin/bash", "Darwin", [".profile"], {}, ".profile", PROFILE_LINE),
        ("/bin/bash", "Darwin", [".profile", ".bash_login"], {}, ".bash_login", PROFILE_LINE),
        (
            "/bin/bash",
            "Darwin",
            [".profile", ".bash_login", ".bash_profile", ".bashrc"],
            {},
            ".bash_profile",
            PROFILE_LINE,
        ),
        ("/usr/bin/fish", "Linux", [], {}, ".config/fish/config.fish", _FISH_LINE),
        (
            "/usr/bin/fish",
            "Linux",
            [],
            {"XDG_CONFIG_HOME": "{home}/settings"},
            "settings/fish/config.fish",
            _FISH_LINE,
        ),
        # Not absolute, so not used.
        (
            "/usr/bin/fish",
            "Linux",
            [],
            {"XDG_CONFIG_HOME": "settings"},
            ".config/fish/config.fish",
            _FISH_LINE,
        ),
    ],
)
def test_the_line_goes_into_the_profile_the_persons_shell_reads(
    computer: Computer,
    shell: str,
    system: str,
    there: list[str],
    settings: dict[str, str],
    profile: str,
    line: str,
) -> None:
    processor = "arm64" if system == "Darwin" else "x86_64"
    computer.runs_on(system, processor)
    target = "macos-arm64" if system == "Darwin" else "linux-x86_64"
    for name in there:
        (computer.home / name).write_text("# theirs\n", encoding="utf-8")
    settings = {name: value.format(home=computer.home) for name, value in settings.items()}

    run = computer.installed(
        _archive(computer.folder / "dist", target=target), SHELL=shell, **settings
    )

    written = computer.home / profile
    assert written.read_text(encoding="utf-8").splitlines()[-1] == line
    assert f"was just added to your PATH in {written}" in run.stdout
    # The same line, without its mark, is what works in this terminal.
    assert f"{IN_THIS_TERMINAL}  {line.removesuffix(f' {PROFILE_MARK}')}\n" in run.stdout
    marked = [
        path.relative_to(computer.home).as_posix()
        for path in computer.home.rglob("*")
        if path.is_file()
        and not path.is_relative_to(computer.home / ".local")
        and PROFILE_MARK in path.read_text(encoding="utf-8")
    ]
    assert marked == [profile]


@posix
@pytest.mark.parametrize("shell", ["zsh", "fish"])
def test_the_line_puts_the_command_on_path_in_that_shell(computer: Computer, shell: str) -> None:
    program = shutil.which(shell)
    if program is None:
        pytest.skip(f"this computer has no {shell}")

    computer.installed(_archive(computer.folder / "dist"), SHELL=program)

    profile = ".zshrc" if shell == "zsh" else ".config/fish/config.fish"
    read = "source" if shell == "fish" else "."
    found = subprocess.run(
        [program, "-c", f'{read} "{computer.home / profile}"; command -v autogpt-shim'],
        env={"HOME": str(computer.home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert found.stdout.strip() == str(computer.link), found.stderr


@posix
@pytest.mark.parametrize("shell", ["/bin/tcsh", "/usr/bin/nu", "/bin/sh"])
def test_for_a_shell_it_does_not_know_it_prints_the_line_to_add(
    computer: Computer, shell: str
) -> None:
    run = computer.installed(_archive(computer.folder / "dist"), SHELL=shell)

    assert f"{computer.commands} is not on your PATH" in run.stdout
    assert f"does not know the profile of your shell ({shell})" in run.stdout
    assert (
        '\n  export PATH="$HOME/.local/bin:$PATH"\n'
        "Run that line in this terminal as well, and you can go on in it.\n"
    ) in run.stdout
    assert "open a new terminal" in run.stdout
    assert "go back to AutoGPT" in run.stdout
    assert sorted(path.name for path in computer.home.iterdir()) == [".local"]


@posix
def test_with_no_shell_named_it_prints_the_line_to_add(computer: Computer) -> None:
    named = subprocess.run(
        ["/bin/sh", "-c", 'printf %s "${SHELL:-}"'],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    if named:
        # bash, which is macOS's sh, sets SHELL to the account's login shell
        # where it is not set, and the script then goes by that.
        pytest.skip(f"this computer's sh names the login shell itself ({named})")

    run = computer.installed(_archive(computer.folder / "dist"), SHELL=None)

    assert "does not know the profile of your shell (SHELL is not set)" in run.stdout
    assert '\n  export PATH="$HOME/.local/bin:$PATH"\n' in run.stdout
    assert sorted(path.name for path in computer.home.iterdir()) == [".local"]


@posix
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can write to any file"
)
def test_a_profile_it_cannot_write_is_left_and_the_line_printed(computer: Computer) -> None:
    profile = computer.home / ".bashrc"
    profile.write_text("# theirs\n", encoding="utf-8")
    profile.chmod(0o444)

    run = computer.installed(_archive(computer.folder / "dist"))

    assert profile.read_text(encoding="utf-8") == "# theirs\n"
    assert f"{profile} could not be changed to add it" in run.stdout
    assert (
        '\n  export PATH="$HOME/.local/bin:$PATH"\n'
        "Run that line in this terminal as well, and you can go on in it.\n"
    ) in run.stdout


@posix
def test_it_says_when_no_new_terminal_is_needed(computer: Computer) -> None:
    run = computer.installed(
        _archive(computer.folder / "dist"), PATH=f"{computer.path}{os.pathsep}{computer.commands}"
    )

    assert "autogpt-shim is on your PATH, so no new terminal is needed." in run.stdout
    assert "export PATH" not in run.stdout
    # The person's profile is left alone.
    assert sorted(path.name for path in computer.home.iterdir()) == [".local"]


@posix
def test_it_says_when_another_install_comes_first_on_path(computer: Computer) -> None:
    other = computer.stand_in("autogpt-shim", "echo an earlier install")

    run = computer.installed(_archive(computer.folder / "dist"))

    assert f"Another autogpt-shim comes first on your PATH: {other}" in run.stdout
    assert sorted(path.name for path in computer.home.iterdir()) == [".local"]


@posix
def test_a_home_folder_with_a_space_and_other_alphabets_in_its_name_works(
    tmp_path: Path,
) -> None:
    computer = Computer(tmp_path)
    computer.home = tmp_path / "Jürgen 山田's home"
    computer.data = computer.home / "data folder"
    computer.home.mkdir()
    first, second = (_archive(computer.folder / label, label) for label in ("first", "second"))

    computer.installed(first)
    run = computer.installed(second)

    assert computer.says() == f"autogpt-shim {VERSION} (second)"
    assert computer.builds() == sorted([computer.build(first).name, computer.build(second).name])
    assert f"Installed autogpt-shim {VERSION} (second):\n  {computer.link}\n" in run.stdout
    assert (computer.home / ".bashrc").read_text(encoding="utf-8") == f"{PROFILE_LINE}\n"
    assert computer.working_folders() == []
