"""The one-command install: install.sh and install.ps1.

The platform's setup card shows one command per operating system, and each
runs a script the deployment serves from the frontend's public/local-pc/
folder. The script downloads the companion for the computer from the
newest AutoGPT release (a folder with the program, its own Python and
cua-driver), checks it against the SHA-256 that release lists for it, runs
it once, and puts it in place.

Three things are checked here, none of which touches the network:

- The two scripts download from one place, and name a release's files as
  the build names them.
- What install.sh does, on a computer of stand-ins: a release is a folder
  that holds a tiny real archive whose program is a shell script, curl is
  a stand-in that hands the folder's files out as GitHub would, and the
  programs the script asks about the computer (uname, ldd) are stand-ins
  too. The shell, tar and the checksum are real.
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
FAILED = "AutoGPT install failed:"
RELEASES = "https://github.com/Significant-Gravitas/AutoGPT/releases"
# The newest release's files, and a named one's, as the scripts ask for them.
NEWEST = f"{RELEASES}/latest/download"
SUMS = "autogpt-shim-SHA256SUMS"
MANUAL_INSTALL = "blob/dev/local_executor/README.md#with-pipx"
PROFILE_MARK = "# Added by the AutoGPT Local PC installer"
PROFILE_LINE = f'export PATH="$HOME/.local/bin:$PATH" {PROFILE_MARK}'
# What the script says before the line that puts the folder on PATH in the
# terminal it was run in, where a new terminal would have it and that one
# does not.
IN_THIS_TERMINAL = "Or go on in this terminal, after running this line in it:\n"
# The version the tests' builds say they are, and the release they were
# made for.
VERSION = "9.9.9"
TAG = "autogpt-platform-beta-v9.9.9"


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


build_script = _script("build_standalone")
proof = _script("prove_install_script")


def _text(script: Path) -> str:
    # A Windows checkout gives install.ps1 its own line endings.
    return script.read_bytes().decode("ascii").replace("\r\n", "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── The two scripts agree ────────────────────────────────────────────────────


def test_the_two_scripts_download_from_one_place() -> None:
    """Each script says where the releases are in one line, which is the
    line a fork changes. The newest release's files and a named one's are
    both under it."""
    shell, powershell = _text(INSTALL_SH), _text(INSTALL_PS1)

    assert re.findall(r"^SHIM_RELEASES='([^'\n]*)'$", shell, re.MULTILINE) == [RELEASES]
    assert re.findall(r"^    \$ShimReleases = '([^'\n]*)'$", powershell, re.MULTILINE) == [RELEASES]
    for script in (shell, powershell):
        assert script.count("github.com/Significant-Gravitas/AutoGPT/releases") == 1
    assert "            from=$SHIM_RELEASES/latest/download\n" in shell
    assert "            from=$SHIM_RELEASES/download/$release\n" in shell
    assert '    $downloads = "$ShimReleases/latest/download"\n' in powershell
    assert '        $downloads = "$ShimReleases/download/$release"\n' in powershell
    # The list of checksums, which the release workflow attaches last.
    assert f"SUMS='{SUMS}'\n" in shell
    assert f"    $Sums = '{SUMS}'\n" in powershell
    assert proof.SUMS == SUMS
    # The proof points install.ps1 at a server of its own through that line.
    changed = proof.downloading_from("http://127.0.0.1:9/releases")(powershell)
    assert changed != powershell
    assert changed.replace("'http://127.0.0.1:9/releases'", f"'{RELEASES}'") == powershell


@pytest.mark.parametrize("script", [INSTALL_SH, INSTALL_PS1], ids=lambda script: script.name)
def test_the_scripts_carry_no_release_of_their_own(script: Path) -> None:
    """They installed one release, which they named, held to checksums
    written into them. Now a download is held to its own release's list,
    and neither script has a version or a checksum in it."""
    text = _text(script)

    assert not re.search(r"\b[0-9a-fA-F]{64}\b", text)
    for gone in (
        "SHIM_VERSION",
        "ShimVersion",
        "SHIM_SHA256SUMS",
        "ShimSha256Sums",
        "local-executor-v",
        "pin_install_release",
        "pinned",
        "to install yet",
    ):
        assert gone not in text, gone


def test_the_builds_the_scripts_know_are_the_ones_a_release_holds() -> None:
    """A release's file has the same name every week, with no version in
    it, so that `releases/latest/download/<name>` is one address."""
    assert [build_script.archive_name(target) for target in build_script.TARGETS] == [
        "autogpt-shim-linux-x86_64.tar.gz",
        "autogpt-shim-linux-aarch64.tar.gz",
        "autogpt-shim-macos-arm64.tar.gz",
        "autogpt-shim-macos-x86_64.tar.gz",
        "autogpt-shim-windows-x86_64.zip",
    ]
    assert "    archive=autogpt-shim-$target.tar.gz\n" in _text(INSTALL_SH)
    assert (
        "    $target = 'windows-x86_64'\n    $archive = \"autogpt-shim-$target.zip\"\n"
    ) in _text(INSTALL_PS1)
    targets = set(re.findall(r"^ +target=([a-z0-9$_-]+)$", _text(INSTALL_SH), re.MULTILINE))
    assert targets == {"macos-arm64", "macos-x86_64", "linux-$cpu"}
    assert {"linux-x86_64", "linux-aarch64"} <= set(build_script.TARGETS)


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


# ── The docs give the commands the scripts take ──────────────────────────────

_MAIN_REPOSITORY = "github.com/Significant-Gravitas/AutoGPT"
# The platform release a deployment runs, by its tag, or one commit by its
# full ID. The tag is written with a placeholder or with a version.
_PIPX_SOURCE = re.compile(
    rf"git\+https://{re.escape(_MAIN_REPOSITORY)}\.git"
    r"@(autogpt-platform-beta-v(?:<version>|[0-9]+\.[0-9]+\.[0-9]+)|<commit>|[0-9a-f]{40})"
    r"#subdirectory=local_executor"
)
_DOCUMENTS = [
    "README.md",
    "AGENTS.md",
    "packaging/README.md",
    *sorted(f"docs/{path.name}" for path in (ROOT / "docs").glob("*.md")),
]
# The one command, which installs AutoGPT and connects the computer. The
# script is at the root of the deployment's address, and an address of the
# usual kind needs no quotes.
_UNIX_COMMAND = "curl -fsSL <your AutoGPT address>/install.sh | sh"
# For an address on this computer itself over plain HTTP: curl follows no
# redirect.
_LOOPBACK_COMMAND = "curl -fsSL --max-redirs 0 <your AutoGPT address>/install.sh | sh"
# The same commands where they install and do no more.
_UNIX_INSTALL_ONLY = f"{_UNIX_COMMAND} -s -- install-only"
_LOOPBACK_INSTALL_ONLY = f"{_LOOPBACK_COMMAND} -s -- install-only"
# What the script ends with where it was told to install and no more.
# What the command at a deployment's root says after a run that was told
# `install-only`, where it is true: run again without the word, it connects.
TO_CONNECT = 'To connect this computer to AutoGPT, run the command again without "install-only".'
# What the installer ends with where nothing follows the command: the setup
# card that gives the installer's own address shows what signs in and starts.
BACK_TO_AUTOGPT = "Next, go back to AutoGPT and run the sign-in command it shows."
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
        ("@autogpt-platform-beta-v<version>", True),
        ("@autogpt-platform-beta-v0.12.2", True),
        ("@autogpt-platform-beta-v1.0.0", True),
        ("@<commit>", True),
        (f"@{'0123456789abcdef' * 2}01234567", True),
        # A branch, a tag of another kind, a short commit, or nothing.
        ("@dev", False),
        ("@master", False),
        ("@autogpt-platform-beta-v", False),
        ("@autogpt-platform-beta-vnext", False),
        ("@local-executor-v1.2.3", False),
        ("@v1.2.3", False),
        ("@0123abc", False),
        ("", False),
    ],
)
def test_a_release_is_named_by_its_tag_with_a_version_or_the_placeholder(
    revision: str, named: bool
) -> None:
    """The docs may give the tag of a release that is out, as well as the
    placeholder for whichever one a deployment runs."""
    source = f"git+https://{_MAIN_REPOSITORY}.git{revision}#subdirectory=local_executor"

    assert bool(_PIPX_SOURCE.search(f'pipx install "{source}"')) is named


def test_the_readme_gives_both_commands_and_the_manual_way() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    install = readme[readme.index("## Install") : readme.index("### Which platform")]

    # The one command for macOS and Linux, as it is to be typed: curl's
    # `-fsSL` and the address, with nothing else to copy wrong. And irm's,
    # which follows no redirect.
    assert f"```bash\n{_UNIX_COMMAND}\n```" in install
    assert f"```bash\n{_UNIX_INSTALL_ONLY}\n```" in install
    assert _WINDOWS_COMMAND in install
    assert f"#     {_UNIX_COMMAND}\n" in _text(INSTALL_SH)
    assert _WINDOWS_COMMAND in _text(INSTALL_PS1)
    # For an address on this computer over plain HTTP curl follows no
    # redirect, with such an address in the README's.
    loopback = _LOOPBACK_COMMAND.replace("<your AutoGPT address>", "http://localhost:3000")
    assert f"```bash\n{loopback}\n```" in install
    assert f"#     {_LOOPBACK_COMMAND}\n" in _text(INSTALL_SH)
    # Nowhere in the form it had: with curl's two options for HTTPS, the
    # address in quotes, or the script under /local-pc/, which a deployment
    # still serves and no document sends a person to.
    for document in (
        readme,
        _text(INSTALL_SH),
        (ROOT / "docs" / "RELEASE_RUNBOOK.md").read_text(encoding="utf-8"),
    ):
        assert "--proto '=https'" not in document.replace(
            "curl -fsSL --proto '=https' --tlsv1.2 \\", ""
        )
        assert not re.search(r"curl [^|\n]*local-pc/install\.sh", document)
        assert not re.search(
            r"curl [^|\n]*'[^'\n]*install\.sh'",
            document.replace("'http://[::1]:3000/install.sh'", ""),
        )
    # Every command that pipes the script to a shell follows redirects with
    # `-fsSL`, and over plain HTTP follows none.
    for command in re.findall(
        r"^(?:#     )?(curl [^|\n]*install\.sh) \|", readme + _text(INSTALL_SH), re.MULTILINE
    ):
        assert command.startswith(("curl -fsSL <", "curl -fsSL --max-redirs 0 ")), command
        assert ("--max-redirs 0" in command) is (
            "http://" in command or command.startswith("curl -fsSL --max-redirs 0 <")
        ), command
    assert _PIPX_SOURCE.search(install)
    # The scripts send a person here when they can't install.
    assert "### With pipx" in install
    for script in (INSTALL_SH, INSTALL_PS1):
        assert MANUAL_INSTALL in _text(script)
    assert "## Install (alpha)" in readme


def _card() -> str:
    """The setup card's helper, which builds the commands it shows."""
    return next(FRONTEND.glob("src/app/**/LocalExecutorSetup/helpers.ts")).read_text(
        encoding="utf-8"
    )


def test_the_setup_card_the_proof_and_the_readme_give_one_command() -> None:
    card = _card()
    proof = _script("prove_install_script")
    address = "<your AutoGPT address>"

    # The proof's address is on this computer over plain HTTP, for which
    # the card leaves curl's two HTTPS options out and has it follow no
    # redirect.
    assert proof.card_command(address, powershell=False) == _LOOPBACK_COMMAND
    assert proof.card_command(address, powershell=True) == _WINDOWS_COMMAND
    assert proof.card_command(address, "install-only", powershell=False) == _LOOPBACK_INSTALL_ONLY
    # The card is another pull request's to change. Until it gives the
    # command in its short form, it gives it as it did, which the script and
    # a deployment still take: curl held to HTTPS by two options, the
    # address in quotes, and the script under /local-pc/. Either way, over
    # plain HTTP curl follows no redirect.
    assert '"curl -fsSL --max-redirs 0"' in card
    as_it_was = "\"curl --proto '=https' --tlsv1.2 -fsSL\"" in card
    assert as_it_was is ('"curl -fsSL"' not in card)
    assert ('"/local-pc/install.sh"' in card) or ('"/install.sh"' in card)
    # What the card pipes the script to: `sh`, or `sh -s --` and what it
    # hands the script (_what_the_card_hands_the_script). All of them now
    # go on to connect the computer.
    piped = re.findall(r"`\$\{curl\} \$\{[^`|]*\} \| (sh[^`]*)`", card)
    assert len(piped) == 1 and piped[0].split(" ", 1)[0] == "sh", piped
    # Windows has the app, and a card may show no command for it. One that
    # does shows this one.
    shows = re.findall(r"`(irm [^`]*)`", card)
    as_ever = "irm -MaximumRedirection 0 ${shellArgument(powerShellScript)} | iex"
    assert shows in ([], [as_ever]), shows
    assert ("install.ps1" in card) is bool(shows)


# What the card puts in an address's place in a command: the address in
# single quotes (`shellArgument`).
_AN_ADDRESS_FROM_THE_CARD = re.compile(r"\$\{shellArgument\((?:platformURL|oauthURL)\)\}")


def _what_the_card_hands_the_script(card: str) -> list[str]:
    """Each thing the card puts after `sh -s --` that begins with
    `connect`, as its helper spells it, or nothing for a card that hands
    the script no such word."""
    return re.findall(r"""[`"](connect(?: [^`"]*)?)[`"]""", card)


def test_what_the_setup_card_hands_the_script_is_what_the_script_takes() -> None:
    """A card whose command names `connect` gives it as `... | sh -s --
    connect`, with the two addresses of the deployment. A word in it the
    script doesn't take would end every such command with a refusal, for
    every person who pastes it; and so would `connect` with no address,
    which names no AutoGPT."""
    handed = _what_the_card_hands_the_script(_card())
    # A card that hands the script no `connect` (the one whose command only
    # installs, and the one that gives the command at a deployment's root,
    # which hands the installer the addresses itself) has nothing for this
    # to hold.
    assert set(handed) <= {_WITH_THE_WORD}, handed
    script = _text(INSTALL_SH)
    words = _AN_ADDRESS_FROM_THE_CARD.sub("ADDRESS", _WITH_THE_WORD).split(" ")
    assert words[0] == "connect"
    assert "            connect)\n" in script
    # After it, each option the script reads, and its address.
    assert words[1::2] == ["--platform-url", "--platform-oauth-url"]
    assert set(words[2::2]) == {"ADDRESS"}
    assert "            --platform-url | --platform-oauth-url)\n" in script


# `connect` and the deployment's two addresses, as a card's helper spells
# what it hands the script.
_WITH_THE_WORD = (
    "connect --platform-url ${shellArgument(platformURL)} "
    "--platform-oauth-url ${shellArgument(oauthURL)}"
)
# And the two addresses with no word and no quotes, as a command gives them
# that names an AutoGPT other than the one that serves it.
_THE_ADDRESSES_ALONE = (
    "--platform-url https://backend.example.com --platform-oauth-url https://app.example.com/auth"
)


@pytest.mark.skipif(sys.platform == "win32", reason="install.sh is for macOS and Linux")
@pytest.mark.parametrize(
    "command",
    [_WITH_THE_WORD, _THE_ADDRESSES_ALONE],
    ids=["with the word", "the addresses alone"],
)
def test_the_script_takes_what_a_card_that_connects_hands_it(tmp_path: Path, command: str) -> None:
    """Run for real: the words as the card spells them, with an address
    where it puts one, through a shell as a pasted command goes."""
    computer = Computer(tmp_path)
    computer.released(_archive(computer.folder / "dist", program=_STAND_IN_THAT_CONNECTS))
    spelled = command.replace(
        "${shellArgument(platformURL)}", "'https://backend.example.com'"
    ).replace("${shellArgument(oauthURL)}", "'https://app.example.com/auth'")
    assert "${" not in spelled
    # A shell reads the words, as it reads a command that was pasted.
    pasted = tmp_path / "pasted.sh"
    pasted.write_text(f'exec /bin/sh "{INSTALL_SH}" {spelled}\n', encoding="utf-8")

    run = computer.install(SCRIPT=str(pasted))

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.endswith(
        "\nconnected with: --platform-url=https://backend.example.com "
        "--platform-oauth-url=https://app.example.com/auth connect\n"
    )


# A build that has `connect`, and says what it was started with.
_STAND_IN_THAT_CONNECTS = """#!/bin/sh
case "$*" in
    --version) echo "autogpt-shim VERSION (LABEL)" ;;
    "connect --help") echo "usage: autogpt-shim connect" ;;
    *) echo "connected with: $*" ;;
esac
"""


def _matches(path: str, pattern: str) -> bool:
    """Whether a workflow's path filter takes `path`, as GitHub reads the
    pattern: `*` stops at a `/`, and `**` does not."""
    parts = re.split(r"(\*\*|\*)", pattern)
    spelled = "".join({"**": ".*", "*": "[^/]*"}.get(part, re.escape(part)) for part in parts)
    return re.fullmatch(spelled, path) is not None


def test_a_change_to_the_setup_card_alone_runs_these_tests() -> None:
    """They hold the card's command to the scripts, the proof and the
    README, so the workflow that runs them starts for the card's files as
    it does for the others. And for the command at a deployment's root,
    which the frontend writes: what it answers is kept beside it, and run
    here (tests/test_install_root_command.py) and by the proof."""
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
    root_command = sorted((FRONTEND / "src" / "app" / "install.sh").rglob("*.*"))
    assert {"route.ts", "helpers.ts", "this-computer.sh", "https.sh"} <= {
        path.name for path in root_command
    }
    for changed in (*card, *root_command, INSTALL_SH, INSTALL_PS1, Path(__file__).resolve()):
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


_BACKEND_HINTS = (
    FRONTEND.parent / "backend" / "backend" / "copilot" / "tools" / "local_pc_errors.py"
)
# The sections a person is sent to by their address, from outside the
# package's documents: the document, the section, each file that carries
# the address, and one of the package's own documents that links to the
# section. The backend's hints and the shim hold theirs in two pieces.
_SECTIONS_SENT_TO = [
    (
        "README.md",
        "with-pipx",
        [
            INSTALL_SH,
            INSTALL_PS1,
            ROOT / "scripts" / "prove_install_script.py",
            Path(__file__),
            _BACKEND_HINTS,
        ],
        "docs/CROSS_PLATFORM.md",
    ),
    # The setup card's "Other ways to install": every way but the card's own.
    (
        "README.md",
        "install-alpha",
        [next(FRONTEND.glob("src/app/**/LocalExecutorSetup/LocalExecutorSetup.tsx"), None)],
        "packaging/README.md",
    ),
    (
        "docs/COMPUTER_USE.md",
        "turning-it-on",
        [
            ROOT / "autogpt_local_executor" / "computer_use" / "driver.py",
            _BACKEND_HINTS,
        ],
        "README.md",
    ),
]


@pytest.mark.parametrize(
    ("document", "section", "carriers", "linked_by"),
    _SECTIONS_SENT_TO,
    ids=[f"{document}#{section}" for document, section, _carriers, _by in _SECTIONS_SENT_TO],
)
def test_every_link_to_a_section_people_are_sent_to_names_a_heading_it_has(
    document: str, section: str, carriers: list[Path], linked_by: str
) -> None:
    """The scripts, the setup card, the shim and the backend's hints send
    a person to a section of the README or of COMPUTER_USE.md, by its
    address. A heading renamed there would leave each of them pointing at
    the top of the page."""
    sent_to = ROOT / document
    anchors = _anchors(sent_to.read_text(encoding="utf-8"))
    assert section in anchors, sorted(anchors)
    if INSTALL_SH in carriers:
        assert section == MANUAL_INSTALL.rsplit("#", 1)[1]

    address = f"https://{_MAIN_REPOSITORY}/blob/dev/local_executor/{document}#{section}"
    name = re.escape(Path(document).name)
    for carrier in carriers:
        assert carrier is not None and carrier.is_file(), "a file that carries the address is gone"
        # As one string, where the source splits the address over two.
        joined = re.sub(r'"\s*\n\s*"', "", carrier.read_text(encoding="utf-8"))
        named = re.findall(rf"local_executor/(?:docs/)?{name}#([\w-]+)", joined)
        assert named, f"{carrier.name} no longer links to {document}"
        assert set(named) == {section}, (carrier.name, named)
        whole = re.findall(rf"https://[^\s\"'`<>)]*{name}#[\w-]+", joined)
        assert set(whole) <= {address}, (carrier.name, whole)
        # A page's link is opened as it is written: one that began at the
        # site's root would open the deployment's own page of that path.
        if FRONTEND in carrier.parents:
            assert len(whole) == len(named), (carrier.name, named, whole)

    # The package's own documents link to that document's sections by a
    # path from where they are.
    linked_from = []
    for other in _DOCUMENTS:
        here = ROOT / other
        links = re.findall(r"\]\(([^)#\s]*)#([\w-]+)\)", here.read_text(encoding="utf-8"))
        for target, anchor in links:
            linked = (here.parent / target).resolve() if target else here
            if linked == sent_to.resolve():
                assert anchor in anchors, (other, anchor)
                linked_from.append((other, anchor))
    assert (linked_by, section) in linked_from, linked_from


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


def test_the_readme_names_the_settings_the_scripts_read() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    settings = set(re.findall(r"AUTOGPT_SHIM_INSTALL_[A-Z_]+", _text(INSTALL_SH)))

    assert settings == {"AUTOGPT_SHIM_INSTALL_ARCHIVE", "AUTOGPT_SHIM_INSTALL_RELEASE"}
    assert settings == set(re.findall(r"AUTOGPT_SHIM_INSTALL_[A-Z_]+", _text(INSTALL_PS1))) - {
        # No setting: a variable install.ps1 writes to tell Windows the Path changed.
        "AUTOGPT_SHIM_INSTALL_PATH_CHANGED"
    }
    for setting in sorted(settings):
        assert f"`{setting}" in readme, setting
    assert proof.ARCHIVE_SETTING in settings and proof.RELEASE_SETTING in settings


@pytest.mark.parametrize("document", _DOCUMENTS)
def test_the_docs_describe_no_release_the_scripts_name(document: str) -> None:
    """The scripts named one release, with its checksums written into them
    by a tool, and the executor had releases and a tag of its own. It is
    attached to each platform release now, and the scripts take the
    newest."""
    text = (ROOT / document).read_text(encoding="utf-8")

    for gone in (
        "pin_install_release",
        "SHIM_VERSION",
        "install script (pinned release)",
        "to install yet",
        "autogpt-shim-<version>-",
        "local-executor-release` environment",
    ):
        assert gone not in text, gone
    # The executor's own tag. (`autogpt-local-executor-v0.0.1` is the
    # package's name and a version, in a branch's name for the Homebrew tap.)
    assert not re.search(r"(?<!autogpt-)local-executor-v", text)
    # The list of checksums by its whole name, which says whose it is on a
    # release's page.
    assert not re.search(r"(?<!autogpt-shim-)SHA256SUMS", text), "SHA256SUMS without its prefix"


def test_the_installers_settings_are_none_of_the_shims() -> None:
    """They share the shim's AUTOGPT_SHIM_ prefix. One that was also a
    setting of the shim would configure it, in the shell it was set in."""
    from autogpt_local_executor.config import ShimConfig

    assert not [field for field in ShimConfig.model_fields if field.startswith("install_")]


# ── install.sh, on a computer of stand-ins ───────────────────────────────────

posix = pytest.mark.skipif(sys.platform == "win32", reason="install.sh is for macOS and Linux")

# The program inside the tests' builds. It writes down each time it is run,
# and from where; run from a working folder, also what that folder says of
# the run that made it.
_STAND_IN_SHIM = """#!/bin/sh
here=$(dirname "$0")
if [ -n "${STAND_IN_LOG:-}" ]; then
    echo "$here" >> "$STAND_IN_LOG.runs"
    if [ -f "$here/../../pid" ]; then
        cat "$here/../../pid" > "$STAND_IN_LOG.owner"
    fi
fi
echo "autogpt-shim VERSION (LABEL)"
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
    """A build as build_standalone.py packs one, in a folder of its own:
    `autogpt-shim/` with the program and the driver. `label` is what tells
    two builds apart, and stands where a real build names its release."""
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
    archive = folder / (name or build_script.archive_name(target))
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as packed:
        packed.add(source, arcname="autogpt-shim")
    return archive


class Computer:
    """A home folder to run install.sh in, and the releases it can reach."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.home = folder / "home"
        self.data = folder / "data"
        self.stand_ins = folder / "stand-ins"
        # A repository's releases, laid out as GitHub lays them out, which
        # the stand-in for curl hands out.
        self.releases = folder / "releases"
        self.log = folder / "log"
        for made in (self.home, self.stand_ins, self.releases):
            made.mkdir()
        # None of the PATH of whoever runs the tests: an autogpt-shim on it
        # (CI installs the package) is one the script would find.
        self.path = os.pathsep.join([str(self.stand_ins), "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
        self.runs_on("Linux", "x86_64")
        # Run by an ordinary account, whoever runs the tests: the script
        # says a warning first to root, which a test of that stands in for.
        self.stand_in("id", "echo 1000")
        proof.stand_in_curl(self.stand_ins)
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

    def build(self, archive: Path, *, data: Path | None = None) -> Path:
        """Where the build in `archive` is installed: a folder named by the
        start of the archive's SHA-256."""
        return (data or self.data) / COMPANION / "standalone" / _sha256(archive)[:12]

    def released(self, *archives: Path, tag: str = TAG, **how: object) -> None:
        """Attach these builds to the release `tag`, the newest unless said
        otherwise, with the list of their checksums."""
        proof.attach(self.releases, tag, *archives, **how)

    # What the script is handed where a test hands it nothing: nothing. It
    # then installs, and no more. What it does with an AutoGPT's addresses
    # is another file's to test (test_install_script_connect.py).
    by_default: tuple[str, ...] = ()

    def install(self, *options: str, **settings: str | None) -> subprocess.CompletedProcess[str]:
        options = options or self.by_default
        env: dict[str, str | None] = {
            "PATH": self.path,
            "HOME": str(self.home),
            "XDG_DATA_HOME": str(self.data),
            "SHELL": "/bin/bash",
            "STAND_IN_LOG": str(self.log),
            "STAND_IN_RELEASES": str(self.releases),
            **settings,
        }
        shell = (env.pop("RUN_WITH", None) or "/bin/sh").split()
        script = env.pop("SCRIPT", None) or str(INSTALL_SH)
        process = subprocess.Popen(
            [*shell, script, *options],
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
        """Install the build in `archive` from the file itself, and no more."""
        run = self.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=str(archive), **settings)
        assert run.returncode == 0, run.stdout + run.stderr
        return run

    def downloaded(self, **settings: str | None) -> subprocess.CompletedProcess[str]:
        """Install what the releases in reach give, and no more."""
        run = self.install(**settings)
        assert run.returncode == 0, run.stdout + run.stderr
        return run

    def curl_calls(self) -> list[list[str]]:
        return proof.curl_calls(self.log)

    def asked_for(self) -> list[str]:
        """The addresses curl was asked for."""
        return [call[-1] for call in self.curl_calls()]

    def runs_of_a_build(self) -> list[str]:
        """Each time the script ran a build, to ask what it is: `unpacked`
        for a copy in a working folder, `in place` for one in its place."""
        log = Path(f"{self.log}.runs")
        if not log.exists():
            return []
        return [
            "unpacked" if "/.install." in line else "in place"
            for line in log.read_text(encoding="utf-8").splitlines()
        ]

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
        computer.install()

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


# ── A release's download ─────────────────────────────────────────────────────


@posix
@pytest.mark.parametrize("shell", _SHELLS)
def test_it_installs_the_newest_releases_build(computer: Computer, shell: str) -> None:
    archive = _archive(computer.folder / "dist")
    computer.released(archive)
    build = computer.build(archive)

    run = computer.install(RUN_WITH=shell)

    assert run.returncode == 0, run.stdout + run.stderr
    # Two downloads from the newest release: its list of checksums, then
    # this computer's build. Each is held to HTTPS and given up where
    # nothing comes, and each asks for the answer's status.
    listed, download = computer.curl_calls()
    for call in (listed, download):
        assert call[:4] == ["-fsSL", "--proto", "=https", "--tlsv1.2"]
        assert call[4:-5] == list(proof.CURL_LIMITS)
        assert (call[-5], call[-3], call[-2]) == ("-o", "-w", "%{http_code}")
    assert listed[-1] == f"{NEWEST}/{SUMS}"
    assert download[-1] == f"{NEWEST}/{archive.name}"
    # In a folder of that build's own, named by the start of its SHA-256,
    # with the command a link to it.
    assert build.name == _sha256(archive)[:12]
    assert os.readlink(computer.link) == str(build / "autogpt-shim" / "autogpt-shim")
    assert computer.builds() == [build.name]
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert (build / "autogpt-shim" / "_internal" / "cua_driver" / "bin" / "cua-driver").is_file()
    assert "Looking for AutoGPT in the newest AutoGPT release...\n" in run.stdout
    assert "Downloading AutoGPT for this computer (linux-x86_64)...\n" in run.stdout
    # What the build said of itself, the release it was made for included.
    assert f"Installed autogpt-shim {VERSION} (one):\n  {computer.link}\n" in run.stdout
    assert run.stdout.endswith(f"\n{BACK_TO_AUTOGPT}\n")
    # A first install: there is no executor to restart, and nothing was
    # installed from a file.
    assert "restart" not in run.stdout
    assert "SHA-256" not in run.stdout
    assert computer.working_folders() == []
    # Run once where it was unpacked, before anything was touched, and once
    # in its place. The report is of that last run, and asks no third time.
    assert computer.runs_of_a_build() == ["unpacked", "in place"]


def _a_list_for_every_build() -> list[str]:
    """A release's list of checksums, with a line for each build."""
    return [
        f"{hashlib.sha256(target.encode()).hexdigest()}  {build_script.archive_name(target)}"
        for target in build_script.TARGETS
    ]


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
    wanted = f"autogpt-shim-{target}.tar.gz"
    # A release that lists every build and holds none of them.
    computer.released(lines=_a_list_for_every_build())

    run = computer.install()

    _refused(run, f"has no download for this computer ({wanted})")
    assert computer.asked_for() == [f"{NEWEST}/{SUMS}", f"{NEWEST}/{wanted}"]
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
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install()

    _refused(run, why)
    if "no build" in why:
        assert "with pipx instead" in run.stderr
        assert MANUAL_INSTALL in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()


@posix
def test_a_newest_release_with_no_downloads_yet_says_they_arrive_shortly(
    computer: Computer,
) -> None:
    """The downloads are built once a release is published, and attached
    some minutes later. Until then GitHub answers that the newest release
    has no such file, which is not a network this computer can't reach."""
    run = computer.install()

    _refused(run, "the newest AutoGPT release has no download for this installer yet")
    assert "so nothing was installed" in run.stderr
    assert (
        "A release's downloads arrive a few minutes after it is published: "
        "run the command again shortly."
    ) in run.stderr
    # A release from before the executor came with releases stays without
    # one, so the message also gives the other way to install.
    assert "install with pipx instead" in run.stderr
    assert "README.md#with-pipx" in run.stderr
    assert "can reach github.com" not in run.stderr.split(FAILED)[1]
    assert computer.asked_for() == [f"{NEWEST}/{SUMS}"]
    assert computer.working_folders() == []
    assert not computer.link.exists()


@posix
def test_a_github_that_cannot_be_reached_is_said_to_be_out_of_reach(computer: Computer) -> None:
    run = computer.install(STAND_IN_RELEASES=None)

    _refused(run, f"could not download {NEWEST}/{SUMS}")
    assert "Check that this computer can reach github.com" in run.stderr
    assert "a few minutes" not in run.stderr
    assert computer.working_folders() == []
    assert not computer.link.exists()


@posix
def test_a_connection_over_which_nothing_arrives_is_given_up(computer: Computer) -> None:
    """curl waits for good on a connection that never answers, unless it is
    told how long to wait. The stand-in does as curl does: told, it gives
    up; not told, it would outlast this test's patience."""
    (computer.releases / "stalled").write_text("Nothing arrives.\n", encoding="utf-8")
    computer.patience = 30.0

    run = computer.install()

    _refused(run, f"could not download {NEWEST}/{SUMS}")
    assert "Check that this computer can reach github.com" in run.stderr
    (call,) = computer.curl_calls()
    assert "--connect-timeout" in call and "--speed-time" in call
    assert computer.working_folders() == []
    assert not computer.link.exists()


@posix
@pytest.mark.parametrize(
    "lines",
    [
        # Another computer's build alone.
        [f"{'1' * 64}  autogpt-shim-macos-arm64.tar.gz"],
        [],
        # Not a SHA-256.
        [f"{'1' * 63}  autogpt-shim-linux-x86_64.tar.gz"],
        [f"{'1' * 65}  autogpt-shim-linux-x86_64.tar.gz"],
        [f"{'A' * 64}  autogpt-shim-linux-x86_64.tar.gz"],
        [f"{'g' * 64}  autogpt-shim-linux-x86_64.tar.gz"],
        # Two answers.
        [
            f"{'1' * 64}  autogpt-shim-linux-x86_64.tar.gz",
            f"{'2' * 64}  autogpt-shim-linux-x86_64.tar.gz",
        ],
        # A longer name that ends in the build's.
        [f"{'1' * 64}  old-autogpt-shim-linux-x86_64.tar.gz"],
        # Not a list of checksums at all.
        ["<html><body>Not Found</body></html>"],
    ],
)
def test_a_list_that_gives_no_one_checksum_for_the_build_is_refused(
    computer: Computer, lines: list[str]
) -> None:
    """Nothing is downloaded that the script has no checksum to hold it to."""
    computer.released(_archive(computer.folder / "dist"), lines=lines)

    run = computer.install()

    _refused(
        run,
        "the newest AutoGPT release lists no SHA-256 for autogpt-shim-linux-x86_64.tar.gz "
        f"in its {SUMS}",
    )
    assert "nothing was installed" in run.stderr
    assert computer.asked_for() == [f"{NEWEST}/{SUMS}"]
    assert computer.working_folders() == []
    assert computer.builds() == []


@posix
@pytest.mark.parametrize("written", ["{sum}  {name}\n", "{sum} *{name}\n", "{sum}  {name}"])
def test_the_list_of_checksums_is_read_as_sha256sum_writes_it(
    computer: Computer, written: str
) -> None:
    """With a star before the name of a file read as binary, and whether
    or not the last line has an end."""
    archive = _archive(computer.folder / "dist")
    computer.released(archive)
    others = f"{'1' * 64}  autogpt-shim-macos-arm64.tar.gz\n"
    line = written.format(sum=_sha256(archive), name=archive.name)
    (computer.releases / "latest" / "download" / SUMS).write_text(others + line, encoding="ascii")

    computer.downloaded()

    assert computer.says() == f"autogpt-shim {VERSION} (one)"


@posix
@pytest.mark.parametrize("option", ["--bogus", "--computer-use", "--no-computer-use", "-h", ""])
def test_it_takes_no_option_but_the_two_addresses_and_install_only(
    computer: Computer, option: str
) -> None:
    """--computer-use went with the packages it added: every download has
    the driver. A word the script doesn't know is never passed over. What
    it does take, and does with it, is in tests/test_install_script_connect.py."""
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install(option)

    _refused(
        run,
        f'"{option}" is not an option of this installer. It takes --platform-url and '
        '--platform-oauth-url, each with an address, and "install-only" to install AutoGPT '
        "without connecting this computer. Run the command again as AutoGPT shows it.",
    )
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
def test_without_a_home_folder_it_installs_nothing(computer: Computer) -> None:
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install(HOME=None)

    _refused(run, "HOME is not set")
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
def test_a_data_folder_that_is_not_absolute_is_not_used(computer: Computer) -> None:
    """As the XDG specification says of XDG_DATA_HOME."""
    archive = _archive(computer.folder / "dist")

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
# And what it runs to put a download in place.
_TO_INSTALL = (*_BEFORE_DOWNLOAD, "tar", "gzip", "mv", "ln", "readlink", "dirname", "grep", "cat")


@posix
def test_a_computer_with_neither_curl_nor_wget_is_told_so(computer: Computer) -> None:
    (computer.stand_ins / "curl").unlink()
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install(PATH=_only(computer, *_BEFORE_DOWNLOAD))

    _refused(run, "neither curl nor wget")
    assert computer.working_folders() == []
    assert not computer.link.exists()


# wget, where there is no curl: a stand-in that answers `--version` and
# `--help` as that wget does, hands out the release's files, and says a
# file is not there in that wget's words.
_STAND_IN_WGET = r"""case "$1" in
    --version) ABOUT_VERSION ;;
    --help) ABOUT_HELP ;;
esac
{ printf '%s\037' "$@"; printf '\n'; } >> "$STAND_IN_LOG.wget"
while [ $# -gt 1 ]; do if [ "$1" = -O ]; then to=$2; fi; shift; done
case "$1" in
    */releases/latest/download/*) file=latest/download/${1##*/} ;;
    */releases/download/*) file=download/${1#*/releases/download/} ;;
esac
if [ -z "${STAND_IN_RELEASES:-}" ]; then
    echo "wget: unable to resolve host address 'github.com'" >&2
    exit 4
fi
if [ ! -f "$STAND_IN_RELEASES/$file" ]; then
    echo "NOT_THERE" >&2
    exit 8
fi
cat "$STAND_IN_RELEASES/$file" > "$to"
"""
_NO_SUCH_OPTION = "echo \"wget: unrecognized option '$1'\" >&2; exit 1"
# Each wget: what it says of itself, how it says a file is not there
# (measured: GNU Wget 1.21.4, BusyBox 1.36.1), and the options the script
# gives it.
_WGETS = {
    "GNU wget": (
        "echo 'GNU Wget 1.21.4 built on linux-gnu.'; exit 0",
        "echo 'Usage: wget [OPTION]... [URL]...'; "
        "echo '       --max-redirect              maximum redirections allowed per page'; exit 0",
        "2026-11-30 06:09:37 ERROR 404: Not Found.",
        ["-nv", "--connect-timeout=30", "--read-timeout=60", "--tries=3"],
    ),
    "BusyBox wget": (
        _NO_SUCH_OPTION,
        "echo 'Usage: wget [-cqS] [-O FILE] [-o LOGFILE] [-P DIR] [-U AGENT] [-T SEC] URL...' >&2; "
        "echo '	-T SEC		Network read timeout is SEC seconds' >&2; exit 1",
        "wget: server returned error: HTTP/1.1 404 Not Found",
        ["-q", "-T", "60"],
    ),
    "a wget with no time limit to set": (
        _NO_SUCH_OPTION,
        "echo 'Usage: wget [-cq] [-O FILE] URL...' >&2; exit 1",
        "wget: server returned error: HTTP/1.1 404 Not Found",
        ["-q"],
    ),
}


def _with_wget_alone(computer: Computer, which: str) -> list[str]:
    """Take curl away and put that wget in its place. Returns the options
    the script is to give it."""
    version, usage, not_there, options = _WGETS[which]
    (computer.stand_ins / "curl").unlink()
    computer.stand_in(
        "wget",
        _STAND_IN_WGET.replace("ABOUT_VERSION", version)
        .replace("ABOUT_HELP", usage)
        .replace("NOT_THERE", not_there),
    )
    return options


def _wget_calls(computer: Computer) -> list[list[str]]:
    log = Path(f"{computer.log}.wget")
    if not log.exists():
        return []
    return [line.split("\x1f")[:-1] for line in log.read_text(encoding="utf-8").splitlines()]


@posix
@pytest.mark.parametrize("which", list(_WGETS))
def test_wget_downloads_where_there_is_no_curl(computer: Computer, which: str) -> None:
    options = _with_wget_alone(computer, which)
    archive = _archive(computer.folder / "dist")
    computer.released(archive)

    computer.downloaded(PATH=_only(computer, *_TO_INSTALL))

    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    listed, download = _wget_calls(computer)
    # The time limits that wget has options for.
    for call, name in ((listed, SUMS), (download, archive.name)):
        assert call[: len(options)] == options
        assert call[len(options)] == "-O"
        assert Path(call[len(options) + 1]).parent.parent == computer.base
        assert call[len(options) + 2 :] == [f"{NEWEST}/{name}"]
    assert computer.working_folders() == []


@posix
@pytest.mark.parametrize("which", list(_WGETS))
def test_wget_tells_a_release_with_no_download_from_a_github_out_of_reach(
    computer: Computer, which: str
) -> None:
    _with_wget_alone(computer, which)
    path = _only(computer, *_TO_INSTALL)

    not_there = computer.install(PATH=path)

    _refused(not_there, "the newest AutoGPT release has no download for this installer yet")
    # What wget said of it is left out: the script says it in its own words.
    assert _WGETS[which][2] not in not_there.stderr
    assert computer.working_folders() == []

    out_of_reach = computer.install(PATH=path, STAND_IN_RELEASES=None)

    _refused(out_of_reach, f"could not download {NEWEST}/{SUMS}")
    assert "Check that this computer can reach github.com" in out_of_reach.stderr
    assert "unable to resolve host address" in out_of_reach.stderr
    assert computer.working_folders() == []


@posix
@pytest.mark.parametrize("which", ["wget", "busybox"])
def test_this_computers_own_wget_downloads_and_says_when_a_file_is_not_there(
    computer: Computer, which: str
) -> None:
    """The wget of the computer the tests run on, against a server on it:
    what each wget prints for a file that is not there is its own."""
    program = shutil.which(which, path="/usr/bin:/bin:/usr/sbin:/sbin")
    if program is None:
        pytest.skip(f"this computer has no {which}")
    (computer.stand_ins / "curl").unlink()
    path = _only(computer, *_TO_INSTALL)
    # BusyBox is wget when it is called by that name.
    (computer.stand_ins.with_name("only") / "wget").symlink_to(program)
    archive = _archive(computer.folder / "dist")

    # The releases are served from this computer, and a copy of the script
    # names that server in the one line a fork changes. wget is not held to
    # HTTPS, so plain HTTP serves.
    with proof.served(computer.folder) as server:
        script = computer.folder / "install-from-this-computer.sh"
        there = f"{server.address}/releases"
        script.write_bytes(_text(INSTALL_SH).replace(RELEASES, there).encode("ascii"))

        not_there = computer.install(PATH=path, SCRIPT=str(script))

        _refused(not_there, "the newest AutoGPT release has no download for this installer yet")
        assert computer.working_folders() == []

        computer.released(archive)
        computer.downloaded(PATH=path, SCRIPT=str(script))

    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert server.fetched(SUMS, under="/releases/latest/download/") == 2
    assert server.fetched(archive.name, under="/releases/latest/download/") == 1


@posix
def test_a_computer_with_nothing_to_check_a_download_with_downloads_nothing(
    computer: Computer,
) -> None:
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install(PATH=_only(computer, "mkdir", "rm", "mktemp", "cut"))

    _refused(run, "no sha256sum, shasum or openssl to check the download with")
    assert computer.curl_calls() == []
    assert not computer.base.exists()


@posix
@pytest.mark.parametrize("comes_down", ["another build", "not a build"])
def test_a_download_that_fails_its_checksum_is_refused_and_removed(
    computer: Computer, comes_down: str
) -> None:
    listed = _archive(computer.folder / "listed", "listed")
    computer.released(listed)
    # What comes down under that name is something else.
    served = computer.releases / "latest" / "download" / listed.name
    if comes_down == "another build":
        shutil.copyfile(_archive(computer.folder / "other", "other"), served)
    else:
        served.write_bytes(b"not the build\n")

    run = computer.install()

    _refused(
        run, "the download does not match the SHA-256 that the newest AutoGPT release lists for it"
    )
    assert f"expected {_sha256(listed)}, got {_sha256(served)}" in run.stderr
    assert "it was removed and nothing was installed" in run.stderr
    # The list was read a second time before the download was refused, and
    # the build was not downloaded again.
    assert "the list was read twice" in run.stderr
    assert computer.asked_for() == [
        f"{NEWEST}/{SUMS}",
        f"{NEWEST}/{listed.name}",
        f"{NEWEST}/{SUMS}",
    ]
    assert computer.runs_of_a_build() == []
    assert computer.working_folders() == []
    assert computer.builds() == []
    assert not computer.link.exists()


@posix
def test_a_list_from_the_release_before_is_settled_by_a_second_look(computer: Computer) -> None:
    """Two requests can fall either side of a new release: the list of
    checksums of the one before, and the build of the new one."""
    before, now = (_archive(computer.folder / label, label) for label in ("before", "now"))
    computer.released(now, lines_at_first=[proof.checksum_line(before)])

    run = computer.downloaded()

    assert computer.asked_for() == [f"{NEWEST}/{SUMS}", f"{NEWEST}/{now.name}", f"{NEWEST}/{SUMS}"]
    assert computer.says() == f"autogpt-shim {VERSION} (now)"
    assert f"Installed autogpt-shim {VERSION} (now):" in run.stdout
    # In the folder of the build that came down, not of the one first listed.
    assert computer.builds() == [computer.build(now).name]
    assert computer.working_folders() == []


@posix
def test_a_list_that_names_the_build_in_place_downloads_nothing(computer: Computer) -> None:
    """The same straddle, for a computer that has the build of the release
    before: its list names what is installed, and that is all it learns.
    The next run finds the new release."""
    before, now = (_archive(computer.folder / label, label) for label in ("before", "now"))
    computer.released(before, tag="autogpt-platform-beta-v9.9.8")
    computer.downloaded()
    computer.released(now, lines_at_first=[proof.checksum_line(before)])

    run = computer.downloaded()

    assert f"autogpt-shim {VERSION} (before) is already installed:" in run.stdout
    assert computer.asked_for()[2:] == [f"{NEWEST}/{SUMS}"]

    run = computer.downloaded()

    assert f"Installed autogpt-shim {VERSION} (now):" in run.stdout
    assert computer.says() == f"autogpt-shim {VERSION} (now)"


# ── A release that is named ──────────────────────────────────────────────────

_EARLIER_TAG = "autogpt-platform-beta-v9.9.8"


@posix
def test_a_named_release_is_installed_in_place_of_the_newest(computer: Computer) -> None:
    """For a deployment on an earlier release, and to go back one."""
    earlier, newest = (_archive(computer.folder / label, label) for label in ("earlier", "newest"))
    computer.released(earlier, tag=_EARLIER_TAG, newest=False)
    computer.released(newest)
    named = f"{RELEASES}/download/{_EARLIER_TAG}"

    run = computer.downloaded(AUTOGPT_SHIM_INSTALL_RELEASE=_EARLIER_TAG)

    assert computer.asked_for() == [f"{named}/{SUMS}", f"{named}/{earlier.name}"]
    assert computer.says() == f"autogpt-shim {VERSION} (earlier)"
    assert f"Looking for AutoGPT in the release {_EARLIER_TAG}...\n" in run.stdout
    assert f"Installed autogpt-shim {VERSION} (earlier):" in run.stdout
    assert "AUTOGPT_SHIM_INSTALL_ARCHIVE" not in run.stdout


@posix
def test_naming_the_release_before_goes_back_to_its_build(computer: Computer) -> None:
    earlier, newest = (_archive(computer.folder / label, label) for label in ("earlier", "newest"))
    computer.released(earlier, tag=_EARLIER_TAG, newest=False)
    computer.released(newest)
    computer.downloaded(AUTOGPT_SHIM_INSTALL_RELEASE=_EARLIER_TAG)
    computer.downloaded()
    assert computer.says() == f"autogpt-shim {VERSION} (newest)"

    run = computer.downloaded(AUTOGPT_SHIM_INSTALL_RELEASE=_EARLIER_TAG)

    assert computer.says() == f"autogpt-shim {VERSION} (earlier)"
    assert f"Installed autogpt-shim {VERSION} (earlier):" in run.stdout
    assert "restart it to use this install" in run.stdout
    # Its build was still there, so only the list of checksums was read.
    assert computer.asked_for()[-1] == f"{RELEASES}/download/{_EARLIER_TAG}/{SUMS}"
    assert "Downloading" not in run.stdout
    assert computer.builds() == sorted([computer.build(earlier).name, computer.build(newest).name])


@posix
def test_a_named_release_with_no_downloads_is_said_to_have_none(computer: Computer) -> None:
    """A release from before the executor was attached to them, or a tag
    that names no release."""
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install(AUTOGPT_SHIM_INSTALL_RELEASE=_EARLIER_TAG)

    _refused(run, f"the release {_EARLIER_TAG} has no download for this installer")
    assert "Check the tag in AUTOGPT_SHIM_INSTALL_RELEASE" in run.stderr
    assert "a few minutes" not in run.stderr
    assert computer.asked_for() == [f"{RELEASES}/download/{_EARLIER_TAG}/{SUMS}"]
    assert computer.working_folders() == []
    assert not computer.link.exists()


_NO_TAGS = [
    "../../elsewhere",
    "..",
    ".hidden",
    "-rf",
    "v1.0 beta",
    "releases/v1.0",
    "v1.0;id",
    "$(id)",
    "v1.0'",
    'v1.0"',
    "v1.0\nv2.0",
    "v1.0?x=1",
    "v1.0#top",
    "v1.0%2F..",
    "vé1",
]


@posix
@pytest.mark.parametrize("named", _NO_TAGS)
@pytest.mark.parametrize("with_a_file", [False, True])
def test_a_release_named_by_what_is_no_tag_is_refused_before_any_download(
    computer: Computer, named: str, with_a_file: bool
) -> None:
    """The name goes into an address. Only a plain tag does: letters,
    digits, `.`, `-` and `_`, beginning with a letter or a digit. It is
    refused also where a build is given as a file, which would be the one
    installed."""
    archive = _archive(computer.folder / "dist")
    computer.released(archive)
    settings = {"AUTOGPT_SHIM_INSTALL_ARCHIVE": str(archive)} if with_a_file else {}

    run = computer.install(AUTOGPT_SHIM_INSTALL_RELEASE=named, **settings)

    assert run.returncode == 1, run.stdout + run.stderr
    assert f"{FAILED} AUTOGPT_SHIM_INSTALL_RELEASE is" in run.stderr
    assert "which is not a release's tag" in run.stderr
    assert "autogpt-platform-beta-v0.12.2" in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()


@posix
@pytest.mark.parametrize(
    "named", ["autogpt-platform-beta-v0.12.2", "v1", "1.0_rc-1", "preview-seed-fixture", "A.b_c-9"]
)
def test_a_plain_tag_is_looked_for(computer: Computer, named: str) -> None:
    run = computer.install(AUTOGPT_SHIM_INSTALL_RELEASE=named)

    _refused(run, f"the release {named} has no download for this installer")
    assert computer.asked_for() == [f"{RELEASES}/download/{named}/{SUMS}"]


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
    computer.released(_archive(computer.folder / "dist", **build))

    run = computer.install()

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
    computer.released(_archive(computer.folder / "newer", "newer", program=_DOES_NOT_START))

    run = computer.install()

    _refused(run, "does not start on this computer")
    assert "GLIBC_2.28 not found" in run.stderr
    assert "nothing that was here has changed" in run.stderr
    assert MANUAL_INSTALL in run.stderr
    assert os.readlink(computer.link) == link
    assert computer.says() == f"autogpt-shim {VERSION} (before)"
    assert computer.builds() == [computer.build(before).name]
    assert computer.working_folders() == []


@posix
def test_a_second_run_reads_the_list_and_changes_nothing(computer: Computer) -> None:
    archive = _archive(computer.folder / "dist")
    computer.released(archive)
    computer.downloaded()
    link = computer.link.lstat()
    folder = (computer.build(archive) / "autogpt-shim").stat()
    Path(f"{computer.log}.runs").unlink()

    run = computer.downloaded()

    # The newest release's list of checksums says the build in place is
    # the newest, so nothing else is downloaded.
    assert computer.asked_for() == [
        f"{NEWEST}/{SUMS}",
        f"{NEWEST}/{archive.name}",
        f"{NEWEST}/{SUMS}",
    ]
    assert f"autogpt-shim {VERSION} (one) is already installed:\n  {computer.link}\n" in run.stdout
    assert "Downloading" not in run.stdout
    assert "restart" not in run.stdout
    assert run.stdout.endswith(f"\n{BACK_TO_AUTOGPT}\n")
    # The build was run once, to see that it still starts. What it said
    # then is what the report gives.
    assert computer.runs_of_a_build() == ["in place"]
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
    assert "If AutoGPT is running on this computer, restart it to use this install." in run.stdout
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
def test_a_weekly_release_updates_the_install(computer: Computer) -> None:
    """The same command, a release later: the newest release's build takes
    the command, and the one before it is kept for a shim still running."""
    last_week, this_week = (
        _archive(computer.folder / label, label) for label in ("last-week", "this-week")
    )
    computer.released(last_week, tag="autogpt-platform-beta-v9.9.8")
    computer.downloaded()
    computer.released(this_week)

    run = computer.downloaded()

    assert computer.says() == f"autogpt-shim {VERSION} (this-week)"
    assert f"Installed autogpt-shim {VERSION} (this-week):" in run.stdout
    assert "If AutoGPT is running on this computer, restart it to use this install." in run.stdout
    assert computer.builds() == sorted(
        [computer.build(last_week).name, computer.build(this_week).name]
    )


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
def test_a_build_unpacked_since_this_run_started_is_not_removed(computer: Computer) -> None:
    """Another run has unpacked its build and not yet moved the command to
    it. The command doesn't name that build, and it is not the one this
    run keeps for a shim still running: only that it was not here when
    this run started says it is another run's. A build that was here then,
    and that nothing uses, still goes."""
    first, second, third, fourth = (
        _archive(computer.folder / label, label) for label in ("first", "second", "third", "fourth")
    )
    computer.installed(first)
    computer.installed(second)
    theirs = computer.build(fourth)
    # The other run's build lands as this one is about to move the command.
    computer.stand_in(
        "ln",
        f'mkdir -p "{theirs}" && tar -xzf "{fourth}" -C "{theirs}"\nexec {_real("ln")} "$@"',
    )

    computer.installed(third)

    assert computer.says() == f"autogpt-shim {VERSION} (third)"
    assert (theirs / "autogpt-shim" / "autogpt-shim").is_file()
    # The first build is gone; the one the command named, this run's own
    # and the other run's are kept.
    assert computer.builds() == sorted(
        build.name for build in (computer.build(second), computer.build(third), theirs)
    )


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
    archive = _archive(computer.folder / "dist")
    computer.released(archive)
    computer.downloaded()
    held = computer.build(archive) / "autogpt-shim"
    if damage == "no driver":
        (held / "_internal" / "cua_driver" / "bin" / "cua-driver").unlink()
    elif damage == "does not start":
        (held / "autogpt-shim").write_text(_DOES_NOT_START, encoding="utf-8")
    else:
        (held / "autogpt-shim").unlink()

    run = computer.downloaded()

    # The build was downloaded a second time.
    assert computer.asked_for().count(f"{NEWEST}/{archive.name}") == 2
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
    archive = _archive(computer.folder / "dist")
    computer.released(archive)
    build = computer.build(archive)
    # The other run's copy lands while this one is downloading its own.
    hands_out = proof.stand_in_curl(computer.folder / "curl-itself")
    computer.stand_in(
        "curl",
        f'"{hands_out}" "$@" || exit\n'
        'case "$*" in\n'
        "    *.tar.gz)\n"
        f'        mkdir -p "{build}" && tar -xzf "{archive}" -C "{build}" &&\n'
        f'            touch "{build}/autogpt-shim/theirs"\n'
        "        ;;\n"
        "esac",
    )

    computer.downloaded()

    assert (build / "autogpt-shim" / "theirs").is_file()
    assert not (build / "autogpt-shim" / "autogpt-shim" / "autogpt-shim").exists()
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert computer.working_folders() == []


@posix
def test_a_build_folder_a_killed_run_left_empty_is_filled(computer: Computer) -> None:
    archive = _archive(computer.folder / "dist")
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


@posix
def test_a_build_that_could_not_be_put_in_place_is_not_reported_installed(
    computer: Computer,
) -> None:
    """The copy that was unpacked started. Whether the one in place does
    is asked of that one, from its place."""
    archive = _archive(computer.folder / "dist")
    # Whatever is moved into a build's folder does not arrive.
    computer.stand_in(
        "mv",
        f'case "$2" in "{computer.base}"/standalone/*) exit 1 ;; esac\nexec {_real("mv")} "$@"',
    )

    run = computer.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=str(archive))

    _refused(run, "could not be put into")
    assert "Installed" not in run.stdout
    assert not computer.link.exists()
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
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install()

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
def test_a_build_from_a_file_is_installed_in_place_of_a_download(computer: Computer) -> None:
    computer.released(_archive(computer.folder / "released", "released"))
    mine = _archive(computer.folder / "dist", "mine", version="0.0.1.dev0")

    run = computer.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine))

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.curl_calls() == []
    assert computer.says() == "autogpt-shim 0.0.1.dev0 (mine)"
    assert computer.builds() == [_sha256(mine)[:12]]
    assert f"Installing the build in {mine}..." in run.stdout
    assert f"It is the build in {mine} (SHA-256 {_sha256(mine)})." in run.stdout
    assert "AUTOGPT_SHIM_INSTALL_RELEASE" not in run.stdout


@posix
def test_a_build_from_a_file_needs_no_release_in_reach(computer: Computer) -> None:
    mine = _archive(computer.folder / "dist", "mine")

    run = computer.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine), STAND_IN_RELEASES=None)

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.says() == f"autogpt-shim {VERSION} (mine)"
    assert computer.curl_calls() == []


@posix
def test_a_build_from_a_file_wins_over_a_named_release_and_says_so(computer: Computer) -> None:
    computer.released(_archive(computer.folder / "released", "released"), tag=_EARLIER_TAG)
    mine = _archive(computer.folder / "dist", "mine")

    run = computer.install(
        AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine), AUTOGPT_SHIM_INSTALL_RELEASE=_EARLIER_TAG
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.says() == f"autogpt-shim {VERSION} (mine)"
    assert computer.curl_calls() == []
    assert (
        f"AUTOGPT_SHIM_INSTALL_RELEASE is set as well ({_EARLIER_TAG}) and was not used: "
        "AUTOGPT_SHIM_INSTALL_ARCHIVE names the build to install."
    ) in run.stdout


@posix
@pytest.mark.parametrize(
    "name",
    [
        # Another computer's build.
        "autogpt-shim-linux-aarch64.tar.gz",
        "autogpt-shim-macos-arm64.tar.gz",
        "autogpt-shim-windows-x86_64.zip",
        # Not as build_standalone.py names one.
        "build.tar.gz",
        # As it named one while the name carried a version.
        f"autogpt-shim-{VERSION}-linux-x86_64.tar.gz",
        "autogpt-shim--linux-x86_64.tar.gz",
        "autogpt-shim-linux-x86_64.tar.gz.sha256",
        "autogpt-shim-linux-x86_64.tgz",
        "old-autogpt-shim-linux-x86_64.tar.gz",
        "autogpt-shim-$(id)-linux-x86_64.tar.gz",
    ],
)
def test_a_file_that_is_not_named_as_this_computers_build_is_refused(
    computer: Computer, name: str
) -> None:
    mine = _archive(computer.folder / "dist", name=name)

    run = computer.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=str(mine))

    _refused(run, "a build for this computer is named autogpt-shim-linux-x86_64.tar.gz")
    assert f'names "{name}"' in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()


@posix
@pytest.mark.parametrize(
    "named",
    [
        "{folder}/dist/autogpt-shim-linux-x86_64.tar.gz",
        "{folder}",
        # A file on this computer only, never an address.
        "https://example.com/autogpt-shim-linux-x86_64.tar.gz",
        "file://{folder}/there/autogpt-shim-linux-x86_64.tar.gz",
    ],
)
def test_a_build_that_is_not_a_file_on_this_computer_is_refused(
    computer: Computer, named: str
) -> None:
    _archive(computer.folder / "there")
    named = named.format(folder=computer.folder)

    run = computer.install(AUTOGPT_SHIM_INSTALL_ARCHIVE=named)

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
    assert run.stdout.endswith(f"\n{BACK_TO_AUTOGPT}\n")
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
@pytest.mark.parametrize(
    ("handed", "would_run_it", "then"),
    [
        # With nothing after the command, what comes next is what the setup
        # card shows, and its commands are what would run the other install.
        ((), "the commands AutoGPT shows", f"{BACK_TO_AUTOGPT}\n"),
        # Told to install only, the script sends the person nowhere: how to
        # connect is the command's to say, which was run to get here.
        (("install-only",), "the autogpt-shim command", ""),
    ],
    ids=["nothing after it", "install-only"],
)
def test_it_says_when_another_install_comes_first_on_path(
    computer: Computer, handed: tuple[str, ...], would_run_it: str, then: str
) -> None:
    other = computer.stand_in("autogpt-shim", "echo an earlier install")
    archive = _archive(computer.folder / "dist")

    run = computer.install(*handed, AUTOGPT_SHIM_INSTALL_ARCHIVE=str(archive))

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.endswith(
        f"\nAnother autogpt-shim comes first on your PATH: {other}. Remove that one, or "
        f"{would_run_it} will run it and not this install.\n{then}"
    )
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


def _printed_by_the_script() -> list[str]:
    """Each line of install.sh that is not a comment, as it is written."""
    return [
        line
        for line in _text(INSTALL_SH).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_every_line_the_script_prints_says_autogpt_and_names_no_part_of_it() -> None:
    """A person was shown one command and one name, AutoGPT. No line the
    script prints names a part of it ("Local PC executor", "the executor"),
    on the path that connects or on the one that only installs."""
    lines = _printed_by_the_script()

    # "executor" is left in two names a computer reads: the folder the
    # install lives in, and the address of the manual install's steps.
    assert [line for line in lines if "executor" in line.lower()] == [
        f"COMPANION='{COMPANION}'",
        "MANUAL_INSTALL='https://github.com/Significant-Gravitas/AutoGPT/" f"{MANUAL_INSTALL}'",
    ]
    # "Local PC" is left in two: the mark a second run finds its own line
    # in a shell's profile by, which an install made before this one wrote,
    # and the name of the setup in AutoGPT that a person on Windows is sent to.
    assert [line.strip() for line in lines if "local pc" in line.lower()] == [
        f"PROFILE_MARK='{PROFILE_MARK}'",
        'fail "this is the installer for macOS and Linux. On Windows, run the PowerShell '
        "command from AutoGPT's Local PC setup instead.\"",
    ]
    # What every failure starts with.
    assert "    printf '\\nAutoGPT install failed: %s\\n' \"$*\" >&2" in lines
    assert FAILED == "AutoGPT install failed:"


@posix
def test_a_computer_it_has_no_build_for_is_told_so_in_autogpts_name(computer: Computer) -> None:
    computer.runs_on("Linux", "riscv64")
    computer.released(_archive(computer.folder / "dist"))

    run = computer.install()

    assert run.returncode == 1
    assert run.stderr == (
        f"\n{FAILED} this installer has no build for Linux on riscv64. Install it with pipx "
        f"instead: https://github.com/Significant-Gravitas/AutoGPT/{MANUAL_INSTALL}\n"
    )
    assert run.stdout == ""


@posix
def test_the_runbook_quotes_what_the_script_says_before_the_downloads_arrive(
    computer: Computer,
) -> None:
    """The release runbook gives the line a person is told in the minutes
    before a release has its downloads, as install.sh says it."""
    run = computer.install()

    assert run.returncode == 1
    told = run.stderr.strip("\n")
    assert told.startswith(
        f"{FAILED} the newest AutoGPT release has no download for this installer"
    )
    runbook = (ROOT / "docs" / "RELEASE_RUNBOOK.md").read_text(encoding="utf-8")
    assert f"```text\n{told}\n```" in runbook
