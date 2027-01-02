"""The one command a deployment gives, and what serves it.

    curl -fsSL <your AutoGPT address>/install.sh | sh

Which AutoGPT a computer is connected to is said by whoever serves the
command or runs it. The installer (`/local-pc/install.sh`,
tests/test_install_scripts.py) never chooses: handed no address it installs
and connects to nothing. The command at a deployment's root is what says
which. The frontend writes it for each deployment, from the deployment's own
settings (autogpt_platform/frontend/src/app/install.sh/), and it fetches
that deployment's installer and hands it that deployment's two addresses.

The frontend is another language's to run. Its tests keep, word for word,
what the route answers for three deployments (`__tests__/served/`), and hold
that the addresses are written into the text and nothing else of it follows
from them. Here those texts are run for real: piped to a shell as the
command pipes them, against the installer as it is, on a computer of
stand-ins, for a deployment at an address of this test's own.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.test_install_script_connect import (
    _BEFORE_CONNECT,
    _HAS_CONNECT,
    _SAYS_WHAT_THE_PROGRAM_SAYS_OF_ROOT,
    NOT_CONNECTED,
    WARNED_WITH_SUDO,
    _everything_in,
    _starts,
    handed_anothers_home,
    run_by_root,
    the_programs_own_python,
)
from tests.test_install_scripts import (
    _STAND_IN_WGET,
    _TO_INSTALL,
    _WGETS,
    BACK_TO_AUTOGPT,
    FAILED,
    FRONTEND,
    INSTALL_SH,
    TO_CONNECT,
    VERSION,
    Computer,
    _archive,
    _only,
    _text,
    _wget_calls,
    posix,
    proof,
)

SERVED = FRONTEND / "src" / "app" / "install.sh" / "__tests__" / "served"
# What the frontend answers for a self-hosted AutoGPT over HTTPS, whose
# backend is at another address than its pages; for one on this computer
# over plain HTTP; and for one over plain HTTP that is not this computer.
OVER_HTTPS = SERVED / "https.sh"
ON_THIS_COMPUTER = SERVED / "this-computer.sh"
OVER_PLAIN_HTTP = SERVED / "plain-http.sh"

# The deployment OVER_HTTPS was written for.
ORIGIN = "https://autogpt.example.com"
BACKEND = "https://api.autogpt.example.com"
SIGN_IN_PAGES = "https://autogpt.example.com/auth"

# The hosted AutoGPT, which a build connects to where it is told no other.
HOSTED = "agpt.co"

# What the setup card says of a deployment over plain HTTP, and the script it
# serves says to whoever runs the command anyway: one sentence, written once
# in the card's helpers.ts.
HTTPS_NEEDED = (
    "This AutoGPT is reached over plain HTTP. A computer can only connect over HTTPS, unless "
    "AutoGPT runs on that same computer."
)

# curl for an address this test serves from files: each file in
# $STAND_IN_PAGES is named by the address it answers, with every "/" as
# "%". Such a call is written down like any other. Any other address is the
# other stand-in's, which hands out the releases.
_SERVES_PAGES = r"""#!/bin/sh
for url in "$@"; do :; done
page=$STAND_IN_PAGES/$(printf '%s' "$url" | tr / %)
if [ ! -f "$page" ]; then
    exec "$STAND_IN_RELEASES_CURL" "$@"
fi
{ printf '%s\037' "$@"; printf '\n'; } >>"$STAND_IN_LOG.curl"
to=''
previous=''
for argument in "$@"; do
    if [ "$previous" = -o ]; then
        to=$argument
    fi
    previous=$argument
done
if [ -n "$to" ]; then
    cat "$page" >"$to"
else
    cat "$page"
fi
"""


class _Deployment:
    """A computer, and an AutoGPT it can reach whose pages are at
    `address`: the command at its root, and its installer."""

    def __init__(self, computer: Computer, address: str, **settings: str) -> None:
        self.computer = computer
        self.address = address
        # A temporary folder of the test's own, which the command's
        # download is to be gone from afterwards.
        self.temporary = computer.folder / "tmp"
        self.temporary.mkdir()
        self.settings = {"TMPDIR": str(self.temporary), **settings}

    def paste(self, line: str, **settings: str | None) -> subprocess.CompletedProcess[str]:
        """Run `line` as a person who pasted it into a terminal."""
        pasted = self.computer.folder / "pasted.sh"
        pasted.write_text(f"{line}\n", encoding="utf-8")
        return self.computer.install(SCRIPT=str(pasted), **{**self.settings, **settings})

    def command(self, *words: str) -> str:
        """The one command, with `words` after `sh -s --`."""
        shell = " ".join(["sh", "-s", "--", *words]) if words else "sh"
        if self.address.startswith("https:"):
            return f"curl -fsSL {self.address}/install.sh | {shell}"
        return f"curl -fsSL --max-redirs 0 {self.address}/install.sh | {shell}"

    def asked_of_curl(self) -> list[str]:
        """Every address curl was asked for, in order."""
        return self.computer.asked_for()


@pytest.fixture
def on_this_computer(tmp_path: Path) -> Iterator[_Deployment]:
    """A deployment on this computer over plain HTTP, served for real: the
    installer is the file, and /install.sh is what the frontend answers for
    a deployment at that address."""
    computer = Computer(tmp_path)
    real = shutil.which("curl", path="/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin")
    if real is None:
        pytest.skip("the command is fetched with this computer's own curl")
    proof.stand_in_curl(computer.stand_ins, real=real)
    with proof.served(proof.PUBLIC) as server:
        yield _Deployment(computer, server.address)


@pytest.fixture
def over_https(tmp_path: Path) -> _Deployment:
    """The deployment of OVER_HTTPS. No test serves HTTPS, so curl is a
    stand-in for these two addresses too, and writes down how it was asked."""
    computer = Computer(tmp_path)
    pages = tmp_path / "pages"
    pages.mkdir()
    for address, page in (
        (f"{ORIGIN}/install.sh", OVER_HTTPS),
        (f"{ORIGIN}/local-pc/install.sh", INSTALL_SH),
    ):
        shutil.copyfile(page, pages / address.replace("/", "%"))
    releases = proof.stand_in_curl(tmp_path / "releases-curl")
    computer.stand_in("curl", _SERVES_PAGES.split("\n", 1)[1])
    return _Deployment(
        computer, ORIGIN, STAND_IN_PAGES=str(pages), STAND_IN_RELEASES_CURL=str(releases)
    )


def _release(computer: Computer, program: str = _HAS_CONNECT) -> Path:
    archive = _archive(computer.folder / "dist", program=program)
    computer.released(archive)
    return archive


# ── What the frontend's tests keep is what this runs ─────────────────────────


@pytest.mark.parametrize("served", [OVER_HTTPS, ON_THIS_COMPUTER, OVER_PLAIN_HTTP])
def test_what_is_served_is_one_block_that_a_download_cut_short_leaves_open(served: Path) -> None:
    """`curl ... | sh` runs each command as it arrives. All of it is one
    block in braces, which a shell reads to its end before it runs any of
    it, and nothing follows the brace that closes it."""
    raw = served.read_bytes()
    # Plain ASCII, with no carriage return on any checkout: `sh` reads one
    # as part of the command.
    assert raw.isascii() and b"\r" not in raw
    lines = raw.decode("ascii").splitlines()
    assert lines[0] == "#!/bin/sh"
    does = [line for line in lines if line.strip() and not line.startswith("#")]
    assert does[0] == "{" and does[-1] == "}" == lines[-1]
    assert [line for line in does if line in ("{", "}")] == ["{", "}"]


def test_the_command_holds_the_installer_to_the_installers_own_last_line() -> None:
    """Before it runs what it fetched. A page that is no installer, or half
    of one, does not end with it."""
    last = _text(INSTALL_SH).rstrip("\n").splitlines()[-1]
    assert last == 'main "$@"'
    for served in (OVER_HTTPS, ON_THIS_COMPUTER):
        text = served.read_text(encoding="ascii")
        assert f"    ends_with='{last}'\n" in text
        assert '[ "$(tail -n 1 "$fetched")" != "$ends_with" ]' in text


def test_the_proof_serves_the_command_of_a_deployment_at_its_own_address() -> None:
    address = "http://127.0.0.1:49152"

    served = proof.root_command(address).decode("ascii")

    assert f"    installer='{address}/local-pc/install.sh'\n" in served
    assert f"    oauth_url='{address}/auth'\n" in served
    assert f"    platform_url='{proof.ROOT_COMMAND_BACKEND}'\n" in served
    assert proof.ROOT_COMMAND_IS_FOR not in served
    assert proof.ROOT_COMMAND == ON_THIS_COMPUTER


@posix
@pytest.mark.parametrize("served", [OVER_HTTPS, ON_THIS_COMPUTER, OVER_PLAIN_HTTP])
@pytest.mark.parametrize("shell", ["dash", "bash --posix"])
def test_each_shell_people_have_as_sh_reads_what_is_served(served: Path, shell: str) -> None:
    program, *options = shell.split()
    if shutil.which(program) is None:
        pytest.skip(f"this computer has no {program}")

    read = subprocess.run(
        [program, *options, "-n", str(served)], capture_output=True, text=True, check=False
    )

    assert read.returncode == 0, read.stderr


# ── A setup card from before the one command ─────────────────────────────────

# The first command of the setup card that is on `dev` as this is written,
# for an address over HTTPS and for one on this computer over plain HTTP. It
# gives every deployment that command, the hosted AutoGPT and a self-hosted
# one alike, and then commands of its own that sign in and start, with the
# deployment's addresses in them.
_DEVS_CARD_OVER_HTTPS = "curl --proto '=https' --tlsv1.2 -fsSL '{address}/local-pc/install.sh' | sh"
_DEVS_CARD_ON_THIS_COMPUTER = "curl -fsSL --max-redirs 0 '{address}/local-pc/install.sh' | sh"


def _nothing_was_connected(run: subprocess.CompletedProcess[str], computer: Computer) -> None:
    assert run.returncode == 0, run.stdout + run.stderr
    # The build was asked what it is, twice, and never whether it has
    # `connect`, let alone to connect.
    assert _starts(computer) == []
    assert computer.runs_of_a_build() == ["unpacked", "in place"]
    assert run.stdout.endswith(f"\n{BACK_TO_AUTOGPT}\n")
    assert "connected" not in run.stdout
    assert run.stderr == ""
    assert computer.says() == f"autogpt-shim {VERSION} (one)"


@posix
def test_devs_cards_command_for_a_deployment_on_this_computer_connects_to_nothing(
    on_this_computer: _Deployment,
) -> None:
    """The card on `dev` gives the installer's own address with nothing
    after it, to every deployment. With the installer connecting by
    itself, that command signed a self-hosted computer in to the hosted
    AutoGPT and set it to start at login for it."""
    computer = on_this_computer.computer
    _release(computer)

    run = on_this_computer.paste(
        _DEVS_CARD_ON_THIS_COMPUTER.format(address=on_this_computer.address)
    )

    _nothing_was_connected(run, computer)
    assert on_this_computer.asked_of_curl()[0] == f"{on_this_computer.address}/local-pc/install.sh"


@posix
@pytest.mark.parametrize("address", [ORIGIN, "https://platform.agpt.co"])
def test_devs_cards_command_over_https_connects_to_nothing(tmp_path: Path, address: str) -> None:
    """For a self-hosted AutoGPT and for the hosted one, the same."""
    computer = Computer(tmp_path)
    pages = tmp_path / "pages"
    pages.mkdir()
    shutil.copyfile(INSTALL_SH, pages / f"{address}/local-pc/install.sh".replace("/", "%"))
    releases = proof.stand_in_curl(tmp_path / "releases-curl")
    computer.stand_in("curl", _SERVES_PAGES.split("\n", 1)[1])
    deployment = _Deployment(computer, address)
    _release(computer)

    run = deployment.paste(
        _DEVS_CARD_OVER_HTTPS.format(address=address),
        STAND_IN_PAGES=str(pages),
        STAND_IN_RELEASES_CURL=str(releases),
    )

    _nothing_was_connected(run, computer)
    assert computer.curl_calls()[0] == [
        "--proto",
        "=https",
        "--tlsv1.2",
        "-fsSL",
        f"{address}/local-pc/install.sh",
    ]


def test_those_are_the_commands_of_the_card_while_it_is_the_one_on_dev() -> None:
    """Held to the card's helper for as long as it gives the installer's
    own address: a card that gives the command at the root is another
    card, and these stay what the earlier one gave."""
    card = next(FRONTEND.glob("src/app/**/LocalExecutorSetup/helpers.ts")).read_text(
        encoding="utf-8"
    )
    if '"/local-pc/install.sh"' not in card:
        return
    assert "\"curl --proto '=https' --tlsv1.2 -fsSL\"" in card
    assert '"curl -fsSL --max-redirs 0"' in card
    assert "unix: `${curl} ${shellArgument(script)} | sh`," in card
    assert 'return `\'${value.replaceAll("\'", "%27")}\'`;' in card


# ── The command at a deployment's root ───────────────────────────────────────


@posix
def test_the_command_connects_this_computer_to_the_deployment_that_served_it(
    on_this_computer: _Deployment,
) -> None:
    """A stand-in for a self-hosted AutoGPT, served for real on this
    computer. The command with nothing after it hands the build that
    deployment's two addresses, and nothing of any other AutoGPT."""
    computer, address = on_this_computer.computer, on_this_computer.address
    _release(computer)

    run = on_this_computer.paste(on_this_computer.command())

    assert run.returncode == 0, run.stdout + run.stderr
    # The build is asked whether it has `connect`, then handed it once, for
    # this deployment: its backend, and the sign-in pages at its address.
    assert _starts(computer) == [
        ["connect", "--help"],
        [
            f"--platform-url={proof.ROOT_COMMAND_BACKEND}",
            f"--platform-oauth-url={address}/auth",
            "connect",
        ],
    ]
    assert run.stdout.endswith("\n\nThis computer is connected to AutoGPT.\n")
    assert run.stderr == ""
    # What was fetched: the command, then that deployment's installer, then
    # the release's files. Nothing else, and nothing of the hosted AutoGPT.
    asked = on_this_computer.asked_of_curl()
    assert asked[:2] == [f"{address}/install.sh", f"{address}/local-pc/install.sh"]
    assert all(each.startswith("https://github.com/") for each in asked[2:]), asked
    assert HOSTED not in run.stdout + " ".join(asked)
    for started in _starts(computer):
        assert HOSTED not in " ".join(started)
    # The installer was fetched to a file, with no redirect followed, and
    # the file is gone.
    fetch = computer.curl_calls()[1]
    assert fetch[:3] == ["-fsSL", "--max-redirs", "0"] and fetch[-3] == "-o"
    assert Path(fetch[-2]).parent.parent == on_this_computer.temporary
    assert list(on_this_computer.temporary.iterdir()) == []


@posix
def test_over_https_the_command_fetches_the_installer_over_https_alone_and_names_the_deployment(
    over_https: _Deployment,
) -> None:
    """A self-hosted AutoGPT whose backend is not where its pages are: the
    build gets both addresses as that deployment has them."""
    computer = over_https.computer
    _release(computer)

    run = over_https.paste(over_https.command())

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == [
        ["connect", "--help"],
        [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"],
    ]
    command, installer = computer.curl_calls()[:2]
    assert command == ["-fsSL", f"{ORIGIN}/install.sh"]
    # Held to HTTPS, redirects included, as the installer's own downloads.
    assert installer[:4] == ["--proto", "=https", "--tlsv1.2", "-fsSL"]
    assert installer[-3] == "-o" and installer[-1] == f"{ORIGIN}/local-pc/install.sh"
    assert "--max-redirs" not in installer
    assert HOSTED not in " ".join(sum(_starts(computer), []))


@posix
def test_the_word_connect_after_the_command_is_handed_on_and_changes_nothing(
    over_https: _Deployment,
) -> None:
    computer = over_https.computer
    _release(computer)

    run = over_https.paste(over_https.command("connect"))

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer)[-1] == [
        f"--platform-url={BACKEND}",
        f"--platform-oauth-url={SIGN_IN_PAGES}",
        "connect",
    ]


@posix
def test_told_to_install_only_the_command_connects_nothing_and_says_how_to(
    over_https: _Deployment,
) -> None:
    """`install-only` is handed on, with no address. And what the command
    then says is true of it: run again without the word, it connects."""
    computer = over_https.computer
    _release(computer)

    run = over_https.paste(over_https.command("install-only"))

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == []
    assert run.stdout.endswith(f"\n{TO_CONNECT}\n")
    assert BACK_TO_AUTOGPT not in run.stdout

    again = over_https.paste(over_https.command())

    assert again.returncode == 0, again.stdout + again.stderr
    assert _starts(computer)[-1][-1] == "connect"
    assert TO_CONNECT not in again.stdout


@posix
def test_an_address_of_the_persons_own_is_handed_on_in_the_deployments_place(
    over_https: _Deployment,
) -> None:
    """Whoever runs the command may say which AutoGPT. Then theirs reaches
    the build in the deployment's place. The one of the two they left out
    is still the deployment's: left out of what the build is handed, it
    would be the program's own choice of one, the hosted AutoGPT's."""
    computer = over_https.computer
    _release(computer)

    run = over_https.paste(over_https.command("--platform-url", "https://theirs.example"))

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer)[-1] == [
        "--platform-url=https://theirs.example",
        f"--platform-oauth-url={SIGN_IN_PAGES}",
        "connect",
    ]

    run = over_https.paste(over_https.command("--platform-oauth-url=https://theirs.example/auth"))

    assert run.returncode == 0, run.stdout + run.stderr
    assert sorted(_starts(computer)[-1][:-1]) == [
        "--platform-oauth-url=https://theirs.example/auth",
        f"--platform-url={BACKEND}",
    ]

    # Given both, nothing of the deployment's reaches the build.
    run = over_https.paste(
        over_https.command(
            "--platform-url=https://api.theirs.example",
            "--platform-oauth-url",
            "https://theirs.example/auth",
        )
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer)[-1] == [
        "--platform-url=https://api.theirs.example",
        "--platform-oauth-url=https://theirs.example/auth",
        "connect",
    ]


@posix
def test_a_word_the_installer_does_not_take_is_refused_by_the_installer(
    over_https: _Deployment,
) -> None:
    computer = over_https.computer
    _release(computer)

    run = over_https.paste(over_https.command("--bogus"))

    assert run.returncode == 1
    assert f'{FAILED} "--bogus" is not an option of this installer.' in run.stderr
    assert not computer.base.exists()


@posix
def test_a_build_from_before_connect_is_given_its_commands_with_the_deployments_addresses(
    over_https: _Deployment,
) -> None:
    """The newest release may be from before `connect`. The commands that
    build has are printed for the deployment that served the command."""
    computer = over_https.computer
    _release(computer, _BEFORE_CONNECT)

    run = over_https.paste(over_https.command())

    assert run.returncode == 1
    assert run.stderr.startswith(f"\n{NOT_CONNECTED} ")
    named = f"--platform-url={BACKEND} --platform-oauth-url={SIGN_IN_PAGES}"
    for command in ("auth", "start", "install"):
        assert f"\n  {computer.link} {named} {command}\n" in run.stderr
    assert HOSTED not in run.stdout + run.stderr


@posix
@pytest.mark.parametrize("status", [78, 1, 130])
def test_the_command_ends_as_the_build_ended(over_https: _Deployment, status: int) -> None:
    computer = over_https.computer
    _release(computer)

    run = over_https.paste(over_https.command(), STAND_IN_CONNECT_STATUS=str(status))

    assert run.returncode == status


@posix
def test_pasted_by_root_the_command_shows_the_warning_once(over_https: _Deployment) -> None:
    """Three programs run one after the other: the command at the
    deployment's root, the installer it fetches, and the build that one
    starts. Somebody who put `sudo` in front of the pasted command reads
    the warning once, from the installer, and the command then does all
    it does for anybody."""
    computer = over_https.computer
    computer.released(
        _archive(computer.folder / "dist", program=_SAYS_WHAT_THE_PROGRAM_SAYS_OF_ROOT)
    )
    run_by_root(computer)

    run = over_https.paste(over_https.command(), SUDO_UID="1000", **the_programs_own_python())

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == WARNED_WITH_SUDO
    assert run.stdout.endswith("\n\nThis computer is connected to AutoGPT.\n")
    assert over_https.asked_of_curl()[:2] == [
        f"{ORIGIN}/install.sh",
        f"{ORIGIN}/local-pc/install.sh",
    ]
    assert list(over_https.temporary.iterdir()) == []


@posix
def test_pasted_through_a_sudo_that_keeps_the_home_folder_nothing_of_theirs_is_written(
    over_https: _Deployment,
) -> None:
    """A Mac's sudo hands the command the home folder of whoever ran it.
    The whole of the pasted command then sets AutoGPT up under root's own
    home, and that person's home folder is as it was: their next run,
    without sudo, starts from where it would have."""
    computer = over_https.computer
    _release(computer)
    (computer.home / ".bashrc").write_text("# theirs\n", encoding="utf-8")
    theirs = _everything_in(computer.home)
    own, as_sudo_hands_it = handed_anothers_home(computer)

    run = over_https.paste(over_https.command(), **as_sudo_hands_it)

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == WARNED_WITH_SUDO
    assert (own / ".local" / "bin" / "autogpt-shim").is_symlink()
    assert _starts(computer) == [
        ["connect", "--help"],
        [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"],
    ]
    assert Path(f"{computer.log}.home").read_text(encoding="utf-8") == f"{own}\n"
    assert _everything_in(computer.home) == theirs
    assert list(over_https.temporary.iterdir()) == []


# ── A computer with no curl ──────────────────────────────────────────────────

# wget for the deployment's installer, which is answered from the file
# $STAND_IN_INSTALLER names and written down like any other call. Any other
# call is the installer's own, for a release's files.
_SERVES_THE_INSTALLER = (
    r"""for url in "$@"; do :; done
if [ "$url" = "ADDRESS" ]; then
    { printf '%s\037' "$@"; printf '\n'; } >> "$STAND_IN_LOG.wget"
    while [ $# -gt 1 ]; do if [ "$1" = -O ]; then to=$2; fi; shift; done
    cat "$STAND_IN_INSTALLER" > "$to"
    exit 0
fi
"""
    + _STAND_IN_WGET
)


def _with_wget_alone(computer: Computer, which: str) -> dict[str, str]:
    """Take curl away, and give the computer that wget, which also answers
    for the installer of OVER_HTTPS's deployment. Returns the settings a
    run on that computer takes."""
    version, usage, not_there, _options = _WGETS[which]
    (computer.stand_ins / "curl").unlink()
    computer.stand_in(
        "wget",
        _SERVES_THE_INSTALLER.replace("ADDRESS", f"{ORIGIN}/local-pc/install.sh")
        .replace("ABOUT_VERSION", version)
        .replace("ABOUT_HELP", usage)
        .replace("NOT_THERE", not_there),
    )
    temporary = computer.folder / "tmp"
    temporary.mkdir()
    return {
        "PATH": _only(computer, *_TO_INSTALL, "sh", "tail"),
        "STAND_IN_INSTALLER": str(INSTALL_SH),
        "TMPDIR": str(temporary),
    }


@posix
def test_with_no_curl_the_command_has_wget_follow_no_redirect(tmp_path: Path) -> None:
    """curl is held to HTTPS past every redirect, or follows none on this
    computer. wget has no such hold, but it can be told to follow no
    redirect at all, and none is needed: the deployment serves the
    installer itself. A redirect could lead to plain HTTP, where what
    arrives is anybody's to change before it is run."""
    computer = Computer(tmp_path)
    settings = _with_wget_alone(computer, "GNU wget")
    _release(computer)

    run = computer.install(SCRIPT=str(OVER_HTTPS), **settings)

    assert run.returncode == 0, run.stdout + run.stderr
    fetched, *for_the_release = _wget_calls(computer)
    assert fetched[:5] == [
        "-q",
        "--max-redirect=0",
        "--connect-timeout=30",
        "--read-timeout=60",
        "--tries=3",
    ]
    assert fetched[5] == "-O" and fetched[-1] == f"{ORIGIN}/local-pc/install.sh"
    # What it fetched was run, and handed the deployment's two addresses.
    assert _starts(computer)[-1] == [
        f"--platform-url={BACKEND}",
        f"--platform-oauth-url={SIGN_IN_PAGES}",
        "connect",
    ]
    # The installer's own downloads, from GitHub, go on as they did: a
    # release's files are held to their checksums, and GitHub's own
    # redirect is how they arrive.
    assert for_the_release and all("--max-redirect=0" not in call for call in for_the_release)
    assert list((tmp_path / "tmp").iterdir()) == []


@posix
@pytest.mark.parametrize("which", ["BusyBox wget", "a wget with no time limit to set"])
def test_a_wget_that_cannot_be_kept_from_following_a_redirect_is_not_used(
    tmp_path: Path, which: str
) -> None:
    """BusyBox's wget follows every redirect and has no option for it. What
    the command fetches it runs, and nothing checks that but its last
    line: so with such a wget and no curl it fetches nothing, and says
    what to install."""
    computer = Computer(tmp_path)
    settings = _with_wget_alone(computer, which)
    _release(computer)

    run = computer.install(SCRIPT=str(OVER_HTTPS), **settings)

    assert (run.returncode, run.stdout) == (1, "")
    assert run.stderr == (
        f"\n{FAILED} this computer has no curl, and the wget it has can't be kept from "
        "following a redirect. Install curl and run the command again.\n"
    )
    # It was asked what it can do, and never for a file.
    assert _wget_calls(computer) == []
    assert not computer.base.exists()
    assert _starts(computer) == []
    assert list((tmp_path / "tmp").iterdir()) == []


# ── A fetch that fails, and a deployment that gives no command ───────────────


@posix
@pytest.mark.parametrize(
    "answered",
    ["nothing", "half of it", "a page that is no installer"],
)
def test_an_installer_that_did_not_arrive_whole_is_not_run(tmp_path: Path, answered: str) -> None:
    """The command ends 1 and says what it could not download. Nothing of
    what arrived is run: no build is looked for and nothing is installed."""
    computer = Computer(tmp_path)
    pages = tmp_path / "pages"
    pages.mkdir()
    shutil.copyfile(OVER_HTTPS, pages / f"{ORIGIN}/install.sh".replace("/", "%"))
    installer = _text(INSTALL_SH)
    arrived = {
        "half of it": installer[: len(installer) // 2],
        "a page that is no installer": "<!doctype html><title>Sign in to AutoGPT</title>\n",
    }
    if answered in arrived:
        (pages / f"{ORIGIN}/local-pc/install.sh".replace("/", "%")).write_text(
            arrived[answered], encoding="ascii"
        )
    releases = proof.stand_in_curl(tmp_path / "releases-curl")
    computer.stand_in("curl", _SERVES_PAGES.split("\n", 1)[1])
    _release(computer)

    run = _Deployment(computer, ORIGIN).paste(
        f"curl -fsSL {ORIGIN}/install.sh | sh",
        STAND_IN_PAGES=str(pages),
        STAND_IN_RELEASES_CURL=str(releases),
    )

    assert run.returncode == 1
    assert run.stderr.endswith(
        f"\n{FAILED} could not download {ORIGIN}/local-pc/install.sh. Check that this computer "
        f"can reach {ORIGIN}, then run the command again.\n"
    )
    assert run.stdout == ""
    assert not computer.base.exists()
    assert not computer.link.exists()
    assert _starts(computer) == []
    # Nothing was asked of GitHub, where the releases are.
    assert not [
        call for call in computer.curl_calls() if call[-1].startswith("https://github.com/")
    ]


@posix
def test_a_deployment_over_plain_http_elsewhere_gives_a_command_that_says_why_not(
    tmp_path: Path,
) -> None:
    """The setup card gives such a deployment no command. Run all the
    same, the address answers with the card's sentence and ends 1."""
    computer = Computer(tmp_path)

    run = computer.install(SCRIPT=str(OVER_PLAIN_HTTP))

    assert (run.returncode, run.stdout) == (1, "")
    assert run.stderr == f"\n{FAILED} {HTTPS_NEEDED}\n"
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    card = next(FRONTEND.glob("src/app/**/LocalExecutorSetup/helpers.ts")).read_text(
        encoding="utf-8"
    )
    assert f'"{HTTPS_NEEDED}"' in card
