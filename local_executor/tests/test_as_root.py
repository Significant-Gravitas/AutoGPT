"""A run as root goes by root's own home (autogpt_local_executor/as_root.py).

sudo can hand a command the home folder of whoever ran it: a Mac's does,
and `sudo -E` does anywhere. Run so, the program was root's in that
person's own folders, and their next run, without sudo, failed on them. So
a run as root goes by none of another account's folders.

No test here is root's, and none needs to be: each stands in for root, for
whose a folder is and for where root's own home is. tests/conftest.py makes
every other test an ordinary account's, whoever runs the suite.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

from autogpt_local_executor import as_root

# Before tests/conftest.py puts stand-ins in their place for every test.
_REAL_EFFECTIVE_USER = as_root.effective_user
_REAL_OWNER_OF = as_root._owner_of
_REAL_ROOTS_OWN_HOME = as_root._roots_own_home
_REAL_DEFAULT_KEYCHAIN_STATUS = as_root._default_keychain_status

posix = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such accounts")


class Computer:
    """A computer root runs the program on: the home folder of the person
    who ran sudo, and root's own."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.theirs = folder / "home" / "them"
        self.own = folder / "roots-own-home"
        self.theirs.mkdir(parents=True)
        self.own.mkdir()
        self.asked_for_roots_home = 0
        monkeypatch.setattr(as_root, "effective_user", lambda: 0)
        monkeypatch.setattr(as_root, "_owner_of", self._owner_of)
        monkeypatch.setattr(as_root, "_roots_own_home", self._roots_own_home)

    def _owner_of(self, folder: str) -> int:
        """Theirs, and everything in it, is account 1000's. All else is root's."""
        asked = Path(os.path.abspath(folder))
        return 1000 if asked == self.theirs or self.theirs in asked.parents else 0

    def _roots_own_home(self) -> str:
        self.asked_for_roots_home += 1
        return str(self.own)


@pytest.fixture
def computer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Computer:
    return Computer(tmp_path, monkeypatch)


def test_root_handed_anothers_home_goes_by_its_own(computer: Computer) -> None:
    environ = {"HOME": str(computer.theirs), "SUDO_UID": "1000", "PATH": "/usr/bin"}

    as_root.go_by_roots_own(environ)

    assert environ == {"HOME": str(computer.own), "SUDO_UID": "1000", "PATH": "/usr/bin"}


@pytest.mark.parametrize("name", as_root.FOLDERS)
@pytest.mark.parametrize("there", [True, False], ids=["there", "not there yet"])
@pytest.mark.parametrize("home_is", ["theirs", "roots own"])
def test_root_goes_by_no_folder_of_anothers_that_the_environment_names(
    computer: Computer, name: str, there: bool, home_is: str
) -> None:
    """Each is left to its default, which is under the home folder: the
    folder that is there, and one that would be made inside another
    account's. Whether the home folder itself was that account's makes no
    difference, since sudo can hand over either without the other (the
    home folder reset, and these kept)."""
    named = computer.theirs / ".local" / "named"
    if there:
        named.mkdir(parents=True)
    home = computer.theirs if home_is == "theirs" else computer.own
    environ = {"HOME": str(home), name: str(named)}

    as_root.go_by_roots_own(environ)

    assert environ == {"HOME": str(computer.own)}


def test_the_folders_are_every_one_the_program_reads_from_its_environment() -> None:
    """A folder the program came to read from a variable of that kind,
    and did not ask about, would be written into as root. The program
    reads two of them itself today. The rest are for what it loads and
    starts, which read the whole family."""
    package = Path(as_root.__file__).parent
    read: set[str] = set()
    for source in package.rglob("*.py"):
        if source.name != "as_root.py":
            read |= set(re.findall(r"XDG_[A-Z]+_(?:HOME|DIR)", source.read_text(encoding="utf-8")))

    assert read == {"XDG_CONFIG_HOME", "XDG_STATE_HOME"}
    assert read <= set(as_root.FOLDERS)
    assert set(as_root.FOLDERS) == {
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
    }


def test_the_address_of_the_sessions_message_bus_is_left_as_it_is(computer: Computer) -> None:
    """`sudo -E` keeps it with the rest. Another account's bus turns root
    away by itself (seen on Debian 13: no keychain could be reached, and
    systemd's manager could not be asked), so nothing is made of it here."""
    bus = f"unix:path={computer.theirs}/run/bus"
    environ = {"HOME": str(computer.theirs), "DBUS_SESSION_BUS_ADDRESS": bus}

    as_root.go_by_roots_own(environ)

    assert environ == {"HOME": str(computer.own), "DBUS_SESSION_BUS_ADDRESS": bus}


def test_a_folder_root_owns_is_left_as_it_is(computer: Computer) -> None:
    """A root login's own home, or folders root was given on purpose: each
    is root's, wherever it is and whatever the account database says
    root's home is, which is not even asked."""
    given = computer.own.parent / "given-to-root"
    environ = {
        "HOME": str(given / "home"),
        "XDG_CONFIG_HOME": str(given / "config"),
        "XDG_RUNTIME_DIR": "/run/user/0",
    }
    before = dict(environ)

    as_root.go_by_roots_own(environ)

    assert environ == before
    assert computer.asked_for_roots_home == 0


@pytest.mark.parametrize("account", [1000, 1, None], ids=["ordinary", "a service's", "Windows"])
def test_an_account_that_is_not_root_is_left_everything_it_was_handed(
    computer: Computer, monkeypatch: pytest.MonkeyPatch, account: int | None
) -> None:
    """`sudo -u somebody`, a container's account with a home folder that
    is another's, and Windows, which has no such account at all: none is
    root, and none can write where it is not let."""
    monkeypatch.setattr(as_root, "effective_user", lambda: account)
    environ = {
        "HOME": str(computer.theirs),
        "XDG_CONFIG_HOME": str(computer.theirs / ".config"),
        "XDG_RUNTIME_DIR": str(computer.theirs / "run"),
    }
    before = dict(environ)

    as_root.go_by_roots_own(environ)

    assert environ == before
    assert computer.asked_for_roots_home == 0


def test_where_roots_own_home_is_not_known_the_home_folder_is_left(
    computer: Computer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No account database to ask, or no such account in it: there is no
    better folder to go by."""
    monkeypatch.setattr(as_root, "_roots_own_home", lambda: None)
    environ = {"HOME": str(computer.theirs)}

    as_root.go_by_roots_own(environ)

    assert environ == {"HOME": str(computer.theirs)}


def test_a_folder_nothing_can_be_learned_of_belongs_to_nobody_else(
    computer: Computer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(as_root, "_owner_of", lambda folder: None)
    environ = {"HOME": str(computer.theirs), "XDG_CONFIG_HOME": str(computer.theirs / "c")}
    before = dict(environ)

    as_root.go_by_roots_own(environ)

    assert environ == before


def test_with_no_home_folder_named_none_is_made_up(computer: Computer) -> None:
    """The program then asks the account database itself, which is root's."""
    environ: dict[str, str] = {"XDG_CONFIG_HOME": ""}

    as_root.go_by_roots_own(environ)

    assert environ == {"XDG_CONFIG_HOME": ""}


# ── What the stand-ins stand in for ──────────────────────────────────────────


@posix
def test_whose_a_folder_is_is_asked_of_the_folder_or_of_where_it_would_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system's own word. A folder that is not there yet is asked of
    the nearest one above it that is, since that is whose folder it would
    be made in. A link is asked of the folder it leads to."""
    owners = {str(tmp_path): 1000, str(tmp_path / "there"): 501}
    (tmp_path / "there").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "there")
    asked: list[str] = []
    real_stat = os.stat

    def stat(path: object, **how: object) -> os.stat_result:
        asked.append(str(path))
        found = list(real_stat(path, **how))  # type: ignore[arg-type]
        # A link is followed before the owner is read.
        found[4] = owners.get(os.path.realpath(str(path)), 0)
        return os.stat_result(found)

    monkeypatch.setattr(os, "stat", stat)

    assert _REAL_OWNER_OF(str(tmp_path / "there")) == 501
    assert _REAL_OWNER_OF(str(tmp_path / "link")) == 501
    asked.clear()
    assert _REAL_OWNER_OF(str(tmp_path / "there" / "not" / "yet")) == 501
    assert asked == [
        str(tmp_path / "there" / "not" / "yet"),
        str(tmp_path / "there" / "not"),
        str(tmp_path / "there"),
    ]
    assert _REAL_OWNER_OF(str(tmp_path / "nor" / "this")) == 1000


@posix
def test_a_folder_that_cannot_be_asked_about_has_no_known_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(path: object, **how: object) -> os.stat_result:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(os, "stat", refused)

    assert _REAL_OWNER_OF(str(tmp_path / "anything")) is None


@posix
def test_this_accounts_own_folder_is_this_accounts() -> None:
    """With nothing stood in: the real answer for a real folder."""
    assert _REAL_OWNER_OF(str(Path(__file__).parent)) == os.stat(Path(__file__).parent).st_uid


def test_roots_own_home_is_the_account_databases_word_whatever_home_says(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    if sys.platform == "win32":
        assert _REAL_ROOTS_OWN_HOME() is None
        return
    import pwd

    assert _REAL_ROOTS_OWN_HOME() == pwd.getpwuid(0).pw_dir
    assert _REAL_ROOTS_OWN_HOME() != str(tmp_path)
    assert Path(pwd.getpwuid(0).pw_dir).is_absolute()


@posix
def test_a_computer_with_no_account_numbered_0_has_no_such_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pwd

    def nobody(uid: int) -> object:
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.setattr(pwd, "getpwuid", nobody)

    assert _REAL_ROOTS_OWN_HOME() is None


def test_the_account_a_run_acts_as_is_the_systems_own_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Root is the account the system says the run acts as, which is what
    decides what a chat's commands can do. Where the system has no such
    ID (Windows) there is none, and so nothing here applies."""
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    assert _REAL_EFFECTIVE_USER() == 0
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    assert _REAL_EFFECTIVE_USER() == 1000
    monkeypatch.delattr(os, "geteuid")
    assert _REAL_EFFECTIVE_USER() is None


# ── A Mac, where root has no keychain of its own ─────────────────────────────


@pytest.mark.parametrize(
    ("platform", "account", "macos_says", "has_none"),
    [
        ("darwin", 0, -25307, True),
        # Root with a keychain somebody made for it.
        ("darwin", 0, 0, False),
        # Another answer of macOS's is no word on this.
        ("darwin", 0, -25308, False),
        ("darwin", 0, None, False),
        # An ordinary account is not asked about: macOS shows its own
        # dialog there, on that account's own screen.
        ("darwin", 501, -25307, False),
        ("linux", 0, -25307, False),
        ("wsl2", 0, -25307, False),
        ("windows", None, -25307, False),
    ],
)
def test_only_root_on_a_mac_with_no_default_keychain_has_none(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    account: int | None,
    macos_says: int | None,
    has_none: bool,
) -> None:
    monkeypatch.setattr(as_root, "effective_user", lambda: account)
    monkeypatch.setattr(as_root, "_default_keychain_status", lambda: macos_says)

    assert as_root.has_no_keychain_on_a_mac(platform) is has_none


def test_macos_is_asked_only_where_the_answer_matters(monkeypatch: pytest.MonkeyPatch) -> None:
    def asked() -> int:
        raise AssertionError("macOS was asked for a keychain")

    monkeypatch.setattr(as_root, "_default_keychain_status", asked)

    monkeypatch.setattr(as_root, "effective_user", lambda: 501)
    assert as_root.has_no_keychain_on_a_mac("darwin") is False
    monkeypatch.setattr(as_root, "effective_user", lambda: 0)
    assert as_root.has_no_keychain_on_a_mac("linux") is False


def test_what_macos_says_of_the_default_keychain_is_its_own_word() -> None:
    """With nothing stood in. A Mac answers with a status, which is 0 for
    the account that runs the tests there, and a computer that is no Mac
    has nobody to ask."""
    said = _REAL_DEFAULT_KEYCHAIN_STATUS()

    if sys.platform == "darwin":
        assert isinstance(said, int)
    else:
        assert said is None
