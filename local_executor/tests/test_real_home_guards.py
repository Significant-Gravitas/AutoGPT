"""tests/conftest.py keeps the tests from the real home of whoever runs
them, and fails, by its name, a test that leaves that home other than it
found it.

Shown on a suite of its own: a few tests written here, run by a pytest of
their own with this suite's conftest.py, in a home folder that is this
test's. So the "real home" those tests reach, and one of them writes into,
is a throwaway one.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Tests that reach for the account's own home, each in a way that was met.
_A_SUITE = '''
import os
from pathlib import Path

from autogpt_local_executor import install

# As the session has them, before any test.
HOME = os.environ["HOME"]
CONFIG = os.environ["XDG_CONFIG_HOME"]


def test_enables_a_unit_of_real_systemds_and_leaves_the_folder_that_made():
    """What `systemctl --user enable` and then `disable` leave of a unit:
    the link is gone again, and the unit folder made for it is not."""
    wants = Path(CONFIG) / "systemd" / "user" / "default.target.wants"
    wants.mkdir(parents=True)
    wants.rmdir()


def test_a_unit_under_a_home_of_the_tests_own_is_written_under_it(tmp_path):
    """As tests/test_install.py does, and as failed in CI after the test
    above it: XDG_CONFIG_HOME is set for this session, as on GitHub's
    Linux runners, and names the real folder, which is there by now."""
    unit = install.linux_systemd_unit_path(tmp_path)
    assert str(unit).startswith(str(tmp_path)), unit
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\\nExecStart=autogpt-shim start\\n", encoding="utf-8")


def test_sets_a_config_folder_and_does_not_put_it_back():
    os.environ["XDG_CONFIG_HOME"] = "/somewhere/else"


def test_the_next_one_is_not_sent_there(tmp_path):
    assert "XDG_CONFIG_HOME" not in os.environ
    assert str(install.linux_systemd_unit_path(tmp_path)).startswith(str(tmp_path))


def test_sets_the_home_folder_and_does_not_put_it_back():
    os.environ["HOME"] = "/somewhere/else"
    os.environ["USERPROFILE"] = "/somewhere/else"


def test_the_one_after_it_has_the_home_folder_back():
    assert os.environ["HOME"] == HOME


def test_sets_the_home_folder_through_a_fixture_that_puts_it_back(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def test_writes_an_entry_into_the_real_unit_folder():
    units = Path(CONFIG) / "systemd" / "user"
    units.mkdir(parents=True, exist_ok=True)
    (units / "autogpt-shim.service").write_text("[Service]\\n", encoding="utf-8")


def test_enables_an_entry_and_leaves_the_link():
    wants = Path(CONFIG) / "systemd" / "user" / "default.target.wants"
    wants.mkdir(parents=True, exist_ok=True)
    (wants / "autogpt-shim-test-0123456789ab.service").symlink_to("/run/user/0/nowhere")


def test_writes_an_entry_and_removes_it_again():
    """What the guard can't see, and need not."""
    units = Path(CONFIG) / "systemd" / "user"
    entry = units / "autogpt-shim-test-ba9876543210.service"
    entry.write_text("[Service]\\n", encoding="utf-8")
    entry.unlink()


def test_writes_another_programs_file_there():
    """Not an entry of this program's: not this guard's to name."""
    (Path(CONFIG) / "systemd" / "user" / "another-program.service").write_text("", encoding="utf-8")


def test_fails_and_leaves_the_home_folder_changed():
    os.environ["HOME"] = "/somewhere/else"
    raise RuntimeError("the test's own failure")


def test_the_last_one_has_the_home_folder_back_all_the_same():
    assert os.environ["HOME"] == HOME
'''


@pytest.mark.skipif(sys.platform == "win32", reason="the unit folders are macOS's and Linux's")
def test_a_test_that_leaves_the_real_home_other_than_it_found_it_fails_by_name(
    tmp_path: Path,
) -> None:
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    (suite / "tests" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copyfile(ROOT / "tests" / "conftest.py", suite / "tests" / "conftest.py")
    (suite / "tests" / "test_reaches_home.py").write_text(_A_SUITE, encoding="utf-8")
    home = tmp_path / "home"
    config = home / ".config"
    # No unit folder yet, as on a computer that never enabled a unit of
    # its account's: GitHub's runners.
    config.mkdir(parents=True)
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(config),
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rA", "tests"],
        cwd=suite,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    said = run.stdout + run.stderr
    assert run.returncode == 1, said
    named = "tests/test_reaches_home.py::"

    def outcome(test: str) -> list[str]:
        return sorted(
            line.split(" ", 1)[0]
            for line in run.stdout.splitlines()
            if line.split(" - ", 1)[0].endswith(f" {named}{test}")
        )

    # The unit folder a test made in the real config home, and left: what
    # a test of real systemd's did before a fixture took it back.
    assert outcome("test_enables_a_unit_of_real_systemds_and_leaves_the_folder_that_made") == [
        "ERROR",
        "PASSED",
    ]
    assert f"{config / 'systemd' / 'user'} was written" in said
    # A unit a test writes under a home of its own stays under it, with
    # XDG_CONFIG_HOME set for the session and that folder there.
    assert outcome("test_a_unit_under_a_home_of_the_tests_own_is_written_under_it") == ["PASSED"]
    # The config folder is put back by the fixture that took it away, so
    # the next test is not sent elsewhere, and there is nothing to name.
    assert outcome("test_sets_a_config_folder_and_does_not_put_it_back") == ["PASSED"]
    assert outcome("test_the_next_one_is_not_sent_there") == ["PASSED"]
    # The home folder is no fixture's to put back: the test that leaves it
    # changed fails by its name, and the next one has it back.
    assert outcome("test_sets_the_home_folder_and_does_not_put_it_back") == ["ERROR", "PASSED"]
    assert (
        f"{named}test_sets_the_home_folder_and_does_not_put_it_back left the home of whoever "
        "runs the tests other than it found it: HOME was "
    ) in said
    assert "USERPROFILE was " in said
    assert outcome("test_the_one_after_it_has_the_home_folder_back") == ["PASSED"]
    assert outcome("test_sets_the_home_folder_through_a_fixture_that_puts_it_back") == ["PASSED"]
    # An entry of the program's in the real unit folder, and a link that
    # enables one, each fail the test that left it, by the file's path.
    unit = config / "systemd" / "user" / "autogpt-shim.service"
    assert outcome("test_writes_an_entry_into_the_real_unit_folder") == ["ERROR", "PASSED"]
    assert f"{unit} was written" in said
    link = config / "systemd" / "user" / "default.target.wants"
    assert outcome("test_enables_an_entry_and_leaves_the_link") == ["ERROR", "PASSED"]
    assert f"{link / 'autogpt-shim-test-0123456789ab.service'} was written" in said
    # It is left where it is, for whoever runs the tests to look at.
    assert unit.is_file()
    # What it does not name: an entry that was gone again by the test's
    # end, and a file that is not the program's.
    assert outcome("test_writes_an_entry_and_removes_it_again") == ["PASSED"]
    assert outcome("test_writes_another_programs_file_there") == ["PASSED"]
    # A test that failed for a reason of its own keeps that failure, is
    # named for what it left as well, and has the home folder put back.
    assert outcome("test_fails_and_leaves_the_home_folder_changed") == ["ERROR", "FAILED"]
    assert "RuntimeError: the test's own failure" in said
    assert (
        f"{named}test_fails_and_leaves_the_home_folder_changed left the home of whoever "
        "runs the tests other than it found it: HOME was "
    ) in said
    assert outcome("test_the_last_one_has_the_home_folder_back_all_the_same") == ["PASSED"]
    assert "5 errors" in run.stdout and "1 failed" in run.stdout, run.stdout[-600:]


def test_inside_a_test_no_config_folder_of_the_shells_is_named(tmp_path: Path) -> None:
    """Whatever the shell of whoever runs this has set."""
    from autogpt_local_executor import install

    assert "XDG_CONFIG_HOME" not in os.environ
    assert "XDG_STATE_HOME" not in os.environ
    unit = install.linux_systemd_unit_path(tmp_path)
    assert unit == tmp_path / ".config" / "systemd" / "user" / install.SYSTEMD_UNIT_NAME
