"""The setup card's line for a Windows PC, run for real.

Where a deployment is not the hosted AutoGPT, the platform's setup card
gives a person one PowerShell line to run before they open the Windows app:
it puts the deployment's two addresses in the app's settings file
(`windowsSettingsCommand` in the card's helpers.ts). A person may have
written that file themselves, so the line keeps every line of it but the
addresses.

The hosted AutoGPT's card gives the same line with its own two addresses,
folded away, for a PC that was connected to another AutoGPT before: the
settings file there still names the other one, and the app would go on
connecting to it.

The frontend's tests hold the line's text, and store it for one deployment
of each kind in a file. These read those files and run them on Windows, in
Windows PowerShell and in PowerShell 7 where there is one, then read what
they left the way the app does. No frontend test can run PowerShell, and a
line that reads well and writes a file the app can't load would pass all of
them.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from autogpt_local_executor import config
from autogpt_local_executor.config import ShimConfig, load_config

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT.parent / "autogpt_platform" / "frontend"
CARD = next(FRONTEND.glob("src/app/**/LocalExecutorSetup/helpers.ts"), None)
# The line as the card gives it for the deployment below.
STORED = next(
    FRONTEND.glob("src/app/**/LocalExecutorSetup/__tests__/served/windows-settings.ps1"), None
)
BACKEND = "https://api.autogpt.example.com"
SIGN_IN_PAGES = "https://autogpt.example.com/auth"
THE_TWO_ADDRESSES = [
    f'platform_url = "{BACKEND}"',
    f'platform_oauth_url = "{SIGN_IN_PAGES}"',
]
# The line as the hosted AutoGPT's card gives it, and the two addresses the
# app has where no settings file names any.
STORED_FOR_HOSTED = next(
    FRONTEND.glob("src/app/**/LocalExecutorSetup/__tests__/served/windows-settings-hosted.ps1"),
    None,
)
THE_HOSTED_ADDRESSES = [
    f'platform_url = "{config.HOSTED_PLATFORM_URL}"',
    f'platform_oauth_url = "{config.HOSTED_PLATFORM_OAUTH_URL}"',
]

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the line is for a Windows PC")
# Windows PowerShell, which every Windows PC has, and PowerShell 7.
in_each_powershell = pytest.mark.parametrize("shell", ["powershell.exe", "pwsh.exe"])


def _line(stored: Path | None = STORED) -> str:
    assert stored is not None, "the card's tests no longer store the line"
    return stored.read_text(encoding="utf-8").strip()


def _run(
    shell: str, appdata: Path, stored: Path | None = STORED
) -> subprocess.CompletedProcess[bytes]:
    """The line, run by `shell` on a PC whose %APPDATA% is `appdata`."""
    if shutil.which(shell) is None:
        pytest.skip(f"this computer has no {shell}")
    # As -EncodedCommand takes it: the text is the card's, with nothing of
    # it left to a command line's quoting.
    encoded = base64.b64encode(_line(stored).encode("utf-16-le")).decode("ascii")
    return subprocess.run(
        [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        env={**os.environ, "APPDATA": str(appdata)},
        capture_output=True,
        timeout=120,
        check=False,
    )


def _settings_file(appdata: Path) -> Path:
    return appdata / "autogpt-local-executor" / "config.toml"


def _lines(file: Path) -> list[str]:
    return file.read_bytes().decode("utf-8").splitlines()


def _with_no_settings(folder: Path) -> ShimConfig:
    """What the app goes by where no settings file and no variable says
    anything."""
    nothing = folder / "says-nothing.toml"
    nothing.write_bytes(b"")
    return load_config(config_path=nothing, environment=False)


def test_the_stored_line_is_for_the_file_the_app_reads_and_takes_out_its_address_settings() -> None:
    line = _line()

    assert '"$env:APPDATA\\autogpt-local-executor"' in line
    assert '"$folder\\config.toml"' in line
    for address in THE_TWO_ADDRESSES:
        assert f"'{address}'" in line
    # The lines it takes out of a person's file are the settings that say
    # which AutoGPT the app connects to, and no other setting of the app's.
    taken_out = re.search(r"-notmatch '([^']+)'", line)
    assert taken_out is not None
    # TOML takes a name in quotes for the same setting.
    for quote in ("", '"', "'"):
        addresses = {
            name
            for name in ShimConfig.model_fields
            if re.search(taken_out.group(1), f"{quote}{name}{quote} = ")
        }
        assert addresses == {"platform_url", "platform_ws_url", "platform_oauth_url"}


@windows_only
@in_each_powershell
def test_on_a_pc_with_no_settings_file_it_writes_one_the_app_reads(
    tmp_path: Path, shell: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(shell, tmp_path)

    assert run.returncode == 0, run.stderr.decode(errors="replace")
    file = _settings_file(tmp_path)
    assert _lines(file) == THE_TWO_ADDRESSES
    # Where the app looks on a PC with that %APPDATA%.
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert config._default_config_path() == file
    read = load_config(config_path=file, environment=False)
    assert (read.platform_url, read.platform_oauth_url) == (BACKEND, SIGN_IN_PAGES)


@windows_only
@in_each_powershell
def test_it_keeps_a_persons_own_settings_and_takes_the_place_of_the_addresses(
    tmp_path: Path, shell: str
) -> None:
    file = _settings_file(tmp_path)
    file.parent.mkdir(parents=True)
    their_own = [
        "# my settings",
        '# platform_url = "https://commented.example"',
        'machine_id = "my-pc"',
        "enable_shell = false",
        'display_name = "Zoë\'s 机器"',
        "max_concurrent = 7",
    ]
    file.write_bytes(
        "\n".join(
            [
                *their_own[:2],
                '"platform_url" = "https://old.example"',
                '  platform_oauth_url="https://old.example/auth"',
                "'platform_ws_url' = \"wss://old.example/ws\"",
                *their_own[2:],
                "",
            ]
        ).encode("utf-8")
    )

    run = _run(shell, tmp_path)

    assert run.returncode == 0, run.stderr.decode(errors="replace")
    assert [left.name for left in file.parent.iterdir()] == ["config.toml"]
    # The addresses first, then each line of theirs, in their order. The old
    # addresses are gone, the socket's among them: it was the old AutoGPT's.
    assert _lines(file) == [*THE_TWO_ADDRESSES, *their_own]
    read = load_config(config_path=file, environment=False)
    assert (read.platform_url, read.platform_oauth_url) == (BACKEND, SIGN_IN_PAGES)
    assert read.platform_ws_url is None
    assert (read.machine_id, read.enable_shell, read.display_name, read.max_concurrent) == (
        "my-pc",
        False,
        "Zoë's 机器",
        7,
    )


@windows_only
@in_each_powershell
def test_a_file_saved_with_a_byte_order_mark_comes_out_one_the_app_reads(
    tmp_path: Path, shell: str
) -> None:
    """Notepad's "UTF-8 with BOM". The app reads TOML as it is defined,
    which has no such mark."""
    file = _settings_file(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_bytes(b"\xef\xbb\xbf" + 'display_name = "Zoë"\r\n'.encode())

    run = _run(shell, tmp_path)

    assert run.returncode == 0, run.stderr.decode(errors="replace")
    assert not file.read_bytes().startswith(b"\xef\xbb\xbf")
    assert _lines(file) == [*THE_TWO_ADDRESSES, 'display_name = "Zoë"']
    assert load_config(config_path=file, environment=False).display_name == "Zoë"


@windows_only
@in_each_powershell
def test_run_a_second_time_it_changes_nothing(tmp_path: Path, shell: str) -> None:
    file = _settings_file(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_bytes(b'machine_id = "my-pc"\n')
    assert _run(shell, tmp_path).returncode == 0
    once = file.read_bytes()

    again = _run(shell, tmp_path)

    assert again.returncode == 0, again.stderr.decode(errors="replace")
    assert file.read_bytes() == once
    assert _lines(file) == [*THE_TWO_ADDRESSES, 'machine_id = "my-pc"']


@windows_only
@in_each_powershell
def test_settings_it_cannot_write_in_full_leave_the_old_ones(tmp_path: Path, shell: str) -> None:
    """A full disk, say (here, a folder where the new file would go). A file
    cut short could have lost the line that turns commands off."""
    file = _settings_file(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_bytes(b"enable_shell = false\n")
    (file.parent / "config.toml.new").mkdir()

    run = _run(shell, tmp_path)

    assert run.returncode != 0
    assert file.read_bytes() == b"enable_shell = false\n"


@windows_only
@in_each_powershell
def test_a_settings_file_it_cannot_read_is_not_written_over(tmp_path: Path, shell: str) -> None:
    """Whatever stops the read (here, a folder of the file's name), the
    line ends there: it does not go on to write the two addresses over
    settings it never read."""
    file = _settings_file(tmp_path)
    file.mkdir(parents=True)

    run = _run(shell, tmp_path)

    assert run.returncode != 0
    assert file.is_dir()
    assert list(file.iterdir()) == []


# ── On the hosted AutoGPT ────────────────────────────────────────────────────


def test_the_cards_hosted_addresses_are_the_ones_the_app_has_by_itself() -> None:
    """The card shows the line open, as a step before the download, where a
    deployment is not at these two addresses, and folded away where it is.
    They are written in the card's helpers.ts and in config.py, and nothing
    else keeps the two the same."""
    assert CARD is not None, "the card's helpers.ts is gone"
    said = dict(
        re.findall(
            r'^const (HOSTED_PLATFORM_URL|HOSTED_OAUTH_URL) = "([^"]+)";$',
            CARD.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )

    assert said == {
        "HOSTED_PLATFORM_URL": config.HOSTED_PLATFORM_URL,
        "HOSTED_OAUTH_URL": config.HOSTED_PLATFORM_OAUTH_URL,
    }


def test_the_hosted_line_is_the_other_one_with_the_addresses_the_app_has_by_itself() -> None:
    """One function of the card's writes both, so what the runs above find
    of one is so of the other, but for the addresses."""
    with_the_hosted_addresses = _line().replace(BACKEND, config.HOSTED_PLATFORM_URL)
    with_the_hosted_addresses = with_the_hosted_addresses.replace(
        SIGN_IN_PAGES, config.HOSTED_PLATFORM_OAUTH_URL
    )

    assert _line(STORED_FOR_HOSTED) == with_the_hosted_addresses


@windows_only
@in_each_powershell
def test_the_hosted_line_points_a_pc_that_names_another_autogpt_back_at_the_hosted_one(
    tmp_path: Path, shell: str
) -> None:
    """The PC the line is on the card for: its settings file was written for
    another AutoGPT, by that one's card or by hand."""
    file = _settings_file(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_bytes(
        "\n".join(
            [
                *THE_TWO_ADDRESSES,
                'platform_ws_url = "wss://api.autogpt.example.com/ws/local-executor"',
                "enable_computer_use = false",
                "",
            ]
        ).encode("utf-8")
    )
    before = load_config(config_path=file, environment=False)
    assert (before.platform_url, before.derived_oauth_url) == (BACKEND, SIGN_IN_PAGES)

    run = _run(shell, tmp_path, STORED_FOR_HOSTED)

    assert run.returncode == 0, run.stderr.decode(errors="replace")
    # Nothing of the other AutoGPT is left, its socket's address neither,
    # and what the person turned off is still off.
    assert _lines(file) == [*THE_HOSTED_ADDRESSES, "enable_computer_use = false"]
    read = load_config(config_path=file, environment=False)
    assert (read.platform_url, read.derived_oauth_url, read.platform_ws_url) == (
        config.HOSTED_PLATFORM_URL,
        config.HOSTED_PLATFORM_OAUTH_URL,
        None,
    )
    assert read.derived_ws_url == _with_no_settings(tmp_path).derived_ws_url
    assert read.enable_computer_use is False


@windows_only
@in_each_powershell
def test_the_hosted_line_keeps_a_file_of_other_settings(tmp_path: Path, shell: str) -> None:
    """A PC that was never pointed anywhere else, whose owner pressed the
    line all the same: the settings they wrote are all still there."""
    file = _settings_file(tmp_path)
    file.parent.mkdir(parents=True)
    their_own = [
        "# my settings",
        'machine_id = "my-pc"',
        "enable_shell = false",
        'display_name = "Zoë\'s 机器"',
    ]
    file.write_bytes("\n".join([*their_own, ""]).encode("utf-8"))

    run = _run(shell, tmp_path, STORED_FOR_HOSTED)

    assert run.returncode == 0, run.stderr.decode(errors="replace")
    assert _lines(file) == [*THE_HOSTED_ADDRESSES, *their_own]
    read = load_config(config_path=file, environment=False)
    assert (read.platform_url, read.derived_oauth_url) == (
        config.HOSTED_PLATFORM_URL,
        config.HOSTED_PLATFORM_OAUTH_URL,
    )
    assert (read.machine_id, read.enable_shell, read.display_name) == (
        "my-pc",
        False,
        "Zoë's 机器",
    )


@windows_only
@in_each_powershell
def test_on_a_pc_with_no_settings_file_the_hosted_line_changes_which_autogpt_for_nobody(
    tmp_path: Path, shell: str
) -> None:
    """It writes down the two addresses the app has with no file at all, so
    a sign-in made before the line was run is still this PC's."""
    by_itself = _with_no_settings(tmp_path)

    run = _run(shell, tmp_path, STORED_FOR_HOSTED)

    assert run.returncode == 0, run.stderr.decode(errors="replace")
    file = _settings_file(tmp_path)
    assert _lines(file) == THE_HOSTED_ADDRESSES
    read = load_config(config_path=file, environment=False)
    assert (read.platform_url, read.derived_oauth_url, read.derived_ws_url) == (
        by_itself.platform_url,
        by_itself.derived_oauth_url,
        by_itself.derived_ws_url,
    )
