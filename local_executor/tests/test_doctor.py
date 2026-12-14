"""Tests for `autogpt-shim doctor` and the daemon's computer-use preflight."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from autogpt_local_executor import doctor, local_state
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import DaemonPreflightError
from tests.cua_fakes import FAKE, fake_bridge, fake_log

__all__ = ["fake_log"]  # a fixture, used by name


def _config(tmp_path: Path, **overrides) -> ShimConfig:
    return ShimConfig(
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "_audit.log",
        platform_url="http://localhost:9999",
        machine_id="test-machine",
        **overrides,
    )


def test_doctor_returns_zero_when_computer_use_is_turned_off(tmp_path: Path, capsys) -> None:
    config = _config(tmp_path, enable_computer_use=False)

    assert doctor.run_doctor(config) == 0
    assert "turned off in config" in capsys.readouterr().out


def test_doctor_warns_and_passes_where_computer_use_is_on_by_default_and_cant_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Computer use is on unless something turns it off, so a computer
    with no driver, or no desktop, has it on without anybody having asked.
    The daemon connects there, for files and commands, and doctor failed
    such a computer for a thing it was never asked to have. It says what
    keeps computer use from working, as a warning, and passes."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setattr(doctor, "find_driver_binary", lambda _path=None: None)

    assert doctor.run_doctor(_config(tmp_path)) == 0

    report = _report(capsys.readouterr().out)
    marker, detail = report["cua-driver"]
    assert marker == "WARN" and "pipx inject --force autogpt-local-executor" in detail
    marker, detail = report["computer_use"]
    assert marker == "INFO"
    assert "on by default, and not working here" in detail
    assert "still connects, for files and commands" in detail
    assert "enable_computer_use = false" in detail


def test_doctor_still_fails_where_computer_use_was_asked_for_and_cant_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """`enable_computer_use = true` in the settings says this computer is
    meant to have it: what keeps it from working fails doctor, as before."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setattr(doctor, "find_driver_binary", lambda _path=None: None)

    assert doctor.run_doctor(_config(tmp_path, enable_computer_use=True)) == doctor.EX_CONFIG

    report = _report(capsys.readouterr().out)
    assert report["cua-driver"][0] == "FAIL" and "computer_use" not in report


def test_doctor_says_nothing_more_where_computer_use_is_on_by_default_and_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    working = [doctor.CheckResult("OK", "cua-driver", "0.38.0 at /somewhere")]
    monkeypatch.setattr(doctor, "_check_computer_use", lambda _config, _plat: list(working))

    assert doctor.run_doctor(_config(tmp_path)) == 0

    report = _report(capsys.readouterr().out)
    assert report["cua-driver"][0] == "OK" and "computer_use" not in report


def test_control_doctor_checks_browser_without_creating_legacy_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_root = tmp_path / "must-not-be-created"
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    config = _config(tmp_path, session_id=None)
    config.allowed_root = missing_root

    assert doctor.run_doctor(config) == 0
    assert not missing_root.exists()


# ── Computer use ─────────────────────────────────────────────────────────


def _driver_report(version: str = "0.38.0", probes: list[dict] | None = None) -> str:
    return json.dumps(
        {
            "build": {"version": version},
            "ok": True,
            "probes": probes
            if probes is not None
            else [
                {"label": "binary", "message": f"cua-driver {version}", "status": "ok"},
                {"label": "AT-SPI", "message": "org.a11y.Bus reachable", "status": "ok"},
            ],
        }
    )


class _Commands(list):
    """The cua-driver commands doctor ran, and the report `doctor --json`
    answers with."""

    def __init__(self) -> None:
        super().__init__()
        self.state: dict[str, Any] = {
            "report": _driver_report(),
            "version": "cua-driver 0.38.0\n",
            # What `--version` exits with, and what running it raises.
            "version_exit": 0,
            "version_fails": None,
        }


@pytest.fixture
def driver_commands(monkeypatch: pytest.MonkeyPatch) -> _Commands:
    ran = _Commands()

    def run(argv, **kwargs):
        ran.append(list(argv[1:]))
        if argv[1:] in (["doctor", "--json"], ["--version"]):
            ran.state["env"] = kwargs.get("env")
        stdout, exit_code = "", 0
        if argv[1:] == ["doctor", "--json"]:
            stdout = ran.state["report"]
        elif argv[1:] == ["--version"]:
            if ran.state["version_fails"] is not None:
                raise ran.state["version_fails"]
            stdout, exit_code = ran.state["version"], ran.state["version_exit"]
        return subprocess.CompletedProcess(argv, exit_code, stdout, "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    return ran


@pytest.fixture
def a_fake_driver(monkeypatch: pytest.MonkeyPatch, fake_log: Path):
    """doctor's driver probes run the fake, as if on `platform`, in a
    desktop session."""
    monkeypatch.setenv("DISPLAY", ":0")
    settings: dict[str, Any] = {"platform": "linux"}

    def bridge(*, tools, binary):
        return fake_bridge(platform=settings["platform"])

    monkeypatch.setattr(doctor, "CuaDriverBridge", bridge)
    return settings


def _report(out: str) -> dict[str, tuple[str, str]]:
    """doctor's output as {label: (marker, detail)}."""
    lines = {}
    for line in out.splitlines():
        match = re.match(r"\[(\w+)\s*\] (.+?)\s{2,}(.*)$", line)
        if match:
            lines[match.group(2)] = (match.group(1), match.group(3))
    return lines


def _with_driver(tmp_path: Path, plat: str = "linux", **overrides) -> ShimConfig:
    return _config(tmp_path, enable_computer_use=True, cua_driver_path=str(FAKE), **overrides)


def test_doctor_prints_what_stdout_cannot_encode_as_escapes(monkeypatch) -> None:
    """A Windows console code page such as CP437 has no em dash, which the
    UAC lines carry, nor most characters a path or a driver message can
    hold: doctor raised UnicodeEncodeError before it reported anything."""
    import io
    import sys

    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="cp437", errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)

    doctor._print_checks(
        [
            doctor.CheckResult("INFO", "UAC", "not elevated — can't drive admin windows"),
            doctor.CheckResult("OK", "folder_browser", "C:\\Users\\Jürgen\\文档"),
        ]
    )
    stdout.flush()

    out = raw.getvalue().decode("cp437")
    assert r"not elevated \u2014 can't drive admin windows" in out
    assert r"C:\Users\Jürgen\\u6587\u6863" in out


def test_doctor_fails_without_cua_driver(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setattr(doctor, "find_driver_binary", lambda _path=None: None)

    assert doctor.run_doctor(_config(tmp_path, enable_computer_use=True)) == doctor.EX_CONFIG
    assert "pipx inject --force autogpt-local-executor" in capsys.readouterr().out


def test_the_install_hint_takes_double_quotes(tmp_path, monkeypatch, capsys) -> None:
    """cmd.exe splits single-quoted text at its spaces. What the hint does,
    and why it no longer reinstalls, is in tests/test_install_hint.py."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setattr(doctor, "find_driver_binary", lambda _path=None: None)

    doctor.run_doctor(_config(tmp_path, enable_computer_use=True))

    out = capsys.readouterr().out
    assert 'pipx inject --force autogpt-local-executor "cua-driver==' in out
    assert "'" not in doctor.COMPUTER_USE_INSTALL


def test_computer_use_md_gives_the_install_command_the_shim_does() -> None:
    from autogpt_local_executor.computer_use.driver import COMPUTER_USE_INSTALL

    docs = Path(__file__).parents[1] / "docs" / "COMPUTER_USE.md"
    assert COMPUTER_USE_INSTALL in docs.read_text(encoding="utf-8")


def test_doctor_runs_the_drivers_own_probes_and_starts_it(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    driver_commands.state["report"] = _driver_report(
        probes=[
            {"label": "binary", "message": "cua-driver 0.38.0", "status": "ok"},
            {
                "label": "display server",
                "message": "neither DISPLAY nor WAYLAND_DISPLAY set",
                "detail": "run from a desktop session",
                "status": "warn",
            },
            {"label": "AT-SPI", "message": "org.a11y.Bus reachable", "status": "ok"},
        ]
    )

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == 0
    assert driver_commands[0] == ["doctor", "--json"]
    assert lines["cua-driver display server"] == (
        "WARN",
        "neither DISPLAY nor WAYLAND_DISPLAY set (run from a desktop session)",
    )
    assert lines["cua-driver AT-SPI"] == ("OK", "org.a11y.Bus reachable")
    assert "cua-driver binary" not in lines
    assert lines["cua-driver start"] == ("OK", "0.38.0, 38 tools offered")
    assert lines["display"] == ("OK", "1920x1080 (scale 1)")


def test_the_drivers_own_doctor_runs_with_the_shims_folder(
    tmp_path, monkeypatch, driver_commands, a_fake_driver
) -> None:
    """cua-driver's `doctor` reports on its telemetry, and to do that it
    moves an older install's identity into the telemetry folder, under a
    lock file it makes there. Run with no folder of the shim's, that was
    the folder of a cua-driver the person installed themselves."""
    from autogpt_local_executor.computer_use import driver

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setenv("CUA_DRIVER_TELEMETRY_HOME", "/home/me/.cua-driver")

    doctor.run_doctor(_with_driver(tmp_path))

    assert driver_commands[0] == ["doctor", "--json"]
    env = driver_commands.state["env"]
    assert {name: env[name] for name in driver.DRIVER_STATE_SETTINGS} == (
        driver.driver_state_settings()
    )
    assert env["CUA_DRIVER_TELEMETRY_HOME"] == str(driver.driver_state_folder())
    assert env["DO_NOT_TRACK"] == "1"


@pytest.mark.parametrize(
    "env", [{}, {"WAYLAND_DISPLAY": "wayland-0"}], ids=["no-display", "wayland-only"]
)
def test_doctor_fails_on_linux_without_a_display_the_driver_can_drive(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver, env
) -> None:
    """The daemon leaves computer_use out of HELLO without a display
    cua-driver can drive, but doctor took the driver's own warning about it
    and exited 0."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "CUA_DRIVER_RS_ENABLE_WAYLAND"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert lines["display"][0] == "FAIL"
    assert lines["display"][1] == doctor.platform_info.linux_display_problem()


def test_doctor_fails_on_a_driver_probe_error(
    tmp_path, monkeypatch, driver_commands, a_fake_driver
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    driver_commands.state["report"] = _driver_report(
        probes=[{"label": "AT-SPI", "message": "no session bus", "status": "error"}]
    )

    assert doctor.run_doctor(_with_driver(tmp_path)) == doctor.EX_CONFIG


def test_doctor_fails_on_another_driver_version(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    driver_commands.state["report"] = _driver_report(version="0.40.1")

    assert doctor.run_doctor(_with_driver(tmp_path)) == doctor.EX_CONFIG
    assert "0.40.1" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="POSIX execute bit")
def test_doctor_runs_a_driver_installed_without_its_execute_bit(tmp_path) -> None:
    """pip can install the wheel's binary without its execute bit. The daemon
    sets it before starting the driver; doctor ran the binary first and
    reported Permission denied."""
    binary = tmp_path / "cua-driver"
    binary.write_text(f"#!/bin/sh\necho '{_driver_report(probes=[])}'\n", encoding="utf-8")
    binary.chmod(0o644)

    [check] = doctor._driver_doctor(binary)

    assert (check.marker, check.label) == ("OK", "cua-driver")


@pytest.mark.parametrize(
    "report",
    [
        "[]",
        "null",
        '"0.38.0"',
        '{"build": "0.38.0", "probes": []}',
        '{"build": {"version": "0.38.0"}, "probes": {"label": "AT-SPI"}}',
        '{"build": {"version": "0.38.0"}, "probes": ["AT-SPI"]}',
    ],
    ids=["array", "null", "string", "build-a-string", "probes-an-object", "probe-a-string"],
)
def test_doctor_fails_on_a_driver_report_it_cannot_read(
    tmp_path, driver_commands, report: str
) -> None:
    """JSON that isn't shaped like the report (an array, or a build or probe
    that isn't an object) ended doctor in an AttributeError."""
    driver_commands.state["report"] = report

    checks = doctor._driver_doctor(FAKE)

    assert any(check.marker == "FAIL" and check.blocking for check in checks)


def test_doctor_reads_the_driver_report_as_utf8(monkeypatch) -> None:
    """cua-driver prints its report in UTF-8, and on Windows `text=True`
    decodes with the ANSI code page: a path naming C:\\Users\\Álvaro
    (UTF-8 0xC3 0x81, and 0x81 isn't cp1252) failed doctor."""
    report = json.dumps(
        {
            "build": {"version": "0.38.0"},
            "probes": [
                {"label": "AT-SPI", "status": "ok", "message": "C:\\Users\\Álvaro reachable"}
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    def run(argv, **kwargs):
        # Windows: without an encoding, text=True reads the ANSI code page.
        decoded = report.decode(
            kwargs.get("encoding") or "cp1252", kwargs.get("errors") or "strict"
        )
        return subprocess.CompletedProcess(argv, 0, decoded, "")

    monkeypatch.setattr(doctor.subprocess, "run", run)

    checks = {check.label: check for check in doctor._driver_doctor(FAKE)}

    assert checks["cua-driver AT-SPI"].marker == "OK"
    assert "Álvaro" in checks["cua-driver AT-SPI"].detail


def test_doctor_keeps_the_probes_it_can_read(tmp_path, driver_commands) -> None:
    driver_commands.state["report"] = json.dumps(
        {
            "build": {"version": "0.38.0"},
            "probes": ["AT-SPI", {"label": "AT-SPI", "message": "reachable", "status": "ok"}],
        }
    )

    checks = {check.label: check.marker for check in doctor._driver_doctor(FAKE)}

    assert checks["cua-driver AT-SPI"] == "OK"
    assert checks["cua-driver probes"] == "FAIL"


def test_the_drivers_own_doctor_is_not_run_on_macos(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    """On macOS cua-driver's `doctor` unloads and deletes the updater of an
    older cua-driver install, which may be one the person installed
    themselves. The shim's doctor ran it on every OS."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    monkeypatch.setattr(doctor, "_request_macos_grants", lambda _missing: None)

    doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert ["doctor", "--json"] not in driver_commands
    # It is asked its version, which changes nothing.
    assert driver_commands[0] == ["--version"]
    assert lines["cua-driver"][0] == "OK"
    assert lines["cua-driver"][1].startswith("0.38.0 at ")
    assert lines["cua-driver probes"][0] == "INFO"
    assert "is not run on macOS" in lines["cua-driver probes"][1]
    # And it is still started and asked what it can see.
    assert lines["cua-driver start"] == ("OK", "0.38.0, 38 tools offered")


def test_a_driver_of_another_version_fails_doctor_on_macos(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    driver_commands.state["version"] = "cua-driver 0.39.1\n"

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert lines["cua-driver"][0] == "FAIL"
    assert "0.39.1" in lines["cua-driver"][1]
    assert "cua-driver start" not in lines


@pytest.mark.parametrize(
    "failure",
    [
        OSError("Bad CPU type in executable"),
        subprocess.TimeoutExpired(["cua-driver", "--version"], 60),
    ],
    ids=["cannot-run", "no-answer"],
)
def test_a_driver_that_cannot_say_its_version_fails_doctor_on_macos(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver, failure
) -> None:
    """On macOS its version is all doctor asks the driver before starting
    it. One that can't be run, or doesn't answer, is not started."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    driver_commands.state["version_fails"] = failure

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert driver_commands == [["--version"]]
    assert lines["cua-driver"][0] == "FAIL"
    assert "--version` failed" in lines["cua-driver"][1]
    assert "cua-driver start" not in lines


def test_a_driver_whose_version_command_fails_is_not_started_on_macos(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    """What a command that failed printed is not taken for a version."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    driver_commands.state["version_exit"] = 1

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert lines["cua-driver"][0] == "FAIL"
    assert "an unknown version" in lines["cua-driver"][1]
    assert "cua-driver start" not in lines


@pytest.mark.parametrize(
    "printed",
    [
        "cua-driver 0.38.0 (3f2a91c 2026-11-20)\n",
        "cua-driver 0.38.0\nupdate check: off\n",
        "0.38.0\n",
        "cua-driver (0.38.0), direct runtime\n",
        "cua-driver v0.38.0.\n",
        "cua-driver-2 0.38.0\n",
    ],
    ids=[
        "a-build-after-it",
        "a-line-after-it",
        "the-version-alone",
        "in-brackets",
        "a-v-and-a-full-stop",
        "a-number-in-its-name",
    ],
)
def test_the_drivers_version_is_found_with_more_printed_after_it(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver, printed: str
) -> None:
    """The version is the first thing written as one, whatever the driver
    printed after it or put around it."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    monkeypatch.setattr(doctor, "_request_macos_grants", lambda _missing: None)
    driver_commands.state["version"] = printed

    doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert lines["cua-driver"][0] == "OK"
    assert lines["cua-driver"][1].startswith("0.38.0 at ")
    assert lines["cua-driver start"] == ("OK", "0.38.0, 38 tools offered")


@pytest.mark.parametrize(
    "printed",
    ["cua-driver 0.41.2 (9c1d07e)\n", "cua-driver 0.41.2, as 0.38.0 was\n"],
    ids=["a-build-after-it", "the-shims-release-named-after-it"],
)
def test_a_driver_of_another_version_is_named_with_more_printed_after_it(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver, printed: str
) -> None:
    """Only the driver's own version is held to the release the shim works
    with, and not one that the rest of the line names."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    driver_commands.state["version"] = printed

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert lines["cua-driver"][0] == "FAIL"
    assert " is 0.41.2; " in lines["cua-driver"][1]
    assert "cua-driver start" not in lines


def test_the_drivers_version_is_asked_with_the_shims_folder(
    tmp_path, monkeypatch, driver_commands, a_fake_driver
) -> None:
    """Asked its version, the driver is given the shim's folders as it is
    for every other run, and none the person set for their own."""
    from autogpt_local_executor.computer_use import driver

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    monkeypatch.setattr(doctor, "_request_macos_grants", lambda _missing: None)
    monkeypatch.setenv("CUA_DRIVER_RS_HOME", "/Users/me/.cua-driver")

    doctor.run_doctor(_with_driver(tmp_path))

    assert driver_commands[0] == ["--version"]
    env = driver_commands.state["env"]
    assert {name: env[name] for name in driver.DRIVER_STATE_SETTINGS} == (
        driver.driver_state_settings()
    )
    assert env["CUA_DRIVER_RS_HOME"] == str(driver.driver_state_folder())


@pytest.mark.parametrize("plat", ["linux", "windows"])
def test_the_drivers_own_doctor_is_run_everywhere_else(
    tmp_path, monkeypatch, driver_commands, a_fake_driver, plat: str
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: plat)

    doctor.run_doctor(_with_driver(tmp_path))

    assert driver_commands[0] == ["doctor", "--json"]


def test_doctor_reports_a_driver_error_instead_of_crashing(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    """The driver can answer a probe with a JSON-RPC error, which used to
    end doctor in a traceback."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    monkeypatch.setenv("FAKE_CUA_RPC_ERROR", "get_screen_size,check_permissions")
    monkeypatch.setattr(doctor, "_request_macos_grants", lambda _missing: None)

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert lines["display"][0] == "WARN"
    assert "get_screen_size broke" in lines["display"][1]
    assert lines["permissions"][0] == "FAIL"


@pytest.mark.parametrize(
    "screen",
    [
        '{"width": 1920}',
        '{"width": "1920", "height": "1080"}',
        '{"width": null, "height": 1080}',
        '{"width": 1920, "height": 1080, "scale_factor": "2x"}',
    ],
    ids=["no-height", "strings", "null-width", "string-scale"],
)
async def test_doctor_warns_on_a_screen_size_it_cannot_read(
    fake_log, monkeypatch: pytest.MonkeyPatch, screen: str
) -> None:
    """A size with a width and no height raised KeyError, and one that
    isn't a number broke the format, so doctor ended in a traceback."""
    monkeypatch.setenv("FAKE_CUA_SCREEN", screen)
    bridge = fake_bridge()
    try:
        check = await doctor._check_screen(bridge)
    finally:
        await bridge.close()

    assert (check.marker, check.label) == ("WARN", "display")


@pytest.mark.parametrize(
    ("env", "marker"),
    [
        ({"DISPLAY": ":0"}, "FAIL"),
        ({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0"}, "FAIL"),
        # The native Wayland backend still sizes the screen through X11 on
        # most compositors, so there a refusal doesn't mean it can't work.
        ({"WAYLAND_DISPLAY": "wayland-0", "CUA_DRIVER_RS_ENABLE_WAYLAND": "1"}, "WARN"),
    ],
    ids=["x11", "xwayland", "native-wayland"],
)
def test_doctor_fails_when_the_driver_cannot_read_an_x_display(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver, env: dict[str, str], marker: str
) -> None:
    """An X display the driver can't reach (refused, or a server gone) made
    doctor warn and exit 0, though the daemon offers computer use there and
    every call then fails."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "CUA_DRIVER_RS_ENABLE_WAYLAND"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FAKE_CUA_SCREEN_ERROR", "cannot open display :0")

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert lines["display"] == (
        marker,
        "cua-driver could not read the screen: cannot open display :0",
    )
    assert rc == (doctor.EX_CONFIG if marker == "FAIL" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "marker"),
    [
        ({"DISPLAY": ":0"}, "FAIL"),
        ({"WAYLAND_DISPLAY": "wayland-0", "CUA_DRIVER_RS_ENABLE_WAYLAND": "1"}, "WARN"),
    ],
    ids=["x11", "native-wayland"],
)
async def test_an_x_display_that_stops_answering_fails_doctor(
    monkeypatch, env: dict[str, str], marker: str
) -> None:
    """An X server that stopped answering left the screen probe to time out,
    and doctor warned and exited 0, though every call would wait on it."""
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "CUA_DRIVER_RS_ENABLE_WAYLAND"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    class Unanswered:
        async def call_tool(self, *_args, **_kwargs):
            raise TimeoutError

    check = await doctor._check_screen(Unanswered(), "linux")  # type: ignore[arg-type]

    assert (check.marker, check.blocking) == (marker, marker == "FAIL")
    assert "no answer" in check.detail


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_a_driver_that_exits_during_the_screen_probe_fails_doctor(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver, plat: str
) -> None:
    """A driver that exited while it read the screen's size made doctor warn
    and exit 0, though no computer-use call would reach it."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: plat)
    a_fake_driver["platform"] = plat
    monkeypatch.setattr(doctor, "_request_macos_grants", lambda _missing: None)
    monkeypatch.setenv("FAKE_CUA_SCREEN_EXIT", "1")

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert lines["display"][0] == "FAIL"
    assert "cua-driver stopped during the call" in lines["display"][1]
    assert rc == doctor.EX_CONFIG


def test_doctor_blocks_computer_use_on_wsl2(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "wsl2")

    assert doctor.run_doctor(_with_driver(tmp_path)) == doctor.EX_CONFIG


def test_doctor_on_macos_reports_missing_grants_and_requests_them(
    tmp_path, monkeypatch, capsys, driver_commands, a_fake_driver
) -> None:
    """The driver is the shim's child and leaves prompting to its host, so
    doctor asks macOS for the shim's app, as it did before cua-driver."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", '{"accessibility": true, "screen_recording": false}')
    requested: list[list[str]] = []
    monkeypatch.setattr(doctor, "_request_macos_grants", requested.append)

    rc = doctor.run_doctor(_with_driver(tmp_path))

    lines = _report(capsys.readouterr().out)
    assert rc == doctor.EX_CONFIG
    assert lines["Accessibility"] == ("OK", "granted")
    assert lines["Screen Recording"][0] == "FAIL"
    assert "the app that runs the local executor" in lines["Screen Recording"][1]
    assert requested == [["screen_recording"]]
    assert ["permissions", "grant"] not in driver_commands


def test_doctor_on_macos_passes_with_both_grants(
    tmp_path, monkeypatch, driver_commands, a_fake_driver
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    a_fake_driver["platform"] = "darwin"
    requested: list[list[str]] = []
    monkeypatch.setattr(doctor, "_request_macos_grants", requested.append)

    assert doctor.run_doctor(_with_driver(tmp_path)) == 0
    assert requested == []


@pytest.mark.parametrize(("present", "marker"), [(True, "OK"), (False, "WARN")])
def test_doctor_checks_the_tool_foreign_clipboard_reads_need(
    monkeypatch, present: bool, marker: str
) -> None:
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(shutil, "which", lambda name: name if present else None)

    result = doctor._check_linux_clipboard_types()

    assert result.marker == marker
    assert "xclip" in result.detail


@pytest.mark.parametrize(
    ("env", "installed", "marker", "tool"),
    [
        ({"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}, {"xclip"}, "OK", "xclip"),
        ({"WAYLAND_DISPLAY": "wayland-0"}, {"wl-paste"}, "OK", "wl-paste"),
        ({}, {"xclip", "wl-paste"}, "WARN", "xclip"),
    ],
    ids=["mixed-session-xclip-only", "wayland", "no-display"],
)
def test_doctor_picks_the_clipboard_tool_the_check_uses(
    monkeypatch, env: dict[str, str], installed: set[str], marker: str, tool: str
) -> None:
    """doctor asked for wl-paste whenever WAYLAND_DISPLAY was set, where the
    check itself goes on to xclip with an X display, and took xclip without
    any display, where the check counts the clipboard as unreadable."""
    for name in ("WAYLAND_DISPLAY", "DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(shutil, "which", lambda name: name if name in installed else None)

    result = doctor._check_linux_clipboard_types()

    assert result.marker == marker
    assert tool in result.detail


# ── Daemon preflight ─────────────────────────────────────────────────────


def _daemon(config: ShimConfig):
    from autogpt_local_executor.daemon import ShimDaemon

    audit = AuditWriter(path=config.audit_log_path, audit_key=b"a" * 32)
    daemon = ShimDaemon(config=config, token_store=MagicMock(), audit=audit)
    # The driver the config names, as the daemon's own bridge has.
    daemon._computer_handler._driver = fake_bridge(
        platform="darwin", binary=config.cua_driver_path or FAKE
    )
    return daemon


@pytest.mark.asyncio
async def test_daemon_preflight_passes_when_computer_use_off(tmp_path) -> None:
    config = _config(tmp_path, enable_computer_use=False)
    await _daemon(config)._preflight_or_raise()


def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def _preflight_failures(tmp_path: Path) -> list[str]:
    log = tmp_path / "_audit.log"
    if not log.exists():
        return []
    return [
        line
        for line in log.read_text(encoding="utf-8").splitlines()
        if "DAEMON_PREFLIGHT_FAILED" in line
    ]


async def test_daemon_preflight_goes_on_without_cua_driver_and_says_how_to_add_it(
    tmp_path, monkeypatch, caplog
) -> None:
    """Computer use is on unless a person turned it off, so a computer
    with no driver is an ordinary one. Its start stopped for good here,
    and it never connected, for files or anything else."""
    config = _config(tmp_path, enable_computer_use=True, cua_driver_path=str(tmp_path / "x"))
    daemon = _daemon(config)

    with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
        await daemon._preflight_or_raise()

    assert daemon._computer_use_problem == "missing"
    [said] = _warned(caplog)
    assert said.startswith("Going on without computer use, for files and commands: ")
    assert "cua-driver is not installed." in said and doctor.COMPUTER_USE_INSTALL in said
    # Nothing failed: the start is not recorded as one that did.
    assert _preflight_failures(tmp_path) == []


async def test_a_packaged_daemons_preflight_names_no_package_manager(
    tmp_path, monkeypatch, caplog
) -> None:
    """The standalone download has no environment to add packages to, so
    `pipx inject` is no answer there (tests/test_packaged.py)."""
    import sys

    from autogpt_local_executor.computer_use.driver import COMPUTER_USE_PACKAGED

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    config = _config(tmp_path, enable_computer_use=True, cua_driver_path=str(tmp_path / "x"))

    with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
        await _daemon(config)._preflight_or_raise()

    [message] = _warned(caplog)
    assert COMPUTER_USE_PACKAGED in message
    assert "pipx" not in message
    assert message.endswith(", then run `autogpt-shim doctor`.")


async def test_daemon_preflight_needs_no_grants_off_macos(tmp_path, monkeypatch, fake_log) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    daemon = _daemon(_with_driver(tmp_path))

    await daemon._preflight_or_raise()

    assert daemon._computer_handler.driver.info is None  # never started


async def test_daemon_preflight_looks_for_the_driver_off_the_event_loop(
    tmp_path, monkeypatch, fake_log
) -> None:
    """Each session's start looked for cua-driver (the named one, the
    wheel's on sys.path, or one on PATH) on the event loop the machine's
    other sessions share, where a stalled mount (NFS, FUSE) in one of those
    folders held a stat for as long as it stalled, and every session too."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    loop_thread = threading.get_ident()
    looked_from: list[int] = []
    stat = os.stat

    def watched(path: Any, *args: Any, **more: Any) -> os.stat_result:
        if isinstance(path, Path) and path == FAKE.absolute():
            looked_from.append(threading.get_ident())
        return stat(path, *args, **more)

    monkeypatch.setattr(os, "stat", watched)

    await _daemon(_with_driver(tmp_path))._preflight_or_raise()

    assert looked_from and loop_thread not in looked_from


@pytest.mark.parametrize(
    ("grants", "missing", "named"),
    [
        ({"accessibility": False, "screen_recording": True}, ["accessibility"], "Accessibility"),
        (
            {"accessibility": True, "screen_recording": False},
            ["screen_recording"],
            "Screen Recording",
        ),
        ({}, ["accessibility", "screen_recording"], "Accessibility and Screen Recording"),
    ],
)
async def test_daemon_on_macos_goes_on_without_computer_use_until_it_has_both_grants(
    tmp_path, monkeypatch, fake_log, caplog, grants: dict, missing: list[str], named: str
) -> None:
    """Without Screen Recording a capture shows only the wallpaper and menu
    bar; without Accessibility there is no input. So computer use is not
    offered until macOS has given both. The start is not stopped for it:
    a Mac that nobody has granted anything on connects for files and
    commands, and says which grant is missing and what to do."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps(grants))
    daemon = _daemon(_with_driver(tmp_path))
    try:
        with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
            await daemon._preflight_or_raise()
            hello = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert daemon._computer_handler.driver.permissions_granted is False
    assert daemon._computer_use_problem == "+".join(missing)
    offered = hello.payload.capabilities
    assert "computer_use" not in offered and {"files", "shell"} <= set(offered)
    assert hello.payload.computer_use_driver is None
    # Said once, by the check, and not again by the HELLO that left it out.
    [said] = _warned(caplog)
    assert said.startswith(
        "Going on without computer use, for files and commands: "
        f"{named} permission not granted to the app that runs the local executor."
    )
    assert "`autogpt-shim doctor`" in said and "System Settings" in said
    # In a person's words, for `status` and the tray.
    assert local_state.NO_COMPUTER_USE[daemon._computer_use_problem] == (
        "Computer use is not working: macOS has not allowed it. In System Settings, under "
        f"Privacy & Security, allow {named}, then start AutoGPT again."
    )
    assert _preflight_failures(tmp_path) == []


async def test_a_grant_given_since_the_start_is_found_by_the_next_check(
    tmp_path, monkeypatch, fake_log
) -> None:
    """A check that passes later (a chat's session makes one when it
    starts) is what lets HELLO offer computer use: nothing a start found
    missing is held against the computer after that."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"accessibility": False}))
    daemon = _daemon(_with_driver(tmp_path))
    try:
        await daemon._preflight_or_raise()
        assert daemon._computer_use_problem == "accessibility+screen_recording"
        without = await daemon._build_hello()

        # The driver the check started reads its permissions from the
        # environment it was started with: a new one, for the grant.
        await daemon._computer_handler.close()
        monkeypatch.delenv("FAKE_CUA_PERMISSIONS")
        daemon._computer_handler._driver = fake_bridge(platform="darwin")
        await daemon._preflight_or_raise()
        with_it = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert "computer_use" not in without.payload.capabilities
    assert "computer_use" in with_it.payload.capabilities
    assert daemon._computer_use_problem is None


async def test_a_chats_check_that_passes_takes_back_what_the_machines_start_said(
    tmp_path, monkeypatch, fake_log
) -> None:
    """The machine's start found a grant missing, and said so to `status`
    and the tray. A chat's session, started after the grant was given,
    checks again and offers computer use: the line that says it is not
    working would stand until the machine's next connection otherwise."""
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    said = DaemonState(tmp_path / "state")
    said.computer_use_works("accessibility")
    parent = _daemon(_with_driver(tmp_path))
    child = _daemon(_with_driver(tmp_path, session_id="chat-1"))
    parent._computer_handler.share_with(child._computer_handler)
    # As the machine's daemon gives each chat's (_start_child_session).
    child._chat_work = said
    try:
        await child._preflight_or_raise()
    finally:
        await parent._computer_handler.close()

    assert parent._computer_handler.driver.permissions_granted is True
    assert said._fields["computer_use_problem"] is None


@pytest.mark.parametrize(
    ("grants", "missing"),
    [
        ({"accessibility": False, "screen_recording": True}, "accessibility"),
        ({"accessibility": True, "screen_recording": False}, "screen_recording"),
        ({}, "accessibility+screen_recording"),
    ],
)
async def test_a_grant_taken_away_since_an_earlier_check_is_no_longer_offered(
    tmp_path, monkeypatch, fake_log, grants: dict, missing: str
) -> None:
    """HELLO offers computer use on macOS once a check has passed, by a
    yes kept on the driver every session shares. A check that found a
    grant missing ended the session, so the yes never outlived the grant.
    It goes on now, and left the yes standing: a session whose own check
    had just found Accessibility gone offered computer use, and took back
    the line that said why it was not working."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    daemon = _daemon(_with_driver(tmp_path))
    try:
        await daemon._preflight_or_raise()
        assert daemon._computer_handler.driver.permissions_granted is True
        assert "computer_use" in (await daemon._build_hello()).payload.capabilities

        # The grant is taken away in System Settings. (The fake reads its
        # permissions when it starts, so it is a new one that says so, with
        # the earlier yes as the driver in its place would have it.)
        await daemon._computer_handler.close()
        monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps(grants))
        daemon._computer_handler._driver = fake_bridge(platform="darwin")
        daemon._computer_handler.driver.permissions_granted = True

        await daemon._preflight_or_raise()
        hello = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert daemon._computer_handler.driver.permissions_granted is False
    assert "computer_use" not in hello.payload.capabilities
    assert {"files", "shell"} <= set(hello.payload.capabilities)
    assert daemon._computer_use_problem == missing


async def test_a_chats_check_that_finds_a_grant_gone_tells_the_machines_state(
    tmp_path, monkeypatch, fake_log
) -> None:
    """The grants are the app's, not the chat's. The machine's start found
    them, and says computer use works; a chat's session, started after one
    was taken away, finds it missing. A chat has no state of its own, so
    `status` and the tray went on saying nothing was wrong."""
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"accessibility": False}))
    said = DaemonState(tmp_path / "state")
    parent = _daemon(_with_driver(tmp_path))
    parent._computer_handler.driver.permissions_granted = True
    child = _daemon(_with_driver(tmp_path, session_id="chat-1"))
    parent._computer_handler.share_with(child._computer_handler)
    child._chat_work = said
    try:
        await child._preflight_or_raise()
        hello = await child._build_hello()
    finally:
        await parent._computer_handler.close()

    assert said.computer_use_problem == "accessibility+screen_recording"
    assert parent._computer_handler.driver.permissions_granted is False
    assert "computer_use" not in hello.payload.capabilities


async def test_the_machines_next_hello_keeps_the_grant_a_chat_found_missing(
    tmp_path, monkeypatch, fake_log
) -> None:
    """The machine's own check passed when it started, so it has no word
    of its own for why computer use is left out of its next HELLO: it
    says the one the chat's check gave, by name, and not a vaguer one."""
    from autogpt_local_executor.audit import AuditWriter
    from autogpt_local_executor.daemon import ShimDaemon
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    config = _with_driver(tmp_path)
    said = DaemonState(tmp_path / "state")
    said.computer_use_works("screen_recording")
    audit = AuditWriter(path=config.audit_log_path, audit_key=b"a" * 32)
    machine = ShimDaemon(config=config, token_store=MagicMock(), audit=audit, local_state=said)
    machine._computer_handler._driver = fake_bridge(platform="darwin")
    try:
        hello = await machine._build_hello()
    finally:
        await machine._computer_handler.close()

    assert "computer_use" not in hello.payload.capabilities
    assert said.computer_use_problem == "screen_recording"


async def test_the_machines_next_hello_goes_by_the_newest_finding_and_not_its_own_old_one(
    tmp_path, monkeypatch, fake_log
) -> None:
    """The machine's start found Accessibility missing. It was granted,
    and Screen Recording taken away: a chat's check told the state so. The
    machine's next HELLO said its own word from its start again, over the
    newer one."""
    from autogpt_local_executor.audit import AuditWriter
    from autogpt_local_executor.daemon import ShimDaemon
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    config = _with_driver(tmp_path)
    said = DaemonState(tmp_path / "state")
    audit = AuditWriter(path=config.audit_log_path, audit_key=b"a" * 32)
    machine = ShimDaemon(config=config, token_store=MagicMock(), audit=audit, local_state=said)
    machine._computer_handler._driver = fake_bridge(platform="darwin")
    machine._computer_use_works("accessibility", "as its own start found it")
    # A chat's check, since.
    said.computer_use_works("screen_recording")
    try:
        await machine._build_hello()
    finally:
        await machine._computer_handler.close()

    assert said.computer_use_problem == "screen_recording"
    assert machine._computer_use_problem == "screen_recording"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
async def test_a_chats_session_that_finds_the_driver_gone_tells_the_machines_state(
    tmp_path, monkeypatch, fake_log, caplog, platform: str
) -> None:
    """The driver was there when the machine started, and is removed
    since. The next chat's session looks for it, finds none, and leaves
    computer use out of its HELLO. It told only its own log: a chat has no
    state of its own, so `status` and the tray went on showing computer
    use as working. What a chat's session finds of the computer is the
    computer's to say."""
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: platform)
    monkeypatch.setenv("DISPLAY", ":0")
    said = DaemonState(tmp_path / "state")
    gone = str(tmp_path / "removed-since")
    without = {"enable_computer_use": True, "cua_driver_path": gone}
    parent = _daemon(_config(tmp_path, **without))
    child = _daemon(_config(tmp_path, session_id="chat-1", **without))
    parent._computer_handler.share_with(child._computer_handler)
    child._chat_work = said
    try:
        with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
            await child._preflight_or_raise()
            hello = await child._build_hello()
    finally:
        await parent._computer_handler.close()

    assert "computer_use" not in hello.payload.capabilities
    assert said.computer_use_problem == "missing"
    # Said in the log too, and not as a warning for each chat.
    assert "Going on without computer use" in caplog.text and _warned(caplog) == []


async def test_a_chats_session_that_is_offered_computer_use_takes_the_reason_back(
    tmp_path, monkeypatch, fake_log
) -> None:
    """And the other way: the driver was added since the machine started
    without it. A chat's HELLO that offers computer use says that it
    works, to the state every other program reads."""
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setenv("DISPLAY", ":0")
    said = DaemonState(tmp_path / "state")
    said.computer_use_works("missing")
    parent = _daemon(_with_driver(tmp_path))
    parent._computer_handler._driver = fake_bridge(platform="linux")
    child = _daemon(_with_driver(tmp_path, session_id="chat-1"))
    parent._computer_handler.share_with(child._computer_handler)
    child._chat_work = said
    try:
        await child._preflight_or_raise()
        hello = await child._build_hello()
    finally:
        await parent._computer_handler.close()

    assert "computer_use" in hello.payload.capabilities
    assert said.computer_use_problem is None


async def test_a_chats_hello_says_the_grant_the_state_names(
    tmp_path, monkeypatch, fake_log
) -> None:
    """A chat's session whose own check could not be made (the driver was
    busy with another chat's call) has no word of its own for why computer
    use is left out. It read the machine's state through a name only the
    machine's daemon has, found nothing, and said a vaguer reason over
    the grant's name."""
    from autogpt_local_executor.local_state import DaemonState

    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    said = DaemonState(tmp_path / "state")
    said.computer_use_works("screen_recording")
    parent = _daemon(_with_driver(tmp_path))
    child = _daemon(_with_driver(tmp_path, session_id="chat-1"))
    parent._computer_handler.share_with(child._computer_handler)
    child._chat_work = said
    try:
        hello = await child._build_hello()
    finally:
        await parent._computer_handler.close()

    assert "computer_use" not in hello.payload.capabilities
    assert said.computer_use_problem == "screen_recording"
    assert child._computer_use_problem == "screen_recording"


async def test_run_stops_the_driver_its_check_started_when_the_start_then_fails(
    tmp_path, monkeypatch, fake_log
) -> None:
    """run() checked the macOS grants through cua-driver before the try
    whose finally closes the driver, so a start that failed after the
    check left the driver's policy directory behind on every start launchd
    made. (A missing grant was such a failure, and is none now.)"""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    daemon = _daemon(_with_driver(tmp_path))
    bridge = daemon._computer_handler.driver
    policies: list[Path] = []
    real_write_policy = bridge._write_policy

    def write_policy() -> Path:
        policies.append(real_write_policy())
        return policies[-1]

    monkeypatch.setattr(bridge, "_write_policy", write_policy)
    clients: list = []
    real_factory = bridge._client_factory

    def client_factory(*args, **kwargs):
        clients.append(real_factory(*args, **kwargs))
        return clients[-1]

    monkeypatch.setattr(bridge, "_client_factory", client_factory)

    async def no_audit_log() -> None:
        raise DaemonPreflightError("the audit log can't be had")

    monkeypatch.setattr(daemon, "_audit_shim_start", no_audit_log)

    with pytest.raises(DaemonPreflightError):
        await daemon.run()

    assert policies and not policies[0].parent.exists()
    assert bridge._client is None
    # Not just let go: the driver the preflight started has exited.
    [client] = clients
    assert client._process is not None and client._process.returncode is not None


async def test_daemon_on_macos_goes_on_without_computer_use_on_a_driver_error(
    tmp_path, monkeypatch, fake_log, caplog
) -> None:
    """A JSON-RPC error from the permission check left `start` with a
    traceback, which launchd restarts. It is no reason to keep the
    computer from connecting either: computer use is left out, and the
    log says why."""
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_RPC_ERROR", "check_permissions")
    daemon = _daemon(_with_driver(tmp_path))
    try:
        with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
            await daemon._preflight_or_raise()
            hello = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert daemon._computer_use_problem == "not_starting"
    assert "computer_use" not in hello.payload.capabilities
    [said] = _warned(caplog)
    assert "cua-driver could not check computer-use permissions" in said
    assert _preflight_failures(tmp_path) == []


async def test_daemon_preflight_on_macos_passes_with_both_grants(
    tmp_path, monkeypatch, fake_log
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "darwin")
    daemon = _daemon(_with_driver(tmp_path))
    try:
        await daemon._preflight_or_raise()
    finally:
        await daemon._computer_handler.close()


# ── Keychain ─────────────────────────────────────────────────────────────


def test_doctor_keychain_warning_states_the_real_requirement(monkeypatch) -> None:
    """OAuth tokens have no file fallback; only the audit key does, and only
    with a passphrase."""
    import sys

    keyring = MagicMock()
    keyring.get_keyring.side_effect = RuntimeError("no backend")
    monkeypatch.setitem(sys.modules, "keyring", keyring)

    result = doctor._check_keychain()

    assert result.marker == "WARN"
    assert "fallback will be used" not in result.detail
    assert "sign-in" in result.detail
    assert "AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE" in result.detail


class _MemoryKeyring:
    def __init__(self, *, keeps: bool = True) -> None:
        self.keeps = keeps
        self.stored: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, name: str, value: str) -> None:
        if self.keeps:
            self.stored[(service, name)] = value

    def get_password(self, service: str, name: str) -> str | None:
        return self.stored.get((service, name))

    def delete_password(self, service: str, name: str) -> None:
        self.stored.pop((service, name), None)


def _keyring_module(backend: object) -> MagicMock:
    module = MagicMock()
    module.get_keyring.return_value = backend
    module.set_password.side_effect = backend.set_password
    module.get_password.side_effect = backend.get_password
    module.delete_password.side_effect = backend.delete_password
    return module


@pytest.mark.parametrize(
    ("keeps", "marker"), [(True, "OK"), (False, "WARN")], ids=["works", "forgets"]
)
def test_doctor_round_trips_a_probe_through_the_keychain(monkeypatch, keeps, marker) -> None:
    """Naming the backend said nothing about whether it stores anything."""
    import sys

    backend = _MemoryKeyring(keeps=keeps)
    monkeypatch.setitem(sys.modules, "keyring", _keyring_module(backend))

    result = doctor._check_keychain()

    assert result.marker == marker
    assert backend.stored == {}


def test_a_probe_left_in_the_keychain_is_cleared_by_the_next_doctor(monkeypatch) -> None:
    """A probe the keychain stored after doctor stopped waiting for it, with
    doctor gone before its thread deleted it, stayed under the token
    service for good: each run probed a new name, so none touched it."""
    import sys

    class GoneBeforeTheDelete(_MemoryKeyring):
        def __init__(self) -> None:
            super().__init__()
            self.first = True

        def delete_password(self, service: str, name: str) -> None:
            if self.first:
                self.first = False
                return
            super().delete_password(service, name)

    backend = GoneBeforeTheDelete()
    monkeypatch.setitem(sys.modules, "keyring", _keyring_module(backend))

    doctor._check_keychain()
    assert len(backend.stored) == 1
    doctor._check_keychain()

    assert backend.stored == {}


def test_doctor_warns_on_a_keyring_backend_that_can_store_nothing(monkeypatch) -> None:
    import sys

    fail_keyring = type("Keyring", (_MemoryKeyring,), {"__module__": "keyring.backends.fail"})
    monkeypatch.setitem(sys.modules, "keyring", _keyring_module(fail_keyring()))

    result = doctor._check_keychain()

    assert result.marker == "WARN"
    assert "keyring.backends.fail" in result.detail


@pytest.fixture(autouse=True)
def _a_keychain_that_works(monkeypatch):
    """doctor round-trips a probe through the keychain; keep the real one,
    which may block on an unlock prompt, out of these tests."""
    import sys

    monkeypatch.setitem(sys.modules, "keyring", _keyring_module(_MemoryKeyring()))


def test_doctor_does_not_hang_on_a_keychain_that_never_answers(monkeypatch) -> None:
    import sys
    import threading

    answer = threading.Event()

    class Blocking(_MemoryKeyring):
        def set_password(self, service: str, name: str, value: str) -> None:
            answer.wait(30)

    monkeypatch.setitem(sys.modules, "keyring", _keyring_module(Blocking()))
    monkeypatch.setattr(doctor, "KEYCHAIN_PROBE_SECONDS", 0.2)
    try:
        result = doctor._check_keychain()
    finally:
        answer.set()

    assert result.marker == "WARN"
    assert "did not answer" in result.detail


def test_doctor_does_not_hang_finding_a_keyring_backend(monkeypatch) -> None:
    """Finding the backend can block too (the Secret Service check makes
    D-Bus calls), and it ran before the time limit started."""
    import sys
    import threading
    import time

    answer = threading.Event()
    module = _keyring_module(_MemoryKeyring())
    module.get_keyring.side_effect = lambda: answer.wait(30)
    monkeypatch.setitem(sys.modules, "keyring", module)
    monkeypatch.setattr(doctor, "KEYCHAIN_PROBE_SECONDS", 0.2)
    started = time.monotonic()
    try:
        result = doctor._check_keychain()
    finally:
        answer.set()

    assert time.monotonic() - started < 5
    assert result.marker == "WARN"
    assert "did not answer" in result.detail
