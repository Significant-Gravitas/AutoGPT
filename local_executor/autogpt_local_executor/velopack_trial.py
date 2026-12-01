"""TRIAL (SECRT-3823), not for release: Velopack in the packaged shim.

The question the trial answers is whether Velopack (https://velopack.io)
can install and update this program. This module is everything the shim
does for it:

- `startup` is what Velopack's guide asks of an entry point: its `App().run()`
  before anything else. Velopack's installer and updater start the program
  with `--veloapp-install <version>` and the like at each stage (the hooks),
  and expect it to do its part and exit. Each hook writes one line to the
  trial's log, which is how a run shows that it was called.
- `autogpt-shim trial-update <action>` checks a source for an update,
  downloads it and applies it. The source is the folder or the address in
  AUTOGPT_SHIM_TRIAL_UPDATE_SOURCE, so that a folder on the test computer
  can stand in for a release.

In a build that Velopack did not install (the archive the install scripts
unpack, or a checkout), `startup` does nothing and `trial-update status`
says so.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import packaged

# The command, as the first argument of the packaged shim.
COMMAND = "trial-update"
# What tells the trial's two builds apart besides the release they name:
# the workflow changes this line for the second one, so the two differ in
# the program's own code as two weekly releases would.
MARK = "one"

# Where updates come from: a folder that holds `releases.<channel>.json`
# and the packages it lists, or an address that serves the same files.
SOURCE = "AUTOGPT_SHIM_TRIAL_UPDATE_SOURCE"
# How the source is read. `auto` is Velopack's own choice: a folder for a
# path, GitHub's API for an address on github.com, plain files for any
# other address. `http` reads plain files at any address, and `github` and
# `github-pre` ask GitHub's API (the second also takes pre-releases).
SOURCE_KIND = "AUTOGPT_SHIM_TRIAL_UPDATE_SOURCE_KIND"
# The file each step writes a line to. With none named, it is
# `autogpt-shim-velopack-trial.log` in %LOCALAPPDATA% on Windows (the same
# for a terminal, a scheduled task and Velopack's own programs, and not
# removed with the install) and in the temporary folder elsewhere.
LOG = "AUTOGPT_SHIM_TRIAL_LOG"
# "1" turns on Velopack's own default, which the trial turns off: to apply
# an update that was downloaded earlier as soon as the program next starts.
AUTO_APPLY = "AUTOGPT_SHIM_TRIAL_AUTO_APPLY"

HEARTBEAT_SECONDS = 2.0


def log_path() -> Path:
    named = os.environ.get(LOG)
    if named:
        return Path(named)
    folder = (sys.platform == "win32" and os.environ.get("LOCALAPPDATA")) or tempfile.gettempdir()
    return Path(folder) / "autogpt-shim-velopack-trial.log"


def note(text: str) -> None:
    """One line in the trial's log: when, which process, which build."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    line = f"{stamp} pid={os.getpid()} build={build()} {text}\n"
    try:
        with log_path().open("a", encoding="utf-8") as file:
            file.write(line)
    except OSError:
        pass


def build() -> str:
    """This build, as the trial tells two apart."""
    return f"{MARK}/{packaged.release() or 'no-release'}"


class _ToTrialLog(logging.Handler):
    """Velopack's own messages, which its package hands to Python's
    logging: into the trial's log, and nowhere else. Left alone they would
    reach the terminal, where a build that Velopack did not install says
    at every start that it could not find its install."""

    def emit(self, record: logging.LogRecord) -> None:
        note(f"velopack {record.levelname.lower()}: {record.getMessage()}")


def _velopack() -> Any | None:
    """Velopack's Python package, which only the packaged build holds."""
    try:
        found = importlib.import_module("velopack")
    except ImportError:
        return None
    theirs = logging.getLogger("velopack")
    if not any(isinstance(handler, _ToTrialLog) for handler in theirs.handlers):
        theirs.addHandler(_ToTrialLog())
        theirs.setLevel(logging.INFO)
        theirs.propagate = False
    return found


def _required() -> Any:
    velopack = _velopack()
    if velopack is None:
        raise SystemExit("This build holds no velopack package: it is not the packaged shim.")
    return velopack


def startup() -> None:
    """What Velopack asks of an entry point. For one of its hooks this
    does not return: the hook runs and the process exits."""
    velopack = _velopack()
    if velopack is None:
        return
    restarted = "VELOPACK_RESTART" in os.environ
    first_run = "VELOPACK_FIRSTRUN" in os.environ
    try:
        app = velopack.App()
        # Velopack's default applies a downloaded update at the next start
        # and starts the program again with the same arguments, in a
        # process of its own. A command's output would be lost with it.
        app.set_auto_apply_on_startup(os.environ.get(AUTO_APPLY) == "1")
        for hook, register in (
            ("after-install", app.on_after_install_fast_callback),
            ("before-update", app.on_before_update_fast_callback),
            ("after-update", app.on_after_update_fast_callback),
            ("before-uninstall", app.on_before_uninstall_fast_callback),
        ):
            register(_hook(hook))
        app.on_first_run(lambda version: note(f"first run after install {version}"))
        app.on_restarted(lambda version: note(f"restarted by Velopack {version}"))
        app.run()
    except Exception as exc:  # noqa: BLE001  (a trial: nothing of it may stop the shim)
        note(f"startup failed: {type(exc).__name__}: {exc}")
        return
    finally:
        # Velopack takes its two signals out of the process's environment,
        # which Python read before that: out of Python's copy as well, so
        # that nothing the shim starts is told it was started by Velopack.
        os.environ.pop("VELOPACK_RESTART", None)
        os.environ.pop("VELOPACK_FIRSTRUN", None)
    if restarted or first_run:
        note(
            f"started by Velopack (restart={restarted} first_run={first_run}) "
            f"argv={sys.argv[1:]} {_console()}"
        )


def _hook(name: str) -> Any:
    """What the shim does for one of Velopack's hooks: say that it ran.
    (An install hook is where the account's PATH would be set, and an
    uninstall hook where the autostart entry would be removed.)"""

    def ran(version: str) -> None:
        note(f"hook {name} {version} {_console()}")

    return ran


def _console() -> str:
    """Whether this process has a console window, and whether it shows."""
    if sys.platform != "win32":
        return "console=n/a"
    import ctypes

    window = ctypes.windll.kernel32.GetConsoleWindow()
    if not window:
        return "console=none"
    visible = bool(ctypes.windll.user32.IsWindowVisible(window))
    return f"console=window visible={visible}"


def _source(named: str | None) -> Any:
    velopack = _required()
    source = named or os.environ.get(SOURCE)
    if not source:
        raise SystemExit(
            f"No update source: set {SOURCE} to a folder or an address, or pass --source."
        )
    kind = os.environ.get(SOURCE_KIND, "auto")
    if kind == "http":
        return velopack.HttpSource(source)
    if kind in ("github", "github-pre"):
        return velopack.GithubSource(source, None, kind == "github-pre")
    if kind != "auto":
        raise SystemExit(f"{SOURCE_KIND} is {kind!r}: auto, http, github or github-pre.")
    return source


def _manager(named: str | None) -> Any:
    """Velopack's update manager for this install. It raises when the
    program was not installed by Velopack."""
    return _required().UpdateManager(_source(named))


def describe() -> dict[str, Any]:
    """What `--packaged-helper self-check` reports of the trial: whether
    the build holds Velopack's package, and whether Velopack installed it."""
    velopack = _velopack()
    if velopack is None:
        return {"importable": False}
    said: dict[str, Any] = {
        "importable": True,
        "package": getattr(velopack, "__version__", None),
        "build": build(),
    }
    try:
        manager = velopack.UpdateManager("")
    except Exception as exc:  # noqa: BLE001
        said["installed"] = False
        said["why"] = str(exc)
        return said
    said["installed"] = True
    said["app_id"] = manager.get_app_id()
    said["version"] = manager.get_current_version()
    said["portable"] = manager.get_is_portable()
    pending = manager.get_update_pending_restart()
    said["pending"] = pending.Version if pending is not None else None
    return said


def _status() -> int:
    said = describe()
    print(f"program: {packaged.shim_command()[0]}")
    print(f"build: {build()}")
    print(f"log: {log_path()}")
    for name, value in said.items():
        if name != "build":
            print(f"{name}: {value}")
    print(_console())
    return 0


def _check(manager: Any) -> Any | None:
    found = manager.check_for_updates()
    if found is None:
        print(f"No update: {manager.get_current_version()} is the newest the source has.")
        return None
    target = found.TargetFullRelease
    deltas = [delta.FileName for delta in found.DeltasToTarget]
    megabytes = target.Size / 1_000_000
    print(
        f"Update: {manager.get_current_version()} -> {target.Version} "
        f"({target.FileName}, {megabytes:.1f} MB)"
    )
    if deltas:
        sizes = sum(delta.Size for delta in found.DeltasToTarget) / 1_000_000
        print(f"  by {len(deltas)} delta package(s), {sizes:.2f} MB: {', '.join(deltas)}")
    else:
        print("  by the full package (no delta applies)")
    return found


def _download(manager: Any, found: Any) -> None:
    started = time.monotonic()
    manager.download_updates(found)
    took = time.monotonic() - started
    note(f"downloaded {found.TargetFullRelease.Version} in {took:.1f}s")
    print(f"Downloaded and checked in {took:.1f} s.")


def _apply(manager: Any, found: Any, *, show: bool, restart: Sequence[str] | None) -> None:
    """Hand the downloaded update to Velopack's updater, which waits for
    this process to end (60 seconds at most), stops every other process
    running from the install, swaps the folder, and then starts the
    program with `restart` unless that is None."""
    note(
        f"applying {found.TargetFullRelease.Version} "
        f"silent={not show} restart={list(restart) if restart is not None else None}"
    )
    manager.wait_exit_then_apply_updates(
        found,
        silent=not show,
        restart=restart is not None,
        restart_args=list(restart or []),
    )


def _update(args: argparse.Namespace) -> int:
    manager = _manager(args.source)
    found = _check(manager)
    if found is None or args.action == "check":
        return 0
    _download(manager, found)
    if args.action == "download":
        print("Not applied. Velopack keeps it for `trial-update apply`.")
        return 0
    _apply(manager, found, show=args.show, restart=_restart(args))
    print(
        "Handed to Velopack's updater, which swaps the install once this command has "
        "ended. Run `autogpt-shim --version` in a few seconds."
    )
    return 0


def _restart(args: argparse.Namespace) -> list[str] | None:
    """The arguments Velopack starts the program with after the update, or
    None for no start. `--then` with nothing after it starts it bare."""
    return None if args.then is None else list(args.then)


def _hold(args: argparse.Namespace) -> int:
    """Stay running, as the daemon does under its scheduled task, and say
    so in the log every couple of seconds. With --update-after, look for an
    update after that many seconds and apply it from inside, with no window
    and nobody at a terminal: what the executor would do for itself."""
    role = "leaf" if args.leaf else "holder"
    note(f"hold {role} started argv={sys.argv[1:]} {_console()}")
    child = None
    if not args.leaf:
        # A second process from the same install, as the supervisor has
        # its daemon: Velopack has to stop both.
        child = subprocess.Popen(
            [*packaged.shim_command(), COMMAND, "hold", "--leaf"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        note(f"hold started its leaf pid={child.pid}")
    started = time.monotonic()
    updated = False
    parent = os.getppid()
    while True:
        time.sleep(HEARTBEAT_SECONDS)
        note(f"hold {role} alive")
        if args.leaf and sys.platform != "win32" and os.getppid() != parent:
            # Velopack stops what runs from an install on Windows alone:
            # elsewhere the leaf leaves when its holder has.
            note("hold leaf: the holder has gone, leaving")
            return 0
        due = args.update_after is not None and time.monotonic() - started >= args.update_after
        if due and not updated and not args.leaf:
            updated = True
            try:
                manager = _manager(args.source)
                found = manager.check_for_updates()
                if found is None:
                    note("hold: no update at the source")
                    continue
                _download(manager, found)
                _apply(manager, found, show=False, restart=_restart(args))
            except Exception as exc:  # noqa: BLE001
                note(f"hold: update failed: {type(exc).__name__}: {exc}")
                continue
            # The updater waits for this process, then stops the leaf.
            note("hold: update handed over, leaving")
            return 0


def _run_task(args: argparse.Namespace) -> int:
    """Ask Task Scheduler to run a task again: what an update would end
    with where the executor runs under its scheduled task, in place of a
    start by Velopack's updater. Asked twice, a few seconds apart: the
    task takes no second instance, and may still count the run that
    started the update as going on."""
    note(f"run-task {args.name} {_console()}")
    code = 1
    for _ in range(2):
        for command in (
            ["schtasks", "/Query", "/TN", args.name, "/FO", "CSV", "/NH"],
            ["schtasks", "/Run", "/TN", args.name],
        ):
            ran = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            said = f"{ran.stdout.strip()} {ran.stderr.strip()}".strip()
            note(f"run-task {command[1]} exit={ran.returncode} {said}")
        code = min(code, ran.returncode)
        time.sleep(5)
    return code


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=f"autogpt-shim {COMMAND}",
        description="TRIAL (SECRT-3823): update this install with Velopack.",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="say whether Velopack installed this, and which build it is")
    for name, text in (
        ("check", "look for an update at the source"),
        ("download", "look for an update and download it, without applying it"),
        ("apply", "look for an update, download it and apply it"),
    ):
        action = actions.add_parser(name, help=text)
        action.add_argument("--source", help=f"the source, in place of {SOURCE}")
        _add_apply_options(action)
    hold = actions.add_parser("hold", help="stay running in the background, as the daemon does")
    hold.add_argument("--leaf", action="store_true", help=argparse.SUPPRESS)
    hold.add_argument("--update-after", type=float, metavar="SECONDS")
    hold.add_argument("--source", help=f"the source, in place of {SOURCE}")
    _add_apply_options(hold)
    task = actions.add_parser("run-task", help="run a scheduled task again (schtasks /Run)")
    task.add_argument("name")
    args = parser.parse_args(list(arguments))

    if args.action == "status":
        return _status()
    if args.action == "hold":
        return _hold(args)
    if args.action == "run-task":
        return _run_task(args)
    try:
        return _update(args)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        note(f"{args.action} failed: {type(exc).__name__}: {exc}")
        print(f"autogpt-shim {COMMAND}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _add_apply_options(action: argparse.ArgumentParser) -> None:
    action.add_argument(
        "--show", action="store_true", help="let Velopack's updater show its progress window"
    )
    action.add_argument(
        "--then",
        nargs=argparse.REMAINDER,
        help="have Velopack start the program with these arguments after the update "
        "(the last option; without it nothing is started)",
    )
