"""
CLI entry point — `autogpt-shim <command>`

Commands:
    auth       Run the OAuth flow to authenticate with the AutoGPT platform
    connect    Sign in if needed, start at login, start now, and wait until connected
    start      Start the shim daemon (foreground)
    status     Show whether this computer is connected, and the configuration
    pause      Close the connection, and make none until `resume`
    resume     Connect again after `pause`
    revoke     Revoke OAuth tokens and disconnect
    install    Register the shim as a per-user autostart entry
    uninstall  Stop the autostart service and remove its entry
    audit      Read/verify/export/rotate/prune the audit log (see subcommands)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import logging
import os
import signal
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

if TYPE_CHECKING:
    from . import local_state
    from .auth import KeychainTokenStore
    from .config import ShimConfig

logger = logging.getLogger(__name__)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    _configure_logging(args.log_level)
    if args.command == "connect":
        # The one command the setup card gives a Mac or a Linux computer.
        # It is run here, before the warning every other command begins
        # with, so that a run of `connect` prints none, however it is
        # started and however it ends: the page a person approves its
        # sign-in on says what they are giving access to, and what it
        # prints is read by people who were shown one command and no part
        # of the program. It loads the config itself, and says what it
        # can't do in its own words (connect).
        from . import connect

        sys.exit(connect.run(args))

    print("WARNING: This is experimental, untested software.")
    print("   A connected computer lets AutoGPT chats work with files in the folders you choose,")
    print("   run commands with your own permissions, and see and control the screen.")
    print("   Commands and computer use can each be turned off. Read docs/SECURITY.md first.\n")

    # install / uninstall don't need a full config load — they only need the
    # config path so the rendered autostart file points at the right file.
    if args.command == "install":
        _cmd_install(args)
        return
    if args.command == "uninstall":
        exit_code = _cmd_uninstall(args)
        if exit_code:
            sys.exit(exit_code)
        return

    if args.command == "start" and args.supervise:
        # The daemon runs in a child process, which loads the config itself
        # and exits by what it finds (supervise).
        from . import supervise

        sys.exit(supervise.run_supervised(sys.argv[1:]))

    taken_from = None
    if args.command == "status":
        args, taken_from = _status_options_that_load(args)
    config = _config_or_exit(lambda: _build_config(args))

    if args.command == "auth":
        exit_code = _cmd_auth(config)
        if exit_code:
            sys.exit(exit_code)
    elif args.command == "start":
        exit_code = asyncio.run(_cmd_start(config))
        if exit_code:
            sys.exit(exit_code)
    elif args.command == "status":
        _cmd_status(config, args, taken_from=taken_from)
    elif args.command in ("pause", "resume"):
        exit_code = _cmd_pause(config, paused=args.command == "pause")
        if exit_code:
            sys.exit(exit_code)
    elif args.command == "revoke":
        exit_code = asyncio.run(_cmd_revoke(config, args))
        if exit_code:
            sys.exit(exit_code)
    elif args.command == "doctor":
        from .doctor import run_doctor

        sys.exit(run_doctor(config))
    elif args.command == "audit":
        exit_code = _cmd_audit(config, args)
        if exit_code:
            sys.exit(exit_code)
    else:
        parser.print_help()
        sys.exit(1)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # websockets logs every handshake header at DEBUG, the bearer token
    # included, and the start of every frame, so it never goes below INFO.
    root_level = logging.getLogger().getEffectiveLevel()
    logging.getLogger("websockets").setLevel(max(logging.INFO, root_level))


def _build_parser() -> argparse.ArgumentParser:
    from .config import HOSTED_PLATFORM_OAUTH_URL, HOSTED_PLATFORM_URL

    parser = argparse.ArgumentParser(
        prog="autogpt-shim",
        description="EXPERIMENTAL: AutoGPT Local PC Executor shim",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version_line()}")
    parser.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Override the directory that FILE_* operations are jailed to.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a TOML config file (defaults to per-OS location).",
    )
    parser.add_argument(
        "--platform-url",
        default=None,
        help=f"Base URL of the AutoGPT platform's backend (default: {HOSTED_PLATFORM_URL}, "
        "the hosted platform).",
    )
    parser.add_argument(
        "--platform-oauth-url",
        default=None,
        help="OAuth base URL, including /auth: where the platform's sign-in pages are "
        f"(default: {HOSTED_PLATFORM_OAUTH_URL} for the hosted platform, and "
        "<platform-url>/auth for any other).",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Legacy direct copilot session. Omit for the persistent machine control channel.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Python logging level.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("auth", help="Authenticate with the AutoGPT platform (OAuth)")
    connect_p = sub.add_parser(
        "connect",
        help="Connect this computer in one step (macOS and Linux): sign it in if it isn't, "
        "set AutoGPT to start at login, start it, and wait until it is connected",
    )
    for option in ("--platform-url", "--platform-oauth-url"):
        connect_p.add_argument(
            option,
            default=argparse.SUPPRESS,
            help=f"As {option} before the command, which is where the setup card's one "
            "command gives it.",
        )
    # Written into the start-at-login entry, for the service's `start`
    # (connect.switches_for_the_entry).
    _add_switches(connect_p)
    start_p = sub.add_parser("start", help="Start the shim daemon")
    start_p.add_argument(
        "--session-id",
        dest="session_id",
        default=argparse.SUPPRESS,
        help="Legacy direct copilot session (also accepted globally).",
    )
    _add_switches(start_p)
    start_p.add_argument(
        "--enable-clipboard",
        action="store_true",
        default=False,
        help="Offer cua-driver's clipboard tools (default off; see docs/COMPUTER_USE.md).",
    )
    start_p.add_argument(
        "--enable-clipboard-read-foreign",
        action="store_true",
        default=False,
        help="With --enable-clipboard, also permit reading clipboard contents "
        "the shim didn't write, except content a password manager marked private.",
    )
    start_p.add_argument(
        "--enable-recording",
        action="store_true",
        default=False,
        help="Reserved design-preview flag; currently fails startup closed on every OS.",
    )
    start_p.add_argument(
        "--supervise",
        action="store_true",
        default=False,
        help="Run the daemon as a child process, and start it again after an exit that "
        "asks for it (75) or a crash; 0, 77 and 78 end it. The Windows task that "
        "`install` writes uses this, since Task Scheduler doesn't restart a program "
        "that exited; launchd and systemd do it themselves.",
    )
    sub.add_parser(
        "status",
        help="Show whether this computer is connected, the configuration and autostart",
    )
    sub.add_parser(
        "pause",
        help="Close this computer's connection and its chats, and make none, now or after "
        "a restart, until `resume`. The daemon keeps running.",
    )
    sub.add_parser("resume", help="Connect again after `pause`")
    sub.add_parser("revoke", help="Revoke tokens and disconnect")
    sub.add_parser(
        "doctor",
        help="Run preflight checks (allowed_root, keychain, OS permissions, display).",
    )
    install_p = sub.add_parser(
        "install",
        help="Write a per-OS autostart entry (launchd / systemd / Task Scheduler)",
    )
    install_p.add_argument(
        "--at-login",
        action="store_true",
        default=True,
        help="Trigger autostart at login (default; v0 supports no other trigger).",
    )
    # Handed on to the service's `start` (_service_start_args).
    _add_switches(install_p)
    sub.add_parser(
        "uninstall",
        help="Stop the service `autogpt-shim install` set up, and remove its autostart entry",
    )

    audit_p = sub.add_parser("audit", help="Inspect / verify the audit log")
    audit_sub = audit_p.add_subparsers(dest="audit_command", required=True)
    audit_sub.add_parser("tail", help="Tail the current audit log (follow appends).")
    show_p = audit_sub.add_parser("show", help="Pretty-print a single record by seq.")
    show_p.add_argument("seq", type=int, help="Record sequence number.")
    audit_sub.add_parser("verify", help="Chain-verify the current audit log.")
    audit_sub.add_parser("verify-all", help="Chain-verify every audit log in the directory.")
    export_p = audit_sub.add_parser(
        "export",
        help="Zip current + rotated logs and sign the manifest for upload.",
    )
    export_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output zip path. Defaults to ./audit-export-{timestamp}.zip.",
    )
    audit_sub.add_parser("rotate", help="Explicit rotation; starts a fresh chain.")
    prune_p = audit_sub.add_parser("prune", help="Delete rotated files older than threshold.")
    prune_p.add_argument(
        "--older-than",
        default="90d",
        help="Threshold like `90d` or `30d`. Default 90d.",
    )

    return parser


# Commands and computer use, which a connected computer has on: the
# setting each is, the option that turns it off and the one that asks for
# it, and what the options' help calls it.
_SWITCHES = (
    (
        "enable_shell",
        "shell",
        "commands a chat asks for, which run with this account's own permissions and are "
        "not kept to the folders a chat was given",
    ),
    (
        "enable_computer_use",
        "computer-use",
        "computer use: a chat sees the screen and controls the mouse and keyboard "
        "(docs/COMPUTER_USE.md)",
    ),
)


def _add_switches(parser: argparse.ArgumentParser) -> None:
    """`--disable-shell` and `--disable-computer-use`, and the options that
    ask for each. Both are on unless something turns them off, so asking
    for one changes nothing where nothing did; the option stays for the
    commands and services written when they were off unless asked for, and
    turns on what a config file or the environment turned off."""
    for _field, name, what in _SWITCHES:
        parser.add_argument(
            f"--disable-{name}",
            action="store_true",
            default=False,
            help=f"Turn off {what}. On by default.",
        )
        parser.add_argument(
            f"--enable-{name}",
            action="store_true",
            default=False,
            help=f"Turn on {what}: the default, so this is needed only over a config file or "
            f"an environment variable that turns it off. --disable-{name} wins over it.",
        )


def _switches_given(args) -> dict[str, bool]:
    """What the command line says of commands and computer use, by
    setting: nothing for one it doesn't name. Off wins where both options
    are given, in whatever order."""
    given: dict[str, bool] = {}
    for field, name, _what in _SWITCHES:
        option = name.replace("-", "_")
        if getattr(args, f"disable_{option}", False):
            given[field] = False
        elif getattr(args, f"enable_{option}", False):
            given[field] = True
    return given


def _installed_version() -> str:
    """The installed distribution's version, which releases are tagged with;
    pyproject.toml's when running from a source tree (_version)."""
    from ._version import __version__

    return __version__


def _version_line() -> str:
    """What `--version` prints after the program's name: the version, and
    in a build made for a release the release's tag after it, since the
    version is the same from one weekly release to the next."""
    from . import packaged

    return packaged.version_line(_installed_version())


def _config_error_exit_code() -> int:
    """78 (EX_CONFIG), except under the LaunchAgent. launchd restarts any
    non-zero exit and a bad config fails the same way every time, so there
    the shim stops instead of looping."""
    if os.environ.get("AUTOGPT_SHIM_SUPERVISOR") == "launchd":
        _print_launchagent_stopped("Fix the configuration")
        return 0
    return 78


def _print_launchagent_stopped(fix: str) -> None:
    from .install import LAUNCHD_LABEL

    print(
        f"The LaunchAgent will not restart on its own. {fix}, then run "
        f"`launchctl kickstart -k gui/$(id -u)/{LAUNCHD_LABEL}`.",
        file=sys.stderr,
        flush=True,
    )


def _build_config(args, *, environment: bool = True):
    from .config import load_config

    overrides = {}
    if args.allowed_root is not None:
        overrides["allowed_root"] = args.allowed_root
    if args.platform_url is not None:
        overrides["platform_url"] = args.platform_url
    if args.platform_oauth_url is not None:
        overrides["platform_oauth_url"] = args.platform_oauth_url
    if args.session_id is not None:
        overrides["session_id"] = args.session_id
    # Subcommand-specific flags (start) — argparse only sets them when
    # the corresponding subparser ran, so guard with hasattr.
    overrides.update(_switches_given(args))
    if getattr(args, "enable_clipboard", False):
        overrides["enable_clipboard"] = True
    if getattr(args, "enable_clipboard_read_foreign", False):
        overrides["enable_clipboard_read_foreign"] = True
    if getattr(args, "enable_recording", False):
        overrides["enable_recording"] = True
    return load_config(config_path=args.config, overrides=overrides, environment=environment)


def _cmd_auth(config) -> int:
    from .auth import (
        CredentialScopeError,
        KeychainTokenStore,
        OAuthDenied,
        OAuthFlow,
        SignInBusyError,
    )

    try:
        flow = OAuthFlow(config=config, token_store=KeychainTokenStore(config))
        flow.run()
    except CredentialScopeError as exc:
        print(f"Authentication failed: {exc}")
        return 1
    except SignInBusyError as exc:
        # The sign-in went through, but another process kept the stored
        # sign-in's turn, so it wasn't stored.
        print(f"The sign-in could not be stored. {exc}")
        return 1
    except OAuthDenied as exc:
        from .doctor import _printable

        # The platform's own reason, from the redirect: safe to show, with
        # what stdout's encoding can't carry (a legacy Windows code page, a
        # redirect to a file) written as escapes rather than raising.
        print(_printable(f"Sign-in was refused: {exc}"))
        return 1
    except Exception:
        print(
            "Authentication did not complete. Check the deployment configuration, "
            "network connection, and OS keychain, then run `autogpt-shim auth` again."
        )
        return 1
    return 0


async def _cmd_start(config) -> int:
    from . import local_state
    from .auth import KeychainTokenStore
    from .daemon import (
        DaemonAuthenticationError,
        DaemonPreflightError,
        NoSignInError,
        ShimDaemon,
        resolve_machine_id,
    )

    daemon = None
    # What this start is, by name, and the sign-in it uses: asked before it
    # gives itself any setting (local_state.name_of_a_start).
    named = (
        local_state.name_of_a_start(config, sys.argv[1:]),
        local_state.name_of_a_sign_in(config),
    )
    # What this computer's other programs read of the machine's connection
    # (local_state), and the reason its last word gives for the stop.
    state = None
    why = "crashed"
    # systemd and launchd stop the service with SIGTERM, whose default action
    # ends the process at once: no stop, no SHIM_STOP record, and a running
    # command's process group left behind. Cancel this task instead, as
    # asyncio.run does for Ctrl+C. (No asyncio signal handlers on Windows.)
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    sigterm_handled = False
    if task is not None:

        def stop_for_the_signal() -> None:
            # The run is ending from the signal, not from when the cancel
            # has closed its session, which takes as long as its requests
            # take to be let go: a refresh of the sign-in asked for
            # meanwhile sends nothing, and the time the service manager
            # gives is counted from here (ShimDaemon.ending).
            if daemon is not None:
                daemon.ending()
            task.cancel()

        try:
            loop.add_signal_handler(signal.SIGTERM, stop_for_the_signal)
            sigterm_handled = True
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        if not (config.session_id and config.session_id.strip()):
            # The machine's own connection, of which the platform lets one
            # stand: a second daemon for it would end the first one's, and
            # be ended by its next start in turn.
            try:
                state = local_state.DaemonState.open(config)
            except local_state.AlreadyRunning as exc:
                return _already_running(exc.pid)
            # Its own word of what it was started as and of the sign-in it
            # uses, which `connect` holds the service manager's start to
            # (local_state.name_of_a_start, name_of_a_sign_in).
            state.started_as(*named)
        # The shim's own ID for this computer, unless the person set one: the
        # first start makes the value it is derived from (machine_identity).
        # Of all the commands, only this one does.
        print(f"Starting shim daemon (machine_id={resolve_machine_id(config)})")
        if config.session_id and config.session_id.strip():
            print(f"Legacy direct session: {config.session_id.strip()}")
            print(f"Allowed root: {config.allowed_root}")
        else:
            print("Mode: persistent machine control (folders are selected per chat)")
        for line in _what_is_on(config):
            print(line)
        if config.enable_hardware:
            print("Note: enable_hardware has no effect yet; no hardware access is offered.")
        print("Press Ctrl+C to stop.\n")
        store = KeychainTokenStore(config)
        # Building it reads the audit log's key from the keychain, here and
        # now, on this thread, and the look before it reads the sign-in. A
        # keychain that asks a person first (macOS, of an item another
        # build wrote) holds a read for as long as the person takes: said,
        # and the state kept young meanwhile, so that nothing reads a
        # daemon that waits as one that is not running.
        with state.reading_the_keychain() if state is not None else contextlib.nullcontext():
            # Not where this computer is paused, or where that can't be
            # told: a paused daemon makes no connection, so it reads no
            # sign-in, and it stays running, signed in or not, so that
            # whatever started it needn't start it again and can ask it to
            # stop for an update. It is left exactly as it was.
            looked = False
            if state is None or local_state.pause_set(state.where) is False:
                looked = _end_where_no_sign_in_is_kept(store)
            daemon = ShimDaemon(config=config, token_store=store, local_state=state)
        if looked:
            # The start's reads of the keychain are over, the audit log's
            # key last. The time its look at the sign-in is good for is
            # counted from here, and not from before a question a person
            # may have taken minutes to answer.
            store.start_reads_done()
        await daemon.run()
        why = getattr(daemon, "ended_why", None) or "ended"
    except DaemonPreflightError as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr, flush=True)
        why = "waiting" if exc.transient else "setting"
        if exc.transient:
            # It can clear on its own (audit storage that is full or not
            # mounted yet, a keychain still locked): 75 (EX_TEMPFAIL), which
            # systemd and launchd both restart, and the shim's own supervisor
            # under the Windows task (supervise).
            return 75
        if exc.permanent and os.environ.get("AUTOGPT_SHIM_SUPERVISOR") == "launchd":
            # A setting or a missing package fails the same way on every
            # restart, and launchd restarts any non-zero exit, so stop until
            # the user has fixed it. (The systemd unit won't restart on 78.)
            _print_launchagent_stopped("Fix the above")
            return 0
        # Exit 78 (EX_CONFIG): launchd's KeepAlive: SuccessfulExit=false
        # starts us again after any nonzero exit (at most every ten seconds),
        # and the start after the grant comes up. See COMPUTER_USE.md "macOS".
        return 78
    except DaemonAuthenticationError as exc:
        print(f"Authentication failed: {exc}", file=sys.stderr, flush=True)
        # No sign-in kept, or one the platform didn't take (a permission it
        # lacks, an account Local PC isn't on for): "Not signed in." of the
        # second would send a person to sign in with nothing said of why
        # that didn't hold.
        why = "signed_out" if isinstance(exc, NoSignInError) else "refused"
        if os.environ.get("AUTOGPT_SHIM_SUPERVISOR") == "launchd":
            # The LaunchAgent's KeepAlive restarts any non-zero exit, so 77
            # would retry the rejected credentials every few seconds. Signing
            # in again is the fix, so stop here until the user has done it.
            _print_launchagent_stopped("Run `autogpt-shim auth`")
            return 0
        return 77
    except (KeyboardInterrupt, asyncio.CancelledError):
        # On Ctrl+C, asyncio.run cancels this task; KeyboardInterrupt only
        # reaches code that runs outside the event loop. (Where the stop was
        # the daemon's yes to an ask to stop if nothing is using this
        # computer, its last word says that instead: DaemonState.close.)
        why = "stopped"
        if daemon is not None:
            await daemon.stop()
        print("\nShim stopped.")
    finally:
        if sigterm_handled:
            loop.remove_signal_handler(signal.SIGTERM)
        if state is not None:
            state.close(why)
    if state is not None and state.said_yes:
        # Its yes to an ask to stop if nothing is using this computer, for
        # an asker whose only other word of it is the last one just
        # written, which a folder that stalls keeps from being written.
        from . import supervise

        return supervise.IDLE_STOP
    return 0


def _end_where_no_sign_in_is_kept(store: KeychainTokenStore) -> bool:
    """End a start that has no sign-in to connect with, before the audit
    log's key is read (daemon.NoSignInError, as its first connection
    raises it), and say whether a sign-in was found.

    A start with no sign-in does nothing on this computer, so it has
    nothing to record and no use for that key, and on macOS a read of the
    key can be a question on the screen, here before anyone has signed in
    (docs/SECURITY.md, "What macOS asks about the keychain").

    Only a keychain that answers, and holds no sign-in, ends the start
    here. One that can't be asked, or holds a sign-in that can't be
    verified, is the daemon's to say, in its own words and with its own
    exit status: False, with the kind of the failure in the log."""
    from .daemon import NO_SIGN_IN, NoSignInError

    try:
        kept = store.look_for_a_start()
    except Exception as exc:
        # Its kind and not its text, as for every keychain failure.
        logger.debug("Whether a sign-in is kept could not be asked: %s", type(exc).__name__)
        return False
    if not kept:
        raise NoSignInError(NO_SIGN_IN)
    return True


def _what_is_on(config) -> list[str]:
    """What `start` says a connected computer lets AutoGPT do, as the
    Windows app's first window says it (what_is_on): what is on, that
    commands and computer use reach past the folders a chat was given,
    and the option that turns each off."""
    from . import what_is_on

    computer_use, commands = config.enable_computer_use, config.enable_shell
    one_chat = bool(config.session_id and config.session_id.strip())
    files, folders = what_is_on.WORKS_WITH_FILES, "those folders"
    if one_chat:
        # A connection for one chat alone is kept to one folder (Allowed
        # root, above), and has no folders chosen in a chat.
        files, folders = f"work with files in {config.allowed_root}", "that folder"
    said = [what_is_on.can_do(computer_use=computer_use, commands=commands, files=files)]
    beyond = what_is_on.beyond_the_folders(
        computer_use=computer_use, commands=commands, folders=folders
    )
    if beyond is not None:
        on = [
            (name, option)
            for name, option, is_on in (
                (what_is_on.COMPUTER_USE, "--disable-computer-use", computer_use),
                (what_is_on.COMMANDS, "--disable-shell", commands),
            )
            if is_on
        ]
        turn = what_is_on.to_turn([name for name, _option in on], [True] * len(on))
        options = " or ".join(option for _name, option in on)
        said.append(f"{beyond} {turn}, start with {options}.")
    return said


def _already_running(pid: int | None) -> int:
    """Say that this deployment's daemon runs already, and give the exit
    status no supervisor starts the shim again after: 78, as for a setting
    (supervise.STOP_CODES, the systemd unit), and 0 under the LaunchAgent,
    which restarts any other."""
    process = f" (process {pid})" if pid else ""
    # Only Windows has a tray program so far.
    tray = ", which the tray program may have started" if sys.platform == "win32" else ""
    print(
        f"This computer's connection to AutoGPT is already kept by another "
        f"`autogpt-shim start`{process}{tray}. Not starting a second one: the platform "
        "keeps one connection for each computer.",
        file=sys.stderr,
        flush=True,
    )
    if os.environ.get("AUTOGPT_SHIM_SUPERVISOR") == "launchd":
        _print_launchagent_stopped("Stop the other one")
        return 0
    return 78


def _status_options_that_load(args) -> tuple[Any, Path | None]:
    """`_status_options`, where the settings taken from the entry load. Where
    they don't (its config file no longer parses, or holds a value that is
    not valid), that is said, naming the entry, and status answers by the
    run's own options as it did before there was an entry: a report, not a
    configuration error about a file the run never named."""
    from .config import ConfigFileError
    from .doctor import _printable

    taken, taken_from = _status_options(args)
    if taken_from is None:
        return args, None
    try:
        _build_config(taken)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        why = f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
    except ConfigFileError as exc:
        why = str(exc)
    else:
        return taken, taken_from
    print(
        _printable(
            f"The start-at-login entry {taken_from} starts AutoGPT with settings that "
            f"can't be read ({why}), so this answers for the AutoGPT this run names."
        ),
        file=sys.stderr,
    )
    return args, None


def _status_options(args) -> tuple[Any, Path | None]:
    """The options `status` goes by, and the start-at-login entry they were
    taken from, or None where they are the run's own.

    On a Mac and on Linux, a run that names no AutoGPT address (by option,
    by its environment or in the config file it names) goes by what the
    entry in place holds and the run did not give, as `connect` takes it
    (connect.taking_what_it_holds): the entry's addresses, and the config
    file it names, which may be where its address is. So a bare `status`
    answers for the AutoGPT the entry connects this computer to. Where
    there is no entry, or it can't be read or taken over, the run's own
    options stand."""
    from . import connect, install
    from .config import ConfigFileError, environment_settings

    if args.platform_url is not None or args.platform_oauth_url is not None:
        return args, None
    plat = install._current_platform_for_install()
    if plat not in ("linux", "wsl2", "darwin"):
        return args, None
    try:
        said = {*environment_settings(), *connect._said_in_its_file(args)}
        # A WebSocket address the run gives is an address too: it picks the
        # state folder status reads, so the entry's addresses would name an
        # AutoGPT other than the one whose state is shown.
        if {"platform_url", "platform_oauth_url", "platform_ws_url"} & said:
            return args, None
        in_place = connect.entry_in_place(plat)
        if in_place is None:
            return args, None
        taken = connect.taking_what_it_holds(args, in_place, said)
    except (ConfigFileError, connect.EntryNotRead, connect.NotTakenOver):
        return args, None
    if (taken.platform_url, taken.platform_oauth_url, taken.config) == (None, None, args.config):
        return args, None
    return taken, in_place.where


def _cmd_status(config, args, taken_from: Path | None = None) -> None:
    from . import connect, local_state
    from .doctor import _printable

    where = local_state.folder(config)
    state = local_state.read(where)
    # What the service manager says of the service, asked once, for the
    # first line and for the lines about the entry.
    runs, on = _asked_of_the_service_manager()
    if config.session_id and config.session_id.strip():
        # Its daemon keeps no state here, and "Not running." of a session
        # that is connected would be wrong.
        print("This computer: a legacy session's connection is not reported here.")
    else:
        others = [] if state is not None and state.live else _running_for_other_addresses(where)
        described = local_state.describe(state)
        if described == local_state.NOT_RUNNING and runs and not others:
            # The daemon has said nothing that stands, and the service
            # manager says it runs: the first line never says "Not
            # running." over an entry's line that says it runs. (Unless
            # one runs for another address, which the service may be the
            # one of.)
            described = _RUNS_AND_HAS_NOT_SAID
        if others and described == local_state.NOT_RUNNING:
            # "Not running" is of the address that was asked about, and
            # says so: a plain `status` asks about the hosted AutoGPT
            # where no start-at-login entry names another
            # (_status_options), on a computer that may be connected to
            # another. A WebSocket address, where one is set, is the one the
            # state was read for.
            asked = config.platform_ws_url or config.platform_url
            described = f"Not running for {asked}, the AutoGPT this was asked about."
        print(_printable(f"This computer: {described}"))
        if others:
            how = "; ".join(local_state.describe(other) for other in others)
            print(
                f"  {len(others)} other `autogpt-shim start` "
                f"{'is' if len(others) == 1 else 'are'} running on this computer for another "
                f"AutoGPT address ({how}): `status` with the --platform-url or --config it "
                "was started with shows it."
            )
        # The persistent daemon's, and said of it alone: a legacy session
        # for the same address reads none of this, and its connection is
        # not held back by a pause that `resume` then refuses to take away.
        if state is not None and (state.live or state.phase == local_state.STOPPED):
            if state.signed_in is not None:
                print(f"  Signed in: {'yes' if state.signed_in else 'no'}")
            for line in local_state.on_or_off(state):
                print(f"  {line}")
            # The counts are those of the last snapshot: a stopped daemon is
            # running nothing, whatever it last saw.
            if state.live:
                for line in local_state.work_lines(state):
                    print(f"  {line}")
        if local_state.is_paused(where):
            # Typed with the options this run went by, which may be the
            # entry's (_status_options): a bare `resume` takes away the
            # pause of the AutoGPT a bare command names, which can be
            # another, and says "Resumed." all the same.
            resume = connect.typed_with(args)("resume")
            # As `revoke` says its command: a config file's name this
            # output can't carry must not end status before the rest.
            says = f"  Paused: no connection is made until `{resume}`."
            shown = _printable(says)
            print(shown)
            if shown != says:
                print(f"  {_NOT_EXACT}")
    # Escaped as the Paused line is: an address or a name this output can't
    # carry must not end status.
    print(_printable(f"Configured platform: {config.platform_url}"))
    if config.platform_ws_url:
        # A WebSocket address picks the AutoGPT it connects to, and the state
        # this status read, whatever the configured platform says.
        source = f", as {taken_from} starts it" if taken_from is not None else ""
        print(_printable(f"  It connects to {config.platform_ws_url}{source}."))
    elif "platform_url" not in config.model_fields_set:
        # Whatever was taken from the entry: one that names only the sign-in
        # pages, or a config file without an address, starts it for the
        # hosted AutoGPT too.
        print("  No --platform-url given: this is the hosted default.")
    elif taken_from is not None:
        print(
            _printable(
                f"  No --platform-url given: the address is the one {taken_from} starts it with."
            )
        )
    if config.session_id and config.session_id.strip():
        print(f"Legacy session: {config.session_id.strip()}")
        print(f"Configured allowed_root: {config.allowed_root}")
    else:
        print("Mode: persistent machine control; allowed roots are selected per chat")
    print()
    _print_autostart_status(on)


# What `status` says of a service that the service manager runs and that
# has written nothing that stands: not yet, or not for a while.
_RUNS_AND_HAS_NOT_SAID = "AutoGPT is running, but it has not said yet how it is doing."


def _asked_of_the_service_manager() -> tuple[bool, bool]:
    """Whether the service manager says it runs AutoGPT, and whether it
    also starts it at each login (connect.runs_and_is_on). Neither where
    there is no entry, where this OS has no service manager `connect`
    asks, and where it could not be asked."""
    from . import install as _install

    plat = _install._current_platform_for_install()
    if plat not in ("linux", "wsl2", "darwin") or not _install.status_for(plat).installed:
        return False, False
    from . import connect

    return connect.runs_and_is_on(
        plat, run=_install.run_command, uid=getattr(os, "getuid", lambda: 0)()
    )


def _cmd_pause(config, *, paused: bool) -> int:
    """`pause` and `resume`: a file the daemon looks for (local_state), so
    either works on a daemon whatever started it, and with none running.

    Not for a legacy session, whose daemon looks for no such file: saying
    "paused" of a connection that stays up would be worse than refusing."""
    from . import local_state

    if config.session_id and config.session_id.strip():
        print(
            "A legacy session (session_id) has no pause: its `autogpt-shim start` keeps "
            "its connection until it is stopped. Stop it there, or leave session_id out "
            "for the persistent connection, which `pause` and `resume` are for.",
            file=sys.stderr,
        )
        return 1
    where = local_state.folder(config)
    try:
        if paused:
            local_state.pause(where)
        else:
            local_state.resume(where)
    except OSError as exc:
        print(
            f"Could not {'pause' if paused else 'resume'}: {where} can't be written "
            f"({exc.strerror or exc}).",
            file=sys.stderr,
        )
        return 1
    if not paused:
        print("Resumed. A running `autogpt-shim start` connects again within a few seconds.")
        return 0
    state = local_state.read(where)
    if state is not None and state.live:
        # The pause is set, and the daemon takes it at its next look: said
        # as what will be, not as done, while its state may still say
        # `connected`.
        print(
            "Paused. The running `autogpt-shim start` closes its connection to AutoGPT "
            "within a few seconds, and this computer makes none, now or after a restart, "
            "until `autogpt-shim resume`."
        )
    else:
        # Said of this AutoGPT alone: with none of its daemons running, "this
        # computer keeps no connection" could be read of one that runs for
        # another address, which this pause doesn't reach.
        print(
            f"Paused for {config.platform_url}. No `autogpt-shim start` is running for "
            "it now; one that starts makes no connection until `autogpt-shim resume`."
        )
    others = _running_for_another_address(where)
    if others:
        print(
            f"{others} other `autogpt-shim start` {'is' if others == 1 else 'are'} running "
            "on this computer for another AutoGPT address, which this pause doesn't "
            "reach: pause it with the --platform-url or --config it was started with.",
            file=sys.stderr,
        )
    return 0


def _running_for_another_address(where: Path) -> int:
    """How many daemons run for another address than `where`'s: each has a
    state folder of its own beside it (local_state.folder), which a pause
    here doesn't reach."""
    return len(_running_for_other_addresses(where))


def _running_for_other_addresses(where: Path) -> list[local_state.State]:
    """What each daemon says of itself that runs for another address than
    `where`'s."""
    from . import local_state

    try:
        beside = sorted(folder for folder in where.parent.iterdir() if folder != where)
    except OSError:
        return []
    states = (local_state.read(folder) for folder in beside)
    return [state for state in states if state is not None and state.live]


async def _cmd_revoke(config, args=None) -> int:
    """`args` is the parsed command line the settings came from, for the
    line that says how to sign in again; with none, that line names
    `auth`."""
    from .auth import CredentialScopeError, KeychainTokenStore, OAuthFlow, SignInBusyError

    store = KeychainTokenStore(config)
    flow = OAuthFlow(config=config, token_store=store)
    try:
        revoked = await flow.revoke_tokens()
    except Exception as exc:
        detail = (
            str(exc)
            if isinstance(exc, CredentialScopeError | SignInBusyError)
            else "Check the deployment configuration, network connection, and OS keychain."
        )
        print(
            "Token revocation did not complete; local credentials were left in place "
            f"where possible so you can retry. {detail}"
        )
        return 1
    if not revoked:
        # Not "Tokens revoked.": nothing was, and a person removing the shim
        # takes that line as leave to delete what the keychain still holds.
        print(
            f"No sign-in for {config.platform_url} is kept on this computer, so nothing "
            "was revoked. A sign-in made with other settings is kept under those: give "
            "the same --platform-url and --platform-oauth-url, or the same --config, "
            "before `revoke`."
        )
        return 0
    from . import connect
    from .doctor import _printable

    # `connect` signs in and starts it again, in one step. `auth` where
    # `connect` would only refuse (a session_id, a setting the service
    # would not get) or does nothing (Windows).
    command = "connect" if args is not None and connect.takes(args) else "auth"
    # Typed as `connect` types its own commands, with the options this
    # `revoke` was given: a bare command is for the hosted AutoGPT.
    # `connect` would set this computer to start for that one, and `auth`
    # sign in to it, where the sign-in just ended was another's.
    again = connect.typed_with(args)(command) if args is not None else f"autogpt-shim {command}"
    then = "to sign in and connect again" if command == "connect" else "to re-authenticate"
    # The sign-in is ended by now: a config file's name that this output
    # can't carry must not end the command before it says how to go on.
    says = f"Tokens revoked. Run `{again}` {then}."
    shown = _printable(says)
    print(shown)
    if shown != says:
        # What was shown in the place of a character names another file:
        # the command is no longer one to run as it stands.
        print(_NOT_EXACT)
    return 0


# Said after a command that could not be shown as it is.
_NOT_EXACT = (
    "The file's name has a character this terminal can't show, so the command above is not "
    "exact: type the real name in its place."
)


def _config_or_exit(load: Callable[[], ShimConfig]) -> ShimConfig:
    """The config `load` returns, or, when it can't be loaded, a message
    saying why and an exit with the config error's status."""
    from .config import ConfigFileError

    try:
        return load()
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            field = ".".join(str(part) for part in error["loc"])
            print(f"Configuration error ({field}): {error['msg']}", file=sys.stderr)
    except ConfigFileError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
    sys.exit(_config_error_exit_code())


# The settings the service gets as options: the ones `install` was given,
# else the ones this shell's environment sets, since the service never sees
# that environment.
_SERVICE_OPTIONS = (
    ("--platform-url", "platform_url"),
    ("--platform-oauth-url", "platform_oauth_url"),
    ("--allowed-root", "allowed_root"),
    ("--session-id", "session_id"),
)
# Settings that pick the deployment, and so its saved credentials, that no
# option carries to the service.
_UNCARRIED_DEPLOYMENT_SETTINGS = ("platform_ws_url", "oauth_client_id")


def _cmd_install(args) -> None:
    from . import install as _install
    from .config import environment_settings, environment_variable

    # The service starts with the same config file and options; a set it
    # can't load would stop it at every start, where nobody sees the error.
    config = _config_or_exit(lambda: _build_config(args))
    environment = environment_settings()
    config_file = args.config if args.config is not None else _install.default_config_path()
    if (
        args.allowed_root is None
        and "allowed_root" not in environment
        and not config.allowed_root.is_absolute()
    ):
        # From the config file, which the service reads in the folder it
        # starts in (the home folder, under systemd): a legacy session there
        # would be jailed to another folder, a wider one for `.`. A flag's
        # or the environment's is made absolute against this shell's
        # (_service_global_args).
        print(
            f"Configuration error: allowed_root in {config_file} is {config.allowed_root}, "
            "a relative path, which the service would take from the folder it starts in. "
            "Make it absolute there, or pass --allowed-root.",
            file=sys.stderr,
        )
        sys.exit(_config_error_exit_code())
    uncarried = [field for field in _UNCARRIED_DEPLOYMENT_SETTINGS if field in environment]
    for field in uncarried:
        print(
            f"Configuration error: {environment_variable(field)} is set in this shell, but "
            "the service doesn't get this shell's environment, so it would look for another "
            f"deployment's credentials. Set it in {config_file} instead.",
            file=sys.stderr,
        )
    if uncarried:
        sys.exit(_config_error_exit_code())
    try:
        status = _install.install_autostart(
            at_login=args.at_login,
            config_path=args.config,
            global_args=_service_global_args(args, environment),
            start_args=_service_start_args(args, environment, config),
        )
    except _install.AutostartError as exc:
        print(f"Could not write the autostart entry: {exc}.", file=sys.stderr)
        sys.exit(1)
    from .doctor import _printable

    def say(text: str) -> None:
        # The entry is written by now. A path stdout's encoding can't carry
        # (a profile folder in another alphabet, with the output piped on
        # Windows) must not end the command in an error after that.
        print(_printable(text))

    say(f"Wrote autostart entry: {status.target_path}")
    say(f"Platform: {status.platform}")
    if status.enable_command:
        say("\nTo activate, run:")
        say(f"  {status.enable_command}")
    if status.disable_command:
        say("\nTo stop the service and remove this entry later, run:")
        say(f"  {status.disable_command}")
    for note in status.notes:
        say(f"\nNote: {note}")
    carried = {field for _flag, field in _SERVICE_OPTIONS}
    carried.update(field for field, _name, _what in _SWITCHES)
    for field in sorted(set(environment) - carried):
        say(
            f"\nNote: {environment_variable(field)} is set in this shell, but the service "
            f"doesn't get this shell's environment. Set it in {config_file} to keep it."
        )


def _service_global_args(args, environment: dict[str, object]) -> tuple[str, ...]:
    """The global options `start` needs too, from `install`'s own or this
    shell's environment. Without the platform URLs the service would talk to
    the default platform, with credentials scoped to another one, and fail
    at every start."""
    from . import install as _install

    out: list[str] = []
    for flag, field in _SERVICE_OPTIONS:
        value = getattr(args, field)
        if value is None:
            value = environment.get(field)
        if value is None:
            continue
        if field == "allowed_root":
            # The service runs in another working directory. A `~` the
            # shell left alone (quoted, after `=`, from the environment) is
            # the home directory, as the config reads it.
            value = _install._absolute_as_given(os.path.expanduser(str(value)))
        out += [flag, str(value)]
    return tuple(out)


def _service_start_args(args, environment: dict[str, object], config) -> tuple[str, ...]:
    """The options the service's `start` gets for commands and computer
    use: the ones `install` was given, else the ones this shell's
    environment sets, since the service never sees that environment.

    Both are on unless something turns them off. So a computer whose shell
    turns commands off (AUTOGPT_SHIM_ENABLE_SHELL=false) would run them
    under the service if the setting were left behind here: said once in a
    note, as the other settings of the environment are, it would be on
    until somebody read the note. `config` is what `install` came to with
    its own options over the environment, so it has each one's value."""
    given = _switches_given(args)
    out: list[str] = []
    for field, name, _what in _SWITCHES:
        if field in given or field in environment:
            out.append(f"--{'enable' if getattr(config, field) else 'disable'}-{name}")
    return tuple(out)


def _cmd_uninstall(args) -> int:
    """Stop the autostart service, unregister it and remove its entry. The
    exit status is 1 when the service may still be running, or the entry is
    still there."""
    from . import install as _install
    from .doctor import _printable

    def say(text: str, *, error: bool = False) -> None:
        # A path, or a service manager's own words, in any language.
        print(_printable(text), file=sys.stderr if error else sys.stdout)

    done = _install.uninstall_autostart()
    service, path = done.service, done.status.target_path
    if service.problem is None:
        say(service.said)
    else:
        if done.may_still_run:
            what = "Could not stop the service: "
        elif service.found is None:
            what = "Could not check for a running service: "
        else:
            what = "The service wasn't running, but "
        # The service manager's own words may end their sentence or not.
        say(what + service.problem.rstrip(".") + ".", error=True)
    if done.entry_problem is not None:
        say(f"Could not remove the autostart entry {path}: {done.entry_problem}", error=True)
    elif done.entry_installed:
        say(f"Removed the autostart entry: {path}")
    else:
        say(f"No autostart entry is installed at {path}.")
    if done.former_entry_problem is not None:
        say(f"Could not remove the earlier autostart entry {done.former_entry_problem}", error=True)
    for note in done.notes:
        say(f"Note: {note}")
    where = f" {service.stop_where}" if service.stop_where else ""
    if done.may_still_run:
        say(f"The service may still be running. To stop it, run{where}:", error=True)
        say(f"  {service.stop_command}", error=True)
    elif service.problem is not None and service.found is None:
        say(f"If one is still running from an earlier install, stop it{where} with:")
        say(f"  {service.stop_command}")
    failed = (
        done.may_still_run
        or done.entry_problem is not None
        or done.former_entry_problem is not None
    )
    return 1 if failed else 0


def _print_autostart_status(on: bool | None = None) -> None:
    """The lines about the start-at-login entry. `on` is whether the
    service manager has it turned on and runs it now, where the caller
    asked already (_asked_of_the_service_manager)."""
    from . import install as _install
    from .doctor import _printable

    plat = _install._current_platform_for_install()
    if on is None:
        _runs, on = _asked_of_the_service_manager()
    status = _install.status_for(plat)
    marker = "installed" if status.installed else "not installed"
    print(f"Autostart entry ({status.platform}): {marker}")
    # A folder's name this output can't carry must not end status here.
    print(_printable(f"  path: {status.target_path}"))
    if not status.installed:
        # The enable command names the entry's file, and the notes describe it.
        print("  set up with: autogpt-shim install")
        return
    # Where the service manager has it turned on and runs it now, the step
    # that turns it on is done, and is not offered as one left to do. Where
    # it does not, or could not be asked, the step is given as before.
    if on:
        by = "launchd has it loaded" if plat == "darwin" else "systemd has it turned on"
        print(f"  starts at login: yes ({by}, and runs it now)")
    elif status.enable_command:
        print(f"  enable: {status.enable_command}")
    if status.disable_command:
        print(f"  disable: {status.disable_command}")
    for note in status.notes:
        if on and status.enable_command and status.enable_command in note:
            # A note that gives the same command, for the same step.
            continue
        print(f"  note: {note}")


# ── `audit` subcommands ───────────────────────────────────────────────────────


def _cmd_audit(config, args) -> int:
    """Dispatch one of the `audit` subcommands. Returns process exit code."""
    sub = args.audit_command
    if sub == "tail":
        return _audit_tail(config.audit_log_path)
    if sub in ("show", "verify", "verify-all", "export", "prune"):
        from .audit import AuditLockError

        try:
            if sub == "show":
                return _audit_show(config.audit_log_path, args.seq)
            if sub == "verify":
                return _audit_verify(config.audit_log_path)
            if sub == "verify-all":
                return _audit_verify_all(config.audit_log_path)
            if sub == "export":
                return _audit_export(config.audit_log_path, args.output)
            return _audit_prune(config.audit_log_path, args.older_than)
        except AuditLockError as exc:
            # Without the writers' lock a read could meet a half-written record,
            # and a prune could delete a file an export is reading.
            print(f"Could not lock the audit log: {exc}", file=sys.stderr)
            return 2
    if sub == "rotate":
        return _audit_rotate(config.audit_log_path)
    print(f"Unknown audit subcommand: {sub}")
    return 2


def _audit_tail(path: Path) -> int:
    """Print existing records then follow appends. Like `tail -f` for the
    audit log — but we strict-decode each line so a truncated final write
    is visible as a parse error rather than silently garbled output."""
    import time

    from .doctor import _printable

    if not path.is_file():
        print(_printable(f"Audit log not found: {path}"))
        return 1
    try:
        for line in _follow(path, wait=lambda: time.sleep(0.5)):
            _print_record_line(line)
    except KeyboardInterrupt:
        pass  # Ctrl+C, the only way to stop following: an end, not a failure
    return 0


def _follow(path: Path, wait) -> Iterator[bytes]:
    """Every complete line of `path`, then each one appended, like `tail -F`.
    A line still being written is held until its newline arrives. When a
    rotation moves the log away, the old file is read to its end and the new
    one at `path` is followed from its start."""
    f = _open_for_following(path)
    try:
        pending = b""
        while True:
            # Asked before the read: nothing is written to a file once a
            # rotation has moved it, so a read that comes back empty after
            # the move has seen its last record. Asked after, a record and a
            # rotation landing between the two were lost.
            moved = _moved_away(path, f)
            chunk = f.readline()
            if chunk:
                pending += chunk
                if pending.endswith(b"\n"):
                    yield pending
                    pending = b""
                continue
            if os.fstat(f.fileno()).st_size < f.tell():
                # Truncated in place: the same file, now shorter than where
                # reading had got to. Start again from its beginning.
                f.seek(0)
                pending = b""
                continue
            if moved:
                try:
                    reopened = _open_for_following(path)
                except FileNotFoundError:
                    wait()
                    continue
                if pending:
                    yield pending
                    pending = b""
                f.close()
                f = reopened
                continue
            wait()
    finally:
        f.close()


def _open_for_following(path: Path):
    """Open `path` for reading without blocking a rotation. On Windows a
    plain open() shares no delete access, so while tail held the log open
    the writer could not rename it away; this handle shares it."""
    if sys.platform != "win32":
        return open(path, "rb")
    import ctypes
    import errno
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    generic_read, open_existing, attribute_normal = 0x80000000, 3, 0x80
    share_all = 0x1 | 0x2 | 0x4  # read, write and delete
    handle = create_file(
        str(path), generic_read, share_all, None, open_existing, attribute_normal, None
    )
    if handle is None or handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error in (2, 3):  # ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
        raise ctypes.WinError(error)
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb")


def _moved_away(path: Path, f) -> bool:
    """Whether `path` now names another file than the one `f` has open."""
    try:
        now = os.stat(path)
    except FileNotFoundError:
        return False
    opened = os.fstat(f.fileno())
    return (now.st_dev, now.st_ino) != (opened.st_dev, opened.st_ino)


def _audit_show(current: Path, seq: int) -> int:
    """Print every record with this seq across current + rotated files. seq
    restarts at 1 in each file, so each match is printed with its file name.
    Useful for jumping to a specific event referenced in a bug report
    without leaving the terminal."""
    import json

    from .audit import holding_log_lock
    from .doctor import _printable

    found = False
    # The listing and the current log's contents share one hold of the
    # writers' lock: a rotation in between would move records to a name the
    # listing lacks. Each rotated log, which never changes but may be pruned,
    # is read under a hold of its own, and searched and printed after it, so
    # the daemon's audit writes wait neither for the scan nor for a slow
    # terminal or pager.
    with holding_log_lock(current):
        files = _audit_files(current)
        contents = _read_audit_file(files[0]) if files else None
    for index, path in enumerate(files):
        if index:
            with holding_log_lock(current):
                contents = _read_audit_file(path)
        if contents is None:
            continue
        for raw in contents.splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):  # past Python's int or nesting limit
                continue
            if isinstance(rec, dict) and rec.get("seq") == seq:
                # Escaped where stdout can't carry a character (a Windows code
                # page, redirected), and the record as JSON's ASCII escapes,
                # which a lone surrogate from a non-UTF-8 path needs anywhere.
                print(_printable(f"# from {path.name}"))
                print(json.dumps(rec, indent=2))
                found = True
    if not found:
        print(_printable(f"No record with seq={seq} in {current} or rotated files."))
        return 1
    return 0


def _audit_verify(current: Path) -> int:
    from .audit import AuditWriter, holding_log_lock, load_audit_key

    if not current.is_file():
        print(f"Audit log not found: {current}")
        return 1
    try:
        key = load_audit_key()
    except Exception as exc:
        print(f"Could not load audit key: {exc}")
        return 2
    # The daemon may be appending; a half-written record would read as a
    # break. So the log is read whole under the writers' lock, and checked
    # after it, as verify-all does: checking parses and HMACs every record,
    # and the daemon's audit writes, and the requests that wait on them,
    # would wait for all of it.
    with holding_log_lock(current):
        contents = _read_audit_file(current)
    if contents is None:
        print(f"Audit log not found: {current}")
        return 1
    violations = AuditWriter.verify_records(contents, key)
    status = _print_violations(current, violations)
    _print_removals(contents, verified=not violations)
    return status


def _same_file(a: Path, b: Path) -> bool:
    """Whether two paths name one file: the same spelling once resolved, or,
    when both exist, the same file under another name (a hard link, say)."""
    try:
        if a.resolve() == b.resolve():
            return True
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _audit_files(current: Path) -> list[Path]:
    """The current log, if there is one, then its rotated files, oldest first."""
    from .audit import list_rotated_files

    files = [current] if current.is_file() else []
    files.extend(list_rotated_files(current))
    return files


def _audit_verify_all(current: Path) -> int:
    from .audit import AuditWriter, holding_log_lock, load_audit_key

    try:
        key = load_audit_key()
    except Exception as exc:
        print(f"Could not load audit key: {exc}")
        return 2
    # Each file is read whole under the writers' lock, so no record is half
    # written and no prune removes the file part way, and checked after it:
    # checking parses and HMACs every record, and the daemon's audit writes
    # wait on that lock. The listing and the read of the current log share one
    # hold, since a rotation between them would move records to a name the
    # listing lacks. A rotated file never changes, though a prune may remove it.
    with holding_log_lock(current):
        files = _audit_files(current)
        contents = _read_audit_file(files[0]) if files else None
    if not files:
        print("No audit logs found.")
        return 0
    failures = 0
    checked = 0
    for index, path in enumerate(files):
        if index:
            with holding_log_lock(current):
                contents = _read_audit_file(path)
        if contents is None:
            print(f"{path.name}: removed while the check ran")
            continue
        violations = AuditWriter.verify_records(contents, key)
        checked += 1
        if violations:
            failures += 1
        _print_violations(path, violations)
        _print_removals(contents, verified=not violations)
    if failures:
        print(f"\n{failures} of {checked} files have violations.")
        return 1
    print(f"\nAll {checked} files verified clean.")
    return 0


def _read_audit_file(path: Path) -> bytes | None:
    """The contents of an audit log file, or None when it's gone."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


# The names an export archive keeps its manifest and signature under.
_EXPORT_METADATA = frozenset({"manifest.json", "manifest.sig"})


def _audit_export(current: Path, output: Path | None) -> int:
    """Zip current + rotated files and sign the manifest with the audit key.

    The manifest pins each file's size + SHA-256, and is itself HMACed with
    the audit key. An operator with the key (the user) can prove the bundle
    is intact. We use HMAC (not RSA) because the audit key is symmetric;
    the trust path is "user shares key out-of-band with support"."""
    import datetime
    import hashlib
    import hmac
    import json
    import zipfile

    from .audit import (
        KEYCHAIN_AUDIT_KEY_USERNAME,
        _file_identity,
        _lock_path,
        holding_log_lock,
        load_audit_key,
    )
    from .fsops import temporary_sibling

    try:
        key = load_audit_key()
    except Exception as exc:
        print(f"Could not load audit key: {exc}")
        return 2

    # The default name has one-second precision, so a second export in that
    # second gets a numbered name rather than replacing the first archive.
    numbered = output is None
    if output is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        output = Path.cwd() / f"audit-export-{stamp}.zip"

    manifest: dict = {
        "exported_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "files": [],
        "key_username": KEYCHAIN_AUDIT_KEY_USERNAME,
    }
    # Take one consistent set under the lock, then read the rotated logs and
    # write the archive after releasing it: appends wait on that lock, and a
    # slow destination would hold them, and the requests behind them, until
    # the export finished. The current log, which grows, is read into memory.
    # A rotated log never changes, so its identity is noted and checked when
    # it is read, one at a time: holding them all open ran out of file
    # descriptors with enough of them. A log pruned or replaced in between
    # fails the export, which then writes nothing.
    current_data = b""
    listed: list[tuple[Path, tuple[int, int, int] | None]] = []
    with holding_log_lock(current):
        files = _audit_files(current)
        if not files:
            print("Nothing to export: no audit logs present.")
            return 1
        # The finished archive replaces `output`, so it must not be a log being exported.
        if any(_same_file(output, path) for path in (current, *files)):
            print(f"Refusing to write the export over an audit log: {output}")
            return 2
        # Nor the writers' lock: a writer that then opened the new file would
        # take a lock the daemon, holding the old one, doesn't, and both
        # would append.
        if _same_file(output, _lock_path(current)):
            print(f"Refusing to write the export over the audit log's lock: {output}")
            return 2
        # Nor named like a rotated log beside it, which verify-all would read.
        if _same_file(output.parent, current.parent) and output.name.startswith(current.name + "."):
            print(f"Refusing to name the export like a rotated audit log: {output}")
            return 2
        # Nor holding a log under a name the archive's manifest takes: two
        # members of one name, where a reader by name gets the manifest, or,
        # unpacked where case is ignored, one in place of the other.
        for path in files:
            if path.name.casefold() in _EXPORT_METADATA:
                print(f"Refusing to export an audit log named like the export's manifest: {path}")
                return 2
        for path in files:
            if path == current:
                current_data = path.read_bytes()
            listed.append((path, None if path == current else _file_identity(path)))
    # Built beside the output and moved into place when complete, so a failed
    # export leaves nothing behind. Owner-only, like the logs it holds,
    # whatever the umask.
    temp = temporary_sibling(output)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(temp, flags, 0o600)
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, 0o600)
        with (
            os.fdopen(descriptor, "wb") as archive,
            zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf,
        ):
            for path, identity in listed:
                # A rotated log whose identity couldn't be read fails the check.
                data = current_data if path == current else _read_unchanged(path, identity)
                digest = hashlib.sha256(data).hexdigest()
                manifest["files"].append({"name": path.name, "size": len(data), "sha256": digest})
                zf.writestr(path.name, data)
            manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
            signature = hmac.new(key, manifest_bytes, hashlib.sha256).hexdigest()
            zf.writestr("manifest.json", manifest_bytes)
            zf.writestr("manifest.sig", signature)
        output = _install_export(temp, output, numbered=numbered)
    except _ExportSetChanged as exc:
        temp.unlink(missing_ok=True)
        print(
            f"{exc} was pruned or replaced during the export, so nothing was written. "
            "Run the export again."
        )
        return 1
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    print(f"Wrote {output}")
    print(f"  files: {len(files)}")
    print(f"  signature (HMAC-SHA256): {signature}")
    return 0


class _ExportSetChanged(Exception):
    """A rotated log listed for an export is gone, or is another file."""


def _read_unchanged(path: Path, identity: tuple[int, int, int] | None) -> bytes:
    """The contents of a rotated log, if it is still the file listed."""
    try:
        with open(path, "rb") as source:
            info = os.fstat(source.fileno())
            if (info.st_dev, info.st_ino, info.st_size) != identity:
                raise _ExportSetChanged(path.name)
            return source.read()
    except FileNotFoundError:
        raise _ExportSetChanged(path.name) from None


def _install_export(temp: Path, output: Path, *, numbered: bool) -> Path:
    """Move a finished archive to `output`. An --output that exists is
    replaced, as asked; the default name gets a number instead."""
    if not numbered:
        os.replace(temp, output)
        return output
    from .fsops import rename_no_replace

    candidate = output
    for number in range(1, 1000):
        try:
            rename_no_replace(temp, candidate)
            return candidate
        except FileExistsError:
            candidate = output.with_name(f"{output.stem}-{number}{output.suffix}")
    raise FileExistsError(errno.EEXIST, "no free name for the export", str(output))


def _audit_rotate(current: Path) -> int:
    from .audit import AuditLogCorruptError, AuditWriter, load_audit_key

    if not current.is_file():
        print(f"Audit log not found: {current}")
        return 1
    try:
        key = load_audit_key()
    except Exception as exc:
        print(f"Could not load audit key: {exc}")
        return 2
    # Opening the log verifies it first, as every writer does.
    try:
        writer = AuditWriter(path=current, audit_key=key)
    except AuditLogCorruptError as exc:
        print(
            f"{exc}: {current}. Check it with `autogpt-shim audit verify`, and move it "
            "aside to start a new log."
        )
        return 1
    except OSError as exc:
        print(f"Could not open {current}: {exc}")
        return 1
    try:
        rotated = writer.force_rotate()
    except OSError as exc:
        print(f"Could not rotate {current}: {exc}")
        return 1
    if rotated is None:
        print("Audit log was empty; nothing to rotate.")
        return 0
    print(f"Rotated to {rotated}")
    return 0


def _audit_prune(current: Path, older_than: str) -> int:
    """Delete rotated files where the *newest* record is older than `older_than`.

    Threshold parser accepts `Nd` (days), `Nh` (hours), `Nm` (minutes). The
    shim never auto-prunes — this is operator-initiated."""
    import time

    seconds = _parse_duration(older_than)
    if seconds is None:
        print(f"Could not parse duration: {older_than!r}. Use e.g. 90d, 12h, 30m.")
        return 2
    cutoff = time.time() - seconds
    return _prune_rotated(current, cutoff)


def _prune_rotated(current: Path, cutoff: float) -> int:
    from .audit import _file_identity, holding_log_lock, list_rotated_files

    rotated = list_rotated_files(current)
    if not rotated:
        print("No rotated audit files to prune.")
        return 0
    # A rotated log never changes, so it is read without the writers' lock:
    # reading every line of every one under it held off every audit write.
    # The deletes run under the lock, so verify-all and show, which read each
    # file under it, never lose a file part way, and only of files that are
    # still the ones read. What they did is printed after the lock is let go:
    # a terminal or pipe that stops reading would hold off the audit writes.
    expired: list[tuple[Path, tuple[int, int, int], float]] = []
    for path in rotated:
        newest = _newest_record_ts(path)
        if newest is not None and newest[1] < cutoff:
            expired.append((path, *newest))
    deleted = 0
    report: list[str] = []
    with holding_log_lock(current) if expired else contextlib.nullcontext():
        for path, identity, newest_ts in expired:
            if _file_identity(path) != identity:
                report.append(f"Kept {path.name}: it changed after it was read.")
                continue
            try:
                path.unlink()
                deleted += 1
                report.append(f"Deleted {path.name} (newest_ts={newest_ts:.0f})")
            except OSError as exc:
                report.append(f"Could not delete {path.name}: {exc}")
    for line in report:
        print(line)
    print(f"\nPruned {deleted} of {len(rotated)} rotated files.")
    return 0


def _newest_record_ts(path: Path) -> tuple[tuple[int, int, int], float] | None:
    """A rotated log's identity and the latest timestamp of any record in it;
    None when it can't be read, is empty, or a record has no timestamp.

    The latest, not the last line's: a clock that went back while the file
    was written leaves its last record older than one before it, and judging
    by the last would delete the newer one with the file. A record can run
    past any fixed window (an EXECUTE_COMMAND with a long command, say), so
    every line is read whole."""
    import json

    try:
        newest_ts: float | None = None
        with open(path, "rb") as f:
            info = os.fstat(f.fileno())
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                ts = record.get("ts") if isinstance(record, dict) else None
                if ts is None:
                    print(f"Kept {path.name}: a record in it has no timestamp.")
                    return None
                # The writer writes a finite number. float() would turn
                # -Infinity, as a JSON token or a string, into a time older
                # than any cutoff, and delete the file; an integer past a
                # float's range raises OverflowError instead.
                if not isinstance(ts, int | float) or isinstance(ts, bool) or not _finite(ts):
                    print(f"Kept {path.name}: a record in it has a timestamp that isn't a time.")
                    return None
                newest_ts = float(ts) if newest_ts is None else max(newest_ts, float(ts))
        if newest_ts is None:
            return None
        return (info.st_dev, info.st_ino, info.st_size), newest_ts
    except (OSError, TypeError, ValueError, RecursionError):
        # RecursionError: a line nested past Python's limit, read as unreadable.
        return None


def _finite(number: int | float) -> bool:
    import math

    try:
        return math.isfinite(number)
    except OverflowError:
        return False


def _parse_duration(s: str) -> float | None:
    """Tiny duration parser: `90d`, `12h`, `30m`, `45s`."""
    if not s:
        return None
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    suffix = s[-1].lower()
    if suffix not in units:
        return None
    number = s[:-1]
    # A positive whole number only: `-1d` would put the cutoff a day ahead,
    # and prune would delete every rotated file.
    if not (number.isascii() and number.isdigit()):
        return None
    try:
        value = int(number)
    except ValueError:
        return None  # more digits than int() converts (4300 by default)
    if value == 0:
        return None
    seconds = value * units[suffix]
    # The cutoff is a float: one past its range would raise OverflowError.
    return seconds if _finite(seconds) else None


def _print_record_line(raw: bytes) -> None:
    import json

    # Escaped where stdout can't carry a character (a Windows code page,
    # redirected), as _audit_show does: a truncated record's CJK path, or the
    # U+FFFD a byte that isn't UTF-8 reads as, ended tail with
    # UnicodeEncodeError at the damaged record a person needs to see.
    from .doctor import _printable

    s = raw.decode("utf-8", errors="replace").rstrip("\n")
    if not s.strip():
        return
    try:
        rec = json.loads(s)
    except (ValueError, RecursionError):
        # ValueError too for an integer past Python's limit; RecursionError
        # for a line nested past it.
        rec = None
    if not isinstance(rec, dict):
        print(_printable(f"[unparseable] {s}"))
        return
    # As text: a null, list or object seq or op can't take a width.
    seq = str(rec.get("seq", "?"))
    op = str(rec.get("op", "?"))
    result = rec.get("result")
    if not isinstance(result, dict):
        result = {}
    ok = result.get("ok")
    marker = "ok" if ok else f"err:{result.get('error_code')}"
    print(_printable(f"seq={seq:>5}  {op:<22}  {marker}"))


def _print_removals(contents: bytes, *, verified: bool) -> None:
    """Say what a log's AUDIT_RECORDS_REMOVED records say. The chain can
    verify with one in it: the record is the sign that the log a shim was
    writing was emptied, removed or replaced under it, or rotated and then
    pruned.

    The records are read off the file as it is. In a log that failed
    verification (not `verified`) one of them may be a record nobody
    signed, so what it says is given as what the file reads, not as what
    happened."""
    from .audit import removals_recorded

    for seq, last in removals_recorded(contents):
        at = f"seq={'?' if seq is None else seq}"
        up_to = f"seq={'?' if last is None else last}"
        if verified:
            print(
                f"  note: {at} records that the log before it, up to {up_to}, was no longer "
                "on disk while the shim ran (emptied, removed or replaced, or rotated and "
                "pruned)"
            )
        else:
            print(
                f"  note: {at} reads as a record that the log before it, up to {up_to}, was "
                "no longer on disk while the shim ran. This file failed verification, so "
                "the record may not be the shim's."
            )


def _print_violations(path: Path, violations: list) -> int:
    """Pretty-print a verify result. Returns shell exit code (0 clean, 1 dirty)."""
    if not violations:
        print(f"{path.name}: OK")
        return 0
    print(f"{path.name}: {len(violations)} violation(s)")
    for v in violations:
        seq_part = f"seq={v.seq}" if v.seq is not None else "seq=?"
        print(f"  [{v.kind}] {seq_part}: {v.message}")
    return 1
