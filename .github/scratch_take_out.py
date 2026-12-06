#!/usr/bin/env python3
"""Take each behaviour out in turn, in a copy of the tree, and see a test fail.

    python mutate.py <tree> <python> [--appkit] [name ...]

<tree> is a checkout that is not the working one. Each change is made to one
file, the tests are run, and the file is put back from a kept copy and held
to that copy's hash. With --appkit, the changes are the ones only a Mac's
tests can see (they call into AppKit), for a macOS runner. It ends with 1
where a change went unseen or could not be made.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

TREE = Path(sys.argv[1]).resolve()
PYTHON = sys.argv[2]
APPKIT_ONLY = "--appkit" in sys.argv[3:]
ONLY = {name for name in sys.argv[3:] if name != "--appkit"}
LE = TREE / "local_executor"
TESTS = ["tests/test_tray_macos.py", "tests/test_tray_build.py", "tests/test_tray_app.py"]
WORKFLOW_TESTS = [*TESTS, "tests/test_release_workflow.py"]

MODEL = "local_executor/autogpt_local_executor/tray/model.py"
APP = "local_executor/autogpt_local_executor/tray/app.py"
HOOKS = "local_executor/autogpt_local_executor/tray/hooks.py"
INSTALL = "local_executor/autogpt_local_executor/install.py"
PACKAGED = "local_executor/autogpt_local_executor/packaged.py"
MACOS = "local_executor/autogpt_local_executor/tray/macos.py"
BUILD = "local_executor/scripts/build_standalone.py"
SPEC = "local_executor/packaging/standalone/autogpt-shim.spec"
ICON = "local_executor/scripts/make_macos_icon.py"
CHECK = "local_executor/scripts/check_macos_app.py"
WORKFLOW = ".github/workflows/local-executor-standalone.yml"

# name, file, old, new
MUTATIONS: list[tuple[str, str, str, str]] = [
    (
        "a Mac's menu is in Windows' order",
        MODEL,
        "    if manner is Manner.MAC:\n        # What takes a tick together",
        "    if False:\n        # What takes a tick together",
    ),
    (
        "a Mac's Quit does not name the app",
        MODEL,
        'Entry(f"Quit {NAME}", Action.QUIT),',
        'Entry("Quit", Action.QUIT),',
    ),
    (
        "the Mac's window lists computer use though it is off",
        MODEL,
        "    does = [MAC_SEES_AND_CONTROLS] if allowed.computer_use else []\n",
        "    does = [MAC_SEES_AND_CONTROLS]\n",
    ),
    (
        "the Mac's window lists commands though they are off",
        MODEL,
        "    if allowed.commands:\n        does.append(MAC_RUNS_COMMANDS)\n",
        "    does.append(MAC_RUNS_COMMANDS)\n",
    ),
    (
        "the Mac's window does not say what is off",
        MODEL,
        "    if turned_off:\n        off = what_is_on.off(turned_off)\n",
        "    if False:\n        off = what_is_on.off(turned_off)\n",
    ),
    (
        "the Mac's window names an entry the menu can't change",
        MODEL,
        "            (COMPUTER_USE, allowed.computer_use, allowed.computer_use_in_menu),\n"
        "            (COMMANDS, allowed.commands, allowed.commands_in_menu),\n        )\n        if in_menu\n    ]\n    if switches:",
        "            (COMPUTER_USE, allowed.computer_use, allowed.computer_use_in_menu),\n"
        "            (COMMANDS, allowed.commands, allowed.commands_in_menu),\n        )\n    ]\n    if switches:",
    ),
    (
        "the first window on a Mac is Windows' dialog",
        MODEL,
        "    if manner is Manner.MAC:\n        return _mac_welcome(",
        "    if False:\n        return _mac_welcome(",
    ),
    (
        "the Mac's window does not say it now starts at login",
        MODEL,
        "    if starts_at_login:\n        notes.append(MAC_WELCOME_AT_LOGIN)\n",
        "    if False:\n        notes.append(MAC_WELCOME_AT_LOGIN)\n",
    ),
    (
        "the Mac's window does not say it could not be set to start at login",
        MODEL,
        "    elif could_not:\n        notes.append(MAC_WELCOME_NOT_AT_LOGIN)\n    lead =",
        "    elif False:\n        notes.append(MAC_WELCOME_NOT_AT_LOGIN)\n    lead =",
    ),
    (
        "a Mac that is signed in is offered the sign-in",
        MODEL,
        "    lead = MAC_WELCOME_SIGNED_IN if signed_in else MAC_WELCOME_SIGN_IN\n",
        "    lead = MAC_WELCOME_SIGN_IN\n",
    ),
    (
        "a Mac that is signed in gets the two buttons",
        MODEL,
        "    buttons = (OK,) if signed_in else (SIGN_IN_NOW, NOT_NOW)\n    return Asked(NAME, MAC_WELCOME_HEADING",
        "    buttons = (SIGN_IN_NOW, NOT_NOW)\n    return Asked(NAME, MAC_WELCOME_HEADING",
    ),
    (
        "a line of the window is not the approval page's",
        MODEL,
        'MAC_WORKS_WITH_FILES = "Read and change files in the folders you choose"',
        'MAC_WORKS_WITH_FILES = "Work with files in the folders you choose"',
    ),
    (
        "the Mac's window says this computer",
        MODEL,
        'MAC_WELCOME_HEADING = f"{NAME} is on this Mac"',
        'MAC_WELCOME_HEADING = f"{NAME} is on this computer"',
    ),
    (
        "the window's text leaves its notes out",
        MODEL,
        '    text = "\\n\\n".join([lead, "\\n".join([MAC_CAN, *does]), *notes])\n',
        '    text = "\\n\\n".join([lead, "\\n".join([MAC_CAN, *does])])\n',
    ),
    (
        "the program takes every OS for Windows",
        APP,
        "self._manner = shell.manner\n",
        "self._manner = model.Manner.WINDOWS\n",
    ),
    (
        "the first start's window is not told the manner",
        APP,
        "                allowed=self._allowed(),\n                manner=self._manner,\n",
        "                allowed=self._allowed(),\n",
    ),
    (
        "the menu is not told the manner",
        APP,
        "view, asking = model.view(facts, self._manner), self._asking",
        "view, asking = model.view(facts), self._asking",
    ),
    (
        "a Mac's first start on an account is no first start",
        APP,
        "        first_start = first_start or not hooks.started_before(own)\n",
        "        pass\n",
    ),
    (
        "every OS's first start on an account greets",
        APP,
        "    if shell.manner is model.Manner.MAC:\n",
        "    if True:\n",
    ),
    (
        "a Mac has no shell",
        APP,
        "        return macos.MacShell(arguments) if macos.has_appkit() else None\n",
        "        return None\n",
    ),
    (
        "a Mac with no AppKit gets the shell all the same",
        APP,
        "        return macos.MacShell(arguments) if macos.has_appkit() else None\n",
        "        return macos.MacShell(arguments)\n",
    ),
    (
        "every start is the first on the account",
        HOOKS,
        "    return (own / STARTED).exists()\n",
        "    return False\n",
    ),
    (
        "no start is the first on the account",
        HOOKS,
        "    return (own / STARTED).exists()\n",
        "    return True\n",
    ),
    (
        "the note that the window was answered is not written",
        HOOKS,
        '    local_state.write_file(own / STARTED, b"")\n',
        "    pass\n",
    ),
    (
        "the app's program is looked for under the Windows name",
        PACKAGED,
        "    return MAC_APP_PROGRAM if in_a_mac_app() else TRAY_NAME\n",
        "    return TRAY_NAME\n",
    ),
    (
        "any folder named MacOS is an app",
        PACKAGED,
        '    return app if inside and app.endswith(".app") else None\n',
        "    return app if inside else None\n",
    ),
    (
        "any program is in an app",
        PACKAGED,
        '    return app if inside and app.endswith(".app") else None\n',
        '    return app if app.endswith(".app") else None\n',
    ),
    (
        "a sentence in the menu is one long line",
        MACOS,
        '            title = "\\n".join(textwrap.wrap(entry.label, TEXT_CHARACTERS)) or entry.label\n',
        "            title = entry.label\n",
    ),
    (
        "a greyed entry can be chosen",
        MACOS,
        "                place if entry.enabled else 0,\n",
        "                place,\n",
    ),
    (
        "no row is ticked",
        MACOS,
        "                bool(entry.checked),\n",
        "                False,\n",
    ),
    (
        "Quit has no key",
        MACOS,
        '                "q" if entry.action is Action.QUIT else "",\n',
        '                "",\n',
    ),
    (
        "VoiceOver is told the app's name alone",
        MACOS,
        '    return ": ".join(part for part in view.tooltip.splitlines() if part)\n',
        "    return NAME\n",
    ),
    (
        "the window draws its notes before its list",
        MACOS,
        '    parts.append(("lead", window.lead))\n    if window.does:',
        '    parts += [("note", note) for note in window.notes]\n    parts.append(("lead", window.lead))\n    if window.does:',
    ),
    (
        "launchd starts the app again after Quit",
        MACOS,
        '        "RunAtLoad": True,\n        "ProcessType": "Interactive",\n',
        '        "RunAtLoad": True,\n        "KeepAlive": True,\n        "ProcessType": "Interactive",\n',
    ),
    (
        "the entry has the command's service's label",
        MACOS,
        "LOGIN_LABEL = BUNDLE_ID\n",
        "LOGIN_LABEL = install.LAUNCHD_LABEL\n",
    ),
    (
        "an entry turned off in its file reads as on",
        MACOS,
        '    return held.get("ProgramArguments") == list(command) and held.get("Disabled") is not True\n',
        '    return held.get("ProgramArguments") == list(command)\n',
    ),
    (
        "an entry for other options reads as this app's",
        MACOS,
        '    return held.get("ProgramArguments") == list(command) and held.get("Disabled") is not True\n',
        '    return (held.get("ProgramArguments") or [None])[0] == list(command)[0] and held.get("Disabled") is not True\n',
    ),
    (
        "an app run from a path of macOS's making is set to start at login",
        MACOS,
        "    return CANT_FROM_HERE if MOVED_ASIDE in program else None\n",
        "    return None\n",
    ),
    (
        "the entry is written though it can't start the app",
        MACOS,
        "        if cant is not None:\n            # Written all the same",
        "        if False:\n            # Written all the same",
    ),
    (
        "turning start at login off leaves the entry",
        MACOS,
        "        if not on:\n            file.unlink(missing_ok=True)\n            return\n",
        "        if not on:\n            return\n",
    ),
    (
        "a file that is no entry is an error",
        MACOS,
        "        except (OSError, ValueError, ExpatError):\n",
        "        except OSError:\n",
    ),
    (
        "launchd is asked to load the entry",
        MACOS,
        "        entry = plistlib.dumps(login_agent(self._command())).decode(\"utf-8\")\n        install.write_atomic(file, entry)\n",
        "        entry = plistlib.dumps(login_agent(self._command())).decode(\"utf-8\")\n        install.write_atomic(file, entry)\n        subprocess.run([\"launchctl\", \"load\", str(file)], check=False)\n",
    ),
    (
        "nothing ends the daemon with the app",
        MACOS,
        '["/bin/sh", "-c", _END_WITH_THE_APP, "sh", str(pid), str(self.stop_grace_seconds)],',
        '["/bin/sh", "-c", "read -r _", "sh", str(pid), str(self.stop_grace_seconds)],',
    ),
    (
        "a daemon that ended is still asked to stop at the app's end",
        MACOS,
        "        with contextlib.suppress(OSError):\n            watcher.kill()\n",
        "        return\n        with contextlib.suppress(OSError):\n            watcher.kill()\n",
    ),
    (
        "the app says something before it has finished launching",
        MACOS,
        "        if not self._launched and not app.isRunning():\n            app.finishLaunching()\n",
        "        if False:\n            app.finishLaunching()\n",
    ),
    (
        "the app finishes launching each time it says something",
        MACOS,
        "            app.finishLaunching()\n        self._launched = True\n",
        "            app.finishLaunching()\n",
    ),
    (
        "an app whose loop runs is made to finish launching again",
        MACOS,
        "        if not self._launched and not app.isRunning():\n",
        "        if not self._launched:\n",
    ),
    (
        "the app is made for Intel too",
        BUILD,
        '    return target == "macos-arm64"\n',
        '    return target.startswith("macos-")\n',
    ),
    (
        "the app's version is the release's tag",
        BUILD,
        "    return found[1] if found else NO_RELEASE_VERSION\n",
        "    return release or NO_RELEASE_VERSION\n",
    ),
    (
        "the build is not told to make the app",
        BUILD,
        "        env[MAC_APP_VERSION] = app_version(release)\n",
        "        pass\n",
    ),
    (
        "a shell's setting decides whether the app is made",
        BUILD,
        "    env.pop(MAC_APP_VERSION, None)\n",
        "",
    ),
    (
        "an app PyInstaller could not sign is only warned of",
        BUILD,
        '        env["PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR"] = "1"\n',
        "",
    ),
    (
        "a build that left no app goes on",
        BUILD,
        "            if not (programs / name).is_file():\n                raise SystemExit(f\"PyInstaller left no {name} in {programs}\")\n",
        "            pass\n",
    ),
    (
        "the app is signed deep, over the driver's signature",
        BUILD,
        '    run("codesign", "--force", "--sign", "-", app)\n',
        '    run("codesign", "--force", "--deep", "--sign", "-", app)\n',
    ),
    (
        "the app is not signed again after what was added",
        BUILD,
        '    run("codesign", "--force", "--sign", "-", app)\n',
        "",
    ),
    (
        "the app is not verified after signing",
        BUILD,
        '    run("codesign", "--verify", "--deep", "--strict", app)\n',
        "",
    ),
    (
        "the release's tag is a plain file among the libraries",
        BUILD,
        "        add_release(app / APP_FILES, release, at=Path(RELEASE_FILE.name))\n        (app / APP_IMPORTS / RELEASE_FILE.name).symlink_to(\n            Path(\"..\", APP_FILES.name, RELEASE_FILE.name)\n        )\n",
        "        add_release(app / APP_IMPORTS, release, at=Path(RELEASE_FILE.name))\n",
    ),
    (
        "the driver goes among the app's resources",
        BUILD,
        'APP_DRIVER_FOLDER = APP_IMPORTS / "cua_driver" / "bin"\n',
        'APP_DRIVER_FOLDER = APP_FILES / "cua_driver" / "bin"\n',
    ),
    (
        "the licences go among the app's libraries",
        BUILD,
        "    add_licences(app / APP_FILES, licences)\n",
        "    add_licences(app / APP_IMPORTS, licences)\n",
    ),
    (
        "the app is packed without its own folder",
        BUILD,
        '    run("ditto", "-c", "-k", "--keepParent", app, packed)\n',
        '    run("ditto", "-c", "-k", app, packed)\n',
    ),
    (
        "an earlier build's app is added to, not replaced",
        BUILD,
        "    packed.unlink(missing_ok=True)\n    run(\"ditto\"",
        "    run(\"ditto\"",
    ),
    (
        "the app has another identifier",
        PACKAGED,
        'MAC_BUNDLE_ID = "co.agpt.autogpt.localpc"\n',
        'MAC_BUNDLE_ID = "co.agpt.autogpt.mac"\n',
    ),
    (
        "the build's description writes the identifier itself",
        SPEC,
        "bundle_identifier=MAC_BUNDLE_ID,",
        'bundle_identifier="co.agpt.autogpt.localpc",',
    ),
    (
        "an app is made though it was given no identifier",
        SPEC,
        "if MAC_APP_VERSION and not MAC_BUNDLE_ID:\n",
        "if False:\n",
    ),
    (
        "the build is not told the identifier",
        BUILD,
        "        env[MAC_APP_BUNDLE_ID] = MAC_BUNDLE_ID\n",
        "",
    ),
    (
        "a shell's setting decides the app's identifier",
        BUILD,
        "    env.pop(MAC_APP_BUNDLE_ID, None)\n",
        "",
    ),
    (
        "the build writes the identifier a second time",
        BUILD,
        'MAC_BUNDLE_ID = _of_the_package("MAC_BUNDLE_ID")\n',
        'MAC_BUNDLE_ID = "co.agpt.autogpt.localpc"\n',
    ),
    (
        "the build writes the app's program's name a second time",
        BUILD,
        'MAC_APP_PROGRAM = _of_the_package("MAC_APP_PROGRAM")\n',
        'MAC_APP_PROGRAM = "AutoGPT"\n',
    ),
    (
        "the Mac's shell writes the identifier a second time",
        MACOS,
        "BUNDLE_ID = packaged.MAC_BUNDLE_ID\n",
        'BUNDLE_ID = "co.agpt.autogpt.localpc"\n',
    ),
    (
        "the app has an icon in the Dock",
        SPEC,
        '            "LSUIElement": True,\n',
        "",
    ),
    (
        "the app's program goes into the command-line download",
        SPEC,
        "    BUNDLE(  # noqa: F821\n",
        "    programs.append(app_program)\n    BUNDLE(  # noqa: F821\n",
    ),
    (
        "the shim in the app is not the folder's own",
        SPEC,
        '        [("autogpt-shim", executable.name, "EXECUTABLE")],\n',
        "",
    ),
    (
        "the app is made on every Mac build",
        SPEC,
        'MAC_APP_VERSION = os.environ.get("AUTOGPT_SHIM_MAC_APP_VERSION") if ON_MACOS else None',
        'MAC_APP_VERSION = "0.0.1" if ON_MACOS else None',
    ),
    (
        "a picture goes under one name only",
        ICON,
        '    32: (b"icp5", b"ic11"),',
        '    32: (b"icp5",),',
    ),
    (
        "two pictures of one size are taken",
        ICON,
        "    if len(by_width) != len(pictures):\n        raise SystemExit(\"Two of the pictures given have one size\")\n",
        "",
    ),
    (
        "the check expects another first window",
        CHECK,
        '    "Sign in to connect it to your AutoGPT account.",\n    "While Otto',
        '    "Sign in to connect this Mac to your AutoGPT account.",\n    "While Otto',
    ),
    (
        "the check expects another menu",
        CHECK,
        '    "Sign in…",\n    "Open logs",\n    "Quit AutoGPT",\n]\n',
        '    "Sign in…",\n    "Open logs",\n    "Quit",\n]\n',
    ),
    (
        "the check's stand-in says a state no daemon writes",
        CHECK,
        '        "phase": "connected",\n',
        '        "phase": "online",\n',
    ),
    (
        "the check's stand-in stops for any process's stop",
        CHECK,
        '    if [ -f "$asked" ] && [ "$(cat "$asked")" = "$$" ]; then',
        '    if [ -f "$asked" ]; then',
    ),
    (
        "the check's stand-in stays for every command",
        CHECK,
        '  *) exit 0 ;;\nesac',
        '  *) ;;\nesac',
    ),
    (
        "the check reads the app with the account's own keychain",
        CHECK,
        '            PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",\n',
        "",
    ),
    (
        "the check gives its stand-in a word no connection has",
        CHECK,
        'PROBLEM = "not_starting"\n',
        'PROBLEM = "no_such_word"\n',
    ),
    (
        "the check expects another sentence in the alert",
        CHECK,
        'CANT_START = "A setting or a missing part keeps AutoGPT from starting. The logs say which."',
        'CANT_START = "A setting keeps AutoGPT from starting."',
    ),
    (
        "the check expects the app to end with another code",
        CHECK,
        "CANT_START_EXIT = 78\n",
        "CANT_START_EXIT = 1\n",
    ),
    (
        "CI opens the app after the build's own check",
        WORKFLOW,
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
    ),
    (
        "the pictures are kept only where every check passed",
        WORKFLOW,
        "        if: always() && matrix.target == 'macos-arm64'\n",
        "        if: matrix.target == 'macos-arm64'\n",
    ),
    (
        "the app is kept under a name a release fetches",
        WORKFLOW,
        "          name: local-executor-app-macos-arm64\n",
        "          name: local-executor-standalone-app-macos-arm64\n",
    ),
    (
        "CI does not check the app",
        WORKFLOW,
        '          python scripts/check_macos_app.py dist/AutoGPT-macos-arm64.zip "${made_for[@]}" --pictures dist/app-pictures\n',
        '          echo "not checked"\n',
    ),
]

# Round 2: what the review of 4dd1c34f asked for.
ROUND_2: list[tuple[str, str, str, str]] = [
    # A terminal's entry that can't be read.
    (
        "nothing is held off beside a terminal's entry that can't be read",
        APP,
        "        if self._service_not_read is not None:\n",
        "        if False:\n",
    ),
    (
        "an entry whose command raised is no entry that is there",
        APP,
        "            self._service_not_read = self._entry_that_is_there()\n            return False\n",
        "            return False\n",
    ),
    (
        "an entry whose command is no command of this program's is no entry that is there",
        APP,
        "        if read is None:\n            self._service_not_read = self._entry_that_is_there()\n",
        "",
    ),
    (
        "an entry that was held for is held for at every start",
        APP,
        "        if seen and seen == self._service_held_for:\n            return True\n",
        "",
    ),
    (
        "saved settings that can't be read are written over for an entry",
        APP,
        "        if self._settings_not_read:\n            # Both are off already, and said to be.",
        "        if False:\n            # Both are off already, and said to be.",
    ),
    (
        "the entry's name is not written with the switches",
        APP,
        "        if self._service_held_for is not None:\n            kept[SERVICE_SEEN] = self._service_held_for\n",
        "",
    ),
    (
        "the entry's name is not read back",
        APP,
        "        seen = saved.get(SERVICE_SEEN) if saved is not None else None\n",
        "        seen = None\n",
    ),
    (
        "the first window is not told the switches are off for an entry",
        APP,
        "                service_not_read=off_for_service,\n",
        "",
    ),
    (
        "Windows' kept copy of its task is an entry seen",
        INSTALL,
        "    if plat == \"windows\":\n        return None\n    try:\n        held = target_path_for",
        "    try:\n        held = target_path_for",
    ),
    (
        "no entry at all has the empty name",
        INSTALL,
        "    except (FileNotFoundError, NotADirectoryError):\n        return None\n    except OSError:\n        return \"\"\n",
        "    except OSError:\n        return \"\"\n",
    ),
    (
        "an entry that can't be opened is no entry",
        INSTALL,
        "    except OSError:\n        return \"\"\n    return hashlib",
        "    except OSError:\n        return None\n    return hashlib",
    ),
    (
        "every entry has one name",
        INSTALL,
        "    return hashlib.sha256(held).hexdigest()\n",
        "    return \"entry\"\n",
    ),
    (
        "the Mac's window does not say why the switches are off",
        MODEL,
        "    if service_not_read and held:\n",
        "    if False:\n",
    ),
    (
        "what the Mac's own settings turn off is said to be off for the entry",
        MODEL,
        "        if not on and in_menu\n    ]\n    said = []\n",
        "        if not on\n    ]\n    said = []\n",
    ),
    (
        "what is off for the entry is said to be off a second time",
        MODEL,
        "        turned_off = [name for name in turned_off if name not in held]\n",
        "",
    ),
    (
        "an entry that can't be read is said as saved settings that can't",
        MODEL,
        "    return _so_they_are_off(SERVICE_NOT_READ, allowed)\n",
        "    return _so_they_are_off(SETTINGS_NOT_READ, allowed)\n",
    ),
    (
        "the sentence for an entry that can't be read is another",
        MODEL,
        "SERVICE_NOT_READ = f\"{NAME} couldn't read the settings it was set up with in a terminal\"\n",
        "SERVICE_NOT_READ = f\"{NAME} couldn't read how it was set up in a terminal\"\n",
    ),
    # A first start from where the app can't start at login, and elsewhere.
    (
        "the Mac's window does not say the tray's own reason",
        MODEL,
        "    elif why_not_at_login:\n        notes.append(why_not_at_login)\n",
        "",
    ),
    (
        "the first window is not told the tray's own reason",
        APP,
        "                why_not_at_login=why,\n",
        "",
    ),
    (
        "that the OS refused is said as the tray's own reason",
        APP,
        "            why = not_at_login if not_at_login != START_AT_LOGIN_FAILED else None\n",
        "            why = not_at_login\n",
    ),
    (
        "a first start elsewhere does not ask why it can't start at login",
        APP,
        "        if self._first_start and not by_itself:\n",
        "        if False:\n",
    ),
    (
        "start at login is turned on by itself wherever the program is",
        APP,
        "        by_itself = self._first_start and self.shell.at_login_by_itself()\n",
        "        by_itself = self._first_start\n",
    ),
    (
        "the first window's answer is not noted",
        APP,
        "        greeted = functools.partial(hooks.note_started, own)\n",
        "        greeted = None\n",
    ),
    (
        "the first start is noted before its window is answered",
        APP,
        "            self._asking = asked\n            try:\n                chosen = self.shell.ask(asked)\n            finally:\n                self._asking = None\n            self._note_greeted()\n",
        "            self._note_greeted()\n            self._asking = asked\n            try:\n                chosen = self.shell.ask(asked)\n            finally:\n                self._asking = None\n",
    ),
    (
        "a first start from where the app can't start at login is noted as had",
        APP,
        "        if self.shell.why_not_at_login() is not None:\n            return\n        try:\n            self._greeted()\n",
        "        try:\n            self._greeted()\n",
    ),
    (
        "a window the app's end closed is noted as answered",
        APP,
        "        if self._greeted is None or self._ended:\n",
        "        if self._greeted is None:\n",
    ),
    (
        "a note that can't be written ends what the window chose",
        APP,
        "        except OSError as exc:\n            logger.warning(\"That the first start's window was answered",
        "        except ZeroDivisionError as exc:\n            logger.warning(\"That the first start's window was answered",
    ),
    (
        "an app anywhere may turn start at login on by itself",
        MACOS,
        "    return any(Path(app).is_relative_to(folder) for folder in kept)\n",
        "    return True\n",
    ),
    (
        "a run from source may turn start at login on by itself",
        MACOS,
        "    if app is None:\n        return False\n    kept = (Path(\"/Applications\")",
        "    if app is None:\n        return True\n    kept = (Path(\"/Applications\")",
    ),
    (
        "the account's own Applications folder is no place for an app",
        MACOS,
        "    kept = (Path(\"/Applications\"), (home or Path.home()) / \"Applications\")\n",
        "    kept = (Path(\"/Applications\"),)\n",
    ),
    (
        "/Applications is no place for an app",
        MACOS,
        "    kept = (Path(\"/Applications\"), (home or Path.home()) / \"Applications\")\n",
        "    kept = ((home or Path.home()) / \"Applications\",)\n",
    ),
    (
        "the Mac's shell turns start at login on by itself everywhere",
        MACOS,
        "        return in_applications(self._command()[0], self._home)\n",
        "        return True\n",
    ),
    (
        "the reason ends with choosing Start at login again",
        MACOS,
        "    \"folder and open it from there.\"\n",
        "    \"folder, open it from there, then choose Start at login again.\"\n",
    ),
    # The watcher.
    (
        "a process that takes no notice of being asked is left running",
        MACOS,
        "        kill -KILL \"$1\" 2>/dev/null\n",
        "        :\n",
    ),
    (
        "a process is ended with no time to stop",
        MACOS,
        "left=\"$2\"\n",
        "left=0\n",
    ),
    (
        "the watcher is not told how long a process has",
        MACOS,
        "\"sh\", str(pid), str(self.stop_grace_seconds)],",
        "\"sh\", str(pid), \"0\"],",
    ),
    (
        "a process has two seconds to stop",
        MACOS,
        "STOP_GRACE_SECONDS = 20\n",
        "STOP_GRACE_SECONDS = 2\n",
    ),
    (
        "a process is not asked before it is ended",
        MACOS,
        "kill -TERM \"$1\" 2>/dev/null || exit 0\n",
        "kill -KILL \"$1\" 2>/dev/null || exit 0\n",
    ),
    # The check's own words.
    (
        "the check expects another reason where the app was moved aside",
        CHECK,
        "    \"folder and open it from there.\"\n)\nFIRST_WINDOW_MOVED_ASIDE",
        "    \"folder, then open it.\"\n)\nFIRST_WINDOW_MOVED_ASIDE",
    ),
    (
        "the check expects another sentence beside a terminal's entry",
        CHECK,
        "    \"and commands are off.\"\n)\nNOT_READ_SAID",
        "    \"and commands were turned off.\"\n)\nNOT_READ_SAID",
    ),
    (
        "the check expects the first window to say start at login outside Applications",
        CHECK,
        "FIRST_WINDOW_ELSEWHERE = FIRST_WINDOW[:-1]\n",
        "FIRST_WINDOW_ELSEWHERE = FIRST_WINDOW[:]\n",
    ),
    (
        "the check expects computer use in the list beside a terminal's entry",
        CHECK,
        "    *FIRST_WINDOW[:3],\n    FIRST_WINDOW[4],\n",
        "    *FIRST_WINDOW[:5],\n",
    ),
    (
        "the check's terminal's entry is at another path",
        CHECK,
        "SERVICE_AGENT = Path(\"Library\", \"LaunchAgents\", \"co.agpt.shim.plist\")\n",
        "SERVICE_AGENT = Path(\"Library\", \"LaunchAgents\", \"co.agpt.autogpt.plist\")\n",
    ),
    (
        "the check's moved-aside folder is none macOS makes",
        CHECK,
        "MOVED_ASIDE = Path(\"AppTranslocation\", \"0B5D7B1C\", \"d\")\n",
        "MOVED_ASIDE = Path(\"Translocated\", \"0B5D7B1C\", \"d\")\n",
    ),
]

# Round 2, second part: when it is said, and beside a connection that runs.
ROUND_2B: list[tuple[str, str, str, str]] = [
    (
        "the switches are not turned off for an entry",
        APP,
        "        for action in newly:\n            self._on[action] = False\n        if newly:\n",
        "        if newly:\n",
    ),
    (
        "that switches are off for an entry is never to be said",
        APP,
        "            self._off_for_service_not_read = True\n            if self.keeper.keeping:\n",
        "            if self.keeper.keeping:\n",
    ),
    (
        "a daemon that runs already keeps what was just turned off",
        APP,
        "            if self.keeper.keeping:\n                # Met from the menu",
        "            if False:\n                # Met from the menu",
    ),
    (
        "an entry met with both off already is not noted",
        APP,
        "        self._service_held_for = seen or None\n        return self._keep() is None\n",
        "        return self._keep() is None\n",
    ),
    (
        "an entry met with both off already is not written down",
        APP,
        "        self._service_held_for = seen or None\n        return self._keep() is None\n",
        "        self._service_held_for = seen or None\n        return True\n",
    ),
    (
        "switches turned off at an earlier look are taken for a person's own",
        APP,
        "        if self._off_for_service_not_read:\n            # Turned off for it at an earlier look in this run, and still\n            # to be said.\n            return True\n",
        "",
    ),
    (
        "the entry's name is not kept when it is said",
        APP,
        "        self._service_held_for = self._service_not_read or None\n",
        "",
    ),
    (
        "it is not written down when it is said",
        APP,
        "        self._service_held_for = self._service_not_read or None\n        self._keep()\n",
        "        self._service_held_for = self._service_not_read or None\n",
    ),
    (
        "an entry that can't be read is said again and again",
        APP,
        "            if not self._off_for_service_not_read:\n                return False\n            self._off_for_service_not_read = False\n",
        "            if not self._off_for_service_not_read:\n                return False\n",
    ),
    (
        "the first window says it, and an alert says it again",
        APP,
        "            off_for_service = not another and self._says_what_is_off_for_a_service()\n",
        "            off_for_service = not another and self._off_for_service_not_read\n",
    ),
    (
        "no tick says what is off for an entry",
        APP,
        "        self._tell_what_is_off_for_a_service(facts.state)\n",
        "",
    ),
    (
        "it is said whichever daemon's word is there",
        APP,
        "        if state is None or not self.keeper.is_its_daemon(state.pid):\n            return\n",
        "        if state is None:\n            return\n",
    ),
    (
        "it is said before any daemon has said anything",
        APP,
        "        if state is None or not self.keeper.is_its_daemon(state.pid):\n            return\n",
        "        if state is not None and not self.keeper.is_its_daemon(state.pid):\n            return\n",
    ),
    (
        "it is said over a dialog that is up",
        APP,
        "        if not self._off_for_service_not_read or self._dialogs_up > 0:\n            return\n",
        "        if not self._off_for_service_not_read:\n            return\n",
    ),
    (
        "the first window says it though another daemon has the connection",
        APP,
        "            another = self._off_for_service_not_read and self._another_has_the_connection()\n",
        "            another = False\n",
    ),
    (
        "the first window lists the app's own switches beside another's connection",
        APP,
        "                allowed=self._allowed_as_the_connection_has_it() if another else self._allowed(),\n",
        "                allowed=self._allowed(),\n",
    ),
    (
        "the first window names entries the menu can't change beside another's connection",
        APP,
        "            commands=state.commands,\n            computer_use_in_menu=False,\n            commands_in_menu=False,\n",
        "            commands=state.commands,\n            computer_use_in_menu=True,\n            commands_in_menu=True,\n",
    ),
    (
        "the first window lists both whatever the other connection runs with",
        APP,
        "            computer_use=state.computer_use,\n            commands=state.commands,\n",
        "            computer_use=True,\n            commands=True,\n",
    ),
    (
        "the keeper knows no daemon as its own",
        APP,
        "            self._started = process.pid\n",
        "",
    ),
    (
        "every process is the keeper's own daemon",
        APP,
        "        return self._started is not None and pid == self._started\n",
        "        return True\n",
    ),
    (
        "a daemon's last word counts as a connection another has",
        APP,
        "        return state is not None and state.live and not self.keeper.is_its_daemon(state.pid)\n",
        "        return state is not None and not self.keeper.is_its_daemon(state.pid)\n",
    ),
    (
        "a look for the entry that failed ends the start",
        APP,
        "        except OSError as exc:\n            logger.warning(\"Whether an autostart entry is there",
        "        except ZeroDivisionError as exc:\n            logger.warning(\"Whether an autostart entry is there",
    ),
    (
        "a look for the entry that failed is no entry",
        APP,
        "could not be looked up: %s\", exc)\n            return \"\"\n",
        "could not be looked up: %s\", exc)\n            return None\n",
    ),
    (
        "the sentence names a switch that was turned on again",
        MODEL,
        "        if in_menu and not (off_by_now and on)\n",
        "        if in_menu\n",
    ),
    (
        "the saved settings' sentence leaves out what the settings say is on",
        MODEL,
        "    return _so_they_are_off(SETTINGS_NOT_READ, allowed)\n",
        "    return _so_they_are_off(SETTINGS_NOT_READ, allowed, off_by_now=True)\n",
    ),
    (
        "the check expects the menu's note beside the terminal's connection",
        CHECK,
        "    *FIRST_WINDOW[2:6],\n    FIRST_WINDOW[-1],\n]\nSIGNED_IN_BUTTONS",
        "    *FIRST_WINDOW[2:7],\n    FIRST_WINDOW[-1],\n]\nSIGNED_IN_BUTTONS",
    ),
    (
        "the check expects two buttons beside the terminal's connection",
        CHECK,
        "SIGNED_IN_BUTTONS = [\"OK\"]\n",
        "SIGNED_IN_BUTTONS = FIRST_BUTTONS\n",
    ),
    (
        "the check's stand-in holds another file than a daemon's lock",
        CHECK,
        "with open(where / \"lock\", \"a+b\") as lock:",
        "with open(where / \"locked\", \"a+b\") as lock:",
    ),
    (
        "the check's stand-in takes a lock a daemon does not see",
        CHECK,
        "fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)",
        "fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)",
    ),
]

# What only a Mac's tests see: they call into AppKit.
APPKIT: list[tuple[str, str, str, str]] = [
    (
        "the menu's rows change while it is open",
        MACOS,
        "        if view is None or menu is None or self._menu_open or view == self._menu_view:\n",
        "        if view is None or menu is None or view == self._menu_view:\n",
    ),
    (
        "the menu is not made again as it is about to open",
        MACOS,
        "            # As the menu is about to open: its rows are the newest view's.\n            self._shell._safely(self._shell._fill)\n",
        "            pass\n",
    ),
    (
        "a view that came while the menu was open is not drawn at the next tick",
        MACOS,
        "        self._tick()\n        # A view that came while the menu was open is drawn once it closed.\n        self._fill()\n",
        "        self._tick()\n",
    ),
    (
        "the menu never counts as closed again",
        MACOS,
        "            self._shell._menu_open = False\n",
        "            pass\n",
    ),
    (
        "a row does what the newest view has at its place",
        MACOS,
        "            action = Action(str(row.representedObject()))\n",
        "            action = self._view.menu[int(row.tag()) - 1].action  # type: ignore[union-attr]\n",
    ),
    (
        "a greyed row can be chosen in AppKit",
        MACOS,
        "            item.setEnabled_(row.enabled)\n",
        "            item.setEnabled_(True)\n",
    ),
    (
        "no row is ticked in AppKit",
        MACOS,
        "                appkit.NSControlStateValueOn if row.ticked else appkit.NSControlStateValueOff\n",
        "                appkit.NSControlStateValueOff\n",
    ),
    (
        "a row has no place in AppKit",
        MACOS,
        "            item.setTag_(row.place)\n",
        "            item.setTag_(0)\n",
    ),
    (
        "no row has a key in AppKit",
        MACOS,
        "                row.title, \"chosen:\" if row.place else None, row.key\n",
        "                row.title, \"chosen:\" if row.place else None, \"\"\n",
    ),
    (
        "a sentence in the menu is not drawn in lines",
        MACOS,
        "            if \"\\n\" in row.title:\n                item.setAttributedTitle_",
        "            if False:\n                item.setAttributedTitle_",
    ),
    (
        "VoiceOver is not told what the icon says",
        MACOS,
        "        button.setAccessibilityLabel_(spoken(view))\n",
        "",
    ),
    (
        "the icon has no tooltip",
        MACOS,
        "        button.setToolTip_(view.tooltip)\n",
        "",
    ),
    (
        "the icon is shown and said not to be",
        MACOS,
        "        return bool(item.isVisible())\n",
        "        return False\n",
    ),
    (
        "the icon's picture is a template",
        MACOS,
        "                image.setTemplate_(False)\n",
        "                image.setTemplate_(True)\n",
    ),
    (
        "the icon's picture is not the menu bar's size",
        MACOS,
        "                image.setSize_((ICON_POINTS, ICON_POINTS))\n",
        "",
    ),
    (
        "a picture's view is named as well as its cell",
        MACOS,
        "        if said is None:\n            view.setAccessibilityElement_(False)\n        if cell is not None:\n",
        "        view.setAccessibilityElement_(said is not None)\n        if cell is not None:\n",
    ),
    (
        "VoiceOver reads the list's pictures",
        MACOS,
        "        self._said_as(mark, None)\n",
        "",
    ),
    (
        "the logo has no name",
        MACOS,
        "        self._said_as(logo, NAME)\n",
        "",
    ),
    (
        "Return presses nothing in the window",
        MACOS,
        "            if place == 0:\n                button.setKeyEquivalent_(\"\\r\")\n",
        "            if False:\n                button.setKeyEquivalent_(\"\\r\")\n",
    ),
    (
        "Escape presses nothing in the window",
        MACOS,
        "            elif place == len(asked.buttons) - 1:\n",
        "            elif False:\n",
    ),
    (
        "the window's parts are drawn from the bottom",
        MACOS,
        "        for kind, text in window_parts(asked):\n",
        "        for kind, text in reversed(window_parts(asked)):\n",
    ),
    (
        "the window has another title",
        MACOS,
        "        window.setTitle_(asked.title)\n",
        "        window.setTitle_(asked.heading)\n",
    ),
    (
        "every button of the window answers with the first",
        MACOS,
        "                question.answer = buttons[place] if 0 <= place < len(buttons) else None\n",
        "                question.answer = buttons[0]\n",
    ),
    (
        "a window that closed is never answered",
        MACOS,
        "                self._questions.remove(question)\n                question.answered.set()\n",
        "                self._questions.remove(question)\n",
    ),
    (
        "a window that closed is still held",
        MACOS,
        "                self._questions.remove(question)\n                question.answered.set()\n",
        "                question.answered.set()\n",
    ),
    (
        "Yes is the button a stray Return presses",
        MACOS,
        "self._alert(title, text, (NO, YES)), None) == YES)",
        "self._alert(title, text, (YES, NO)), None) == YES)",
    ),
    (
        "an alert is shown after the app has quit",
        MACOS,
        "        if self._ended:\n            return None\n        self._launch(app)\n        alert = ",
        "        self._launch(app)\n        alert = ",
    ),
    (
        "an alert is shown before the app has finished launching",
        MACOS,
        "        self._launch(app)\n        alert = appkit.NSAlert.alloc().init()\n",
        "        alert = appkit.NSAlert.alloc().init()\n",
    ),
    (
        "a question with no parts loses its heading",
        MACOS,
        "            text = f\"{asked.heading}\\n\\n{asked.text}\" if asked.heading else asked.text\n",
        "            text = asked.text\n",
    ),
    (
        "an alert the app's end took away is its first button",
        MACOS,
        "        return buttons[chosen] if 0 <= chosen < len(buttons) else None\n",
        "        return buttons[chosen] if 0 <= chosen < len(buttons) else buttons[-1]\n",
    ),
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def moved_after(text: str) -> str:
    """The workflow with the app's step after the build's own check."""
    start = text.index("      # A Mac with Apple silicon: the app the build step left beside the\n")
    end = text.index("      # cua-driver, which the build brings for computer use, links to three\n")
    step = text[start:end]
    rest = text[:start] + text[end:]
    anchor = "      # Windows: the build that was just run, as the app a person installs.\n"
    assert rest.count(anchor) == 1
    return rest.replace(anchor, step + anchor)


def main() -> None:
    survived, failed_to_apply = [], []
    mutations = APPKIT if APPKIT_ONLY else [*MUTATIONS, *ROUND_2, *ROUND_2B]
    names = [name for name, *_rest in mutations]
    assert len(set(names)) == len(names), "two changes have one name"
    for name, file, old, new in mutations:
        if ONLY and name not in ONLY:
            continue
        path = TREE / file
        kept = path.read_bytes()
        before = digest(path)
        text = kept.decode("utf-8")
        if old is None:
            changed = moved_after(text)
        elif text.count(old) != 1:
            failed_to_apply.append((name, text.count(old)))
            continue
        else:
            changed = text.replace(old, new)
        try:
            path.write_text(changed, encoding="utf-8", newline="")
            tests = WORKFLOW_TESTS if file in (WORKFLOW, BUILD, SPEC) else TESTS
            if APPKIT_ONLY:
                tests = ["tests/test_tray_macos.py"]
            ran = subprocess.run(
                [PYTHON, "-m", "pytest", *tests, "-x", "-q", "-p", "no:cacheprovider",
                 "--basetemp", str(TREE.parent / "basetemp-mut")],
                cwd=LE,
                capture_output=True,
                text=True,
            )
        finally:
            path.write_bytes(kept)
        assert digest(path) == before, f"{file} was not put back"
        if ran.returncode == 0:
            survived.append(name)
            print(f"SURVIVED  {name}", flush=True)
        else:
            which = [line for line in ran.stdout.splitlines() if line.startswith("FAILED")][:1]
            print(f"caught    {name}: {which[0][:150] if which else ran.stdout[-200:]!r}", flush=True)
    print(f"\n{len(survived)} survived, {len(failed_to_apply)} could not be made")
    for name in survived:
        print(f"  survived: {name}")
    for name, count in failed_to_apply:
        print(f"  not made: {name} (found {count} times)")
    if survived or failed_to_apply:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
