# Cross-Platform Support — Local PC Executor

> **Status**: Draft v0.1 — subject to change
>
> This document specifies the per-OS behavior contracts that `LocalPCShim` must
> uphold and the assumptions the platform side may make. It complements
> [PROTOCOL.md](PROTOCOL.md) (wire format), [SECURITY.md](SECURITY.md) (per-OS
> attack surface), and [PLATFORM_HOOKS.md](PLATFORM_HOOKS.md) (adapter work on
> the platform side).

The shim's job is to make every supported OS look the same to the platform
adapter. Where that's impossible, the shim advertises what it actually supports
in `HELLO.capabilities` and the platform degrades gracefully.

---

## 1. Supported OS Matrix

| OS | Architecture | Tier | Notes |
|---|---|---|---|
| macOS 13+ (Ventura/Sonoma/Sequoia) | arm64 (Apple Silicon) | **Tier 1** | Primary dev target. Computer use requires Accessibility + Screen Recording for the app that runs the shim. |
| macOS 13+ | x86_64 (Intel) | **Tier 1** | Same code path as arm64; Rosetta not required. |
| Windows 10 / 11 | x86_64 | **Tier 1** | Computer use works on Win32 desktop; UAC-elevated windows are uncontrollable from a non-elevated shim. |
| Ubuntu 22.04 / 24.04, Debian 12 | x86_64 | **Tier 1** | Computer use needs a desktop session: X11, or Wayland through XWayland (or cua-driver's native Wayland backend, opt-in). |
| Ubuntu / Debian | arm64 | **Tier 2** | Same code path; not all hardware features tested. |
| Fedora 39+ / RHEL 9+ | x86_64 | **Tier 2** | Same code path as Ubuntu. Wayland is the default; computer use goes through XWayland. |
| WSL2 (Ubuntu/Debian on Windows) | x86_64 | **Tier 2** | Treated as Linux. `/mnt/c/...` paths work but cross the Windows/Linux permission boundary; see [WSL2 section](#wsl2). No computer use (no display). |
| Windows on ARM | arm64 | **Best-effort** | Untested. Python 3.11+ runs natively; cua-driver ships a `win_arm64` wheel. The install script has no build for it and points to pipx. |
| Other Linux distros (Arch, openSUSE, Alpine, NixOS) | x86_64 / arm64 | **Best-effort** | Should work via the install script on a distro with glibc 2.28 or later, or via pipx. Where the script's build doesn't start, the script says so, changes nothing and points to pipx. Alpine has musl, for which there is no build: the script sends it to pipx, and cua-driver ships no wheel for musl, so no computer use there. Keychain backend depends on installed Secret Service implementation. |
| FreeBSD, OpenBSD, illumos | any | **Unsupported** | Out of scope. |

**Tier definitions**:
- **Tier 1**: CI runs the test suite; release blockers if broken.
- **Tier 2**: CI smoke-tests; bugs accepted but releases don't block.
- **Best-effort**: Code paths exist; community contributions welcome.

---

## 2. Cross-OS Dimensions

One row per dimension. `n/a` means "doesn't apply on this OS." `same` means
"identical behavior to the cell to the left."

### Path handling

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Path separator | `/` | `/` | `\` (also accepts `/`) | The shim reads a wire path as the OS's own `pathlib.Path`. On macOS and Linux a `\` is an ordinary character of a name. |
| Drive letters / UNC | n/a | n/a | `C:\`, `\\server\share` | A path on another drive, relative to another drive's folder (`D:x`), on another share or host (`\\server\share\x`, `//server/share/x`), or in a device namespace (`\\.\`, `\\?\`) is refused by its name, before anything looks at it: resolving one would have Windows connect to the host and sign in with the person's account, or open the device. A root that is itself on a share or a mapped drive takes the paths under it. See [Path Jail Strategy](#path-jail-strategy). |
| Reserved filenames | none | none | `CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM1`–`COM9`, `LPT1`–`LPT9`, and `COM`/`LPT` with a superscript `¹`, `²` or `³` (case-insensitive, with or without extension, and with spaces before the extension) | Refused for every request that names a path (each FILE_* message and a command's `cwd`), at any depth of the path, with `PATH_RESERVED_NAME`, before anything looks at the path. |
| Invalid path chars | NUL (`\0`) | NUL (`\0`) | `< > " \| ? *` and control chars 0–31, after the drive letter; a `:` there is the next row but one | Refused for every request that names a path, with `PATH_INVALID_CHARS`, before anything looks at the path. A `:` in a name on macOS goes to the filesystem as it is. |
| Max path length | 1024 (PATH_MAX) | 4096 (PATH_MAX) | 32767; a path over 260 (MAX_PATH) is opened only where Windows' long-path setting (`LongPathsEnabled`) is on | The jail refuses a longer path with `PATH_INVALID_CHARS`, counting the characters of the path as sent, with `~` expanded; the OS still applies its own limit to what passes. The shim never adds the `\\?\` prefix, and the jail refuses a path that has one: its `?` is no character of a path. |
| Alternate data streams | n/a | n/a | `file.txt:hidden` (NTFS ADS) | The jail refuses any path with a `:` after the drive letter, with `PATH_INVALID_CHARS`, for every request that names a path. It never strips one. |
| Case sensitivity (default FS) | **Insensitive** (APFS default) | **Sensitive** (ext4/btrfs/xfs) | **Insensitive** (NTFS default) | The jail never folds case to let a path in, on any OS. The resolved path must start with the resolved root exactly, or the filesystem itself must say that the root is one of the path's existing ancestors (the same device and inode), which is how another spelling of the root is recognised on a case-insensitive filesystem. Only the early refusal by name sets case aside, and it can only refuse. See [Path Jail Strategy](#path-jail-strategy). |
| Home dir env var | `$HOME` | `$HOME` | `%USERPROFILE%` (also `%HOMEDRIVE%%HOMEPATH%`) | The jail expands a wire path's leading `~` with `Path.expanduser()`, which reads these. |

### Symlinks, junctions, and reparse points

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Symbolic links | Yes (`ln -s`) | Yes | Yes (NTFS, requires `SeCreateSymbolicLinkPrivilege` or developer mode) | Resolve before jail check. |
| Junctions | n/a | n/a | Yes (`mklink /J`) | NTFS reparse points; `os.path.realpath` follows them. |
| Firmlinks | Yes (`/Users`, `/Applications` etc. on APFS) | n/a | n/a | Transparent: a firmlink is not a symlink, so `realpath` leaves the path as it is. |
| Bind mounts | n/a | Yes | n/a | Not resolved by `realpath`; treated as part of the path tree. |
| Canonicalize call | `os.path.realpath` | `os.path.realpath` | `os.path.realpath` (Python 3.8+ resolves junctions) | Always run realpath before path-jail comparison. |

### Remote directory-browser roots

The persistent control channel starts at virtual host roots rather than
accepting a path from the platform.

| Platform | Roots exposed |
|---|---|
| macOS | Canonical home plus accessible real local data volumes immediately under `/Volumes`; system/startup volumes are excluded. |
| Linux | Canonical home plus accessible user mounts immediately under `/media/<login name>` and `/run/media/<login name>`, where udisks mounts a person's removable disks; the login name is the account's own from the user database, and the home folder's name is looked under as well where it differs (a home like `/home/kris@corp`, an overridden `HOME`). `/`, `/proc`, `/sys`, `/dev`, and general `/run` are never roots. |
| WSL2 | Linux home/user mounts plus accessible one-letter fixed-drive mounts immediately under `/mnt`. |
| Windows | Canonical `%USERPROFILE%` plus accessible fixed and removable drive roots (`GetDriveTypeW` 3 and 2); remote, optical and RAM-disk drives are excluded by their type. Only lettered volumes are listed, so the EFI and recovery partitions, which have no letter, are not; one given a letter is a fixed drive like any other. Redirecting reparse roots are excluded. A reparse point counts as redirecting when its tag has the name-surrogate bit (symlinks, junctions); OneDrive's cloud placeholders don't, and stay browsable. |

"Canonical home" is the home folder by its real place: one that is itself a
link (`/home/u -> /data/u`) is resolved first and offered under that path.
Every other link is refused, as below.

Each request lists one immediate level with fixed host-side scan/response caps.
Symlinks, junctions, inaccessible entries, files, and invalid wire names are
skipped. The result includes directory display names and canonical absolute
paths only; navigation and selection use short-lived opaque references.

An invalid wire name is one that isn't valid UTF-8, or one that could read
as another folder's name in the dialog: it holds a control character, a bidi
control, or a zero-width or other invisible format character. U+200C and
U+200D are the exception where a script uses them: inside a Persian word,
after an Indic virama, between the pictographs of an emoji sequence. The
rule is Unicode's own for names (CONTEXTJ, RFC 5892), and the same on every
OS; [PROTOCOL.md](PROTOCOL.md#directory_list_request--directory_list_response)
has it in full.

On Windows, a drive's top folder is listed without the system's own
folders: `Windows`, `Program Files`, `Program Files (x86)`, `ProgramData`,
`Recovery` and `Documents and Settings`. A folder of one of those names
further down is the person's (the `windows` folder of a Flutter project,
say) and is listed like any other. `$RECYCLE.BIN` and `System Volume
Information`, which the system keeps on every volume, are left out wherever
they are.

A folder is listed and can be opened when the account can read and search
it, and chosen for a chat only when it can also write to it. So a folder
the account can only read is still a way to one inside it that is its own:
a removable ext4 or xfs disk, whose top folder is root's as udisks mounts
it, is among the roots. How each system is asked:

| | Can be opened | Can be chosen |
|---|---|---|
| macOS, Linux, WSL2 | `access(2)` for read and search. It takes ACLs into account, and it doesn't open the folder: on macOS, opening one the privacy settings guard (Desktop, Documents, Downloads) would put a prompt on the screen for a folder the person only browsed past. | `access(2)` for write and search as well. |
| Windows | The folder is opened for listing. `os.access` looks at the read-only attribute alone and would call every folder usable, another account's profile under `C:\Users` among them. | The system is asked for a handle on the folder with the right to add a file to it (`FILE_ADD_FILE`), which its access list grants or refuses. No file is made to find out. It is asked the way a file is made, without the backup and restore privileges (below). |

On Windows the answer is the system's for the shim's own process. An
administrator's process whose backup and restore privileges are switched on
(one started from Git Bash; PowerShell and cmd.exe leave them off) is let
into a folder for listing whatever its access list says, so "can be opened"
says yes for it, and listing such a folder then works. Making a file the
ordinary way doesn't use those privileges and is still refused, so "can be
chosen" asks without them: for that one question the thread that asks runs
under a copy of the process's token with the two switched off, and the
process itself is left as it is. Asked with them, it said yes for a folder
no file could be made in, which was then offered for a chat whose every
file operation failed. With the privileges off, as they are in any process
that isn't an administrator's, nothing is different. The shim isn't meant
to run as an administrator ([SECURITY.md](SECURITY.md)).

These looks are part of a listing, so they share its time limit
([PROTOCOL.md](PROTOCOL.md#a-folder-that-doesnt-answer)).

### Shell selection

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| `shell: "auto"` runs | `bash` if on `PATH`, else `sh` | `bash` if on `PATH`, else `sh` | `cmd.exe` | Shim's default for `EXECUTE_COMMAND`. It ignores the user's login shell, so on macOS `auto` runs `bash`, not the default `zsh`. |
| Explicit `shell` values | `bash`, `sh`, `zsh`, `pwsh` | `bash`, `sh`, `zsh`, `pwsh` | `cmd`, `powershell`, `pwsh`, `bash` (Git Bash / WSL) | Each needs its binary on `PATH`; otherwise `SHELL_NOT_AVAILABLE`. See PROTOCOL.md. |
| POSIX `bash -c "..."` shape | Works | Works | Not available unless Git Bash / WSL installed | Platform must not assume bash on Windows — use `argv` array or `shell: "auto"`. |
| Argument quoting | none: `argv` is executed as given | none: `argv` is executed as given | `subprocess.list2cmdline` joins `argv` into the one command line a Windows program gets | The shim adds no quoting to `command`: a shell gets it as sent. `cmd.exe` gets it on a command line the shim builds, `cmd.exe /d /s /c "..."`, since cmd.exe doesn't undo `list2cmdline`'s quoting. See [PROTOCOL.md](PROTOCOL.md#what-each-shell-is-handed). |

### Process control & signals

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Graceful terminate | `SIGTERM` | `SIGTERM` | `CTRL_BREAK_EVENT` for console apps; `TerminateProcess` for GUI apps | Shim picks per-OS in command runner. |
| Hard kill | `SIGKILL` | `SIGKILL` | `TerminateJobObject` on the command's job, which every command that runs has | Always available. |
| Timeout enforcement | `asyncio.timeout` + SIGTERM to the group → SIGKILL to whatever is left of it after 2s, even once the command itself has exited; a cancelled command is stopped the same way | same | `asyncio.timeout` + CTRL_BREAK → wait 2s → end the job, even once the command itself has exited; a cancelled command is stopped the same way | Common timeout sequence; per-OS signal differs. |
| Process group / job control | `setsid` + kill PGID | same | `CREATE_NEW_PROCESS_GROUP` flag, and a job object per command: the command starts suspended and runs once it is in its job, so every process it starts is in the job; one that can't be put in a job (Windows out of resources, or an unusual restriction on the job the shim runs in) is refused with `INTERNAL_ERROR` before it runs, since its stop could end it alone | So we kill child processes spawned by the command. On Windows the job also ends what it holds when its last handle is closed, which is the shim's, for as long as the command runs: a shim that crashed, or was ended from outside, takes its commands with it (on POSIX they run on). A command that is done is let go of otherwise, the limit taken off first: what it started to outlive it keeps running, as on POSIX. A program that asks to leave the job (`CREATE_BREAKAWAY_FROM_JOB`) may, as a POSIX one may leave its group. |

### Environment variables

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Name case sensitivity | Sensitive | Sensitive | **Insensitive** (`PATH` == `Path` == `path`) | Wire payload uses uppercase by convention; shim merges case-folded on Windows. |
| `PATH` separator | `:` | `:` | `;` | Platform should not synthesize `PATH`; let shim use the OS-native env. |
| `HOME` analog | `$HOME` | `$HOME` | `%USERPROFILE%` | Shim exposes both `HOME` and `USERPROFILE` for portability. |
| Temp dir env | `$TMPDIR` | `$TMPDIR` (often unset, fallback `/tmp`) | `%TEMP%` / `%TMP%` | Use `tempfile.gettempdir()` always. |
| Safe-env baseline | preserves `HOME`, `PATH`, `LANG`, `LC_*`, `TZ`, `TMPDIR`, `USER`, `SHELL` | same | preserves `USERPROFILE`, `HOMEDRIVE`, `HOMEPATH`, `Path`, `SystemRoot`, `TEMP`, `TMP`, `ComSpec`, `OS`, `windir`, `LOCALAPPDATA`, `APPDATA` | Shim drops everything else before injecting wire-supplied env. |

### Text encoding & line endings

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Default text encoding | UTF-8 | UTF-8 | UTF-8 on disk; CP1252/locale on console | Shim always reads/writes files as bytes internally. |
| Line ending on disk | `\n` | `\n` | `\r\n` (when an app writes "text" mode) | Shim does NOT auto-translate. See [PROTOCOL.md FILE_READ semantics](PROTOCOL.md). |
| Console / subprocess encoding | UTF-8 | UTF-8 (depends on `LC_*`) | OEM code page (e.g., CP437) or UTF-8 if `PYTHONIOENCODING=utf-8` | Shim sets `PYTHONIOENCODING=utf-8` for every command, and runs `chcp 65001` first in a `cmd.exe` command. |

### Computer use

Computer use runs on cua-driver; see [COMPUTER_USE.md](COMPUTER_USE.md) and
[CUA_DRIVER.md](CUA_DRIVER.md).

| Dimension | macOS | Linux | Windows |
|---|---|---|---|
| Driver runtime | the driver process the shim starts (`--direct`), never CuaDriver.app's service | the driver process (`--direct`), never a `cua-driver serve` daemon | the driver process (`--direct`), never a `cua-driver serve` daemon |
| Reading windows | Accessibility (AX) tree + ScreenCaptureKit | AT-SPI over the session bus + X11/Wayland capture | UI Automation tree + window capture |
| Acting | AX actions in the background, pixel and foreground input as fallbacks | AT-SPI actions, XSendEvent on X11; foreground input on Wayland | UIA patterns and window messages in the background, foreground input as fallback |
| Permissions | Accessibility + Screen Recording, for the app that runs the shim; `doctor` asks for them; with one missing the daemon connects without computer use and says which | none | a non-elevated shim can't drive elevated windows |
| On from the start | yes | yes | yes: **Computer use** in the tray program's menu turns it off |
| Not supported | | sessions without a display | session 0 services; WSL2 (no Windows desktop) |

### Autostart / background daemon

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Install mechanism | launchd LaunchAgent (`~/Library/LaunchAgents/co.agpt.shim.plist`) | systemd user unit (`~/.config/systemd/user/autogpt-shim.service`) | Task Scheduler `\AutoGPT\Shim`, a task of the account that ran `install` (XML at `%LOCALAPPDATA%\autogpt-local-executor\autogpt-shim.xml`, registered via `schtasks /Create /XML ...` from that account's own prompt: see [The Windows task's account](#the-windows-tasks-account)) | `autogpt-shim install` writes the file; the user registers it with the OS service manager (the CLI prints the exact command). `autogpt-shim uninstall` undoes both: see [Uninstalling](#uninstalling). |
| Start at login | `RunAtLoad` + `KeepAlive: {SuccessfulExit=false}` keys | `systemctl --user enable autogpt-shim.service`, then `restart` (which starts it, and starts a running one again on the options `install` was just given) + `loginctl enable-linger $USER` for headless boxes | Trigger: that account's own logon (Task Scheduler `<LogonTrigger>` with the account's `UserId`), with no network condition: a network may not be up yet at the logon, and the shim waits for the platform itself | All require user opt-in: `install` prints the systemctl / launchctl / schtasks command that starts the service and never runs it. The macOS `SuccessfulExit=false` flag is load-bearing: launchd starts the daemon again after every nonzero exit, no more often than every 10 seconds (its default throttle). It doesn't watch TCC.db: while computer use is requested and Accessibility or Screen Recording isn't granted, each start runs the preflight, which starts cua-driver to check the grants, and exits 78 again, so the start after consent is granted in System Settings comes up without the user touching launchctl. See [COMPUTER_USE.md](COMPUTER_USE.md#macos). |
| Logs | `~/Library/Logs/autogpt-local-executor/*.log` | `journalctl --user -u autogpt-shim` + `$XDG_STATE_HOME/autogpt-local-executor/` | `%LOCALAPPDATA%\autogpt-local-executor\logs\` | Audit log location per row "Audit log" below. |
| Restart after an exit | launchd, on any non-zero exit (`KeepAlive: {SuccessfulExit=false}`), at most every 10 s | systemd, on failure after 5 s (`Restart=on-failure`), except after 77 and 78 | The shim itself: the task runs `autogpt-shim start --supervise` | Task Scheduler doesn't start a program again after it exits. Its restart-on-failure setting applies when the action can't be started at all; a program that starts and then exits, with whatever code, is a run that completed. So under the task the shim runs its daemon as a child process and starts it again after an exit that asks for it (75) or a crash, with a pause of 5 s that doubles up to a minute while the daemon doesn't stay up for a minute. 0, 77 and 78 end it, as under systemd. A plain `autogpt-shim start` in a terminal has no such loop. |
| Headless server / no DM | Works (still has launchd) | Works (with `enable-linger`), once the keychain can be read | Works | None require a logged-in GUI session for the WebSocket loop. The sign-in is in the keychain, though: with a desktop's own keychain (GNOME Keyring), a service started after a restart can't read it until somebody has logged in at the desktop, and connects then (see [A locked keychain under systemd](#one-command-connect)). |

#### One command: `connect`

On macOS and Linux `autogpt-shim connect` does the three steps a computer
took one by one: `auth`, `install` and the service manager's own command
to turn the entry on. It is what the setup card's command runs after the
install (`install.sh`, in the [README](../README.md#one-command-that-also-connects-the-computer)),
and it asks the person for something only where it can't do it itself.

| Step | macOS | Linux | Where it can't |
|---|---|---|---|
| Sign in, if no sign-in is kept | Opens the browser, unless the session came in over SSH (`SSH_CONNECTION`, `SSH_TTY`): then it prints the address | Opens the browser where there is a display (`DISPLAY`, `WAYLAND_DISPLAY`, a forwarded one included); without one it prints the address, since Python's `webbrowser` would start a text browser in the terminal and wait for it | No keychain, a locked one, or one that gives no answer within a minute: nothing is signed in, and nothing else is changed. A sign-in AutoGPT refuses, or that nobody makes within five minutes: the same |
| Start at login | Writes the LaunchAgent where its file is not as this run wants it. launchd loads every LaunchAgent in `~/Library/LaunchAgents` at a login at the Mac's screen, unless the job was turned off, so the file and `launchctl enable gui/<uid>/co.agpt.shim` are what set it | Writes the unit where its file is not as wanted, then `systemctl --user daemon-reload` and `systemctl --user enable autogpt-shim.service` | Linux with no user manager to reach (`systemctl --user` fails or is missing: a container, a shell from `su`): no unit is written, and it gives `autogpt-shim start` |
| Start now | `launchctl print gui/<uid>` first, before anything is unloaded. Then an earlier version's agent is taken away, the job is unloaded wherever it is loaded (`launchctl bootout`, in `gui/<uid>` and `user/<uid>`), turned on (`launchctl enable`) and loaded from its file (`launchctl bootstrap gui/<uid> <plist>`), which starts it (`RunAtLoad`). A job is never started as it stands (`kickstart`): launchd runs it as it was loaded, whatever its file says since | `systemctl --user restart autogpt-shim.service`, which starts a unit that is stopped and replaces one that runs | A Mac nobody is logged in at (`launchctl print gui/<uid>` fails): nothing is unloaded, it stays set to start at the next login there, and `connect` gives `autogpt-shim start` where nothing runs |
| Wait until connected | Reads the daemon's state (`status.json`, as `status` does) for up to a minute | The same | It says what the daemon says of itself, and names the log or `autogpt-shim status` |

**One rule for "nothing to do".** `connect` takes neither of the two
things it ends by saying from the entry's file. The file says what a
login would start; it does not say that the service manager read it, nor
that what runs was started from it (`install` writes it and no more, a
reload or an unload can fail after it is written, and a config file it
names can change under a service that runs). So the service manager and
the daemon are each asked:

| | macOS | Linux |
|---|---|---|
| Starts at each login | `launchctl print-disabled gui/<uid>` does not list the job as `disabled` (`true` on older systems), and no entry under the earlier label is in `~/Library/LaunchAgents` | `systemctl --user show` says `UnitFileState=enabled`, and not `NeedDaemonReload=yes`: it has read the unit as its file is now |
| Runs it as its own process | The `pid = <n>` of `launchctl print gui/<uid>/co.agpt.shim`, loaded in the login session and not in `user/<uid>` | `MainPID`, while `ActiveState` is a running one |
| Was started as this run would start it | The daemon's own word, `started_as` in its `status.json`: a name made of the AutoGPT it connects to and signs in at, every setting it was given (by its config file, its options and its environment, not the ones left at their defaults), the arguments it was started with and its version (`local_state.name_of_a_start`). `connect` makes the same name for the entry it wants, from the settings the service will load: the config file and the entry's options, read as the program reads them, with nothing of the terminal's environment (`connect.what_a_start_comes_to`). The daemon's `pid` there has to be the service manager's | The same |

Only where all three hold, and the entry's file is as wanted, does a run
write nothing, tell the service manager nothing, and leave the keychain
unread. Anything else gets the whole sequence again: write, read, turn
on, start again. Each step is safe to repeat, so a run after one that
failed half way ends where a first run would, with no record kept of
which step failed. The service manager and the daemon are asked again
after the sign-in, which a person can make take minutes, once more
before the last line, and after a step that failed; "started by hand" is
said only of a daemon whose process the service manager says is not its
own. Such a daemon that says it uses another sign-in than this run's
(`signs_in_as` in its `status.json`) connects the computer under that
one: `connect` takes it for no connection of its own at any of those
looks, changes nothing, and says so. One that names no sign-in, being of
an earlier version, is not known to use another, and the keychain is
asked.

**Yes, no, or could not be asked.** Each of those answers is one of
three, and the third is never read as either of the others. A command
that ran to its end and said no is an answer (`launchctl print` ends with
an error of its own for a job it does not have); one that was not found,
or did not finish, is none. That holds for every ask: launchd's for the
job in the background session (nothing is let go of where it gives no
answer, and the run says that it did not finish), its for an earlier
version's job, systemd's two properties where its answer lacks one, and
the login manager's for whether the account lingers. systemd that
can't be reached (`su` from another account has no session of yours to
reach it through), and launchd whose `print-disabled` gives no answer,
or has no login session to answer for, leave "starts at each login"
unknown: `connect` then says that the computer is connected and that this
could not be checked, with why, and ends 1. It does not say "started by
hand", which is the service manager's word too. With nobody logged in at
a Mac's screen it says that the entry is written, and promises a start at
the next login there only where launchd said it does not keep the job
off. A keychain that can't be read is the same for the sign-in: whether
one is kept is not known, and "not signed in" is said only where the
keychain said so and none was made.

**Which sign-in.** A daemon's state is kept for the address it connects
to, and one address can be signed in to through more than one set of
pages (`--platform-oauth-url`). So the daemon also says which sign-in it
uses (`signs_in_as`, `local_state.name_of_a_sign_in`). What `connect`
does about a connected computer goes by that, and by who started the
daemon:

- It says the sign-in this run's entry would use: the keychain is left
  unread.
- It was started by hand and says another sign-in: that connection is not
  this run's. `connect` reads no keychain, opens no browser, changes
  nothing, says so and ends 1, as above.
- It is the service's own and says another sign-in (the entry was written
  for other sign-in pages): the keychain is asked, since the entry this
  run writes uses this run's sign-in, and the service is started again
  from it.
- It says none, being of an earlier version, whoever started it: it is not
  known to use another, and the keychain is asked.

**What it has on.** The daemon says whether commands and computer use are
on for this run of it (`commands`, `computer_use`), and the entry this
run wants says which of the two a daemon started from it runs without
(`Entry.without`). One started by hand that has on what the entry has off
still takes it from a chat, whatever the entry says of the next login. The
entry is written and the service turned on as for any run, and before
each line that would say "connected" of it, `connect` says which of the
two that daemon still has on, and to stop it and run again, and ends 1
(`Connect._on_by_hand_and_off_here`). A daemon of a version from before
it said whether commands are on is taken to have them on.

It loads the LaunchAgent in the login session (`gui/<uid>`) by name, and
not with `launchctl load`, which over SSH loads it in the account's
background session, where there is no keychain and no screen. One it
finds loaded there it unloads and loads in the login session instead,
once it knows there is such a session.

An earlier version's LaunchAgent (`install.FORMER_LAUNCHD_LABEL`) would
start a second daemon for the same computer at each login. `install`
takes it away when it writes the entry; `connect` also looks for it at
every start, and does not load its own job where the earlier one could
not be unloaded or its file not removed. Where the file can't be
removed, the entry `install` wrote first is put back as it was (gone, or
with what it held): left beside the other, both would be loaded at the
next login. With nobody logged in at the Mac's screen and the earlier
version running (loaded over SSH), it writes nothing and leaves that one
running; it does the same where launchd gives no answer for the login
session, and unloads nothing on no answer.

What the daemon's state file held before this run's start is not taken
for this start's word: a last word from an earlier run (it had no sign-in
then) would otherwise send a person who is signed in to sign in again.

**What has been run where.** The Linux half runs against the real
`systemctl --user` in CI (`test_real_systemd_says_what_it_has_of_a_unit_and_takes_it_whole_each_time`):
the four properties as `connect` reads them, a unit never heard of, one
written and not read, one changed since it was read, one turned off while
it runs, one stopped, and the three commands each time. The macOS half
runs against the real `launchctl` on CI's macOS runners, in the login
session those have
(`test_real_launchd_says_what_it_has_of_an_agent_and_loads_it_anew_each_time`):
the `pid` line and the `print-disabled` list as `connect` parses them, a
job turned off while it is loaded, one loaded in the background session,
an earlier label's job and entry, and unload, turn on and load each time.
Both use a throwaway service of the test's own. The whole command has
run on a real Linux desktop (Debian 13, systemd 257, GNOME Keyring 48):
a first run, a second, a restart, a logout, over SSH, from `su`, in a
container, and with lingering on. Not run anywhere yet: the whole command
on a Mac (a real keychain, a real sign-in, a real LaunchAgent of
AutoGPT's), a Mac nobody is logged in at with an agent loaded over SSH
(among it, what `launchctl print-disabled gui/<uid>` answers with no such
session: the code takes any answer but a list for "could not be asked"),
and macOS versions other than the runners'.

**A locked keychain under systemd.** With lingering on and nobody at the
desktop after a restart, the service can't read its sign-in: the daemon
ends 75 and systemd starts it again every 5 seconds (`RestartSec=5`),
with one line in `shim.err.log` each time, until a login at the desktop
unlocks the keychain, and it then connects within seconds. `loginctl
enable-linger` therefore keeps AutoGPT running after a logout and does
not start it without a login after a restart, and the lines that name it
say so. The restarts themselves are left as they are for now: waiting
inside the program for the keychain is the change that would end them
(a longer `RestartSec` would only trade them for a slower connect after
the login, and launchd has no equal).

#### The Windows task's account

The Windows task is one account's own. `install` asks `whoami` for the SID
of the account it runs as and writes it into the task's logon trigger and
its principal. So the task starts the shim at that account's logon and runs
it as that account, with that account's Credential Manager. Such a task is
the account's to register: the `schtasks /Create` command that `install`
prints takes no elevated prompt, and neither does `autogpt-shim uninstall`.
If the account can't be read, `install` writes nothing and says why.

A trigger and a principal that name no account make a task for every
account's logon. Only an administrator may register that, and it runs as
whoever registered it: registered from a prompt opened with an
administrator's credentials, it started the shim at the administrator's
logon and never for the person who had installed it.

Task Scheduler keeps one task of a name for the whole computer, where
launchd and systemd keep each account's services apart. So one account on a
computer can have `\AutoGPT\Shim`. A second account can't register another
under that name, and starts the shim itself with `autogpt-shim start`. From
an elevated prompt, which sees every account's tasks, `uninstall` ends and
deletes the task of that name whichever account it belongs to.

#### Uninstalling

`autogpt-shim uninstall` stops the service, unregisters it and removes the
autostart file, in that order: the service managers' own commands for it
(`launchctl unload <plist>`, `systemctl --user disable`) read the file, so
with the file removed first the shim would run on until the next logout.
It runs the service manager itself, and waits a bounded time for each step:

| OS | What it runs | It waits |
|---|---|---|
| macOS | `launchctl bootout <domain>/co.agpt.shim`, in the login session (`gui/<uid>`) and the background one (`user/<uid>`, where an agent loaded over SSH is), then asks launchd until the service has gone | 30 s (launchd kills a service that hasn't exited after 20 s) |
| Linux, WSL2 | `systemctl --user disable --now autogpt-shim.service` while the unit file is there, or `systemctl --user stop` when it is already gone; then `systemctl --user daemon-reload` | 100 s (systemd kills a unit that hasn't stopped after 90 s) |
| Windows | `schtasks /End` and then `schtasks /Delete` on `\AutoGPT\Shim`. Deleting alone would leave what the task started running | 30 s |

It stops only the service the autostart entry started. A shim started by
hand in a terminal isn't the service manager's, and keeps running.

The LaunchAgent's label is `co.agpt.shim`: a launchd label is the reversed
name of a domain its author owns, and the project's is agpt.co. It had
another before. A Mac that installed the service under that earlier label
still has it, and it would start a second shim for the same computer at
every login beside the new one, where the platform lets one connection per
computer stand. So on macOS `install` and `uninstall` also ask launchd for a
service under the earlier label (`FORMER_LAUNCHD_LABEL` in `install.py`),
unload it and remove its file, and say so; with none they say nothing.
`install` does it once the new entry is written, so a write that fails
leaves the earlier service as it was. `connect` reads what the earlier
entry's command holds before it writes this version's (the config file it
names, and what it turns off), so the entry that takes its place holds as
much; one it can't read is left where it is. If the earlier service can't be
unloaded, launchd can't be asked about it, or its file can't be removed,
`install` says so before the new one is loaded, and `uninstall` exits 1,
with the command that stops it. That code goes once no Mac has such a
service.

When the service can't be stopped, it says what failed, removes the file
all the same, prints one command that stops the service without the file,
and exits 1. That happens when the service manager's tool isn't on `PATH`,
when there is no user session bus to reach systemd through (a shell from
`su` or `sudo -u`), when the wait runs out, and on Windows when a prompt that
isn't elevated sees the task but may not end or delete it, as it may not
for one that was registered from an elevated prompt.
With nothing installed and nothing running it changes nothing and exits 0.

On Windows a prompt that isn't elevated sees the account's own task, the one
`install` has it register, and doesn't see another account's. To such a
prompt a task it can't see looks like one that isn't registered. `uninstall`
then says that this account has no task registered, and what such a prompt
can't see, and exits 0: another account's task isn't this account's service.

The systemd user unit sets `AUTOGPT_SHIM_SUPERVISOR=systemd`. It starts at
login, before the desktop exports its display to the user manager. So when
the service started without `DISPLAY` or `WAYLAND_DISPLAY`, the shim takes
them and the rest from the manager once they are there and follows them
across logins; a service that started with a display keeps its own. See
[COMPUTER_USE.md](COMPUTER_USE.md#linux).

An authentication failure (`start` exits 77, `EX_NOPERM`) stops the
service instead of restarting it, since a restart would only retry the
rejected credentials. The systemd unit sets `RestartPreventExitStatus=77`.
launchd's `KeepAlive` restarts any non-zero exit, so the LaunchAgent sets
`AUTOGPT_SHIM_SUPERVISOR=launchd` and `start` exits 0 for this case.
Under the Windows task the shim's own supervisor (`start --supervise`)
doesn't start the daemon again after 77 either. Run
`autogpt-shim auth`, then restart the service. Errors the shim won't
retry, such as a protocol mismatch or a revoked session, already exit 0
and are logged.

A keychain that can't be read yet (still locked at login, say) is not a
failed sign-in: the shim keeps retrying with its reconnect backoff. Nor is
no keychain at all when it reads its sign-in, as with a Secret Service the
desktop session starts after the systemd unit (once the audit key came from
the file fallback, say): the shim couldn't have signed in without one, so it
waits for it, by exiting 75 (below), since the keyring package picks its
backend once per process and only a new one finds a keychain that started
later. The systemd unit doesn't restart on 78
either (`RestartPreventExitStatus=77 78`): a bad config or a preflight
failure fails the same way every time, and Linux has no permission prompt
to wait for. Under launchd, a bad config and a preflight failure no
restart can fix (a preview turned on) exit 0 for the same
reason. Computer use that can't work is no such failure: with no
cua-driver, or a macOS permission missing, the shim connects without
computer use, for files and commands, and says why
([COMPUTER_USE.md](COMPUTER_USE.md#when-it-cant-work)).

A failure at start that can clear on its own exits 75 (`EX_TEMPFAIL`),
which systemd and launchd both restart, and the shim's supervisor does
under the Windows task: audit storage that is full or
not mounted yet, or a keychain still locked when the audit key is read.
So does no keychain at all when the audit key or the sign-in is read, as
with a Secret Service the desktop session starts after the systemd unit:
the shim can't run without one, so it waits for it. The audit-key file fallback stands
in only with `AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE` set: once its key exists,
or while there is no audit log yet that the keychain's key signed and a
new process, which picks keyring's backend afresh, finds no keychain
either. If that process finds one, the start exits 75 like the rest.
An audit log that fails verification can't clear that way, so under
launchd it exits 0 like the other permanent failures; check it with
`autogpt-shim audit verify` and move it aside to start a new log. Nor can
a keyring backend that `PYTHON_KEYRING_BACKEND` or keyring's configuration
file names but that can't be loaded (no such module or class): fix or
remove the setting. Nor can audit storage the shim may not write (permission denied, read-only) or
whose device failed or is gone (an I/O error): fix it, then start the
shim again. A legacy session's `allowed_root` that can't be created is
sorted the same way: a full disk restarts; no permission, a read-only
disk or a file in its place doesn't. The exception is a folder the app may
not open yet on macOS (Files and Folders), a missing permission that exits
78, so launchd relaunches the shim until it is granted.

#### The tray program (Windows)

The Windows download holds `autogpt-tray.exe`, a windowed program beside
the console `autogpt-shim.exe` ([README](../README.md#in-the-tray-windows)).
It keeps the daemon running as a child process, with no console window,
by the same rules as the task's supervisor: `supervise.supervise` decides
after each exit for both.

Windows ends the daemon, and all it started, with a tray program that ends
without having stopped it: one that crashed, or was ended from Task Manager.
Each daemon the tray program starts is in a job of its own for that
(`windows_jobs.end_with_this_process`). Once that daemon has ended, however
it ended, its job is let go. A command it was running has ended with it,
by the command's own job ([Process control & signals](#process-control--signals)). What is left is what was
started for a person to keep: an app that computer use opened, a program a
command started to outlive it. Those run on whatever becomes of the tray
program, as under the task, and as on Linux and macOS: Quit, or an update,
closes nobody's document.

A job allows a program to leave that asks to (`CREATE_BREAKAWAY_FROM_JOB`),
as a command's job does. A sign-in's command is in no such job, so the
browser it opens never is. What the daemon that runs now has opened by
computer use still ends with a tray program that crashed or was ended: it
is the driver's child, and Windows can't tell it from the rest.

| Dimension | Windows | Notes |
|---|---|---|
| Start at login | `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, value `AutoGPT Local PC`: the tray program and its options | Set from the menu. It takes the place of the Task Scheduler task: turning it on, and every start of the tray program, ends and deletes `\AutoGPT\Shim` if it is registered, as `autogpt-shim uninstall` does. Windows runs an entry of 260 characters at most: a longer one (a long path to a config file) is refused, and said in a dialog, and a task that is registered is then left in place. |
| One for an account | A lock file, `~/.autogpt-local-executor/tray/lock` | A second start exits 0. `--quit` asks the running one to quit, through a `stop` file beside the lock. |
| Its daemon's logs | `%LOCALAPPDATA%\autogpt-local-executor\logs\shim.out.log` and `shim.err.log`, with its own `tray.log` | Task Scheduler keeps no output of a task's program; the tray program writes the daemon's to the files the other OSes' services use. A log past 5 MB is set aside as `<name>.1` when the tray program starts. |
| What it shows | `~/.autogpt-local-executor/tray/status.json` | The icon, the tooltip and the menu as last drawn: what the build check reads on a desktop with nobody at it. |
| The sign-ins it was started for | `~/.autogpt-local-executor/tray/sign-ins.json` | For each address the tray program was started for: the keychain entry its sign-in is kept in, the address that revokes it and the client ID, as the token store names them, and the name of the folder that address's daemon keeps its state in. No token. Added to at each start, and read when the app Setup installed is removed. |

The tray program's menu and icon for each state are decided in
`tray/model.py`, with no OS code, and what the program does in
`tray/app.py`. `tray/windows.py` is the layer that draws them on Windows,
through `Shell_NotifyIconW` and `TrackPopupMenu`, with no package added,
and `tray/macos.py` the one for a Mac's menu bar, through AppKit
([below](#the-app-in-the-menu-bar-macos)). A Linux tray is such a layer,
not yet written. Each OS has its own manner, which `tray/model.py` holds
as well (`Manner`): where its menu keeps what, and its words for where
things are. The states, the entries and what each does are the same.

#### The app that Setup installs (Windows)

A platform release also carries the Windows build as an app
([README](../README.md#the-windows-app)): Setup installs the same folder
with the tray program as its main program, and the app then updates
itself. Velopack does the installing and the swapping; the app decides
when (`tray/updates.py`) and answers Velopack's own starts of it
(`tray/hooks.py`).

| Dimension | Windows | Notes |
|---|---|---|
| Where it is installed | `%LOCALAPPDATA%\AutoGPTLocalPC`: `current\` (the build's folder), `packages\` (the package it was installed from, and one being fetched), `Update.exe` and a small starter, `AutoGPT Local PC.exe` | For one account, with no administrator. `current\` is swapped whole at an update, so its path stays the same: the start-at-login entry names `current\autogpt-tray.exe` and outlives every update. |
| How Windows knows it | `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoGPTLocalPC`, shown as **AutoGPT Local PC**, and `AutoGPT Local PC.lnk` in the Start menu | The ID never changes ([RELEASE_RUNBOOK.md](RELEASE_RUNBOOK.md#the-windows-app)). Nothing is put on the desktop. The name is the one the start-at-login entry has, from one place (`tray/model.py`, `LISTED_AS`, and the packer's title, which a test holds to it): not AutoGPT alone, which AutoGPT's desktop app has for its own shortcut and its own entry in that list. The app's own dialogs and its tooltip say AutoGPT. |
| Velopack's starts of the app | `autogpt-tray.exe --veloapp-install`, `-obsolete`, `-updated` or `-uninstall`, then a version | Answered before anything of the tray's own start: no lock, no window, no daemon, exit 0. Velopack ends one that runs longer than 30, 15, 15 and 60 seconds. What a moment asks is done only for one of those four names, spelled so, with a version after it. Another name that begins `--veloapp-`, with a version after it, is answered with 0 and nothing done (a moment a later Velopack adds). Anything else is the tray's own start, which refuses an option it doesn't know: `autogpt-tray.exe --veloapp-uninstall` alone removes nothing. |
| The first start | A note the install leaves, `~/.autogpt-local-executor/tray/first-start`, or Setup's `VELOPACK_FIRSTRUN` in the environment | Setup run with `--silent` starts nothing, so the note is what makes the first start a person makes the first: Start at login is turned on and one dialog says where the icon is and what the Start menu calls the app. |
| When it looks for a newer version | At its start and about every six hours, at `https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/releases.win-x64.json` | The `update_source` setting names another place, for testing: a folder, or an address that starts with `https://` (any other address is refused, with two slashes after its scheme, one or none). A build made for no release looks nowhere without it. |
| When a version it fetched goes in | When the daemon the tray program started says that nothing is using this computer: asked through [`stop-if-idle`](#the-daemons-state-on-this-computer), it stops only with no request under way and none for five minutes, and is asked again a minute later otherwise. At once when chosen in the menu, which asks first while a chat is using the computer: by what the daemon had written when it is chosen, and otherwise by the daemon's own answer a moment later, since a chat's request can have begun in between. At the next start for one fetched before the app ended. | What the daemon wrote in `status.json` only tells the tray program when to ask: it is a moment old. With no daemon running there is none to ask. The version is handed over only on the daemon's yes: it ended with the code that says it stopped for the ask, and its last word, where one could be written, gives `idle` as why it stopped and names the ask. A daemon that ended for anything else while it was asked (told to stop, its sign-in taken away, its connection taken by another copy) has said no such thing, and the version waits. Two more things hold a version back, by itself or chosen in the menu, before the daemon is asked anything: a look for a newer version that is under way, which can take as long as a download (the version is tried again a minute later, and what is then handed over is what Velopack says is fetched at that moment); and, for a version that would go in by itself, a dialog of the app's that is up, the first start's from that start on. |
| While a daemon something else started runs (`autogpt-shim start` in a terminal) | Never by itself, at the start or later. The menu's entry asks first, in words that say the connection will be stopped; on yes that daemon is asked to stop (`stop`) and waited for, for 10 s | The tray program starts its own daemon after the update, as after any. |
| How it goes in | The tray program hands the package to `Update.exe` and ends, once its daemon has ended and nothing else of the app is running from `%LOCALAPPDATA%\AutoGPTLocalPC` (waited for, for 15 s; with one still there nothing is handed over, and `tray.log` names it) | `Update.exe` ends every program it finds running from that folder (Velopack's `force_stop_package`), swaps `current\`, and starts the tray program with the options it had. |
| What an update keeps | The sign-in (the keychain), the pause and the computer use and commands switches (`~/.autogpt-local-executor/state/`), start at login (the registry), the logs and the config file | None of them is in the app's folder. |
| An update that fails half way | `Update.exe` unpacks the new version beside `current\`, renames `current\` aside, and renames the new folder to `current\`. Where that second rename still fails after 30 tries a second apart, it removes the folder it set aside as well as the new one and reports that the app "was left in a broken state" (Velopack 1.2.161, `src/bins/src/commands/apply_windows_impl.rs`: the renames at lines 162 and 175, the removals at 276 to 278). Its start of the app again then names a `current\` that is gone (`apply.rs`, lines 57 to 62) | The install's folder then holds no program, and the Start menu's entry and the start-at-login entry start nothing. A new version that starts and then fails is not put back either: `Update.exe` checks nothing of the program it starts. Velopack is used as released, so nothing in this repository changes either. Setup, opened again, installs over the folder after asking, and everything in the row above is as it was ([README](../README.md#the-windows-app)). |
| Removal | Windows' list of installed apps, which runs `Update.exe --uninstall` | The app's start for it removes the start-at-login entry, ends the sign-in of each address the app was started for (by `tray/sign-ins.json`, with no config file read: asked of AutoGPT, then deleted from the keychain either way; where another program had that sign-in's turn, the keychain is looked at again once the turn is had, within the same 25 s, and `tray.log` says where it never was) and clears `~/.autogpt-local-executor/tray` and, under `state`, the folder of each address the app was started for (by the same list). A state folder for any other address is another program's daemon's, and stays, with its pause. Where the app's log can't be opened, all of this is done just the same. The logs, the config file, the rest of `~/.autogpt-local-executor` and Velopack's own log (`%LOCALAPPDATA%\velopack\velopack_AutoGPTLocalPC.log`) stay. |

Linux keeps the command.

#### The app in the menu bar (macOS)

On a Mac with Apple silicon the same build is also made into an app,
`AutoGPT.app` ([README](../README.md#the-mac-app)), with one file that
installs it and the files an installed app updates itself from. All of it
is built and checked with every change and attached to no release yet. Its
own program is the tray program, under the app's name, and `autogpt-shim`
is beside it in the app.

| Dimension | macOS | Notes |
|---|---|---|
| What it is drawn with | AppKit, through pyobjc: an `NSStatusItem` and its `NSMenu`, `NSAlert` for what the app says and asks, and a window of the app's own for the first start | The standalone build holds pyobjc already. A run from source needs the package's `computer-use` extra; without AppKit the program says so and ends. VoiceOver reads the icon as the app's name and its state, the menu as any menu, and the window's labels and buttons in the order they are drawn. |
| The menu | The state, then **Computer use**, **Commands**, **Start at login** (each ticked when on), then **Pause** or **Resume**, **Sign in…** or **Sign out**, **Open logs**, then **Quit AutoGPT** | The Windows menu's entries in a Mac's order (`tray/model.py`, `Manner.MAC`). A line that is only text and is long (computer use that can't work) is broken into lines and stays one row. The rows are not changed while the menu is open. Under the state, while macOS still has something to allow: **Let Otto use this Mac's screen…**, in place of the connection's sentence for a missing permission, which names the switch as one version of macOS does and can be a moment old. |
| The first start | Every start until the first window was answered on the account, which the app then notes: `~/.autogpt-local-executor/tray/started` | A Mac's installer leaves no note, as Setup does on Windows: it opens the app, and the app goes by its own. A window says what a connected Mac lets AutoGPT do and offers the sign-in. Sign in (or OK, on a Mac that is signed in) answers it and leaves it up where computer use is on: it says where the sign-in stands, and goes on to what macOS has to allow once the Mac is connected (next row). The note is written once the window was answered (a button, or its corner), so a start that ended before that is no first start that was had. It is not written from a path macOS made up for the app (below): the window there says to move the app, and the first start is had once the app is opened from where it was moved to. |
| What macOS has to allow | A window with a row for each: control (Accessibility), seeing the screen (Screen Recording), the Desktop, Documents and Downloads folders, and scripts that control System Events (Automation; not with commands off). `tray/step.py` has the rows and the words, `tray/walk.py` when the window is up and what its buttons do, `macos_grants.py` what macOS allows | It comes by itself: in the first window's place once the Mac is connected, when a Mac connects with the step never answered, at a start after the app ended with it up (macOS quits and reopens an app whose screen recording was switched on), and when something that worked is found taken back, which also marks the icon. Never with computer use off, and never for a connection the app did not start. Each look is a process started for it (`autogpt-shim --packaged-helper macos-look`), since macOS keeps a "no" in the process that was told it: once after the Mac connects, and while the window is up with something left every two seconds for sixty looks after a person last did something at it, then every ten seconds for sixty looks, then once a minute. With every row done it looks no more. A row is **Working** once the thing was done through computer use's own driver, started for the look, with the calls a chat makes (`check_permissions`, `list_windows`, `get_window_state`, `get_desktop_state`), and **Allowed** where macOS allows it and that could not be done. A row's button sets off macOS's own question by a look that asks (`AXIsProcessTrustedWithOptions`, `CGRequestScreenCaptureAccess`, listing the three folders, a script that counts System Events' processes), or opens System Settings on the row's page. No look the app makes by itself can have macOS ask: it runs no script, and lists the folders only once macOS has answered for them in the same run, by a look a row's button set off. Of scripts it asks what macOS says with no person asked (`AEDeterminePermissionToAutomateTarget`, which answers only while System Events runs). macOS has no such way for the folders, so between two starts the app goes by what macOS last answered, for the same program (`packaged.sealed_program`, a hash of what the app's signature seals). For another program, which an update is while the app is not signed with an identity that stays, the two rows are as never asked, and only what macOS says no to counts as taken back. The line under a row names the switch as that Mac's settings do (`step.names_for`: checked on macOS 15 and 26; the names for 27 are from press coverage and were checked on no Mac). What the app remembers is `tray/step.json`: how the window was last closed, whether it was up, what macOS was asked for, what worked, which program that was for, and what macOS last answered for the folders and for scripts. The picture of the screen is held in memory while the window shows it and written nowhere. Once macOS allows both of the first two, the app asks its connection to look at once (`look-again` in the state folder), so the next chat is given computer use. |
| Start at login | `~/Library/LaunchAgents/co.agpt.autogpt.localpc.plist`: the app's program and its options, `RunAtLoad`, no `KeepAlive` | A LaunchAgent and not the app's own login item (`SMAppService`): it works for an app that is not signed, it carries the options that say which platform, and it is a file, which says what it starts. macOS keeps a login item under the identity an app is signed with, and gives it no options. launchd is asked nothing: it reads the folder at the next login, and an entry it loaded at this one is the app that runs. Not kept running: Quit quits. An entry that names another copy of the app, or other options, is not this app's, and reads as off. The first start turns it on with nobody asked only where the app is kept in `/Applications` or the account's own `Applications` folder, at any depth: elsewhere the entry would name the folder a copy was unpacked or downloaded to, so it stays off until a person chooses it. An app macOS runs from a path of its own making (App Translocation, for a copy opened where a browser downloaded it) can't be set to start at login at all: the first window and the menu's entry both say to move it to the Applications folder and open it from there. |
| Taking the command's service's place | As on Windows: turning Start at login on, and a start, stop and remove `co.agpt.shim` if it is for the same address. Not at a start from a folder the app does not turn Start at login on from by itself (above): the service stays what starts the connection at login there, until a person chooses Start at login | The service's command is read from its LaunchAgent (`install.autostart_arguments`), for the address it is for and for what it was set up without, and what it ran without is kept off in the app before the service is removed, as on Windows. An entry that can't be read is another matter (a file `install` did not write, and the two kinds below): the app can't tell which address it is for, nor what it was set up without, and leaves it in place. While that service's daemon runs for the app's address it keeps the connection, and the app shows it as one it did not start: an address has one connection, by the lock in its state folder, and the app's own daemon ends at once there. Where the service's daemon does not have it (it is for another address, it is not loaded, or the app's daemon was first at a login), the app's own connection has the Mac. So that this never turns on what the service was set up without, an entry that is there and can't be read turns both switches off in the app (`install.autostart_entry_seen`, [SECURITY.md](SECURITY.md#what-keeps-an-off-and-where-one-can-still-be-lost)): once for an entry, by a name for what it holds, and theirs to turn on in the menu. The person is told, and it is written down, once the app's own daemon has said something of itself: while the service's connection has the Mac, the first window and the menu show what that connection has, and nothing is said to be off. An entry under the label the service had before (`FORMER_LAUNCHD_LABEL`), and either label's service that launchd has loaded though its file is gone, are entries that can't be read as well, whatever is read of this label's: the app holds for them and removes nothing while one is there, where `uninstall`, whose code it runs to take a service's place, removes all of them. |
| What ends with the app | Its daemon, however the app ends | macOS ends nothing with the program that started it. A watcher (`/bin/sh`, reading a pipe whose other end only the app holds) asks the daemon to stop with SIGTERM once the app is gone, and ends it with SIGKILL if it is still there 20 seconds later, which is what launchd gives a service: a daemon left behind would keep the Mac connected with no icon to say so. What a daemon that has ended left running (an app that computer use opened) runs on. |
| One for an account, its logs, what it shows | As on Windows: the lock and `status.json` in `~/.autogpt-local-executor/tray/`, and `tray.log` beside the daemon's logs in `~/Library/Logs/autogpt-local-executor/` | **Open logs** opens that folder in the Finder. |
| How macOS knows it | Bundle identifier `co.agpt.autogpt.localpc`, name AutoGPT, `LSUIElement` (no icon in the Dock), Apple silicon alone, from macOS 11 | The identifier never changes: macOS keeps what a person allowed the app, and what it lists the app under, by it. |
| Inside the app | `Contents/MacOS/AutoGPT` and `autogpt-shim`; libraries, and computer use's driver, in `Contents/Frameworks`; everything else, the licences among it, in `Contents/Resources` | PyInstaller's own layout for an app (`BUNDLE` in `packaging/standalone/autogpt-shim.spec`). The command-line download, `autogpt-shim-macos-arm64.tar.gz`, is made from the same description and holds none of this. |
| Its signature | Ad hoc, by PyInstaller and again by the build once the driver and the licences are added. The driver's program keeps its maker's signature, and so does Velopack's updater | Not signed with a Developer ID and not notarized, and neither is the installer. macOS blocks a file that a browser downloaded when it is first opened, until a person allows it, and takes each version for a new program: after every update the keychain asks again, and what a person allowed one version is not the next version's. The packer adds its three files after the build sealed the app, so `codesign --verify` says of an installed app that files were added. Nothing checks that seal for an app with no identity; signing is settings the packer takes (`AUTOGPT_SHIM_MAC_SIGN_APP_IDENTITY`, `AUTOGPT_SHIM_MAC_SIGN_INSTALLER_IDENTITY`), with which vpk signs the app once its files are in. |
| Installing it | `AutoGPTLocalPC-osx-arm64-Setup.pkg`, for macOS's own Installer: `~/Applications/AutoGPT.app`, for the account that opens it, with no administrator. The Installer then opens the app | Made by `scripts/pack_macos_app.py` with `pkgbuild` and `productbuild`, from the app as Velopack's packer packed it. Not vpk's own installer, which installs for every account unless a person chooses otherwise: into `/Applications` as the administrator, where the updater, which asks nothing, could never replace the app. This one offers the account's own home and nothing else, and the app stays where it is put (`BundleIsRelocatable` off): the Installer would otherwise install over a copy of the app it finds anywhere on the Mac. Opened again over an app that runs (a repair, a second download), it has that app quit first, as the menu's Quit does, asks what still runs from the app to stop, and ends what has not stopped 20 seconds later: the Installer would otherwise change the files under a running app, and the app it opens afterwards would find one running and end. What runs from the app is told by the file each process's program is (`ps`), held to the app's folder as it is written and as it resolves, letter for letter: a home folder's name is no pattern, and one with a bracket or a star in it would be a broken or a wide one. Where the processes can't be listed, or something still runs from the app at the end, the script ends with 1 and the Installer changes nothing. An install takes away what an earlier install had fetched, in the home it installed for, which it knows by where it installed to and not by `HOME`. The app is opened only once the Installer has ended the install, by a part of the script that is left running and waits for the Installer's history (`/Library/Receipts/InstallHistory.plist`, for ten seconds at most), then two seconds more. From the moment an app has been opened, macOS asks its person before another program changes anything of it (App Management), and the Installer is not done with the app when its scripts end: it then marks the app as touched. Opened by the script itself, the app made macOS ask "Installer.app would like to modify apps on your Mac" on top of the app's first window. The Installer keeps a receipt for the account (`pkgutil --volume ~ --pkgs`), which removing the app leaves. |
| Updates | As on Windows, by the same code (`tray/updates.py`): the look, the fetch, the five quiet minutes, **An update is ready: install now**. The feed is the Mac's own, `releases.osx-arm64.json` | Velopack 1.2.161, the version Windows is pinned to. Its packer adds three files to the app and changes none: the updater among the app's programs (`Contents/MacOS/UpdateMac`), a note of the version (`Contents/Resources/sq.version`) and a link to that note. Fetched versions are kept outside the app, in `~/Library/Caches/velopack/AutoGPTLocalPC`. The updater waits for the app to end, puts the newer app where the old one is in one step (the two folders change places), and starts it with `open`. macOS gives an app that is opened none of what the opener had, so the variable that tells the Windows app the updater started it never arrives: the app is handed one word more, after its own options (`--after-update`). Before a version is handed over, nothing but the app's own program may run from the app (`ps`): the connection's program is inside it. The app is replaced with the rights of the account it runs as, and the updater is told to ask nothing, so an app kept where the account can't change files is not updated, and `tray.log` says so. The updater's log is `~/Library/Logs/velopack_AutoGPTLocalPC.log`. Only an app that holds the updater looks: the app out of the build's own zip does not. |
| Removal | A start of the app's own, which a person makes before the app is thrown away: `AutoGPT --veloapp-uninstall <a version>` | Nothing of an app runs when it is dragged to the Trash, macOS has no list an app is removed through, and Velopack makes none of its four starts on a Mac. The app answers them all the same (`tray/hooks.py`), and this one does what Windows' removal does: the start-at-login entry, where it starts this app, the sign-ins, the app's own folder and the state of each address it was started for. On a Mac it also takes away the versions the app fetched, which Velopack keeps outside the app there. |
| Not there yet | A download on the setup card; a release that holds the Mac's files; an Intel build; a removal a person does not have to type | |

### The daemon's state on this computer

`autogpt-shim start` says where its connection stands in a file other
programs on the computer read: `autogpt-shim status` prints it. The file
is `status.json` in `~/.autogpt-local-executor/state/<name>/`
(`AUTOGPT_SHIM_FALLBACK_DIR` moves the folder), where `<name>` is made
from the address the daemon connects to, so each deployment has its own.

| File | What it is |
|---|---|
| `status.json` | Signed in or not; `starting`, `connecting`, `connected` (and since when), `paused` or `stopped`; why it isn't connected; whether computer use and commands are on, and why computer use is not working where it is on and can't (`computer_use_problem`); whether a chat's request is being handled, and when the last one ended; the daemon's process and a name it made up for this run of itself (`run`). Replaced in one step when any of that changes, and every 3 s besides. A last word whose reason is `idle` also names the ask the daemon stopped for (`answered`). |
| `paused` | There while the daemon is paused (`autogpt-shim pause`, `resume`). |
| `stop` | The process a stop is asked of. The daemon it names ends as it does for SIGTERM, which Windows doesn't have: see [What a stop waits for](#what-a-stop-waits-for). |
| `stop-if-idle` | The daemon a stop is asked of only if nothing is using this computer, by its process and the name of its run (a later process can have the same number, and never the same name); how long it must have been left alone (seconds); until when the asker waits (10 s); and a name for the ask itself. The daemon it names decides, from what it knows that moment: no request under way, the machine's own or a chat's, and none that ended within that time. A request counts until it has ended, also one that the connection it came on let go of when it closed (a file on a network folder that has stopped answering, say). And it says no while the sign-in is being refreshed, a chat's connection asking for it or the computer's own, and while a sign-in that was refreshed could not be stored yet: the new sign-in is on its way to the daemon, or in the daemon alone, and a daemon that stopped then would have to be signed in again. It stops as for `stop`, from that same step refuses requests and sends no refresh of the sign-in (one a connection asks for in that step, or before the stop has reached it, sends nothing and is left to the next start: the daemon's yes was given with none under way, and the stop would cut it off with its request sent), and says so twice: `start` ends with 79, a code of its own for this, and its last word says that it stopped for this ask (`idle`, `answered`). The code is what makes it a yes, since the last word may not get written (a home folder that stalls, a full disk); the word, where it is there, says which ask. Or it goes on, and says so in `not-idle`. With nobody waiting for the answer, a daemon that ended with 79 is started again. The asker takes the file away when it stops waiting, whatever it was told, and a daemon that starts takes away any it finds: none can be for it. |
| `not-idle` | The daemon's no to a `stop-if-idle`, by that ask's name. |
| `lock` | Held by the daemon for as long as it runs. |

A reader believes a phase other than `stopped` only while the file is
younger than 10 s and the process that wrote it still runs. A daemon that
died, or hangs, stops writing, and `status` then says `Not running.`
whatever that phase was. A daemon that stops on purpose writes `stopped`
and why as its last word, and that is read however old it is: `status`
gives the reason until the next start writes over it. The daemon's stop
waits up to two seconds for a write that is under way, and up to two more
for the last word's own. A last word that takes longer can still land
before the process ends. Where it never does, the file keeps the phase
before it, and goes stale as a daemon's that died.

#### What a stop waits for

A daemon that is stopped, by Ctrl+C, by its service manager's SIGTERM or
by a `stop` in its state folder (how the tray program stops it), cancels
the requests under way, stops its chats and writes its last record to the
audit log. Then, before it says `stopped`, it waits for a refresh of the
sign-in whose request is on its way, the computer's own or a chat's. The
platform replaces the refresh token as it answers a refresh, and only that
answer holds the new sign-in: lost with the process, it leaves the keychain
a refresh token that is used up, and the next start has to be signed in
again (`autogpt-shim auth`). The state's heartbeat goes on meanwhile, so
a daemon that waits is not taken for one that died.

A refresh that has sent nothing when the stop is taken sends nothing, and
is left to the next start: the wait is for an answer alone. That is looked
at twice: when the refresh's turn comes, and again at the last step before
its request, once it has had the stored sign-in's turn (which another
process may hold) and read the keychain. A stop decided during either wait
finds the request unsent.

The wait has a limit, by what is stopping the daemon. Where something ends
the process after a set time, that time runs from the stop, so what the
stop has taken by then (requests cancelled, chats stopped) comes off the
wait, down to none. For a service manager's signal the stop is counted,
and refreshes stop being sent, from the signal itself: `start` says the
run is ending as it comes, before the cancel has closed the session.

| Stopped by | The answer is waited for | Why |
|---|---|---|
| Ctrl+C in a terminal; systemd | 30 s, the time an exchange has in all | Nothing ends the process sooner. systemd kills a unit 90 s after its SIGTERM (its default: the unit sets no `TimeoutStopSec`). |
| launchd | Up to 10 s from the stop | launchd kills a service 20 s after its SIGTERM (its default: the LaunchAgent sets no `ExitTimeOut`). |
| `stop` in the state folder: the tray program, for Quit, Sign out, a change of Computer use or Commands, and an update chosen in the menu | Up to 5 s from the stop | The tray program ends the process 10 s after it first asked, and the daemon may take a second to see the ask. |
| Task Scheduler (`schtasks /End`, and `autogpt-shim uninstall` on Windows), and anything else that ends the process at once | Not at all | Windows has no signal for the daemon to handle. Nothing of its stop runs: no last audit record, no last word, and no wait. |

Past the limit the daemon stops, and its log says that the refresh was
not answered and what that can cost. The service managers' times are not
made longer for this: a platform that takes a request and goes quiet must
not keep a computer's connection from stopping.

Paused, the daemon closes its connection and its chats' and makes no
connection, and it keeps running. From the moment the pause is on, no chat
starts and a request that still reaches the closing connection is refused
unserved. The pause is the file, so it holds
across restarts of the daemon and of whatever asked for it, and taking the
file away connects the daemon again, whatever started it: a terminal,
launchd, systemd or the Windows task. A daemon that exited to pause would
need its starter to start it again, and each of those does that another
way, or (after exit 0) not at all.

The pause holds for as long as the daemon can read its folder. One that
can't tell at its start whether it is paused (a home folder that isn't up
yet) looks five more times, a second apart, before it connects, and takes
the pause at the first look that can tell. A folder that never answers
holds no pause anything could set or take away, and a computer kept
unconnected for it would be of no use until someone found out why.

One daemon runs for a deployment at a time. A second `autogpt-shim start`
finds the lock held, says which process holds it and exits 78 (0 under
launchd), which no supervisor restarts. Without the lock both connected:
the platform keeps one connection for each computer, so it ended the
earlier one, whose daemon then exited 0 and stayed down, until the next
login started both again. A legacy session (`--session-id`) is a
connection of its own and takes no lock, and `pause` refuses it: its
daemon looks for no pause.

The lock is as good as the folder it is in. Where the shim's own folder
can't be written, or is on a filesystem that takes no file locks (some
network homes), the daemon says so in its log and runs without one, as it
did before there was a lock: run one daemon there, or point
`AUTOGPT_SHIM_FALLBACK_DIR` at a folder on a local disk. The process the
refusal names is the one the state file names, so it names none when that
daemon has written no state yet, or when the state there can't be read or
is too old to be that daemon's word.

### Packaging & install

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Primary installer | `install.sh` | `install.sh` | `install.ps1` | The deployment's own script: the command at `<its address>/install.sh`, which the deployment writes with its two addresses in it and which fetches the installer, the file at `/local-pc/install.sh`; `install.ps1` at `<its address>/local-pc/install.ps1`. One command, nothing to install first. On macOS and Linux it goes on to connect the computer, unless it is handed `install-only`. It fetches the standalone download of the newest platform release (or of the one `AUTOGPT_SHIM_INSTALL_RELEASE` names), checks it against the SHA-256 that release lists for it, runs it once, and puts it in place: a folder for each build under `~/.local/share/autogpt-local-executor/standalone/` with `~/.local/bin/autogpt-shim` a link to the one in use, and on Windows one folder, `%LOCALAPPDATA%\autogpt-local-executor\autogpt-shim\`. See the [README](../README.md#install-alpha). |
| Manual installer | `pipx` | `pipx` | `pipx` | For a computer the script has no build for, and for the `hardware` and `local-llm` extras, which are not in the download. From the main repository, at the tag of the platform release the deployment runs: `pipx install "git+https://github.com/Significant-Gravitas/AutoGPT.git@autogpt-platform-beta-v<version>#subdirectory=local_executor"`. The package is not on PyPI. See the [README](../README.md#with-pipx). |
| Standalone download | `.tar.gz`, Apple silicon and Intel | `.tar.gz`, x86_64 and aarch64, glibc 2.28 or later | `.zip`, x86_64 | What the install script installs: one folder with the shim and its own Python, built for each platform release and attached to it ([RELEASE_RUNBOOK.md](RELEASE_RUNBOOK.md)). It comes with cua-driver for computer use, which on Linux needs glibc 2.31 and a desktop's X11 libraries ([COMPUTER_USE.md](COMPUTER_USE.md#turning-it-on)). No build is made for Linux with musl (Alpine) or for Windows on ARM, and on those the script points to pipx. (Windows on ARM runs the x86_64 build through Windows' own emulation; that is not tried, so the script does not install it there.) |
| Secondary | Homebrew tap (`brew install Significant-Gravitas/tap/autogpt-local-executor`) | distro packages (deb/rpm) — best-effort | Scoop / winget — best-effort | Future. The Homebrew and Scoop stubs install from PyPI and are on hold. |
| App | none yet | none: Linux keeps the command | `AutoGPTLocalPC-win-x64-Setup.exe`, x86_64 | A file to download and open, attached to each platform release: it installs the standalone download's folder for one account and the app then keeps itself up to date ([The app that Setup installs](#the-app-that-setup-installs-windows)). |
| Signing | Ad hoc only. Apple Developer ID + notarization, not set up | none | none. Authenticode, not set up (SmartScreen) | A file fetched by `curl` or PowerShell runs as it is. The Windows Setup is downloaded with a browser, and Windows warns before it opens an unsigned one. |
| Python runtime | script: the 3.12 inside the download; pipx: 3.11+ via pyenv/pipx-bundled | script: the 3.12 inside the download; pipx: 3.11+ via distro or pyenv | script: the 3.12 inside the download; pipx: 3.11+ via python.org or Microsoft Store | The script never uses the system's Python, or needs one: every script install runs the Python its build was made with. Pin to 3.11 minimum in `pyproject.toml`. |

### Keychain / credential storage

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| Backend | Keychain Services | Secret Service (D-Bus) — gnome-keyring or kwallet | Windows Credential Manager | Via the `keyring` library. |
| Headless fallback | Requires usable keyring | **`keyring` fails** if no D-Bus / no keyring daemon | Requires usable keyring | OAuth tokens have no file fallback. Configure a supported keyring before pairing. The legacy audit-key fallback does not store OAuth tokens. |
| WSL2 | n/a | Use a supported Linux keyring; none is configured by default in many distros | n/a | Pairing requires working keyring storage. |

### Machine ID

HELLO's `machine_id` is the shim's own ID for the computer: the platform
knows the computer by it, and every audit record and folder grant carries
it. The shim derives it (HMAC-SHA256, written as a UUID) from two things
together, and sends, logs and prints neither:

- **The operating system's identifier**, in the table below. Other software
  on the computer reads the same value, and `machine-id(5)` asks
  applications not to send it over a network, so it is only an input.
- **A random value the shim makes itself** and keeps in its own folder:
  `~/.autogpt-local-executor/machine-id-seed`
  (`%USERPROFILE%\.autogpt-local-executor\machine-id-seed` on Windows; the
  folder is `AUTOGPT_SHIM_FALLBACK_DIR` when that is set).

With no identifier to read, the ID comes from the stored value alone. The
hostname is never part of it.

An identifier that is there and couldn't be read at one start is another
matter. macOS's is read by running `ioreg`, which can fail or not answer in
its five seconds at a busy login. The ID derived without it would be
another one, and for that start the platform would see a new computer, so
the start stops with exit 75 and the next one reads it again. On Linux and
Windows, a file or a registry value that isn't there, or that the account
may not read, stays that way from one start to the next, so it counts as no
identifier, and the ID is the same each time. A read that fails any other
way there (an I/O error) stops the start like the Mac's.

One case on Linux doesn't stay that way: a file the account could read at
one start and may not read at the next (its mode was changed, or the shim
now runs in a sandbox). Counted as no identifier, it would give the
computer the ID it has without one, a new computer to the platform. So a
start that reads the identifier from a file keeps, in
`machine-id-kept` beside the stored value, the ID it derived and what
`stat` says of that file: its inode, when it was last written, and its
size. Changing a file's permissions leaves those as they were; writing it
again or replacing it doesn't. A later start that finds the very same file
shut to it goes on under the kept ID, and says so in its log. That holds
where the two files Linux keeps the identifier in hold different ones, too:
with the first shut, the second's identifier doesn't take its place. Nothing
stops, and the identifier itself is still never stored. A file the account
could never read has nothing kept for it, so it counts as no identifier, as
before; that also keeps two computers that share a home folder apart, since
each finds its own file. An entry is bound to the stored value it was made
under, so deleting `machine-id-seed` for a new ID leaves nothing to take
the old ID from. Two cases are not covered, and still count as no
identifier: a file whose status the system won't give either (a sandbox
that hides it altogether), since there is then nothing to tell the file
by, and a registry value on Windows that the account may no longer read.

| Dimension | macOS | Linux | Windows | Notes |
|---|---|---|---|---|
| The operating system's identifier | `ioreg -rd1 -c IOPlatformExpertDevice` → `IOPlatformUUID` | `/etc/machine-id` (fallback `/var/lib/dbus/machine-id`) | Registry `HKLM\SOFTWARE\Microsoft\Cryptography\MachineGuid` | An input of the ID only: never sent, logged, printed or stored by the shim. |
| It changes on | Logic-board replacement or fresh macOS install | `systemd-machine-id-setup --commit` (rare) | OS reinstall | The machine ID changes with it. |
| WSL2 | n/a | Has its own `/etc/machine-id`, distinct from the Windows host's, and its own home folder | n/a | A Windows host and a WSL2 distribution on it are two computers, by design. |
| Form the derivation takes | 32 hex digits, lower case | same | same | The shim drops the space around the identifier, braces and dashes and lowers its case first, so one computer can't get two IDs from how its identifier is written. Anything that isn't 32 hex digits (an empty file, systemd's `uninitialized`) counts as no identifier. |
| Wire format of the machine ID | UUID string, lowercase, dashes | same | same | |

The derivation is fixed: a change would give every computer a new ID.
`tests/test_machine_identity.py` pins it with known inputs and outputs.

**What counts as one computer.** One account's shim on one installation of
an operating system. Each account's shim keeps its own stored value, so two
accounts on one computer have two IDs, and one person's several computers
each have their own:

- two computers whose operating systems hold the same identifier (made
  from one image) differ by their stored values;
- two computers that share a home folder (an NFS home, a roaming Windows
  profile) share the stored value and differ by their identifiers;
- two computers that share a home folder *and* hold the same identifier
  get the same ID, and the second to connect takes the first one's place.
  Give one of them a folder of its own with `AUTOGPT_SHIM_FALLBACK_DIR`
  (every command of that computer's shim needs the same value), or a
  `machine_id` of its own.

**Where the stored value is kept, and why there.** The folder is the one
every shim of an account uses whatever its config file and audit log: it
holds the lock a new audit key is made under, the stored sign-in's locks,
and the audit key itself where there is no keychain. So an account's shims
share one ID however they are set up, which the platform's one connection
for each computer goes by. Beside the audit log the value would follow
`audit_log_path`, and a second config would look like a second computer.
It isn't in the keychain: Windows' credential store can follow an account
between a domain's computers, and a locked keychain would hold up the ID.

**How it is made.** Once, by the first `autogpt-shim start` that needs an
ID (so by the autostart service too). No other command reads the
operating system's identifier or makes the value: `--help`, `status`,
`doctor`, `auth`, `revoke`, `install`, `uninstall` and the `audit`
commands leave the folder as it was. The value is written whole to a file
of its own, readable by its owner only, and then given its name in a way
that fails when the name is taken, so two starts at once end with one
value and one ID. That way is always one step: a hard link, else a rename
that refuses to replace (Windows' own, Linux's and macOS's with their flag
for it). On a filesystem with neither (FAT and exFAT, an SMB share without
links, sshfs) the name is made new, which fails everywhere if it exists,
and the value written under it; never a look for the name followed by a
rename, between which another start's value could take the name and be
replaced. A file under the name is therefore a whole value, or on those
last filesystems one another start is writing that moment, which a start
waits two seconds for. Once a whole value is under the name it stays, even
if writing its line ending or syncing it to disk then fails, since another
start may have read it by then: whole is what a start takes for the value,
its 64 digits with or without the line ending. A file there that then
isn't a whole value stops
`start` (exit 78) rather than be replaced. So does a folder the value
can't be kept in (exit 78, or 75 when
a restart can fix it, such as a full disk): the shim doesn't run under an
ID made for one start, which the platform would see as a new computer each
time. The message names the file and the two ways out: point
`AUTOGPT_SHIM_FALLBACK_DIR` at a folder that can hold it (the folder a
first start needs for the audit key's lock as well), or set a `machine_id`.
No file locks are needed for it, so a home without them keeps the value
like any other.

**What keeps the ID, and what changes it.** The computer has the same ID
at every start, and after the shim is upgraded or reinstalled, for as long
as the stored value is kept and the operating system's identifier stays
the same. Deleting `machine-id-seed`, or the folder it is in, gives the
computer a new ID at the next start (`machine-id-kept` beside it holds no
ID for a new stored value, and can go with it or stay):

- The platform shows a new computer. It lists the shims that are
  connected, so the old one is simply no longer there.
- Each chat bound to the old ID asks for its computer and folder again.
  Nothing on the computer is lost: its files and its audit log stay.
- Those chats couldn't be restored in any case once the audit key is gone
  as well. A chat's folder comes back from a grant this shim signed with a
  key made from its audit key, and the grant names the machine ID. Where
  there is no keychain the audit key is a file in the same folder, so
  deleting the folder takes both; no grant verifies under a new key,
  whatever the ID. Where the key is in the keychain and only the stored
  value is deleted, the key still verifies the grants' signatures, and
  the grants are refused all the same, for naming another machine; the
  platform doesn't find the chat's computer among the connected ones
  either.

A `machine_id` set in the config file, or with `AUTOGPT_SHIM_MACHINE_ID`,
is sent as given, and nothing above runs.

**Telling two computers apart.** The platform's folder dialog lists each
connected computer by its `display_name` and its operating system. The
display name is the hostname unless you set another, so two computers with
the same hostname look the same there until one of them gets its own: put
`display_name = "Work laptop"` in the config file, or set
`AUTOGPT_SHIM_DISPLAY_NAME`, and start the shim again. `autogpt-shim
start` prints the machine ID it runs under.

### Audit log location

| OS | Path |
|---|---|
| macOS | `~/Library/Logs/autogpt-local-executor/audit.log` |
| Linux | `$XDG_STATE_HOME/autogpt-local-executor/audit.log` (fallback `~/.local/state/autogpt-local-executor/audit.log`) |
| Windows | `%LOCALAPPDATA%\autogpt-local-executor\logs\audit.log` |
| WSL2 | Linux path; `/mnt/c/...` is allowed but discouraged (slow, Windows ACLs). |

### Default `allowed_root`

| OS | Default | Rationale |
|---|---|---|
| macOS | `~/Documents/autogpt-workspace` | Documents is iCloud-syncable and Finder-visible. |
| Linux | `~/autogpt-workspace` | XDG dirs vary too much; flat home is universal. |
| Windows | `%USERPROFILE%\autogpt-workspace` | Same rationale as Linux; visible in Explorer sidebar. |
| WSL2 | `~/autogpt-workspace` inside the distro | Avoid `/mnt/c` by default; user can override. |

Shim creates the directory on first run if missing. User can override via
`--allowed-root /some/path` on the CLI or in `config.toml`. A relative path
in `config.toml` is taken from the folder the shim starts in, which for the
autostart service is the home folder (systemd) rather than the one `install`
ran in, so `install` refuses one; a relative `--allowed-root` given to
`install` is made absolute against its folder.

### OAuth callback port

| Dimension | All OSes |
|---|---|
| Default port | `41899` |
| Fallback strategy | If `41899` is in use, scan `41899–41910` and bind the first free port. |
| Listener address | Loopback only: `127.0.0.1`, and `::1` on the same port where the machine has IPv6 (the redirect says `localhost`, which a browser may try as either). Never `0.0.0.0` or `::`. A port taken on either address is skipped. |
| Firewall behavior | Most OSes prompt for inbound localhost binds on first run (macOS Application Firewall, Windows Defender Firewall). User must approve. |

### Network isolation (future, not v0)

| OS | Mechanism | Status |
|---|---|---|
| Linux | network namespaces + `nftables` egress rules | Planned (root-required helper) |
| macOS | `pf` packet filter rules per-PID via `pfctl` anchor | Future |
| Windows | Windows Filtering Platform (WFP) callouts | Future |

### `HELLO.platform` and `HELLO.arch` values

See [PROTOCOL.md](PROTOCOL.md) for the wire enum. Summary:

| Python detection | Wire `platform` value |
|---|---|
| `sys.platform == "darwin"` | `darwin` |
| `sys.platform == "linux"` AND `/proc/version` lacks `microsoft` | `linux` |
| `sys.platform == "linux"` AND `/proc/version` contains `microsoft` | `wsl2` |
| `sys.platform == "win32"` | `windows` |

| `platform.machine()` | Wire `arch` value |
|---|---|
| `x86_64`, `AMD64`, `amd64` | `x86_64` |
| `arm64`, `aarch64`, `ARM64` | `arm64` |
| anything else | reject HELLO with `UNSUPPORTED_ARCH` |

---

## Path Jail Strategy

The path jail is the most security-critical component of the shim. A naive
prefix string check (`path.startswith(allowed_root)`) is **broken** in three
ways:

1. `/Users/alice/autogpt-workspace2` starts with `/Users/alice/autogpt-workspace`.
2. On case-insensitive FS, `/users/alice/...` is the same directory but a
   different string.
3. Symlinks, junctions, and reparse points let an inside-jail path resolve to
   outside-jail.

### Algorithm

For every FILE_* operation (READ, WRITE, STAT, LIST, DELETE, MOVE — and both
source AND destination of MOVE):

```
def is_inside_jail(requested_path: str, allowed_root: str) -> bool:
    # 1. Lexical normalize. Handle Windows drive letters, UNC, mixed slashes.
    p = pathlib.Path(requested_path).expanduser()

    # 2. Reject obvious bad shapes BEFORE filesystem access.
    if exceeds_path_max(p):           # 1024, 4096 or 32767 characters
        return False
    if is_reserved_name(p):           # Windows: CON, PRN, NUL, COM1, ...
        return False
    if has_alternate_data_stream(p):  # Windows: "file.txt:hidden"
        return False
    if has_invalid_chars(p):          # Windows: < > " | ? * and ctrl chars;
        return False                  # elsewhere NUL

    # 3. Resolve the root, the folder the person chose, and refuse by its
    #    name a path that is plainly outside it, BEFORE anything looks at the
    #    path. Resolving `\\host\share\x` has Windows connect to the host and
    #    sign in with the person's account, `\\.\pipe\x` opens a device, and
    #    on macOS `/net/<host>/x` has autofs contact the host. A relative
    #    path is taken from the root. The path has to begin with the root
    #    as it is written and stay under it name by name, each `..` followed
    #    in its place: one that leaves the root and comes back
    #    (`/net/<host>/../../workspace/x`) would have the folder outside
    #    looked at on the way. The names a path inside the root can start
    #    with are the root as configured, the root as resolved, and the root
    #    by the home folder's own name (what `~` expands to); case, the form
    #    of an accented letter and, on Windows, the separator are set aside.
    root_resolved = os.path.realpath(allowed_root, strict=True)
    if plainly_outside(p, root_spellings(allowed_root, root_resolved)):
        return False

    # 4. Resolve symlinks, junctions, firmlinks, reparse points.
    #    Use os.path.realpath, NOT pathlib.Path.resolve() — realpath handles
    #    junctions correctly on Windows since Python 3.8; resolve() can hang
    #    on broken symlinks on some FS. A relative path is taken from the
    #    root, as the platform means one, never from the shim's working
    #    directory.
    try:
        resolved = os.path.realpath(os.path.join(allowed_root, p), strict=False)
    except OSError:
        return False

    # 5. Exact prefix with a path separator boundary.
    #    Append os.sep to prevent /foo matching /foobar.
    root_prefix = root_resolved.rstrip(os.sep) + os.sep
    if resolved == root_resolved or resolved.startswith(root_prefix):
        return True

    # 6. Same directory, different spelling. A case-insensitive filesystem
    #    accepts any case, and macOS realpath keeps the spelling it was given.
    #    Never fold case to compare: `WS` beside a root `Ws` is a different
    #    directory wherever a directory on the way is case-sensitive (case-
    #    sensitive APFS, per-directory NTFS, case-folding ext4 off). Ask the
    #    filesystem: the path is inside only if the root is one of its
    #    existing ancestors, by device and inode.
    root_info = os.stat(root_resolved)
    if root_info.st_ino == 0:
        return False  # no inode numbers, no identity
    for ancestor in (Path(resolved), *Path(resolved).parents):
        try:
            info = os.stat(ancestor)
        except OSError:
            continue  # not created yet
        if (info.st_dev, info.st_ino) == (root_info.st_dev, root_info.st_ino):
            return True
    return False
```

Key invariants:

- **Look at nothing the name rules out.** A path that is outside the root by
  its name is refused before `realpath`, `stat` or `open` is called on it:
  another drive, share, host or device namespace on Windows, and on every
  OS an absolute path that isn't under the root or one that climbs above
  it through `..` at any point, even to come back down into it: resolving
  looks at every folder a path passes through, so where it ends doesn't
  decide what is looked at. Step 3 only ever lets a path through to be resolved; it
  never lets one in. It compares names more loosely than the filesystem
  may (any case), so what passes is still decided by steps 4 to 6.
- **The root's names are the ones the shim gave out.** The platform sends
  paths under the root the shim reported, already normalized, and a
  command's output names the resolved root. A path that reaches the root
  through some other link outside it (`/var/folders/...` for a root chosen
  as `/private/var/folders/...`, say) is refused: name it by the root. On
  Windows an 8.3 name counts where the root was configured with it
  (`C:\Users\RUNNER~1\ws`): a root given by its long name isn't reached by
  8.3 names.
- **A link inside the root is still followed.** Its name is inside, so it
  is resolved, which is how the jail learns where it points. One that
  points at a network path (`\\host\share`, `/net/<host>`) has the system
  contact that host before the request is refused. Only someone who can
  already write in the shared folder can put such a link there.
- **Always realpath both sides.** Never compare a not-yet-resolved path against
  a resolved root.
- **Always check with a separator boundary.** `/foo` must not match `/foobar`.
- **Never fold case to let a path in.** Case sensitivity varies per volume
  and, on NTFS, per directory, so neither a hardcoded "macOS = insensitive"
  nor a probe of one directory is safe. Compare the exact spelling, then
  filesystem identity. (Step 3 sets case aside only to choose what is
  looked at.) The check never writes anything.
- **Validate complete destinations before creation.** FILE_WRITE may create
  a new file under an existing in-root parent; `create_parents: true` also
  allows missing in-root parents. FILE_MOVE may target a new in-root name.
  Every destination still passes complete canonical-path validation.

Content access has an additional check beyond canonical paths. FILE_READ and
FILE_WRITE reject non-regular files and regular files whose link count is not
exactly one. Hard links have no canonical "original" path, so this deliberately
also rejects multiple links entirely inside the workspace. The content opener
checks existing metadata before opening, opens without truncating, and checks
the opened descriptor with `fstat` before reading or truncating/writing. Where
available, nonblocking and no-follow open flags avoid FIFO waits and reject
replacement final-component symlinks. These are additional defenses, not
descriptor-based traversal of every ancestor or a same-user race guarantee.

FILE_MOVE uses filesystem rename/replace only, without a copy-and-delete
fallback. Cross-device moves fail without pre-deleting the destination;
overwriting a nonempty directory also fails. This prevents a move from reading
linked or special-file content indirectly during a cross-device copy. An
in-root hard-link entry may still be listed, statted, unlinked, or renamed;
these operations do not grant content access, and its content remains blocked.

FILE_DELETE and FILE_MOVE act on the entry a path names: a symlink or junction
is removed, renamed or replaced itself, never its target. The path must still
resolve inside the root, and so must the entry's directory, so neither
operation can act on the root itself.

### What the algorithm catches

| Attack | Caught at step |
|---|---|
| `../../../etc/passwd` | 1 (normalize) → 3 (outside by its name; nothing is looked at) |
| `/etc/passwd`, `/workspace/../etc/passwd` | 3 (outside by its name) |
| `\\host\share\x`, `//host/share/x` (Windows) | 3 (another share: no connection is made) |
| `\\.\pipe\x`, `\\.\C:\workspace\x` (Windows) | 3 (a device namespace) |
| `D:\x`, `D:x` (root on `C:`) | 3 (another drive) |
| `/net/<host>/x` (macOS autofs) | 3 (outside by its name: the host isn't contacted) |
| `/net/<host>/../../workspace/x`, `/workspace/../workspace/x` | 3 (it leaves the root on its way, though it ends inside: nothing outside is looked at) |
| `/workspace/sub/../x` | 3 (passes: its `..` stays inside the root) → 4 → 5 → allowed |
| `/workspace/symlink-to-etc` | 4 (realpath resolves outside) → 5 → 6 |
| `/WORKSPACE/foo` on case-insensitive FS | 3 (passes: case is set aside) → 5 (spelling differs) → 6 (the root is an ancestor) → allowed (correct) |
| `/WS/foo` beside root `/Ws` in a case-sensitive directory | 3 (passes) → 5 → 6 (`/WS` is another directory) |
| `/workspace2/foo` (root is `/workspace`) | 3 (the name only starts like the root's) |
| `C:\workspace\file.txt:hidden` | 2 (ADS check) |
| `C:\workspace\CON` | 2 (reserved name) |
| `\\?\C:\workspace\..\..\etc` | 2 (`?` is no character of a path) |

---

## WSL2

Windows Subsystem for Linux v2 is a special case: a real Linux kernel running
under a Windows host. The shim runs as a normal Linux process and looks like
Linux to all Python APIs (`sys.platform == "linux"`).

### Detection

```python
def is_wsl2() -> bool:
    try:
        with open("/proc/version", "r") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False
```

WSL1 also matches this check, but WSL1 is end-of-life and we don't support it.
If we ever need to distinguish, WSL2 has `WSL_INTEROP` env var set and a
working `/proc/sys/kernel/osrelease` containing `WSL2`.

### Behavior differences from native Linux

1. **`HELLO.platform = "wsl2"`** (not `"linux"`). The platform may want to
   surface "Running on WSL2" in the UI to set user expectations.
2. **`/mnt/c/...` paths cross the filesystem boundary.** They work, but are
   ~10× slower than native ext4 paths and use Windows ACLs instead of POSIX
   permissions. The shim allows them in `allowed_root` if the user explicitly
   configures one, but the default `allowed_root` stays inside the Linux home.
3. **No computer use.** WSL2 has no display server by default. If the user
   has WSLg (Windows 11) running an X server, X11 input injection technically
   works, but coordinates won't match what they see on the Windows host. Shim
   omits `computer_use` from capabilities regardless.
4. **Hardware access is limited.** USB/serial passthrough requires
   `usbipd-win` on the Windows host. Shim detects `/dev/ttyUSB*` presence
   as usual; absence isn't surprising.
5. **Keychain typically unavailable.** Most WSL2 distros don't run a Secret
   Service daemon. Configure a supported keyring before pairing; OAuth token
   storage has no file fallback.
6. **`machine_id` is per-distro, not per-host.** A user with Ubuntu WSL2 and
   Debian WSL2 has two separate shims to the platform — that's intentional;
   they have separate filesystems, and each has its own `/etc/machine-id`
   and its own home folder for the shim's stored value
   ([Machine ID](#machine-id)).

### What the platform should NOT assume about WSL2

- Don't assume the user's "real" desktop apps are reachable.
- Don't assume `/mnt/c/Users/<name>` is writable (Windows ACLs may block).
- Don't assume `127.0.0.1` from WSL2 reaches the Windows host's services —
  it doesn't on WSL2 unless `localhostForwarding` is configured.

---

## References

- [PROTOCOL.md](PROTOCOL.md) — Wire-format enums for `platform`, `arch`,
  `shell`, file ops.
- [SECURITY.md](SECURITY.md) — Per-OS path attack surface, keychain caveats.
- [PLATFORM_HOOKS.md](PLATFORM_HOOKS.md) — The platform-side adapter's
  cross-OS work list, and how each entry landed.
- [OAUTH_FLOW.md](OAUTH_FLOW.md) — Localhost callback port + keychain backends.
