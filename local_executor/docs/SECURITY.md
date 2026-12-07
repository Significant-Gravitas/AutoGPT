# Security Model — Local PC Executor

The executor is experimental software running as your OS user. Its safeguards
limit accepted requests; they do not isolate agent work from that user account.
Use a dedicated workspace and turn off the capabilities you don't need.

## What a connected computer allows

**A connected computer lets AutoGPT chats run commands with your own
permissions, and see and control the screen (computer use).** Both are on from the moment
the computer is connected, on every OS, for the Windows app and for
`autogpt-shim start` alike. Nothing on the computer asks first: not when it
is connected, and not when a chat first uses either. (The platform grants
computer use to a chat by rules of its own and asks for consent in the
chat, and the shim refuses a request for a capability its session was not
granted. That gate is the platform's, and it is the platform that keeps
it.)

- **Commands.** A chat can run any command, as shell text or as a program
  with arguments, as your OS user. Commands are not kept to the folder the
  chat was given: one can read, change or delete any file you can, start
  any program you can, and reach the network. There is no allow list, no
  deny list and no confirmation on this computer.
- **Computer use.** A chat can see what is on the screen,
  windows it didn't open included, and operate any app with the mouse and
  the keyboard, with the access you have in that app: a browser where you
  are signed in, a terminal, a file manager. What it sees goes to the
  platform and the model. A few calls wait for your approval in the chat
  ([COMPUTER_USE.md](COMPUTER_USE.md#files-on-the-disk)); looking at the
  screen, clicking and typing do not.
- **Files.** A chat reads and writes files in the folder chosen for it,
  and nowhere else through the file operations. This is the one of the
  three that is kept to a folder.

Whoever can direct a chat that reaches this computer can do these things:
you, anyone who has your AutoGPT account, and anything a chat reads that
talks the model into it (a web page, a file, a command's output). Treat
connecting a computer as giving that much of it away, and do not connect
one whose contents you could not afford to lose or to have read.

### Turning each off

Each of these turns one off without the other:

| | Commands | Computer use |
|---|---|---|
| Config file | `enable_shell = false` | `enable_computer_use = false` |
| Environment | `AUTOGPT_SHIM_ENABLE_SHELL=false` | `AUTOGPT_SHIM_ENABLE_COMPUTER_USE=false` |
| `autogpt-shim start`, and `connect` or `install` for the service | `--disable-shell` | `--disable-computer-use` |
| The Windows app's menu | **Commands** | **Computer use** |

Turned off, the shim does not offer the capability to the platform, and
refuses a request for it that arrives all the same: the platform cannot
turn on what this computer turned off. **Pause** (in the menu, or
`autogpt-shim pause`) closes the connection altogether, files included,
until it is resumed.

The command line outranks the environment, which outranks the config
file, and where an option that turns one off is given together with the
one that asks for it, off wins. An autostart service gets the options
`install` was given, and what the shell `install` ran in set for these
two, written into its command: it never sees that shell's environment,
and would otherwise run with both on.

They were off unless asked for until 2026-12 (`--enable-shell`,
`--enable-computer-use`, and a question in the Windows app's menu). They
are on now because off was a setting nobody had been shown: a person who
had installed the app and connected their computer asked what was on the
screen and was told no. An install made before the change gets both when it is updated,
with nothing asked, unless it had turned one off: the Windows app keeps a
choice a person made in its menu, and a config file or a variable that
names a setting still decides it.

---

## Threat Model

### What We're Protecting Against

| Threat | Severity | Mitigation |
|--------|----------|------------|
| Prompt injection causing arbitrary command execution | Critical | None by default: commands are on for a connected computer. Turning commands off on the computer (`--disable-shell`, `enable_shell = false`, the Windows app's menu); command audit log |
| Shim token stolen → attacker controls machine | Critical | OS keychain storage; platform ownership/client checks; OAuth uses the dedicated `CONNECT_LOCAL_EXECUTOR` scope |
| Path traversal outside allowed_root | High | Shim enforces path jail; platform validates paths before sending |
| Platform compromise → misuse of paired machines | High | A capability turned off on the computer stays off; commands and computer use are on unless turned off, and no per-operation local confirmation is implemented |
| Man-in-the-middle on WebSocket | High | TLS required except explicit loopback development URLs; certificate verification, no pinning |
| Runaway agent loops (infinite commands) | Medium | Machine-wide rate and concurrency limits |
| Accidental file deletion/overwrite | Medium | Selected-root restriction only; no recycle bin, backup, or rollback |
| Screen capture leaking sensitive info | High | None by default: computer use is on for a connected computer, subject to the platform's grant for the chat. Turning it off on the computer (`--disable-computer-use`, `enable_computer_use = false`, the Windows app's menu); no sensitive-region masking |

### What We Are NOT Protecting Against

- A compromised AutoGPT platform account — if someone has your OAuth token, they can use your shim. Protect your account with 2FA.
- Physical access to the machine running the shim.
- A malicious Claude response that the user explicitly approved.
- Concurrent local processes replacing files or ancestors after path validation.
- Same-user code accessing the account's credentials or executor configuration.
- Elevated operations — the shim does not drop privileges. Do not run it as root
  or an administrator; commands and computer use, which are on unless turned
  off, can request elevation.

---

## Defense Layers

### Layer 1: OAuth and Local Capability Gates
The public shim client receives only the `CONNECT_LOCAL_EXECUTOR` OAuth permission,
which grants this connection and nothing else.
Individual local capabilities are a separate, shim-enforced boundary. Shell
and computer use are advertised unless their local settings turn them off
(`enable_shell`, `enable_computer_use`), computer use only where its driver
and a desktop are there; clipboard access is advertised only when its
setting turns it on. Local models and hardware aren't built, and are never advertised:
turning local models on fails startup, and `enable_hardware` has no effect
yet. Recording remains a design preview, is never advertised, and causes
startup to fail closed if enabled. The platform's grant cannot turn on a
locally disabled capability.

There are no separate OAuth scopes for shell, computer use, hardware, or
background work. No hardware operation exists: there is no message for one
and nothing to dispatch. The daemon checks negotiated capability grants
outside the model before dispatching operations.

All platform endpoints and explicit OAuth/WebSocket overrides require HTTPS
or WSS. HTTP and WS are accepted only for exact `localhost` or literal loopback
IP addresses for local development, not private LAN addresses or hostnames
that merely resolve to loopback. URLs containing credentials, queries,
fragments, invalid ports, or ambiguous characters are rejected. Validation
runs during configuration and again when deriving URLs for use.

### Layer 2: Allowed Root Path Jail
All `FILE_*` operations are jailed to the per-chat `allowed_root`. In normal
control mode the user selects it through one-level remote directory browsing;
legacy `--session-id` mode still reads it from startup configuration.
The full algorithm is in [CROSS_PLATFORM.md → Path Jail Strategy](CROSS_PLATFORM.md#path-jail-strategy);
a naive `path.startswith(allowed_root)` check is **not enough** and the shim
must use the prescribed algorithm. Violation → `PATH_OUTSIDE_ALLOWED_ROOT`
error, no execution. Complete destinations are checked even when the file or
its parent directories do not exist yet.

**This jail is not a shell sandbox.** Shell execution is on unless the user
turns it off, and both shell strings and direct `argv` processes run with the
shim user's normal OS permissions. Validating the subprocess working directory
does not stop a command from reading, writing, executing, or making network
requests outside `allowed_root`. A connected computer with commands on gives
user-account-level access.
Filtering inherited environment variables and storing tokens in keyring do
not isolate credentials from arbitrary code running as that same user.
Computer use can operate applications, browsers, and terminals outside the
selected folder with the user's existing access.

Recommended: create a dedicated workspace directory, not your home dir.
```
~/.autogpt/workspace/   ← good
~/                      ← bad, don't do this
/                       ← extremely bad
```

The platform cannot submit a path to the host browser. Navigation uses random,
five-minute opaque references bound to the current control connection. A
selection consumes the browse and produces an HMAC-signed root grant bound to
machine, session, revision, canonical path, and filesystem fingerprint. Every
control reconnect invalidates all outstanding references. Restoring a session
requires the grant and revalidates the live directory identity.
The paired user can select a folder remotely without a native confirmation on
the executor computer. Detaching a session does not permanently revoke its
signed root grant; restoration still requires platform session authorization.

Directory browsing exposes immediate directory names and canonical paths to the
paired platform. It never returns files, content, sizes, timestamps,
permissions, symlinks/junctions, inaccessible directories, or recursive data.
Control connections cannot execute data-plane operations; activated children
use copied configuration and immutable session-bound audit contexts.

#### Per-OS path attacks the shim must catch

| OS | Attack vector | Defense |
|---|---|---|
| Windows | NTFS Alternate Data Streams: `workspace\file.txt:hidden` writes to a hidden stream that doesn't show in Explorer | Reject any path containing `:` after the drive component (`C:`). |
| Windows | Reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM1`–`COM9`, `LPT1`–`LPT9`, and `COM`/`LPT` with a superscript digit) — case-insensitive, with or without extension. `workspace\CON.txt` opens the console device. | Reject by case-folded basename match against the reserved list, BEFORE checking extension. |
| Windows | `\\?\` path-length prefix bypass — `\\?\C:\workspace\..\..\etc` lets a long path skip normalization in some APIs | Every `\\?\` and `\\.\` path is refused by its name, before anything looks at it. |
| Windows | A path on another share or host (`\\host\share\x`, `//host/share/x`): resolving it has Windows connect to that host over SMB and sign in with the person's Windows account, before the path could be refused. `\\.\pipe\x` opens a device the same way. | Refused by name, before `realpath`, `stat` or `open` is called on it: a path has to be under the root as configured or as resolved, on the root's own drive or share. |
| macOS | `/net/<host>/x`: looking at it has autofs contact the host | Refused by name, like any absolute path that isn't under the root. |
| All | A link inside the shared folder that points at a network path | **Followed.** Its name is inside the root, so it is resolved, which is how the jail learns where it points; the request is then refused, but the system has contacted that host. Only someone who can already write in the shared folder can make such a link. |
| Windows | NTFS junctions and reparse points pointing outside the jail | `os.path.realpath` (Python 3.8+) follows them; compare resolved paths. |
| macOS | APFS firmlinks (`/Users`, `/Applications`, `/Library`) — invisible to most APIs, `realpath` among them: a firmlink is not a symlink, so the path keeps its spelling | Always `realpath` both the requested path and `allowed_root`, which resolves the symlinks on the way (`/tmp`, `/var`). |
| macOS | Case-insensitive default FS: `/Workspace/foo` references the same inode as `/workspace/foo` — naive string `startswith` lets `/workspaceother/foo` through if `allowed_root = /workspace` | Always compare with `os.path.normcase` after `realpath`, AND with a `os.sep` boundary appended. |
| Linux | Bind mounts pointing outside the jail | `realpath` does NOT resolve bind mounts. Document that the user is responsible for not bind-mounting external dirs into `allowed_root`. |
| Linux | Case-folded ext4 dirs (kernel 5.2+) inside a case-sensitive FS | The jail probe must check case-sensitivity *per directory*, not globally. |
| All | Path-jail TOCTOU: attacker swaps a file or ancestor between check and open | **Not contained.** Descriptor-based traversal and Windows reparse-safe handles are not implemented. Do not share the workspace with untrusted concurrent local processes. |
| All | Long-path attacks (`a/../a/../a/...` repeated) to exhaust normalization | Cap path length at OS-appropriate max (4096 Linux, 1024 macOS, 32767 Windows with `\\?\`) before normalization. |

The path jail is not a filesystem sandbox. Bind mounts can expose data whose
names lie inside the selected tree. Content reads/writes conservatively reject
multi-linked regular files, including hard links entirely inside the workspace,
and non-regular files. The opened descriptor is checked before reading or
truncating; this does not contain concurrent same-user changes to links or path
ancestors. Moves never fall back to copying contents across filesystems.
Selecting a broad root
also exposes credentials and executor configuration stored there. Avoid
selecting your home, filesystem root, or executor state/configuration folders.

### Layer 3: Command Auditing

Wire operations (`EXECUTE_COMMAND`, `FILE_*`, `COMPUTER_TOOL_CALL`) plus
shim-internal events (start/stop, WS
connect/disconnect, `JAIL_VIOLATION`, `TOKEN_REFRESHED`) attempt to append to
a JSONL audit log in the per-OS state directory (see
[CROSS_PLATFORM.md → Audit log location](CROSS_PLATFORM.md#audit-log-location)).
Each record carries an HMAC-SHA256 chain to detect modified records and
interior gaps. Deletion of an entire valid tail, rotated file, or log is not
detectable without an independently stored checkpoint. Full format, per-op fields, the tamper-evidence
algorithm, and the `autogpt-shim audit` CLI are spec'd in
[AUDIT_LOG.md](AUDIT_LOG.md). The audit key never leaves the machine;
the user provides it out-of-band when uploading a log for support.
Audit initialization is mandatory: if the key or writer cannot be created,
the daemon doesn't start rather than running in an unaudited degraded mode.
A failure that can clear on its own (a keychain still locked or not up yet,
audit storage full or not mounted) exits 75 (`EX_TEMPFAIL`), which the
supplied systemd unit and LaunchAgent restart; one that can't (a malformed
key, a keyring backend `PYTHON_KEYRING_BACKEND` names that can't be loaded,
a log that fails verification, storage the shim may not write) exits
78 (`EX_CONFIG`), or 0 under the LaunchAgent, which would otherwise restart
it every few seconds. See
[CROSS_PLATFORM.md → Autostart](CROSS_PLATFORM.md#autostart--background-daemon).
An existing log must verify before appending; malformed stored keys or corrupt
logs fail closed without being silently replaced. Runtime audit writes remain
best-effort for most data operations: disk/writer failures can leave completed
operations unrecorded. Audit evidence is not an execution authorization
mechanism or a guaranteed complete record. A same-user attacker who obtains
the audit key can forge records.

### Layer 4: Rate Limiting (Shim-Side)
Shim enforces:
- Max 60 commands per minute across all child chats on the machine
- Max 10 concurrent commands across all child chats, additionally bounded by
  the machine-wide negotiated `max_concurrent`
- Max 10 MiB per file read/write by default; text responses reserve JSON framing headroom
- Max 10 screenshots per minute across all child chats (computer use)

Exceeding limits → `SHIM_OVERLOADED` error returned to platform.

### Layer 5: Optional Local Confirmation Prompts
Future: shim can be configured to require local confirmation (system notification + user click)
before executing commands matching certain patterns (e.g., `rm`, `sudo`, any write to paths
outside a sub-directory). Useful for cautious users who want human-in-the-loop.

### Layer 6: Network Isolation (Future)
No network namespace, outbound destination policy, or network restriction is
implemented. Enabled shell commands and controlled applications use the host's
normal network access. OS isolation and destination approval are future work.

---

## What the Shim Can and Cannot Do By Default

| Operation | Default | Override |
|-----------|---------|----------|
| Read files in allowed_root | ✅ | — |
| Write files in allowed_root | ✅ | — |
| Execute shell commands | ✅ unrestricted user-level access | `start --disable-shell`, `enable_shell = false`, or **Commands** in the Windows app's menu turns it off |
| Access files outside allowed_root through `FILE_*` operations | ❌ | Expand allowed_root (explicit). The jail is the file operations' alone: commands and computer use, both on unless turned off, reach files outside it with the person's own access |
| Take screenshots | ✅ where the platform grants the chat computer use | `start --disable-computer-use`, `enable_computer_use = false`, or **Computer use** in the Windows app's menu turns it off |
| Inject mouse/keyboard | ✅ where the platform grants the chat computer use | The same setting as screenshots |
| Launch programs with arguments | ✅ with computer use | Part of computer use (same setting and grant). Like commands, this is user-account-level access: a launched program, or a terminal driven by keyboard input, runs whatever it is given. A launch with a command line, a program's path, extra arguments, links or an inspector port waits for the person's approval in the chat, unless the chat runs Unsupervised or the person set a standing rule on an earlier approval card ("from now on"), which approves later launches of that kind whatever their arguments. A launch by an app's name alone needs no approval and starts only an installed app: on Linux, where cua-driver would run a name as a command line or open a file of that name, the shim sends it the matched app's own launch command instead, and no name ([CUA_DRIVER.md](CUA_DRIVER.md#residual-risk)). The computer-use handler audits each launch it takes with its arguments kept whole, as a command's record keeps its command line, so an `audit export` holds them too ([AUDIT_LOG.md](AUDIT_LOG.md#reading-and-exporting)); best effort (a launch goes ahead if its record can't be written). |
| Open an address in the driver's browser | ✅ with computer use | Part of computer use (same setting and grant). Web addresses only: `browser_navigate` takes an `http://` or `https://` address, or `about:blank`. A `file:` address, which would load a file from outside the shared folders for `get_browser_state` to read back, the browser's own pages and every other scheme are refused before the call runs, and the refusal is recorded. A file or another kind of link is opened with `launch_app`'s `urls`, which waits for the person's approval. A script (`run_script`), which runs only with the person's approval, calls the driver's browser tools where the shim can't see the address; there cua-driver's own rule applies, which takes no `file:` address either ([CUA_DRIVER.md](CUA_DRIVER.md#enforcement)). |
| Access serial/USB/GPIO | ❌ | Operation dispatch is not implemented |
| Run elevated operations | Uses executor user's privileges | No privilege-dropping or elevation sandbox |
| Background tasks when user absent | Available while daemon is running | No separate background-work permission |
| Access the internet via commands | ✅ | Shell commands use the host's network access; `--disable-shell` turns commands off |

### What identifies this computer to the platform

Two fields of HELLO, sent on every connection
([PROTOCOL.md](PROTOCOL.md#hello-shim--platform-on-connect)):

- `machine_id`, the ID the platform knows the computer by. It is the
  shim's own: derived from the operating system's identifier
  (`IOPlatformUUID`, `/etc/machine-id`, `MachineGuid`) and a random value
  the shim keeps in `~/.autogpt-local-executor/machine-id-seed`, readable
  by its owner only. Neither of those leaves the computer or is written to
  the audit log, a folder grant or the terminal, and the ID can't be
  turned back into either. It holds no hostname. On Linux the shim also
  keeps `machine-id-kept` beside the stored value, readable by its owner
  only: the ID itself and what `stat` says of the file the identifier was
  read from, never the identifier
  ([CROSS_PLATFORM.md](CROSS_PLATFORM.md#machine-id)).
- `display_name`, the label shown beside the computer in the platform's
  folder dialog. By default it is the hostname, which often carries the
  person's name; set another with `display_name` in the config file or
  `AUTOGPT_SHIM_DISPLAY_NAME`.

HELLO also carries the operating system, the CPU architecture, the shim's
version and the capabilities it offers. See
[CROSS_PLATFORM.md](CROSS_PLATFORM.md#machine-id) for how the ID is made
and what gives a computer a new one.

### What the daemon says of itself on this computer

For `autogpt-shim status` and the tray program, the daemon keeps a file in
its own folder
([CROSS_PLATFORM.md](CROSS_PLATFORM.md#the-daemons-state-on-this-computer)).
It holds the daemon's process ID and a random name the daemon makes up
for each run of itself, whether the computer is signed in, connected or
paused, since when and why not, whether computer use and commands are on,
why computer use is not working where it is on and can't, and whether
a chat's request is being handled. It holds no token, no
folder or file name, nothing a chat said or did, and no ID the platform
knows the computer or the account by. The file and its folder are made
readable by their owner only (on Windows they take the profile folder's
permissions). Nothing listens for it: there is no socket or port.

A program that runs as the same account can write the `paused`, `stop` and
`stop-if-idle` files beside it, and so disconnect the daemon or end it.
Such a program can already end the daemon's process. None of the files can
turn a capability on.

The tray program keeps its own settings for computer use and commands
beside them (`tray.json`): which of the two a person turned off in the
menu. It starts the daemon with `--disable-computer-use` or
`--disable-shell` for one that is off. That file is trusted as the config
file is: a program that can write it can turn back on, for the tray
program's next start, what a person turned off in the menu, as it could
by writing `enable_computer_use` or `enable_shell` into `config.toml`.

### What keeps an off, and where one can still be lost

With both on unless turned off, whatever loses a person's "off" turns it
back on. The tray program holds a switch off when a person turned it off
in its menu, when a service it took the place of ran without it, and, for
both switches, when its `tray.json` is there and can't be read, or when a
service's entry is there that it can't read (macOS). What it
holds off it starts the daemon without (`--disable-shell`,
`--disable-computer-use`), whatever the config file or the environment
says: the option outranks them, so a setting that turns one on takes
nothing back. Only choosing the entry in the menu turns it on again.

- **`tray.json`.** A file that can't be opened is tried five times. One
  that still can't be read, or is not what the tray program writes (not
  JSON, not an object), may hold a choice to turn one off: both are held
  off, and the tray program says so. In a file it can read, each switch is
  read by itself: `true` is on, anything else that is written for it is
  off, and a switch the file doesn't name is on, which is what a file from
  before there was a switch for commands looks like. Only a computer that
  has kept nothing starts with both on.
- **A service.** One that `autogpt-shim install` set up for the same
  address without one of them (`--disable-shell`, `--disable-computer-use`,
  a variable in the shell `install` ran in, or the config file the service
  names) hands that on to the tray program that takes its place, also
  where the tray program's own config file turns that switch on. The
  switch is written to `tray.json` and read back before the service is
  removed, and the service is not removed until the file says it. While
  the service is still there (it could not be removed, or the file could
  not be written) the menu greys the switch, since the service says it
  again at every start.
- **A service's entry that can't be read (macOS).** On a Mac the service's
  entry is a file in the account's `LaunchAgents`, so the app knows that
  one is there even where it can't read what the entry starts: a file
  that `autogpt-shim install` did not write, or one that can't be opened.
  Every entry
  a login could start the terminal's service from counts, and not only
  the one whose command is read: the one under the service's label, the
  one under the label it had before (`FORMER_LAUNCHD_LABEL` in
  `install.py`), which no reading covers, and either of them that launchd
  has loaded though its file is gone, of which nothing is left to read.
  `autogpt-shim uninstall` stops and removes each of those, and the app
  runs the same code to take a service's place, so it removes nothing
  while one of them is unread. Such an entry
  may have been set up without commands or without computer use, so the
  app turns both off and starts its own connection without them, at every
  start, until it has said so. It says so once, in its first window or in
  a dialog, and writes it down then, in `tray.json`, with a name for what
  the entry holds. The entry is left as it is: it is not known to be for
  the app's address. What a person then chooses in the menu stands for as
  long as the entry holds the same. An entry that is written again has
  another name, and both are off for it again. One that can't be opened
  has no name to know it by, and both are off for it at every start. The
  same where launchd can't be asked about a label that has no file:
  whether a service is there can't be told then, which is not "none is".

  The app starts no second connection beside one the service holds: an
  address has one connection, by the lock in its state folder, and the
  app's own daemon ends at once where the service's has it. While that is
  so, what runs is what the terminal set up: the menu shows that
  connection's switches and can't change them, the first window lists
  what that connection has, and the app says nothing of switches being
  off, since none is that a person could turn on. It says it once its own
  daemon has said something of itself, which is when its own connection
  is the one this Mac has (the service was stopped, or the app's daemon
  was first at a login).
- **macOS.** A permission check that finds Accessibility or Screen
  Recording gone takes back the yes an earlier check gave, so computer use
  stops being offered. A yes is never assumed: the daemon offers computer
  use only after its driver, started since macOS said yes, reports both.
- **The Mac app's window for what macOS has to allow.** The app never has
  macOS ask anything by itself: each of macOS's questions is set off by a
  button a person presses, one question a press. A look the app or the
  daemon makes by itself asks macOS only what it answers with no person
  asked: whether the app may control the computer, whether it may record
  the screen, and whether its scripts may control System Events
  (`AEDeterminePermissionToAutomateTarget`, told not to ask). It runs no
  script, and it lists Desktop, Documents and Downloads only once macOS
  has answered for them in the same run of the app. macOS has no way to
  say what it allows of those folders without asking, so between two
  starts the app goes by what macOS last answered, for the same program;
  after an update the rows are to be asked for again. The app can't
  answer a question, and can't switch anything on: it opens System
  Settings on the page, and a person turns the switch. What it finds out
  it finds out by a process of the app's own, started for the look
  (`macos_grants.py`), which takes the name of a look, what else to look
  at and the driver's path, and no code and no folder to import from. The
  proof starts computer use's driver, reads the front window with no
  picture and at most five of its elements, and takes one picture of the
  screen at 480 pixels. The picture goes from the driver to the look's
  output to the app's memory to the window. It is written to no file and
  no log, the audit log among them, since no chat asked for it, and it is
  dropped when the window closes or macOS stops allowing it. Otto is not
  shown it. `tray/step.json` holds how the window was last closed,
  whether it was up, which questions macOS was asked, which rows worked,
  what macOS last answered for the folders and for scripts, and a
  SHA-256 of what the app's signature seals, to tell an update by.
  `look-again`, in the daemon's state folder, is an empty file that asks
  the daemon to look at once; any program of the account can write it,
  and all it does is one more look.
- **`autogpt-shim connect`**, which the setup card's one command runs on a
  Mac and on Linux. It writes `--disable-shell` and
  `--disable-computer-use` into the start-at-login entry, where it is
  given one or the terminal turns one off, and it reads the entry that is
  in place before it writes: a run that names neither option for a switch
  leaves it as that entry has it. It takes the rest of that entry's
  command as its own too, wherever the run does not say otherwise, and
  first of all the config file the entry names (`--config`). The card's
  command names no config file, and an entry written without the one that
  was there would start AutoGPT with whatever that file turned off. Where
  it can't take the entry over (the file is gone or can't be opened, or
  the entry is for one chat) it changes nothing and says why. A run that
  names another config file leaves the first one's lines behind, so each
  off among them is written into the new entry as an option. A config
  file the run names is the run's own word, as an option or a setting of
  its terminal is, and nothing of the entry's is put over it: not the
  entry's addresses (the run connects to the AutoGPT its file names), not
  its folder, and not an `--enable-...` or `--enable-clipboard` it held
  where that file has the same thing off. On a Mac all
  of this holds for an earlier version's LaunchAgent as well, which this
  version's entry replaces. So the card's command, pasted again to
  update, keeps an off, where `install` run again would not. Only
  `--enable-shell` and `--enable-computer-use` turn one on again. A
  variable that asks for one (`AUTOGPT_SHIM_ENABLE_SHELL=true`) in the
  terminal `connect` runs in is never written into the entry, where it
  would outrank an off the config file holds: it changes nothing, and
  `connect` says so where that leaves the switch off. An entry it can't
  read (a unit or a LaunchAgent that is not as this program writes it) is
  not taken for one that turns nothing off: `connect` changes nothing
  until it is given the options that say. The commands it prints for a
  person to start AutoGPT by hand carry the entry's options, since a
  start by hand reads no entry.

An off can still be lost in these ways, which this version does not close:

- `tray.json` is deleted. A file that is gone is a computer that has kept
  nothing, and starts with both on. Removing the Windows app deletes it, so
  an app that is installed again starts with both on, and its first window
  says so.
- A switch is turned off in the menu while `tray.json` can't be written.
  It is off for that run, and the tray program says at once that it may be
  back at the next start. It writes the file once more as it quits; where
  that fails too, the switch is on at the next start.
- A service's command can't be read on Windows (Task Scheduler can't be
  asked, or the task is not one `install` wrote). The entry there is a
  task, and nothing but Task Scheduler says whether one is registered. The
  service is left in place and tells the tray program nothing, so the tray
  program's own daemon runs with its own settings. Where that daemon, and
  not the service's, has the connection, what the service was set up
  without is on. (On a Mac the entry is a file, and one that can't be read
  turns both off, above.)
- On a Mac, a switch is turned on in the app's menu after the app turned it
  off for an entry it couldn't read, and the service was set up without
  it. That is a person's own choice of on, and it stands until the entry
  is written again: the app can't say that it differs from what the
  terminal was told.
- On a Mac, AutoGPT is kept connected by something that is not the
  service `install` sets up: a LaunchAgent of a person's own making under
  another label, or `autogpt-shim start --disable-shell` left running in a
  terminal. The app knows the terminal's service by the two labels
  `install` has given it, and by nothing else. While that connection runs
  it has the Mac, as it was started. Once it ends, the app's own
  connection runs with the app's own switches.
- `autogpt-shim install` is run again without the option. It writes the
  service's command from what it is given this time, and does not read
  what the service had: set up with `--disable-shell` and set up again
  without it, the service runs commands. It does not read the tray
  program's `tray.json` either, so going back from the app to the service
  with a plain `install` leaves behind what was turned off in the menu.
  The option, given to `install` each time, always holds: off wins over
  everything else. The config file (`enable_shell = false`), which every
  start reads, keeps an off across every `install` only where nothing
  above it turns the same setting on. The environment outranks the file:
  with `AUTOGPT_SHIM_ENABLE_SHELL=true` set for the account the service
  runs in, or in the shell `install` ran in (which it writes into the
  service's command), the file's off does not hold.
- `autogpt-shim install` is given the option, and the service that is
  already running is not started again. A running service keeps the
  options it was started with, so it goes on running what was just
  turned off until it restarts. What `install` prints restarts it
  (Linux), or says how to stop it and start it again (macOS, Windows).
- `autogpt-shim uninstall` removes the start-at-login entry, and with it
  an off that only the entry held (`connect --disable-shell`). The card's
  command run after that finds no entry, and sets the computer up with
  both on. An off in the config file at the default place is kept across
  it. One in a file that only the entry named (`--config`) goes with the
  entry, unless the next command names that file again.
- A program that runs as the same account writes `tray.json`, the config
  file or the start-at-login entry, as above.
- An install from before 2026-12 had both off unless asked for, and
  nothing written down said so. Updated, it has both on
  ([What a connected computer allows](#what-a-connected-computer-allows)).

---

## The Mac app

A Mac with Apple silicon has an app in the making, `AutoGPT.app`
([README](../README.md#the-mac-app)): built with every change, with the
file that installs it and the files it updates itself from, and attached
to no release yet. What it changes for trust is said here so that it is
not looked for:

- **It is installed for one account, with no administrator.** The
  installer puts the app into the account's own `Applications` folder and
  runs two scripts, as that account. Before: an app that is installed
  there already is asked to quit, and what still runs from that app's
  folder is asked to stop, and ended if it has not. Which processes those
  are is told by the file each one's program is, held to the app's folder
  letter for letter and never as a pattern, so nothing else is signalled
  whatever the home folder is called. Where that can't be told, the
  install stops with nothing changed. After: the versions an earlier
  install had fetched are deleted, in the home that was installed for and
  nowhere else, and the app is opened, once macOS's Installer has ended
  the install. Nothing is installed for the whole Mac.
- **macOS asks before another program changes an app that was opened**
  (App Management, since macOS 13). The installer is made so that it has
  nothing to ask at a first install: the Installer is done with the app
  before the app is opened. Run again over an app that was opened, and at
  each update the app makes of itself, something does change an opened
  app. Whether macOS then asks has been seen on no Mac yet: a build
  machine can't show it, since its System Integrity Protection is off.
- **An update is checked as the Windows app's is**, by the same code:
  the feed is asked of github.com over https, the feed's entry is held to
  the Mac packer's own name for its package before anything is fetched,
  and Velopack checks the fetched file against the size and the SHA-256
  the feed gives ([the Windows app's updates](#how-the-windows-app-is-installed-and-updated)).
  Neither the feed nor the package carries a signature of ours.
- **Nothing is signed.** Not the app, not its installer, not the update
  package. macOS blocks the installer a browser downloaded until a person
  allows it, which is the one moment anything of macOS's stands between a
  download and the account. An update is not looked at by macOS at all:
  what holds it is the https address it comes from and the feed's hash.
- **An update replaces the app with the account's own rights.** The
  updater asks for no password. An app the account can't replace is not
  updated.
- **Its menu is the Windows app's.** **Computer use** and **Commands** are
  on from the start and ask nothing either way, they are kept in the same
  `tray.json`, and what this page says of the Windows app's menu holds for
  it.
- **Beside the terminal's service, the app goes by what that service was
  set up with**, as the Windows app does: it reads the service's command
  from its LaunchAgent, keeps off what the service ran without, and only
  then takes the service's place.
- **Beside an entry of that service that it can't read, both start off.**
  That is an entry under the label the service had before, one launchd
  has loaded though its file is gone, or a file `autogpt-shim install`
  did not write: the app can't tell whether it was set up without
  commands or computer use, nor which AutoGPT it is for. It turns both
  off for its own connection, says so once that connection is the one
  the Mac has, and leaves the entry in place
  ([What keeps an off](#what-keeps-an-off-and-where-one-can-still-be-lost)).
  That is so also where the entry was set up with both on, or is for
  another AutoGPT: a person turns them on in the app's menu, once.
- **It is not signed** with an Apple Developer ID, and not notarized. Its
  signature is ad hoc, made by the build, which says nothing of who built
  it: macOS refuses a copy a browser downloaded until a person allows it.
  macOS takes each build for a new program, so the keychain asks again
  before a new build reads a sign-in an earlier one stored.
- **Start at login is a file in the account's own folder**,
  `~/Library/LaunchAgents/co.agpt.autogpt.localpc.plist`, which any program
  of the account can write, as it can the Windows entry in the registry.
  It names the app's program by its path: whoever can replace the app
  where it is decides what a login starts. So the app writes it with
  nobody asked only where it is kept in `/Applications` or in the
  account's own `Applications` folder, and not from a folder it was
  unpacked or downloaded to, where a person can still choose the entry.
- **The app's end is the connection's end.** macOS ends nothing with the
  program that started it, so the app has a watcher ask its daemon to
  stop once the app is gone, however it went, and end it if it has not
  stopped 20 seconds later. A daemon left behind would keep the Mac
  connected, with commands and computer use on, and no icon to say so.

---

## How the Windows app is installed and updated

On Windows the shim can be installed as an app, by a Setup file from a
platform release, and that app replaces itself with newer versions
([README](../README.md#the-windows-app)). Velopack (MIT) does both, as
released and unchanged. What that means for trust:

- **Setup and the app are not signed.** Windows warns a person who
  downloaded Setup with a browser, and shows no publisher. The release's
  `autogpt-shim-SHA256SUMS` gives Setup's SHA-256.
- **An update is as trustworthy as the release it comes from.** The app
  asks `https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/`
  for the newest platform release's feed, and then for the package the
  feed names. What is checked, and by which side:
  - *The app, before anything is fetched* (`tray/updates.py`,
    `unlike_ours`): the feed's entry for the whole package has a version
    above the installed one; a file name that is exactly
    `AutoGPTLocalPC-<that version>-win-x64-full.nupkg`; a SHA-256 of 64
    hex digits; and a size above zero. Velopack takes each of these from
    the feed as it finds it: it joins the name to the feed's address and
    to the app's `packages` folder, so a name that is an address or a
    path of its own would take the fetch, or the file, somewhere else,
    and with no SHA-256 it holds the file to the feed's SHA-1 alone. An
    entry that fails one of them is not fetched, which is one line in
    `tray.log`.
  - *Velopack, on the file it fetched*
    (`manager.rs`, `verify_package_checksum`): its size and its SHA-256
    are the feed's. A file that is not is not kept.
  - *Nothing else.* The feed is not signed, and the package carries no
    signature of ours. The app sets no rule for the redirects Velopack is
    answered with (GitHub answers each of these addresses with one), so
    nothing here holds them to https or to a host.

  So whoever can publish a platform release, or replace a release's
  files, decides what every installed app becomes at its next look: the
  same people whose release the install scripts already install from,
  now without a person running a command first.
- **Only a newer version, and only a whole package.** The app refuses a
  version that is not above its own, whatever a feed offers, so a feed
  can't send it back to an older build. It asks for the whole package
  alone: that is the file the feed's SHA-256 covers.
- **It installs for one account, with no administrator.** The app's
  folder is `%LOCALAPPDATA%\AutoGPTLocalPC`, which that account can
  write, as it can the folder the install script uses. Another program
  running as the same account can change either.
- **What a look sends.** One request to github.com for the feed, whose
  address carries the installed version, the app's ID and a random ID
  that Velopack makes for each install. Nothing else leaves the computer
  for an update.
- **The `update_source` setting** names another place to look, for
  testing. Whoever can write this account's config file or environment
  can point the app at a feed of their own, and so replace the app: as
  they can by replacing the app's files, which the same account owns. An
  address must start with `https://`. Anything else that begins as an
  address does (a scheme and a colon, with two slashes, one or none:
  `http:/host/feed/`, `https:host/`) is refused as a setting, and so is a
  value with a control character in it: what is not an https address is
  handed to Velopack as a folder, and Velopack would fetch from any of
  those as from an address. A single letter before the colon is a drive.
- **Removing the app** ends the sign-in for each AutoGPT address the app
  was started for: it reads what the keychain holds for that address,
  asks the address to revoke it, within 25 seconds for all of them, and
  deletes the keychain's entry whether or not an answer came. So removal
  tries to end the sign-in at AutoGPT, and can't promise it: with no
  network, or an address that does not answer, this computer's copy is
  gone and AutoGPT may go on accepting that sign-in until it runs out.
  `tray.log` says what removal saw, an answer or none, which is not the
  same as what AutoGPT did: a request can have been taken with its answer
  lost on the way. Each address has an equal share of the
  time, so that one that does not answer takes none of the others', and a
  sign-in is always asked about for a few seconds before its entry goes.
  Each of the two tokens is sent by itself, so that one request that
  fails or gets no answer does not keep the other from being sent. It goes by
  a list the tray program adds to each time it starts
  (`~/.autogpt-local-executor/tray/sign-ins.json`: the entry's name, the
  address that revokes and the client ID, and no token), so a config file
  that was moved, deleted or changed since changes nothing. A start that
  can't read that list leaves it as it is, and writes its own entry into
  a file beside it (`sign-ins.<name>.json`), which removal reads with the
  list. Where removal can't read them, it ends no sign-in, takes nothing
  of the app's own state away and keeps them, and `tray.log` says so. The tokens are
  sent only to the address the stored sign-in itself names: a list that
  names another gets the entry deleted and nothing sent. The sign-in is
  the account's one for that address on this computer, so an install the
  command made, for the same account, is signed out of it too.

  Removal ends the app's own programs, and not a shim that runs from
  another folder. Such a one can be in the middle of a refresh, with the
  stored sign-in's turn, and write its new pair a moment later. Removal
  writes nothing to the keychain outside that turn: a pair stored between
  its look and its delete would go unread, with nobody having asked
  AutoGPT to end it. So where it does not have the turn within three
  seconds, it asks AutoGPT at once to revoke what it read, leaves the
  entry, and waits for the turn with what is left of the 25 seconds. It
  then reads the keychain again, and what is there is revoked and
  deleted. Where the turn stays the other program's for all of that
  time, the entry stays in the keychain, as that program's, and
  `tray.log` says so and how to end it (`autogpt-shim revoke`, once that
  program is stopped).

## Token Security

- Tokens stored in OS keychain (never in dotfiles or env vars)
- Access-token lifetime and refresh rotation are controlled by the platform
- Refresh token stored encrypted in keychain
- Token pairs and checked endpoint metadata are stored in a deployment-specific
  keychain record, bound to the backend path, OAuth client, authorization and
  token/revocation endpoints, and WebSocket base. Changing an endpoint requires
  explicit authentication instead of forwarding another deployment's tokens.
  Legacy unscoped tokens are never forwarded, migrated, or deleted automatically;
  see [OAuth migration guidance](OAUTH_FLOW.md#deployment-bound-credentials).
- The record is changed one step at a time, across processes: a refresh, a
  sign-in and a sign-out each take the record's lock file,
  `.oauth_v1_<digest>.lock` in `AUTOGPT_SHIM_FALLBACK_DIR`, created `0600`
  on POSIX and holding no token. Two shim processes for one deployment therefore
  never send the same refresh token, which the platform would take for
  reuse and answer by revoking the sign-in, and a sign-in or sign-out never
  lands inside a refresh. Where that file can't be made or locked, the shim
  says so once and goes on without it; see
  [OAUTH_FLOW.md](OAUTH_FLOW.md#one-change-at-a-time-across-processes).
- Authenticated WebSocket redirects are rejected, including same-origin path
  changes. OAuth HTTP requests do not follow redirects.
- `autogpt-shim revoke` posts both access and refresh tokens to
  `POST /api/oauth/revoke` as the public client, and only then clears the OS
  deployment's keychain record. Other deployments and legacy credentials are
  untouched. A network/server error preserves local tokens so revocation can be
  retried instead of falsely reporting success.
- A successful platform revocation also pushes session revocation to connected shims.
- Tokens carry `CONNECT_LOCAL_EXECUTOR`; the WebSocket additionally checks session ownership,
  client identity, and local capability gates.

### Per-OS Keychain Availability

| OS | Backend | Reliability | Fallback when unavailable |
|---|---|---|---|
| macOS | Keychain Services (via `keyring`) | Requires usable, unlocked keyring | No OAuth token fallback |
| Windows | Credential Manager (via `keyring`) | Requires usable keyring | No OAuth token fallback |
| Linux (GUI session, GNOME / KDE) | Secret Service (`gnome-keyring`, `kwallet`) via D-Bus | Depends on session setup | Configure a supported keyring |
| Linux (headless server, no D-Bus, no `pass`) | none | OAuth token storage fails | Configure a supported keyring |
| WSL2 (most distros) | none by default | OAuth token storage fails | Configure a supported keyring |

**OAuth tokens have no file fallback.** A legacy audit-key-only fallback uses
`AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE` and `audit-key.enc` under
`AUTOGPT_SHIM_FALLBACK_DIR` (default `~/.autogpt-local-executor`). Its format is
HMAC-derived XOR obfuscation, not authenticated encryption or a slow password
KDF. It does not make headless pairing work. It starts a new key only while
there is no audit log: one the keychain's key signed would never verify with
it, so a keychain missing at start is waited for instead. Only the daemon
starts a key: the `audit` commands (`verify`, `verify-all`, `rotate`,
`export`) read the stored one and stop when there is none, whatever the
keychain's state or the passphrase. Malformed stored
keys fail closed; an existing log detects a wrong decoded key before
appending. Without an
existing log, the fallback cannot authenticate a passphrase or detect
valid-length ciphertext corruption. Prefer a supported OS keyring.

---

## Incident Response

If you believe your shim was compromised:

1. Stop the foreground daemon with Ctrl+C. For the autostart service, run
   `autogpt-shim uninstall`: it stops the service through launchd, systemd or
   Task Scheduler and removes its entry, and says so if it couldn't.
2. `autogpt-shim revoke` — revokes the configured deployment's saved OAuth tokens;
   repeat with each deployment's configuration as needed
3. Review the audit log at the per-OS location (see [AUDIT_LOG.md](AUDIT_LOG.md)) with `autogpt-shim audit tail` / `verify`
4. Change your AutoGPT account password and re-enable 2FA
5. Report it privately, with the audit log: open a
   [security advisory](https://github.com/Significant-Gravitas/AutoGPT/security/advisories/new)
   on the AutoGPT repository (preferred), or write to security@agpt.co

---

## Known Limitations of v0 (MVP)

- No command allow/deny lists yet (shell commands, which are on unless turned
  off, have the shim user's normal access and are not confined to
  `allowed_root`)
- No local confirmation prompts yet: nothing on the computer asks before a
  command runs or before the screen is seen or controlled
- No network isolation
- No separate read-only file capability, recycle-bin deletion, or write rollback
- No protection against concurrent same-user path replacement
- Audit records are HMAC-chained; protect the audit key in the OS keychain.
- Computer use has no "sensitive region" masking (entire screen captured)
- Shim crash does not guarantee in-flight commands are cancelled

Prompt instructions cannot supply these controls. Treat files, webpages,
terminal output, and model output as untrusted input. Additional policy must
be enforced in the executor or an OS isolation layer before granting broader
access.
