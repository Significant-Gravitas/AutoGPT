# ⚠️ EXPERIMENTAL — AutoGPT Local PC Executor

> **DANGER: experimental software that, on instruction from a cloud LLM,
> reads and writes local files, executes unrestricted user-level shell
> commands, and sees and controls the screen.** Commands and computer use
> are on for a connected computer unless you turn them off
> ([how](#turning-commands-and-computer-use-off)). Do not run on any
> machine you care about. Do not run as root. `--allowed-root` protects
> `FILE_*` operations only; it does not sandbox the shell.

> This package lives in the [AutoGPT repository](https://github.com/Significant-Gravitas/AutoGPT/tree/dev/local_executor),
> next to the platform it connects to. It was developed in
> `Significant-Gravitas/autogpt-local-executor` until then.

---

## What Is This?

A daemon you install on your local machine that connects it to the [AutoGPT hosted platform](https://platform.agpt.co) as an execution backend — instead of an E2B cloud sandbox.

Once connected, AutoGPT can:
- Read and write files on your filesystem (jailed to the folder selected for that chat)
- Execute shell commands as your user (per-OS shell selection —
  bash/zsh/pwsh/cmd), with your own permissions, outside that folder too
- See the screen and operate apps on this computer through [cua-driver](https://github.com/trycua/cua): read windows, click, type, fill forms, in the background where it can

Commands and computer use (the screen, the mouse and the keyboard) are on
from the moment a computer is connected. Each can be turned off, and neither
is needed for the other or for files: see
[Turning commands and computer use off](#turning-commands-and-computer-use-off).
- Hardware access (serial, USB, GPIO) is a design, not a feature yet: see [HARDWARE.md](docs/HARDWARE.md).
- Local-model routing is disabled scaffolding; it is not a supported chat mode.

Cross-platform: macOS, Windows, Linux (Tier 1); WSL2 + Windows-on-ARM
(Tier 2). See [CROSS_PLATFORM.md](docs/CROSS_PLATFORM.md) for the
support matrix.

## Platform Binding Layer

The platform-side code (WebSocket route, `LocalPCShim`, `ShimConnectionManager`, rollout flags) lives in the AutoGPT monorepo, where it merged with:
👉 https://github.com/Significant-Gravitas/AutoGPT/pull/13050

## Install (alpha)

Run the command for your operating system, on the computer you want AutoGPT
to use. Nothing has to be installed first: no Python, no pipx, no Git. Your
deployment serves the script, and its Local PC setup card (in a new chat's
folder dialog, while no computer is connected) shows both commands with its
own address in them.

macOS or Linux:

```bash
curl -fsSL <your AutoGPT address>/install.sh | sh
```

That installs AutoGPT on the computer and connects it to the AutoGPT at
that address: it signs the computer in, sets AutoGPT to start at login,
starts it, and says when the computer is connected
([One command that also connects the computer](#one-command-that-also-connects-the-computer)).
To install and do no more, hand the command the word `install-only`:

```bash
curl -fsSL <your AutoGPT address>/install.sh | sh -s -- install-only
```

Windows, in PowerShell:

```powershell
irm -MaximumRedirection 0 '<your AutoGPT address>/local-pc/install.ps1' | iex
```

The address is the one you open AutoGPT at: `https://platform.agpt.co`
for the hosted AutoGPT. What a deployment answers at `/install.sh` it
writes itself, with its own two addresses in it; the installer is the file
at `/local-pc/install.sh`, which that command fetches
([below](#one-command-that-also-connects-the-computer)).
`-MaximumRedirection 0` keeps `irm` from
following any redirect, which Windows PowerShell would follow to plain
HTTP. For a deployment you open at this computer's own address over HTTP
(`http://localhost:3000`, say), curl is told to follow none either, as on
the card:

```bash
curl -fsSL --max-redirs 0 http://localhost:3000/install.sh | sh
```

An address needs quotes in these commands only where it holds a character
your shell reads as its own, which an address of the usual kind does not:
`[` and `]` (an IPv6 address, as in `'http://[::1]:3000/install.sh'`),
`?`, `&`, `*`, `#`, a space. Put such an address in single quotes.

The script does four things before it connects the computer:

1. It downloads the shim for this computer from the newest AutoGPT
   release on GitHub: a folder that holds `autogpt-shim`, a Python of its
   own and cua-driver for computer use, 33 to 43 MB. Every AutoGPT release
   has the shim attached to it, built from that release's code.
2. It checks the download against the SHA-256 the release lists for it
   (`autogpt-shim-SHA256SUMS`), unpacks it and runs
   `autogpt-shim --version` from the unpacked copy. A download that
   doesn't match, or a build that doesn't start on this computer, is
   removed, and an install that was there stays as it was.
3. It puts the build in place. On macOS and Linux each build has a folder
   of its own under `~/.local/share/autogpt-local-executor/standalone/`,
   named by the start of its SHA-256, and `~/.local/bin/autogpt-shim` is a
   link to the one in use. On Windows the shim is in
   `%LOCALAPPDATA%\autogpt-local-executor\autogpt-shim\`.
4. It makes `autogpt-shim` a command. Where `~/.local/bin` is not on your
   PATH, it adds one line to your shell's profile (zsh, bash or fish); on
   Windows it adds the shim's folder to your account's Path. It prints the
   command's full path. Where it installs and does no more (`install-only`,
   and on Windows) it says whether you need a new terminal for the
   command, and where you do, it also prints that line: run it in the
   terminal you are in and you can go on there, whatever a new terminal
   would read.

It ends by saying what it installed, which is what `autogpt-shim --version`
prints: the shim's version and, in brackets, the release the build came
with.

```text
Installed autogpt-shim 0.0.1.dev0 (autogpt-platform-beta-v0.12.2):
```

A release's downloads are attached a few minutes after it is published.
In those minutes the script says that the newest release has no download
yet, and installs nothing: run the command again shortly. A release from
before the shim came with releases never gets one, and the script says the
same of it for as long as it is the newest: [the pipx way](#with-pipx)
installs the shim meanwhile. A download that gets no answer is given up,
with a message to check that the computer can reach github.com.

There are builds for macOS (Apple silicon and Intel), for Linux on x86_64
and ARM with glibc 2.28 or later, and for Windows on x86_64. On any other
computer (Linux with musl, such as Alpine, or Windows on ARM) the script
says so and points to [the pipx way](#with-pipx). It also stops, and says
what to remove, where `~/.local/bin/autogpt-shim` is already there from
another install, such as one made with pipx.

### One command that also connects the computer

On macOS and Linux the command goes on from the install and connects the
computer to the AutoGPT that served it:

```bash
curl -fsSL <your AutoGPT address>/install.sh | sh
```

Which AutoGPT a computer is connected to is said by whoever serves the
command or runs it, and is never chosen by a script. So the command is in
two parts:

- **`/install.sh`, at a deployment's root**, is written by that deployment
  from its own settings: the address its sign-in is set up for, and its
  backend's, the same two the setup card works out (see
  [Which platform](#which-platform)). Nothing of the request that fetches
  it is in it, so no `Host` header and no proxy's cache makes it name
  another AutoGPT, and it is never stored (`Cache-Control: no-store`). It
  downloads the deployment's installer to a file, runs it only once all of
  it is there, and hands it the two addresses. Over HTTPS that download is
  held to HTTPS, redirects included. On a computer with no curl it is made
  with wget, told to follow no redirect at all; a wget that can't be told
  so (BusyBox's) is not used, and the command says to install curl. The
  command itself is `curl -fsSL`,
  which follows a redirect: it relies on the deployment answering
  `/install.sh` itself, as this route does, and not with a redirect to
  plain HTTP. A deployment over plain HTTP that is not this computer
  answers with a command that says so and ends with status 1, as the setup
  card gives it none.
- **`/local-pc/install.sh`, the installer**, is a file. It connects a
  computer to the AutoGPT whose addresses it is handed, and to none
  without them: fetched by itself with nothing after it, it installs and
  does no more, and ends by sending you back to AutoGPT. It hands each
  address to the shim as one argument, as it came, and it is the shim that
  says whether it can use it.

To name the two addresses yourself, put them after the command. They are
handed on in place of the deployment's own. Give only one of the two, and
the other is still the deployment's, never the shim's own default:

```bash
curl -fsSL <your AutoGPT address>/install.sh | sh -s -- --platform-url <its backend> --platform-oauth-url <your AutoGPT address>/auth
```

The word `connect` may come before the addresses, as a card's command had
it once: it says what they do anyway. Handed to the installer with no
address it is refused, since it names no AutoGPT. `install-only` installs
and does no more, and takes no address; the command then ends by saying
how to connect.

Once the install is in place the script runs `autogpt-shim connect`, which
is a command of its own and can be run again by itself. It does three
things:

1. **It signs the computer in**, if no sign-in is kept for that AutoGPT. It
   opens your browser on the sign-in page and waits up to five minutes.
   Where there is no screen to open a browser on (an SSH session, a Linux
   computer with no display) it prints the address instead. The sign-in
   ends by sending the browser to `http://localhost:41899` on the computer
   being connected (or the next free port up to 41910). If the browser is
   on another computer, run `ssh -N -L 41899:localhost:41899 <this computer>`
   there first, with the name you reach this computer by over SSH in place
   of `<this computer>`, and keep it open while you sign in. `connect`
   prints that command with the port it took.
2. **It sets AutoGPT to start at login, and starts it.** It writes the
   autostart entry `autogpt-shim install` writes, with the addresses it was
   given, and then does what `install` leaves to you, all of it each time.
   On Linux: `systemctl --user daemon-reload`, then `enable` and `restart`
   of `autogpt-shim.service`. On macOS: launchd lets go of the job it had
   loaded (`launchctl bootout`), is told to keep the job on (`launchctl
   enable`), and loads the LaunchAgent in the login session at the Mac's
   screen (`launchctl bootstrap gui/<your user ID>`). An AutoGPT the
   service manager was running is started again by this: as the version
   that is installed now, for the addresses this run was given.
3. **It waits until the computer is connected**, for up to a minute: until
   the daemon the service manager started says so, in the state
   `autogpt-shim status` reads. Then it says so, in one line:

```text
This computer is connected to AutoGPT, and connects by itself each time you log in. You can close this terminal.
```

That line says two things, and each is read from what makes it true.
"Connected" is the daemon's own word, which it keeps apart for each
AutoGPT it can connect to. "By itself each time you log in" is the
service manager's: systemd has the unit turned on and has read it as its
file is now; launchd was not told to keep the job off, and no entry of an
earlier version is in place beside it. Both are asked once more just
before the line is printed, and the line is what they say then. The
entry's file is taken for neither. It says what a login would start, and
not that the service manager has read it, nor that what runs was started
from it.

Where the service manager could not be asked, `connect` does not know
whether AutoGPT starts at login, nor who started what is connected, and
says neither. That is so in a shell that is no login of your own (`su`
from another account, where `systemctl --user` has no session to reach),
and on a Mac where launchd does not hand over its list of what it keeps
off. On a computer that is connected it then says:

```text
This computer is connected to AutoGPT now. Whether it connects by itself each time you log in could not be checked: <why>
```

and ends with status 1, since 0 is its word that both hold. From a
terminal of your own login (at the desktop, or over SSH) it can check.

So `connect` changes nothing in one case only: the service manager runs
AutoGPT as its own process and starts it at login, and that AutoGPT says
it was started as this run would start it: for the same AutoGPT, with
the same settings (the config file's and the options', as the service
loads them), by the same version. It then does not read the keychain
either, and says:

```text
This computer is already connected to AutoGPT, and set to connect each time you log in. Nothing was changed.
```

One more case writes nothing and tells the service manager nothing: the
service runs just as described and has not connected yet (AutoGPT can't
be reached right now, say). There is nothing to do over, so `connect`
only waits, for up to a minute, and then says what the daemon says.

In every other case it does all of step 2 again, whatever was done
before: after a run that stopped half way, after `autogpt-shim install`
wrote an entry for another AutoGPT, after the address or any other
setting in a config file was changed under a service that runs (the name
this computer has in AutoGPT, say), after a sign-in made in this run, and
after an update. It looks again after the sign-in, which can take
minutes, before it acts on what it saw before it.

It asks you for something only where it can't do it itself. It then says
what it couldn't do and why, what is true of the computer now, and one
command that goes on from there:

| What it can't do | How the computer is left | The command it gives |
|---|---|---|
| Read the keychain: none can be reached from the terminal (a Linux computer with no Secret Service; an SSH login with nobody at the desktop; a `su` shell, which reaches neither the keychain nor systemd), it is locked, or it gives no answer for a minute | Nothing is changed. Whether a sign-in is kept can't be read until the keychain can be, and `connect` says that, not "not signed in". Where AutoGPT is set to start at login already, on Linux, a login at the desktop is all it takes: it then connects by itself | `autogpt-shim connect`, once the keychain is unlocked, where it doesn't connect by itself |
| Sign in: AutoGPT refused it (its reason is shown), you cancelled on its page, nobody signed in within five minutes, or the keychain would not keep the sign-in | Installed. Not signed in, and nothing else changed | `autogpt-shim connect` |
| Reach a service manager, signed in or able to sign in: there is no `systemctl`, or no user manager to reach (a container that has a keychain) | Installed and signed in. No autostart entry is written | `autogpt-shim start`, which stays connected for as long as it runs |
| Start it on a Mac nobody is logged in at (over SSH): launchd has no login session to load it in. That is asked before anything is unloaded | Installed and signed in, and the entry is written. Whether launchd loads it at the next login at the Mac's screen is said only where launchd says it does not keep the job off, which it may not be able to say with nobody logged in. An AutoGPT that runs, loaded over SSH, is left running | `autogpt-shim start`, where none runs, and `autogpt-shim connect` again after that login |
| Take an earlier version's place on a Mac nobody is logged in at, where that version runs (set up over SSH, before the LaunchAgent was renamed) | Nothing is changed: writing the entry would unload the earlier version, with nothing to load in its place | `autogpt-shim connect`, after a login at the Mac's screen |
| Take an earlier version's LaunchAgent away: launchd can't be asked about it, or its file can't be removed | Installed and signed in. This version's is not loaded beside it: the two would start for one computer. Where the earlier one's file can't be removed, this version's entry is put back as it was, so that the next login doesn't load both | `autogpt-shim start`, and the `launchctl bootout` it names |
| Say that it starts at each login, asked just before the last line: the unit is not turned on or not read as its file is now, launchd was told to keep the job off, an earlier version's entry is in place | Connected now. It says so, and that it is not set to connect by itself, with the reason | `autogpt-shim connect` again, once that is cleared |
| Ask whether it starts at each login: the service manager can't be reached from the terminal (`su`), or launchd doesn't hand over its list | Connected now, and that could not be checked. It says both, and why | `autogpt-shim connect` from a terminal of your own login |
| Get a connection within a minute, or at all (the daemon stopped for a setting, or AutoGPT didn't accept the sign-in a second time) | Installed, signed in, and set to start at login | `autogpt-shim status`, or the service's log, with what the daemon itself says |

A sign-in the keychain keeps and AutoGPT no longer takes (one you ended
from AutoGPT, say) is made again in the same run. A computer you paused
(`autogpt-shim pause`) stays paused, and `connect` gives the `resume`
command. Over SSH on Linux it adds that the service ends when you log
out, and the command that keeps it (`loginctl enable-linger`), unless the
account lingers already. That command keeps AutoGPT running after a
logout. It does not start it without a login after a restart of the
computer: the sign-in is in the keychain, and a desktop's own keychain
stays locked until you log in at the desktop. Until then the service is
started again every few seconds and ends each time with one line in its
log; it connects within seconds of that login.

A computer that an `autogpt-shim start` in a terminal already connects is
set to start at login all the same, and `connect` then says that it is
connected now "by an AutoGPT that was started by hand". It says that only
of a process the service manager says is not its own: never of the
service, and never where the service manager could not be asked. No
sign-in is asked for where that AutoGPT says it uses the sign-in this run
would use. Where, being of an earlier version, it does not say which it
uses, the keychain is read, and a sign-in is made if this run's is not
kept: the entry `connect` writes uses it at the next login.

Where that AutoGPT says it uses another sign-in (one AutoGPT can be signed
in to through more than one set of pages), the computer is connected under
that one, and not under the one this run was asked for. `connect` does not
take that connection for its own: it reads no keychain, opens no browser,
writes no entry and starts nothing beside it, says

```text
This computer is connected to AutoGPT under a different sign-in, by an AutoGPT that was started by hand. Stop that one, then run this again.
```

and ends with status 1. It says the same where such an AutoGPT is started
while the run waits, in place of any line that would say "connected".

Where that AutoGPT uses this run's sign-in and has commands or computer
use on that this run leaves off (`connect --disable-shell`, or a config
file that turns it off), the entry is written all the same, so it is off
from the next login on. A chat can still use it on the one that runs, so
no line says "connected" of it as if it were as asked. `connect` says

```text
This computer is connected to AutoGPT by an AutoGPT that was started by hand, and that one still has commands on. Stop that one, then run this again.
```

and ends with status 1. Run again after that one is stopped, it starts
the service, which runs without what was turned off. One started by hand
with less on than the entry is connected as asked, and nothing is said of
it.

Where a step fails, how the computer is left is asked again after it: a
computer that is still connected is said to be connected, with what could
not be done, and is not told to start what is running.

AutoGPT started at login gets nothing of the terminal `connect` is run
in. For each `AUTOGPT_SHIM_*` setting that terminal has, `connect` does
one thing, before it signs anything in: it writes the two addresses and
the root into the entry, as options; it ends with status 78 for one that
would have the service connect or report somewhere this run does not look
(`AUTOGPT_SHIM_OAUTH_CLIENT_ID` and `AUTOGPT_SHIM_PLATFORM_WS_URL`, which
name another AutoGPT's sign-in, and `AUTOGPT_SHIM_FALLBACK_DIR`, which
moves the folder the daemon says "connected" in); and it prints a note
for any other, with the config file to set it in. Two are not like the
rest. `AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE` gets the note without a file to
set it in: no config file holds a passphrase, so don't move it into one.
`AUTOGPT_SHIM_SUPERVISOR` gets nothing: the entry sets it for the service
itself. `connect` also loads the settings as the service will (the config
file and the entry's options, with nothing of the terminal's), and ends
with status 78 where those alone can't be used, as when a variable in the
terminal was all that made a setting in the file valid.

It ends with status 0 when the computer is connected and set to start at
login, 1 when something is left, and 78 for a setting it can't go by: an
address AutoGPT can't use (it names the option, `--platform-url` or
`--platform-oauth-url`, and never repeats the address), a `session_id`,
which is one chat's connection and not the computer's, one of the
terminal's settings above, or anything
[`install` refuses](#which-platform). The script ends with the same
status. On Windows `connect` only says that AutoGPT is an
[app](#the-windows-app) there, which does all this itself.

**A build from before `connect`.** Your deployment serves the script, and
the build is the newest release's, so the two are of different ages: a
deployment can serve this script while the newest release is from before
`connect` (0.12.2 and earlier). The script asks the build it installed
whether it has the command (`autogpt-shim connect --help`, which a build
without it ends with status 2, having done nothing). For such a build
nothing is signed in or started: the install stands, the script prints
the commands that build has, with the addresses it was given, and ends
with status 1. Where the install took another version's place it adds
that an AutoGPT that is running goes on with the version it had until it
next starts: a build that has `connect` starts it again itself. It adds
the same where the build ends with status 78 for a setting it can't go
by, which it does before it starts anything.

Those commands are printed with the addresses in them, so the script
takes no address that holds more than where AutoGPT is, and says so
before it downloads anything: a user name or a password before the name,
or anything after a `?` or a `#`. The shim refuses each of those as well.

```text
AutoGPT is installed on this computer, but it is not signed in and not started: the version that was installed (autogpt-shim 0.0.1.dev0 (autogpt-platform-beta-v0.12.2)) is from before this one command could do that. Until a newer version is released, these commands do it.
Sign this computer in:
  autogpt-shim --platform-url=https://backend.agpt.co --platform-oauth-url=https://platform.agpt.co/auth auth
Start AutoGPT, which stays connected for as long as this runs:
  autogpt-shim --platform-url=https://backend.agpt.co --platform-oauth-url=https://platform.agpt.co/auth start
Or have it start at each login instead, with this and then the command it prints:
  autogpt-shim --platform-url=https://backend.agpt.co --platform-oauth-url=https://platform.agpt.co/auth install
```

**If it doesn't connect.** Four things met on real computers:

- *From `su`, or any shell that is no login of your own.* Such a shell
  reaches neither your keychain nor your systemd, so `connect` can do
  nothing there but say so: on a computer that is connected, that it is,
  and that the start at login could not be checked; on any other, that no
  keychain can be reached from that terminal. Run it from a terminal at
  the desktop, or over SSH.
- *A new account's first-ever desktop session (GNOME Keyring 48).* The
  keychain that was only just made does not answer: `connect` waits a
  minute, says that the keychain did not answer, and ends with status 1,
  and nothing on the screen asks for a password. `secret-tool` hangs the
  same way then. Log out of the desktop and in again, and run the command
  again.
- *After a restart with nobody at the desktop, with lingering on.* The
  service starts, can't read the locked keychain, and is started again
  every five seconds until somebody logs in at the desktop, with one line
  in `shim.err.log` each time (`... (KeyringLocked) ...`). It connects
  within seconds of that login, and nothing has to be run.
- *On a Mac, the keychain asks before AutoGPT may use it.* The download
  for macOS is not signed with a developer's certificate yet, so to the
  keychain every build is another application, and macOS asks on the
  Mac's screen before one build reads what another stored: once for each
  item, after every update. Choose **Always Allow**. Until it is answered
  AutoGPT is running and not connected, and `connect` and `autogpt-shim
  status` say that it is waiting for the keychain; it connects once it is
  answered, with nothing run again.

### The Windows app

On Windows there is a second way, with no command: an app. A platform
release has `AutoGPTLocalPC-win-x64-Setup.exe` attached, and the newest
release's is at

```text
https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/AutoGPTLocalPC-win-x64-Setup.exe
```

That address answers 404 while the newest release has no Windows files:
one from before the app came with releases, or one whose build failed.

Open Setup. It installs the app for your account alone, with no
administrator, in `%LOCALAPPDATA%\AutoGPTLocalPC`, puts **AutoGPT Local
PC** in the Start menu and in Windows' list of installed apps, and starts
it. Nothing goes on the desktop. (The app's own dialogs and its icon say
AutoGPT. Windows lists it under the longer name, which AutoGPT's desktop
app doesn't have.)

**Setup is not signed.** A browser marks the files it downloads, and
Windows stops an unsigned one that carries the mark with "Windows protected
your PC": **More info**, then **Run anyway**, opens it. The list of
checksums on the release (`autogpt-shim-SHA256SUMS`) gives Setup's SHA-256,
to hold a download to (`Get-FileHash AutoGPTLocalPC-win-x64-Setup.exe`).

The app is the [tray program](#in-the-tray-windows): an icon by the clock,
which Windows may keep behind the arrow there. The first time it starts,
one dialog says so, and what the Start menu calls the app. It says what
AutoGPT can do on this computer once it is connected (see the screen and
control the mouse and keyboard, work with files in the folders you choose,
run commands) and that the menu's **Computer use** and **Commands** turn
the first and the last off. **Start at login** is turned on (the dialog
says where to turn it off), and **Sign in** opens the browser, as the
menu's entry does. Later starts show nothing. `autogpt-shim.exe` is in
the same folder
as the tray program, `%LOCALAPPDATA%\AutoGPTLocalPC\current`, for a
terminal. It is the same build as the `.zip` the command installs, and
the two share one sign-in and one connection: use one or the other.

**It keeps itself up to date.** The app looks for a newer version when it
starts and about every six hours, at the newest platform release's files.
It fetches one in the background and puts it in place when nothing is
using this computer: no request under way, and none in the last five
minutes. The connection says for itself whether that is so, at the moment
the app asks: it stops only if nothing is using the computer, and from
that moment takes no new request. Otherwise it goes on as it was, and the
app asks again a minute later. Until then the menu has **An update is
ready: install now**, which puts it in place at once, after asking if a
chat is using the computer. Where it can't go in just then, the app says
why. Putting it in place stops the connection,
swaps the app's folder and starts the app again, in a few seconds: this
computer is still signed in, still paused if it was, and still starts at
login, with computer use and commands on or off as you left them. A
version that was fetched when the app quit goes in at the next start. The
app never goes back to an older version.

Two things hold an update back:

- **A connection you started another way** (`autogpt-shim start` in a
  terminal). While it runs, the app puts no update in place by itself,
  at its start or later. **An update is ready: install now** asks first,
  and says that the connection will be stopped. On yes it is asked to
  stop, and the app starts its own connection after the update.
- **Another program of the app that is still running** from
  `%LOCALAPPDATA%\AutoGPTLocalPC` (an `autogpt-shim.exe` in a terminal,
  say). The updater would end it, so the app waits up to 15 seconds for
  it to end and otherwise leaves the update for later. `tray.log` names
  the program.

More about updates:

- **What a chat opened stays open.** For an update the app stops its
  connection and ends, and the new version starts. An app that was opened
  on this computer for you is left as it is.
- **What an update is checked against.** The app asks github.com, over
  https, for the newest release's feed (`releases.win-x64.json`). Before
  it fetches anything, the app checks the feed's entry for the package:
  the version is newer than the installed one, the file has the name
  this app's package of that version has
  (`AutoGPTLocalPC-<version>-win-x64-full.nupkg`, with no folder or
  address in it), the SHA-256 is 64 hex digits, and the size is above
  zero. An entry that is not so is not fetched. Velopack, which installs
  and updates the app, then asks for that file at the feed's address and
  holds what arrives to that size and that SHA-256. That is all that is
  checked. Neither the feed nor the package carries a signature of ours,
  and the app sets no rule for where a redirect leads: whoever can
  publish a platform release, or change its files, decides what an
  installed app becomes.
- **What a look sends.** A request to github.com for the feed, with the
  installed version, the app's name and an ID in its address. The ID is a
  random one that Velopack makes for each install. Nothing of this
  computer's account, files or chats.
- **When something goes wrong** (no network, a release with no Windows
  files, a package that is not the one its feed describes, a full disk)
  the app shows nothing and tries again at the next look. `tray.log`, in
  the folder **Open logs** opens, says what happened.
- An install the command made, or pipx, is not kept up to date this way,
  and has no entry for it in the menu.

**If AutoGPT doesn't start after an update**, download Setup and open it
again. It finds the app's folder and asks whether to install over it:
say yes. This computer's sign-in, its pause, its settings and its logs
are kept outside that folder, so nothing is lost. An update swaps the
app's folder in two steps, and one that fails between them leaves no
program there to start.

For testing, the `update_source` setting (`AUTOGPT_SHIM_UPDATE_SOURCE`, or
`update_source` in the config file) names another place to look: a
folder, or an address that starts with `https://`, that holds a
`releases.win-x64.json` and the package it names. Any other address is
refused, `http:` with one slash or none after it too; a drive letter
(`C:\feed`) is a folder. A build made for no release looks nowhere unless
that setting says where, so that a release never replaces a build
somebody is trying.

**To remove it**, use Windows' own list: Settings, Apps, Installed apps,
**AutoGPT Local PC**, Uninstall. That stops the app and takes away its
folder, its Start menu entry and its start-at-login entry. (Removal ends
the app at once where it is running, and may close what a chat had opened
on this computer: choose **Quit** in the menu first to keep those open.)
It ends this computer's
sign-in for each AutoGPT address the app was started for: it asks that
address to end the sign-in, and deletes what this computer keeps of it
whether or not an answer came. That is your account's one sign-in for
that address on this computer, so an install the command made, which
uses the same one, is signed out of that address too. A config file that
named the address can be gone by then, or changed: the app wrote down
where each sign-in is kept when it started. (With no network no answer
comes, and AutoGPT goes on accepting that sign-in until it runs out:
choose **Sign out** in the menu first to be sure.) It also clears what
the app kept for itself, such as whether it was paused and whether
computer use and commands were turned off, for each address it was
started for. What an
`autogpt-shim` that runs from somewhere else keeps for another address
(its pause, say) is not the app's, and stays.

Removing the app doesn't stop an `autogpt-shim` that runs from somewhere
else (one the command or pipx installed). If such a one is refreshing its
sign-in at that moment, the removal still asks AutoGPT to end the sign-in
at once. It deletes what this computer keeps of it once that program is
done, along with what that program stored meanwhile, and waits for that
for up to 25 seconds in all. Where that is not
long enough, a sign-in may be left on this computer, and `tray.log` says
so, with what ends it: stop that program, then run its `autogpt-shim
revoke`. Its own copy, by its full path where that is not on `PATH` (the
app's copy went with the app), and with the options that program was
started with: a bare `revoke` signs out of the default address, which may
not be the one that sign-in is for
([Removing it](#removing-it) says how, address by address).

It leaves these on purpose:

| What | Where | To remove it |
|---|---|---|
| The logs, the audit log among them | `%LOCALAPPDATA%\autogpt-local-executor\logs` | Delete the folder. |
| A config file, if you wrote one | `%APPDATA%\autogpt-local-executor\config.toml` | Delete the file. |
| The value this computer's ID is made from, and what computer use's driver keeps | `%USERPROFILE%\.autogpt-local-executor` | Delete the folder. With it kept, the platform knows the app, installed again, as the same computer. |
| The audit log's key | Credential Manager, Windows Credentials, among the entries for `autogpt-local-executor`: the one whose user name is `audit_key` | Remove that entry. An entry there whose user name is neither that nor `recording_key` (the next row) is a sign-in the app left alone, for an address it was never started for: deleting it ends nothing at AutoGPT, and leaves nothing here to end it with ([Removing it](#removing-it) says how to end one first). |
| The key that recordings are kept under, where there is one: recording is a design preview that the app does not turn on | The same place: the entry whose user name is `recording_key` | Remove that entry. |
| The log of what Setup and the updater did | `%LOCALAPPDATA%\velopack\velopack_AutoGPTLocalPC.log` | Delete the file. |

Linux keeps the command.

### The Mac app

A Mac with Apple silicon is getting an app as well: `AutoGPT.app`, which
lives in the menu bar and has no icon in the Dock. It is **not released
yet**. Every change builds it, with the one file that installs it
(`AutoGPTLocalPC-osx-arm64-Setup.pkg`), and keeps both with the run; no
platform release has them attached. Until it is released, a Mac is
connected with [the command](#install-alpha).

What it is today:

- **One file installs it.** Open `AutoGPTLocalPC-osx-arm64-Setup.pkg` and
  click through macOS's own Installer. It installs for your account alone,
  with no administrator, into your own `Applications` folder
  (`~/Applications/AutoGPT.app`), and opens the app. Open it again at any
  time, also while the app runs: it has the app quit, replaces it and
  opens it. That is also what to do if AutoGPT doesn't start after an
  update. Where it can't tell whether the app still runs, or can't stop
  it, macOS's Installer says that the installation failed, and nothing was
  changed: quit AutoGPT and open the installer again.
- **It keeps itself up to date**, as [the Windows app](#the-windows-app)
  does and by the same rules: it looks for a newer version when it starts
  and about every six hours, fetches it, and puts it in place once nothing
  is using this Mac and nothing has for five minutes. Until then the menu
  has **An update is ready: install now**. The app ends, the newer app
  takes its place in the same folder, and it comes back connected. What an
  update is checked against is what Windows' is, with a feed of the Mac's
  own (`releases.osx-arm64.json`). An app kept where your account can't
  change files is not updated: the updater asks for no password, and
  `tray.log` says that the update could not be put in place.
- **Removing it.** Nothing of an app runs when it is dragged to the Trash,
  so what the app set up on your account is taken away by a start of the
  app that you make first. Quit the app, then:

  ```bash
  ~/Applications/AutoGPT.app/Contents/MacOS/AutoGPT --veloapp-uninstall 0.0.0
  ```

  The app takes that start only with a version after it, as the Windows
  updater makes it, so that the option alone removes nothing: any version
  will do. It takes away the entry that starts the app at login, the
  versions it fetched (`~/Library/Caches/velopack/AutoGPTLocalPC`), this
  Mac's sign-ins and what the app kept for itself, as
  [removing the Windows app](#the-windows-app) does. Then drag the app to
  the Trash. The logs stay, in `~/Library/Logs`.
- Its icon in the menu bar shows whether this Mac is connected, and when a
  chat is using it. Its menu has the entries the Windows app's has:
  **Computer use**, **Commands** and **Start at login**, each ticked when
  on, then **Pause**, **Sign in…** or **Sign out**, **Open logs** and
  **Quit AutoGPT**.
- When it is opened on an account it shows a window that says what a
  connected Mac lets AutoGPT do, and offers the sign-in, until that window
  was answered once. **Sign in** leaves the window up: it says that the
  sign-in is in your browser, and once this Mac is connected it goes on to
  what macOS has to allow.
- **What macOS has to allow.** Before Otto can see the screen and work in
  your apps, macOS asks you four things, and the window has a row for
  each: controlling the mouse and keyboard, seeing the screen, your
  Desktop, Documents and Downloads folders, and controlling System Events,
  which Otto's scripts type and click through. A row's button has macOS
  show its own question, or opens System Settings on the page with the
  switch where macOS has no question to show (it asks once). The row
  names the switch as your Mac's settings do. A row changes by itself
  within a few seconds of the switch being turned on: nothing is pressed
  for it, and nothing needs starting again. The first two rows say
  **Working** only once AutoGPT has done the thing, with the part that
  does computer use: read the front window, and taken a picture of the
  screen. With nothing left, the window shows that picture, small. It is
  not kept: not in a file and not in a log. For any other app a script
  controls, macOS asks when a script first does: nothing can ask ahead for
  an app nobody has named.
- macOS quits and reopens an app as screen recording is switched on for
  it (**Quit & Reopen**). The app comes back on the rows that are left.
  **Not now** closes the window, and the menu has **Let Otto use this
  Mac's screen…** for as long as something is left. With **Computer use**
  turned off the window is not shown; it comes when this Mac is next
  connected with it turned on.
- The same is looked at every time the app starts, which is also after
  every update, and whenever a chat finds computer use not working. Where
  macOS has taken back something it had allowed, the icon carries a
  warning mark and the window opens on that row.
- The app never has macOS ask you anything by itself: macOS's questions
  come only from a row's button. macOS has no way to say what it allows of
  your folders without asking, so for those the app goes by what macOS
  last answered. After an update, which is a new program to macOS while
  the app is not signed, the rows for the folders and for scripts are to
  be asked for again, and the menu has **Let Otto use this Mac's screen…**
  until they are. A folder switch you turn off in System Settings later
  is noticed while the window is up in the same run, and otherwise not
  until the row's button is pressed again.
- While the window is up and something is left, the app looks every two
  seconds for two minutes after you last did something at it, then every
  ten seconds for ten minutes, then once a minute. With every row done it
  looks no more.
- **Start at login** is a file of the account's own,
  `~/Library/LaunchAgents/co.agpt.autogpt.localpc.plist`, which names the
  app where it is. Opened for the first time from `/Applications` or from
  your own `Applications` folder, the app turns it on. Anywhere else it
  stays off until you choose it in the menu. Move the app and the entry is
  no longer its own: the menu shows it unticked, and choosing it writes it
  again.
- macOS runs a copy it was not told to trust, such as one opened from the
  folder a browser downloaded it to, from a place of its own that is
  another one each time. The app can't start at login from there, and
  says to move it to the Applications folder and open it from there.
- **Beside the command's service** (`autogpt-shim install`, or the setup
  card's command), the app does what [the Windows app](#the-windows-app)
  does. Where that service is for the same AutoGPT, the app takes its
  place: what the service was set up without (Computer use, Commands) is
  off in the app from then on, the service is stopped and removed, and
  the app starts at login instead. Opened from a folder that is no
  Applications folder, the app leaves the service in place until you
  choose Start at login. A service for another AutoGPT is left alone.
- Where an entry of that service is there that the app can't read (one
  from before the service's name changed, one macOS has loaded though its
  file is gone, or a file `autogpt-shim install` did not write), the app
  turns Computer use and Commands off for its own connection and leaves
  the entry as it is. While that service's connection has the Mac, the app
  shows that connection and its menu can't change it. Once the app's own
  connection is the one that runs, it says once that both are off: turn
  either on in the app's menu. Or remove the service first with
  `autogpt-shim uninstall`.
- It is **not signed** with an Apple Developer ID, and neither is its
  installer. A file downloaded with a browser is blocked by macOS when it
  is first opened, until it is allowed under System Settings, Privacy &
  Security. Each new version is a new program to macOS, so after every
  update the keychain asks again before the app may read the sign-in the
  version before stored, and what macOS was allowed for one version (the
  screen, the mouse and keyboard) is not the next version's: the window
  above comes back on those rows. System Settings can still show AutoGPT
  switched on there for the version before; switch it off and on again.

To try a build, open the installer a run kept
(`local-executor-app-installer-macos-arm64`). Or take the app alone, which
does not update itself: unpack it with `ditto`, which packed it and keeps
an app's links and its programs' modes, and open it:

```bash
ditto -x -k AutoGPT-macos-arm64.zip ~/Applications
open ~/Applications/AutoGPT.app
```

For a platform other than the hosted one, give it the options
`autogpt-shim` takes: `open ~/Applications/AutoGPT.app --args
--platform-url https://your.platform.example`.

### Updating

Run the same command again. It installs the newest release's build, and
changes nothing when that one is already in place and starts. An install
the command made doesn't update by itself; [the Windows
app](#the-windows-app) does.

On macOS and Linux the command connects again as well: `connect` starts
the service again as the version that was just installed, and leaves
commands and computer use as they were
([what is off stays off](#turning-commands-and-computer-use-off)). Run with
`install-only`, it starts nothing: a shim that is running keeps the build
it was started from, until you restart it. The script keeps that build's
folder and removes the ones before it.

On Windows the new build takes the place of the shim's folder in one step,
which Windows refuses while a program is running from that folder. Stop
the shim first (Ctrl+C in the window it runs in, and
`schtasks /End /TN "\AutoGPT\Shim"` if a scheduled task starts it), then
run the command. An update that is refused changes nothing.

### Computer use and the other extras

Computer use needs nothing more installed: cua-driver comes inside every
download. It is on from the start
([COMPUTER_USE.md](docs/COMPUTER_USE.md#turning-it-on) says what it needs,
and how to turn it off).

The package's other extras (`hardware`, `local-llm`) are not in the
download. They need an install made with pipx, below, with the extra's
packages added to it: `pipx inject autogpt-local-executor <package>`.

### Another release than the newest

`AUTOGPT_SHIM_INSTALL_RELEASE` installs the build of the release it names,
by that release's tag, in place of the newest: for an AutoGPT you host
yourself that runs an earlier release, or to go back a release. It is no
setting of the shim itself.

```bash
curl -fsSL <your AutoGPT address>/install.sh | AUTOGPT_SHIM_INSTALL_RELEASE=autogpt-platform-beta-v<version> sh
```

```powershell
$env:AUTOGPT_SHIM_INSTALL_RELEASE = 'autogpt-platform-beta-v<version>'; irm -MaximumRedirection 0 '<your AutoGPT address>/local-pc/install.ps1' | iex
```

The tags are on the
[releases page](https://github.com/Significant-Gravitas/AutoGPT/releases).
A release from before the shim was attached to them has no download, and
the script says so. In PowerShell the setting stays for the window it was
set in: `Remove-Item Env:AUTOGPT_SHIM_INSTALL_RELEASE` takes it away
again, and the command then installs the newest release's build.

### A build that is not released

`AUTOGPT_SHIM_INSTALL_ARCHIVE` installs a build from a file in place of a
download: the path of an archive that `scripts/build_standalone.py`
made for this computer, under the name the script gave it
(`autogpt-shim-<target>.tar.gz`, `.zip` on Windows). The install
script prints the SHA-256 of what it installed. It takes a file on this
computer and never an address, and it is no setting of the shim itself.
Where a release is named as well, the file is what is installed.

```bash
curl -fsSL --max-redirs 0 http://localhost:3000/install.sh | AUTOGPT_SHIM_INSTALL_ARCHIVE="$PWD/dist/autogpt-shim-<target>.tar.gz" sh -s -- install-only
```

Without `install-only` the command goes on to connect the computer with
that build, to the AutoGPT at that address.

```powershell
$env:AUTOGPT_SHIM_INSTALL_ARCHIVE = "$PWD\dist\autogpt-shim-windows-x86_64.zip"; irm -MaximumRedirection 0 'http://localhost:3000/local-pc/install.ps1' | iex
```

### With pipx

The manual way, for a computer the script has no build for, for the
`hardware` and `local-llm` extras, or if you would rather manage the
install yourself. It needs Python 3.11 or later,
[pipx](https://pipx.pypa.io/latest/how-to/install-pipx.html) and Git.
`<version>` is the platform release your deployment runs. For the hosted
platform that is the newest on the
[releases page](https://github.com/Significant-Gravitas/AutoGPT/releases).

```bash
pipx install "git+https://github.com/Significant-Gravitas/AutoGPT.git@autogpt-platform-beta-v<version>#subdirectory=local_executor"
```

A shim of another revision may speak another protocol version than the
platform, and the two then refuse each other (close code 4426). An install
made this way has no cua-driver until you add it:
[COMPUTER_USE.md](docs/COMPUTER_USE.md#turning-it-on) has the command.

An earlier install from the package's former repository
(`pipx install "git+https://github.com/Significant-Gravitas/autogpt-local-executor.git@<revision>"`)
is of code that is no longer updated there. Remove it with
`pipx uninstall autogpt-local-executor` before you install again, either
way, so that `autogpt-shim` names one install.

### Removing it

The Windows app is removed from Windows' own list of installed apps:
[The Windows app](#the-windows-app) says what that takes and what it
leaves. The rest of this section is for an install the command or pipx
made.

`autogpt-shim revoke` signs this computer out of AutoGPT: run it first if
you won't use the shim here again, while the shim is still installed. It
signs out of the one AutoGPT its settings name. So run it once for each
AutoGPT this computer signed in to, with the settings that sign-in was made
with, which go before the command (`autogpt-shim --platform-url <address>
revoke`, with the same `--platform-oauth-url` if one was given, or
`autogpt-shim --config <file> revoke`). Look for `Tokens revoked.` each
time (the command it names after that, `connect` or `auth` with the same
settings, is for signing in again, which you are not doing here): where
no sign-in is kept for those settings, it says that nothing was
revoked, and nothing is left to revoke or to delete for them. Go on when
each has given one of those two answers. A revoke that failed gives
neither: it keeps its sign-in to be tried again, and the steps further
down take away the command that tries it.

Then stop it. `autogpt-shim uninstall` stops the autostart service and
removes its entry, if you set one up. Stop a shim you started yourself as
well. On Windows, if you used the tray program, turn **Start at login** off
in its menu and choose **Quit**: the entry is the tray program's own, which
`uninstall` leaves, and Windows won't remove a folder a program runs from.
This comes before the next step because a shim that still runs goes on
writing its audit log, and writes one more record as it stops
(`SHIM_STOP`).

Before anything is removed, decide about the audit log, the record of what
was done on this computer through AutoGPT. The steps below delete it on
Windows, where it is inside the folder they remove. They also delete a log
you put somewhere yourself with `audit_log_path` (in the config file, or as
`AUTOGPT_SHIM_AUDIT_LOG_PATH`) if that file is inside a folder they remove:
a log at a path of your own stays only where that path is outside those
folders. To keep the whole record, export it now. Nothing writes to it any
more, and the shim and the log's key, which the export needs, are both
still here:

```bash
autogpt-shim audit export
```

It writes one archive, `audit-export-YYYYMMDD-HHMMSS.zip` in the folder you
run it from (or the file `--output` names), which holds the log and every
rotated file beside it, signed with the log's key
([AUDIT_LOG.md](docs/AUDIT_LOG.md#reading-and-exporting)). Run it with the
settings the shim ran with, which go before the command
(`autogpt-shim --config <file> audit export`), so that it reads the log
those settings name. Keep the archive outside the folders removed below.
Go on only once it has printed `Wrote` and the archive's name: the steps
below take away the program that makes the export, and further down the
key it is signed with.

Then remove the install. One the script made, on macOS and Linux:

```bash
rm -f ~/.local/bin/autogpt-shim
rm -rf ~/.local/share/autogpt-local-executor
```

(`$XDG_DATA_HOME` stands in for `~/.local/share` where it is set.) The line
the script added to your shell's profile stays. It ends in
`# Added by the AutoGPT Local PC installer`, and all it does is put
`~/.local/bin` on your PATH, where other commands of yours may be: remove
it by hand if you want it gone.

On Windows, in PowerShell:

```powershell
$folder = "$env:LOCALAPPDATA\autogpt-local-executor"
Remove-Item -Recurse -Force $folder
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
$kept = @($key.GetValue('Path', '', 'DoNotExpandEnvironmentNames') -split ';' | Where-Object { $_ -ne "$folder\autogpt-shim" })
$key.SetValue('Path', ($kept -join ';'), $key.GetValueKind('Path'))
$key.Close()
```

The first two lines remove the shim, and with it the shim's logs, its
audit log among them: export the record first, as above, or copy the `logs`
folder out, if you want to keep it. The other four take the shim's folder
off your account's Path, and leave the rest of it as it was.

One made with pipx: `pipx uninstall autogpt-local-executor`.

Three things stay after any of these, and a later install uses them again:

- `~/.autogpt-local-executor/` (`%USERPROFILE%\.autogpt-local-executor\` on
  Windows), or the folder `AUTOGPT_SHIM_FALLBACK_DIR` names if you set that,
  which holds the value this computer's ID is made from. With it
  kept, the platform knows a reinstalled shim as the same computer. Its
  `cua-driver/` folder holds what computer use's driver keeps: the
  profiles of the browsers it opened for an agent, and with them any site
  that was signed in to there
  ([COMPUTER_USE.md](docs/COMPUTER_USE.md#if-you-use-cua-driver-yourself)).
- The logs, on macOS and Linux: `~/.local/state/autogpt-local-executor/`
  on Linux (`$XDG_STATE_HOME` stands in for `~/.local/state` where it is
  set), `~/Library/Logs/autogpt-local-executor/` on macOS. It holds what
  the service wrote (`shim.out.log`, `shim.err.log`) and the audit log
  (`audit.log`), the record of what was done on this computer through
  AutoGPT. Nothing above deletes it, so that removing the shim doesn't
  take that record with it. (On Windows the logs are inside the folder
  the PowerShell lines remove, as said there.) If you set `audit_log_path`,
  the audit log is the file that names, on any OS, with its rotated files
  and its lock beside it, and not the one in these folders. It stayed only
  if that path is outside the folders removed above.
- The audit log's key, in your system's keychain under the name
  `autogpt-local-executor`. The sign-in is kept under the same name, and
  `autogpt-shim revoke` is what removes it: without that step it stays too.

To leave nothing behind, delete those two folders once nothing of the shim
runs (the service was stopped above, and so was a shim you started
yourself). For an audit log at an `audit_log_path` of your own, delete the
file and what the shim wrote beside it: its rotated files, which have the
log's name with the time of the rotation after it
(`activity.log.20261205-120000` beside `activity.log`, with `-1` after that
for a second rotation in the same second), and its lock, the log's name
with a dot before it and `.lock` after (`.activity.log.lock`). A rotated
file is part of the record as much as the log is. If you want to keep the
record and did not export it above, copy all of those out first. Do one or
the other before the key goes: without the key in the keychain what is
left on the disk can still be read, and no longer be checked. Then delete
what the keychain
holds under that name with your system's own tool: Keychain Access on macOS,
Credential Manager on Windows, and on Linux whichever app shows your keyring
(Passwords and Keys, KWallet Manager). On Windows there can be several
entries: `autogpt-local-executor`, and one or more whose names end with
`@autogpt-local-executor`. Which of them holds a sign-in changes as the
shim writes to them, so delete every one:
`cmdkey /list | findstr autogpt-local-executor` shows them, and
`cmdkey /delete:<name>` removes each, `<name>` being what follows
`target=` in its line.

Deleting a sign-in from the keychain removes this computer's copy of it
and nothing else: AutoGPT goes on accepting it until it runs out, and
without the copy there is nothing left here to revoke it with. That is why
the revokes come first, before the shim is removed: delete an entry only
when the revoke for its sign-in has answered `Tokens revoked.` One that
fails keeps the sign-in where it can, so that it can be tried again.

Entries named `access_token` and `refresh_token` are from a release that
kept one sign-in for every AutoGPT. `revoke` doesn't reach them, and the
shim never uses or removes them: end that authorization at the AutoGPT it
was made with before deleting them
([OAUTH_FLOW.md](docs/OAUTH_FLOW.md#deployment-bound-credentials)).

### Running it

```bash
# On macOS and Linux, everything a computer needs in one step: sign in if it
# isn't, start at login, start now, and wait until it is connected (see "One
# command that also connects the computer" above). The commands below are
# its parts.
autogpt-shim connect

# One-time: sign in. With no --platform-url this is the hosted AutoGPT
# platform (see "Which platform" below).
autogpt-shim auth

# Keep the paired machine online. This opens an outbound control connection;
# the platform's new-chat flow lets you browse and select a folder per chat.
# Ctrl+C stops it. If this computer's sign-in is being refreshed just then,
# it waits for AutoGPT's answer first, for 30 seconds at most, so that you
# are not asked to sign in again.
autogpt-shim start

# Whether this computer is connected right now, and if not, why.
autogpt-shim status

# Close the connection and its chats, and make none until `resume`, across
# restarts. The daemon keeps running, so `resume` needs nothing started.
autogpt-shim pause
autogpt-shim resume

# Commands and computer use are on. To start without one or both:
autogpt-shim start --disable-shell
autogpt-shim start --disable-computer-use

# Compatibility only: connect directly to one pre-existing copilot session.
# In this legacy mode --allowed-root remains the one session's file jail.
autogpt-shim \
  --allowed-root ~/autogpt-workspace \
  start --session-id "<copilot-session-id>"

# --enable-recording is reserved for the design preview. The daemon currently
# refuses this flag with EX_CONFIG because capture + interpretation aren't yet
# safe to expose end to end.
```

### Turning commands and computer use off

A connected computer runs the commands a chat asks for, with your own
permissions and not kept to the folders the chat was given, and has
computer use: a chat sees the screen and controls the mouse and keyboard.
Both are on unless you turn them off. `autogpt-shim start` says so when it starts:

```text
While Otto is working for you, AutoGPT can see the screen and control the mouse and keyboard, work with files in the folders you choose, and run commands on this computer.
Commands and computer use are not kept to those folders: they act with your own permissions. To turn computer use or commands off, start with --disable-computer-use or --disable-shell.
```

Each of these turns one off and leaves the other, and files, as they are:

| | Commands | Computer use |
|---|---|---|
| Config file | `enable_shell = false` | `enable_computer_use = false` |
| Environment | `AUTOGPT_SHIM_ENABLE_SHELL=false` | `AUTOGPT_SHIM_ENABLE_COMPUTER_USE=false` |
| `start`, and `connect` or `install` for the service | `--disable-shell` | `--disable-computer-use` |
| The Windows app's menu | **Commands** | **Computer use** |

The command line outranks the environment, which outranks the config
file. `--enable-shell` and `--enable-computer-use` are still accepted, so
a command or a service written when both were off unless asked for still
starts; they ask for what a computer has anyway, and matter only over a
config file or a variable that turns one off. Where both options are
given for one of them, the one that turns it off wins.

`autogpt-shim install` writes the options it was given into the service's
command. It does the same for `AUTOGPT_SHIM_ENABLE_SHELL` and
`AUTOGPT_SHIM_ENABLE_COMPUTER_USE` where the shell it runs in sets them,
since the service never sees that shell's environment: a computer whose
shell turns commands off does not get a service that runs them. `install`
run again writes the command anew from what it is given then. So give
`install` the option each time (`--disable-shell`,
`--disable-computer-use`): an option that turns one off wins over
everything else. The config file keeps an off across every `install` too,
but only where nothing above it turns the same setting on: the environment outranks the file, and that is the environment of the
account the service runs in as well as the one `install` ran in, which
it writes into the service's command.
With `AUTOGPT_SHIM_ENABLE_SHELL=true` set in either, a config file that
says `enable_shell = false` does not turn commands off.
`autogpt-shim status` says which are on.

`autogpt-shim connect` takes the same options, and is the switch on a Mac
or a Linux computer that the setup card's command set up:

```bash
autogpt-shim connect --disable-shell
autogpt-shim connect --disable-computer-use
```

It writes the option into the start-at-login entry and starts the service
again with it. An `autogpt-shim start` in a terminal keeps what it was
started with: where that is what connects the computer, `connect` says
what it still has on, and to stop it and run this again. (For another AutoGPT than the hosted one, give it the
addresses the card's command had, before the command as every command
takes them: `autogpt-shim --platform-url <its backend> --platform-oauth-url
<your AutoGPT address>/auth connect --disable-shell`.) Here it differs from
`install`, on purpose: **what is off stays off.** `connect` reads the entry that is in place, and a run that
names neither option for one of the two leaves it as that entry has it.
The card's command, pasted again to update, is such a run, and never turns
commands or computer use back on. Only `--enable-shell` and
`--enable-computer-use` turn one on again:

```bash
autogpt-shim connect --enable-shell
```

A terminal that turns one off (`AUTOGPT_SHIM_ENABLE_SHELL=false`) has that
written into the entry, as `install` writes it. A terminal that asks for
one (`=true`) turns on nothing that is off, in the entry or in the config
file: `connect` says so, with the command above. The config file keeps
the weight it has for `start`, and `connect` writes nothing over it
unless it is given the option. Where an entry is in place that `connect`
can't read (a unit changed by hand, say), it can't tell what was turned
off in it: it changes nothing, and asks for the options that say.

The same goes for the rest of what that entry holds. A run takes from it
whatever it does not say itself: the config file the entry names
(`--config`), the folder chats are kept to (`--allowed-root`) and, where
the run and its terminal give neither address, the AutoGPT the computer
is connected to. So a computer set up with `autogpt-shim --config <file>
install` keeps its file through the card's command, which names none, and
what that file turns off stays off. What the run does give wins: an
address, to move the computer to another AutoGPT, or another config file.
A run that names another config file leaves the first one's lines behind,
so each off among them is written into the entry as `--disable-shell` or
`--disable-computer-use`, unless the run says `--enable-...` for it.

What a run gives, it gives by its options, by its terminal's settings or
by the config file it names with `--config`, and the entry fills in only
what none of the three says. So `autogpt-shim --config <file> connect`
connects the computer to the AutoGPT that file names, whatever the entry
was for, and takes its folder from the file where the file names one:
that is the command `revoke --config <file>` prints. A file a run names
that turns commands or computer use off is not outranked by an
`--enable-...` the entry held from an earlier run: say the option again to
have it on over that file. (A file that asks for one does not turn on what
the entry has off: only the option does.) A run that names no config file
takes the entry's, and that file is the entry's own, which the entry's
options outrank as they do each time the service starts.

Where `connect` can't take the entry over, it changes nothing and says
why: the config file the entry names is gone or can't be opened, or the
entry is for one chat (`install --session-id`). Put the file back, or
take the entry away with `autogpt-shim uninstall` and run `connect`
again, which sets the computer up from what that run is given.

A service that is already running keeps the options it was started with:
what `install` writes is read when the service next starts. So run what
`install` prints after it has written the entry. On Linux that restarts
the service (`systemctl --user restart autogpt-shim.service`, which also
starts one that wasn't running). On macOS a service that is loaded
already is stopped first (`launchctl bootout gui/$(id -u)/co.agpt.shim`)
and then loaded again. On Windows the task is ended and run again
(`schtasks /End /TN "\AutoGPT\Shim"`, then `schtasks /Run /TN "\AutoGPT\Shim"`).
Until then, the service runs commands and computer use as it did before.

Computer use needs a desktop, and a driver that every download brings.
Where it can't work (a server with no desktop, an install without the
driver, a Mac that has not granted the permissions), the computer connects
all the same, for files and commands, and `status` says why
([COMPUTER_USE.md](docs/COMPUTER_USE.md#when-it-cant-work)). A connection
made for one chat with `--session-id` keeps nothing for `status` to read:
its own log says why.

[SECURITY.md](docs/SECURITY.md#what-a-connected-computer-allows) says what
each of the two lets a chat do.

### In the tray (Windows)

On Windows the download holds a second program, `autogpt-tray.exe`, beside
`autogpt-shim.exe`. It puts an icon in the notification area that shows
whether this computer is connected, and when a chat is using it, and it
runs the connection from a menu: no terminal stays open. [The Windows
app](#the-windows-app) is this program, installed by Setup and started
from the Start menu, where it is **AutoGPT Local PC**. From the download
the command unpacked, start it by its path:

```powershell
& "$env:LOCALAPPDATA\autogpt-local-executor\autogpt-shim\autogpt-tray.exe"
```

It takes `--config`, `--platform-url` and `--platform-oauth-url`, as
`autogpt-shim` does, for a platform other than the hosted one. A
configuration that names one chat's session (`session_id`) is not run
from the tray, which could neither show nor pause it: the tray program
says a setting keeps it from starting. Use `autogpt-shim start` for that.

| Icon | Means |
|---|---|
| Green disc | Connected. |
| Grey ring | Not connected: not signed in, connecting, or stopped. The tooltip and the menu's first line say which, and why. |
| Amber disc with two bars | Paused. |
| Red disc with a white centre | A chat is using this computer: one of its requests is being handled, or was in the last ten seconds. |

The menu has **Sign in** or **Sign out** (the browser opens, as for
`autogpt-shim auth`), **Pause** or **Resume**, **Computer use**,
**Commands**, **Open logs**, **Start at login** and **Quit**. Quit stops
the connection the tray program started, too, and whatever a chat still
had running. An app that was opened on this computer for you stays open.
If this computer's sign-in is being refreshed at that moment, Quit waits
for AutoGPT's answer first, for five seconds at most, so that you are not
asked to sign in again. Where Setup installed the program, the menu also
has **An update is ready: install now** while a newer version waits to be
put in place.

**Computer use** and **Commands** are ticked from the start: a connected
computer lets a chat see the screen and control the mouse and keyboard,
and run commands. Choosing one turns it off and starts the connection
again without it; choosing it again turns it back on. Neither asks
anything, and the choice is kept across restarts and updates. Where the
config file or the environment sets one (`enable_computer_use`,
`enable_shell`), its entry shows what they say, ticked or not, and is
greyed: it is changed where it was set. One thing outranks a setting that
turns a switch on: an off the app holds, because you turned it off here
or because a service the app replaced ran without it. That switch stays
off, and its entry is unticked and can be chosen, which is what turns it
on. Where computer use is on and can't work on this computer, a line
under the menu's first says so, and why. If the app can't read what it
had kept of the two (its file is damaged, say), it starts with both off
and says so, whatever the config file or the environment says of them: a
choice of yours may be in there, and only a computer that has kept
nothing starts with both on.

The first window the app shows after Setup says the same before anything
is connected: "While Otto is working for you, AutoGPT can see the screen
and control the mouse and keyboard, work with files in the folders you
choose, and run commands on this computer. To turn computer use or
commands off, choose its icon, then Computer use or Commands."

The tray program runs `autogpt-shim start` itself, with no window, and
starts it again when it exits to be started again. So it is the tray
program or the autostart service, never both:

- When the tray program starts, it stops and removes a task that
  `autogpt-shim install` set up, and turns its own **Start at login** on
  in the task's place. Start at login is an entry of your account's own
  (Task Manager lists it under Startup apps), which starts the tray
  program, and with it the connection. A task that was installed for
  another AutoGPT address (`install` with `--platform-url` or `--config`,
  for a platform of your own) is not this program's to replace, and stays.
  A task that was set up without commands or without computer use
  (`install --disable-shell`, `--disable-computer-use`) hands that on: the
  menu's switch for it goes off, and stays off until you choose it, also
  where the config file turns it on. A task that could not be removed
  still says it at every start, so its switch is greyed while the task is
  there.
- While a daemon you started another way has the connection (a terminal's
  `autogpt-shim start`), the tray program starts none: it shows that
  daemon's state, and its Pause works on it. Computer use and Commands
  show what that daemon runs with and can't be changed from the menu, and
  Quit leaves it running: stop it where you started it.
- A second `autogpt-tray.exe` does nothing and exits: one runs for an
  account. `autogpt-tray.exe --quit` asks the one that runs to quit.

To go back to the service, turn Start at login off in the menu, quit, and
run `autogpt-shim install`. The service does not read what you turned off
in the menu: for each of Computer use and Commands that is off there, give
`install` its option (`--disable-computer-use`, `--disable-shell`), or the
service runs with it on. The option always holds. The config file does
where the environment doesn't turn the same setting on
([above](#turning-commands-and-computer-use-off)). Before [updating](#updating) an install the
command made, quit the tray program: Windows won't replace a folder a
program runs from. [Removing it](#removing-it) says what to do first.

macOS and Linux have no tray program yet: run `autogpt-shim start` there,
or set up the autostart service.

### For development

To run the package from your checkout of this repository, with your changes
in it, from the repository's root:

```bash
pipx install --editable ./local_executor
```

For work on the package itself, `AGENTS.md` beside this file sets up a
virtual environment with the test tools.

### Which platform

With nothing configured, the shim connects to the hosted AutoGPT platform:
its backend at `https://backend.agpt.co`, and its sign-in pages at
`https://platform.agpt.co/auth`. Those are the two URLs the hosted
platform's one command hands on as `--platform-url` and
`--platform-oauth-url`, so a computer set up from its setup card and the
bare commands above use the same sign-in.

For a platform you host yourself, give its backend as `--platform-url` (or
`platform_url` in the config file) to every command. Its sign-in pages are
taken to be at `<platform-url>/auth`; where the frontend is on another host,
give their base as `--platform-oauth-url` too. The hosted platform's sign-in
pages are only ever the default for the hosted backend.

`autogpt-shim connect` takes the two options as well, before the command
or after it (`autogpt-shim connect --platform-url ...`). That is how the
setup card's one command runs it: the command itself has nothing after
`sh`, and what the deployment answers at `/install.sh` hands the
deployment's two addresses on
([One command that also connects the computer](#one-command-that-also-connects-the-computer)).
`connect` writes them into the autostart entry: with it there is no config
file to write and no service to enable by hand. It refuses what `install`
refuses below, before it signs anything in.

For autostart, run `autogpt-shim install`, enable the generated per-user service,
and omit `session_id` from the TOML configuration. The service maintains the
persistent paired-machine connection; selected roots are isolated per chat.
`autogpt-shim uninstall` stops that service, unregisters it and removes the
autostart entry; it exits 1, and prints the command to run, if it couldn't
stop the service (see [CROSS_PLATFORM.md](docs/CROSS_PLATFORM.md#uninstalling)).
The service names a config file with `--config` when you passed one or a file
exists at the default location; otherwise the shim looks at the default
location itself. `install` refuses a `--config` it can't load, such as one that
names no file, since the service could never start with it; create the file
before you install. The service also gets the `--platform-url`,
`--platform-oauth-url`, `--allowed-root` and `--session-id` you give
`install`, or, for any you leave out, the `AUTOGPT_SHIM_` variable that sets
it in `install`'s environment: credentials are kept per deployment, so give
it the same platform URLs you gave `auth`. The service doesn't get any other
setting from that environment, so `install` refuses
`AUTOGPT_SHIM_PLATFORM_WS_URL` and `AUTOGPT_SHIM_OAUTH_CLIENT_ID` there (they
choose the deployment too; put them in the config file) and names any other
`AUTOGPT_SHIM_` setting the service won't see.

The platform never sends an arbitrary host path to the shim. Folder navigation
uses short-lived opaque references issued by the host, and selecting a folder
produces a machine-signed root grant that can restore that chat after a daemon
restart. Folder names and canonical paths are visible to the paired platform
during browsing; file names, file content, sizes, timestamps, and permissions
are not returned by this control API.

The daemon also fails startup if its tamper-evident audit writer cannot be
initialized; there is no implicit unaudited mode.

Then on the platform: ask an operator to flip the `local-pc-executor`
PostHog feature flag for your user. Once on, copilot turns route through
your shim instead of E2B. Audit log lives at the per-OS path documented
in [AUDIT_LOG.md](docs/AUDIT_LOG.md); review it with
`autogpt-shim audit tail` / `verify`.

### Several computers

One account can have a shim on each of several computers. The platform's
folder dialog lists each connected computer by its `display_name` and its
operating system. The display name is the computer's hostname unless you
set another, with `display_name = "Work laptop"` in the config file or
`AUTOGPT_SHIM_DISPLAY_NAME`; two computers with the same hostname look the
same in that list until one of them gets a name of its own.

Behind the name, the platform knows each computer by its `machine_id`: a
UUID the shim derives for itself from the operating system's own
identifier and a random value that the first `autogpt-shim start` makes
and keeps in `~/.autogpt-local-executor/machine-id-seed`. Neither of the
two is sent. The computer keeps its ID across restarts, upgrades and
reinstalls of the shim for as long as that file is kept. Delete it and the
platform sees a new computer, and each chat that was bound to the old one
asks for its computer and folder again. See
[CROSS_PLATFORM.md](docs/CROSS_PLATFORM.md#machine-id).

### Recording design preview (disabled)

Recording protocol and macOS capture code exist for design/testing, but the
capture-to-interpretation path is incomplete. The daemon never advertises the
capability, and setting `enable_recording=true` or passing `--enable-recording`
fails startup clearly. The intended trust boundary below remains design
documentation, not a currently enabled product promise.

## Docs

| Doc | Description |
|-----|-------------|
| [VISION.md](docs/VISION.md) | Full dream + platform changes needed per capability |
| [PROTOCOL.md](docs/PROTOCOL.md) | WebSocket message protocol spec |
| [OAUTH_FLOW.md](docs/OAUTH_FLOW.md) | Auth design (uses AutoGPT's existing OAuth provider) |
| [SECURITY.md](docs/SECURITY.md) | Threat model and defense layers |
| [PLATFORM_HOOKS.md](docs/PLATFORM_HOOKS.md) | The platform-side design sketch, and what the platform built |
| [CROSS_PLATFORM.md](docs/CROSS_PLATFORM.md) | Per-OS support matrix and path-jail strategy |
| [AUDIT_LOG.md](docs/AUDIT_LOG.md) | Audit log format, HMAC tamper-evidence, CLI |
| [HARDWARE.md](docs/HARDWARE.md) | Hardware access wire spec (serial / USB / GPIO) |
| [COMPUTER_USE.md](docs/COMPUTER_USE.md) | Computer use: setup per OS, clipboard, privacy, troubleshooting |
| [CUA_DRIVER.md](docs/CUA_DRIVER.md) | How the shim runs cua-driver: tool catalog, policy, enforcement, residual risk |
| [MULTI_MACHINE.md](docs/MULTI_MACHINE.md) | Multi-machine orchestration spec (one session, N shims) |
| [PRIVACY_MODE.md](docs/PRIVACY_MODE.md) | Privacy mode design proposal — not a current guarantee that files or local-model content stay on the machine |
| [RELEASE_RUNBOOK.md](docs/RELEASE_RUNBOOK.md) | Operator runbook: releasing the standalone downloads (no Python needed), and the Homebrew / Scoop stubs |
| [WORKFLOW_RECORDING.md](docs/WORKFLOW_RECORDING.md) | Record a workflow → agent generalizes it into a skill (design draft) |

## Contributing

Issues with `[local-executor]` prefix. PRs welcome — understand this interface will break repeatedly.
