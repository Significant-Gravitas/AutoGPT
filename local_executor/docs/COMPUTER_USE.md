# Computer use

With computer use, an AutoGPT agent operates apps on this computer: it
reads windows, clicks, types, fills forms, runs menus and drives Chromium
pages. The shim runs [cua-driver](https://github.com/trycua/cua) to do it and
relays a reviewed set of cua-driver's tools to the platform.
[CUA_DRIVER.md](CUA_DRIVER.md) explains the design and its limits;
[PROTOCOL.md](PROTOCOL.md#computer-use) has the wire messages.

The agent works mostly in the background. It reads a window's accessibility
tree and acts on its elements directly, so the window you are using keeps
focus, and it checks what changed. It falls back to clicking pixels, or to
bringing a window forward, only when an app gives it no other way. On Windows
and Linux, a cursor overlay in the session color shows where the agent is
working.

## Turning it on

Computer use is on for a connected computer: there is nothing to turn on,
and [Turning it off](#turning-it-off) says how to turn it off. A chat can
then see this computer's screen and control its mouse and keyboard, with
your access to everything on it, outside the folders the chat was given
too ([SECURITY.md](SECURITY.md#what-a-connected-computer-allows)).

What it takes to work is cua-driver, at the version the shim was reviewed
with, and on macOS the three pyobjc packages the permission checks use.
Whether the shim has them depends on how it was installed. A computer
without them still connects, for files and commands: the shim goes on
without computer use and says why ([When it can't work](#when-it-cant-work)).

### An install made with the install script

It has them. The command on the platform's setup card installs the
standalone download (one folder with the shim and its own Python), which
comes with cua-driver 0.38.0 inside, and on macOS with the three pyobjc
packages. There is nothing to add, and no environment that packages could
be added to: go on to [Then, for either](#then-for-either).

Should the driver go missing from the install, `doctor` and the shim's
errors say to install the download again. Run the setup card's command: it
puts the install back in place.

On Linux the driver in the download needs glibc 2.31 or later (Debian 11,
Ubuntu 20.04, RHEL 9) and three of a desktop's libraries (`libX11`,
`libXi`, `libxkbcommon`). The shim itself needs only glibc 2.28: on a
system older than the driver's, its file and command work runs, and
`doctor` reports that the driver doesn't.

### An install made with pipx

Add the packages to the install you have. On Linux and Windows:

```bash
pipx inject --force autogpt-local-executor "cua-driver==0.38.0"
```

On macOS:

```bash
pipx inject --force autogpt-local-executor "cua-driver==0.38.0" "pyobjc-framework-ApplicationServices>=10.0" "pyobjc-framework-Cocoa>=10.0" "pyobjc-framework-Quartz>=10.0"
```

`autogpt-shim doctor` and the shim's own errors print the one for the
computer they run on. `pipx inject` installs the packages into the
environment pipx keeps for the shim, and records them as added to it. pip
leaves an installed package as it is, whatever it was installed from, so
the shim stays at the revision your deployment pins. What pipx recorded
the shim was installed from stays too: a later `pipx reinstall` installs
the shim from that record and adds the same packages back.

The `--force` is `pipx inject`'s, and is about the packages the command
names, not the shim. Without it pipx leaves a package the environment
already has as it is, at whatever version, and still reports success: a
cua-driver of another version, which the shim refuses, would still be
there afterwards. With it, that driver is replaced by the pinned one. A
package that was already as named is installed once more, which takes a
moment. The driver is named by its exact version, so it comes back the
same. The macOS packages are named by their least version (`>=10.0`), so
running the command again can bring a newer release of them.

Two ways that look simpler change what is installed, now or later:

- Adding the extra by name (`pipx runpip autogpt-local-executor install
  "autogpt-local-executor[computer-use]"`) leaves the shim's files alone,
  but pipx then takes `autogpt-local-executor[computer-use]` for what the
  shim was installed from. Its next `pipx reinstall` or `pipx upgrade`
  looks for the shim by that name on the package index, not at the
  revision you installed.
- Reinstalling from the repository with no revision takes the default
  branch's head, which may speak another protocol version than your
  deployment. (`pipx install` without `--force` does nothing for a package
  pipx already has.)

In an install neither the script nor pipx manages, install the same
packages with the pip of the Python the shim runs under (`python -m pip
install` and the quoted names above). The commands work as they are in
Windows `cmd.exe` and PowerShell too: both take the double quotes.

### Then, for either

Run `autogpt-shim doctor`: it checks the driver, the display and, on
macOS, the permissions. The platform still has to grant the `computer_use`
capability to each chat session; the shim advertises it only once
cua-driver has started.

Doctor goes by the config file and the environment, and takes no options
of `start`. Where computer use is on only because nothing turned it off,
doctor reports what keeps it from working as a warning and exits 0, since
the shim connects without it. Where `enable_computer_use = true` is set
(or `AUTOGPT_SHIM_ENABLE_COMPUTER_USE=true`), you have said this computer
is meant to have it, and doctor fails (exit 78) on what keeps it from
working. With `enable_computer_use = false` it skips those checks and
reports computer use "turned off in config".

## Turning it off

Any of these turns computer use off, and none of them touches commands or
files:

- `enable_computer_use = false` in the config file.
- `AUTOGPT_SHIM_ENABLE_COMPUTER_USE=false` in the environment the shim
  starts in.
- `autogpt-shim start --disable-computer-use`. `autogpt-shim install
  --disable-computer-use` writes the option into the autostart service's
  command, and so does `install` run in a shell that has the variable set:
  the service never sees that shell's environment.
- `autogpt-shim connect --disable-computer-use`, on a Mac or a Linux
  computer the setup card's command set up. It writes the option into the
  start-at-login entry and starts the service again with it, and a later
  `connect` without the option keeps it: only `connect
  --enable-computer-use` turns it on again
  ([README](../README.md#turning-commands-and-computer-use-off)).
- On Windows, **Computer use** in the tray program's menu
  ([README](../README.md#in-the-tray-windows)). It is ticked from the
  start. Choosing it turns computer use off and starts the connection
  again with `--disable-computer-use`; choosing it again turns it back on.
  Neither asks anything, and the choice is kept across restarts. The entry
  is greyed where the config file or the environment sets
  `enable_computer_use`, ticked or not as they have it: that is changed
  where it was set. Turned off in the menu, or by a service the app took
  the place of, it stays off where one of them turns it on: the entry is
  then unticked and can be chosen, which is what turns it on.

`--enable-computer-use` is still accepted, by `start`, `install` and
`connect`. It asks for what a computer has anyway, so it changes something only over a
config file or a variable that turns computer use off. Where both options
are given, `--disable-computer-use` wins.

Turned off, the shim doesn't look for the driver, doesn't start it, and
doesn't offer computer use to the platform; a computer-use request that
arrives all the same is refused.

## When it can't work

Computer use is on from the start, so a computer where it can't work is
an ordinary one, not a setup that failed. The shim connects there, with
files and commands as they are, leaves computer use out of what it offers
the platform, and says why:

- In its log: `Going on without computer use, for files and commands: ...`,
  with what to do.
- In `autogpt-shim status`, and on Windows in the tray program's menu, as
  a line that starts "Computer use is not working:". Each chat's session
  says what it finds when it starts, so a driver that was removed, or a
  permission that was taken away, while the shim runs shows there from
  the next chat on. A connection made for one chat with `--session-id`
  keeps nothing for `status` to read: its log has it.

| What is said | What it means, and what to do |
|---|---|
| A part it needs is missing from this computer | No cua-driver. Add it ([Turning it on](#turning-it-on)); the log has the command for this install. |
| A part it needs did not start | The driver is there and didn't start, didn't answer in time, or is another release than the shim works with. The log says which; `autogpt-shim doctor` checks it. |
| AutoGPT found no desktop to control on this computer | Linux with no display in the shim's environment ([Linux](#linux)), or WSL2. |
| macOS has not allowed it | Accessibility, Screen Recording, or both, are not granted ([macOS](#macos)). |

To stop the shim looking, and saying so, on a computer that will never
have a desktop, turn computer use off.

## Settings

| Setting | Default | Effect |
|---|---|---|
| `--disable-computer-use` | not given | Turn computer use off. |
| `--enable-computer-use` | not given | Ask for computer use, which is on anyway. `--disable-computer-use` wins over it. |
| `--enable-clipboard` | off | Also offer `clipboard_read` and `clipboard_write`. |
| `--enable-clipboard-read-foreign` | off | Let `clipboard_read` return what you copied, not only what the agent wrote. See [Clipboard](#clipboard). |
| `max_screenshots_per_minute` | 10 | Screenshots sent to the platform per minute, across all sessions. |
| `cua_driver_path` | unset | A cua-driver to run instead of the bundled one. It must be the same minor release (0.38). |

## If you use cua-driver yourself

The shim runs its own copy of cua-driver and leaves yours alone. It doesn't
start, stop, update or talk to your install, its background service or
CuaDriver.app. Its own copy never updates itself and sends no telemetry.

What the shim's copy keeps, it keeps in
`~/.autogpt-local-executor/cua-driver/`
(`%USERPROFILE%\.autogpt-local-executor\cua-driver\` on Windows): today
that is the profiles of the browsers it opens for the agent, and the folder
isn't there until it opens one. If you set `AUTOGPT_SHIM_FALLBACK_DIR`, the
shim's folder is the one that names, and its copy of the driver keeps these
in `cua-driver/` inside it instead. None of it goes in your own cua-driver's
folders, but for the one file named below, on Linux with Wayland. A folder
setting of cua-driver's that you made for your own install
(`CUA_DRIVER_RS_HOME`, say) doesn't move the shim's copy.

A browser profile keeps what a browser keeps: a site that was signed in to
in a browser the agent opened stays signed in there. Deleting that
`cua-driver/` folder, wherever the shim's folder is, removes those profiles
and their sign-ins. Profiles made by a shim from before its driver had a
folder of its own are not moved: they are still in cua-driver's own profile
folder
([CUA_DRIVER.md](CUA_DRIVER.md#a-cua-driver-the-person-installed-themselves)
names it for each system), where a cua-driver of your own can open them, and
that is where to delete them.

cua-driver 0.38 has no setting to keep two things apart, so these of
yours still reach the shim's copy:

- It reads `~/.cua-driver/config.json`, and never writes it. What you set
  there for your own cua-driver, the agent's gets as well:
  `max_image_dimension`, `capture_mode`, the cursor's motion and badges,
  and `disable_run_script`.
- On Linux with `CUA_DRIVER_RS_ENABLE_WAYLAND=1`, the shim's copy uses the
  input permission you gave your own cua-driver
  (`~/.config/cua-driver/libei-persistent.token`), and you are not asked
  again for it. It writes that file too: the token the desktop answers
  with takes the place of the one that was there, for your own cua-driver
  as well.

[CUA_DRIVER.md](CUA_DRIVER.md#a-cua-driver-the-person-installed-themselves)
has the whole list, and what in cua-driver would end it.

## macOS

Computer use needs **Accessibility** (to act) and **Screen Recording** (to
see; without it a capture shows only the wallpaper and menu bar).

The shim runs its own cua-driver, so both permissions belong to the app that
runs the shim: the terminal you start it from, or, for the autostart service,
the Python that runs it (`autogpt-shim` itself, for the standalone download,
which has no Python). It doesn't use a CuaDriver.app you may have
installed for other tools (see [CUA_DRIVER.md](CUA_DRIVER.md#how-the-driver-runs)).

`autogpt-shim doctor` reports both permissions and asks macOS to show the
prompts for any that are missing. A shim that starts with a permission
missing connects all the same, for files and commands, without computer
use: it does not ask macOS for anything by itself, and says which
permission is missing in its log and in `autogpt-shim status`. Grant it in
System Settings → Privacy & Security, and nothing needs starting again.
macOS keeps a "no" in the program that was told it, so the driver that
heard one goes on saying it with the switch on. While a permission is
missing, the machine's own connection therefore asks macOS afresh, by a
process started for the asking (`macos_grants.py`): every ten seconds for
the first ten minutes, then once a minute. Once macOS says yes to both, it
starts the driver again, checks through the new one, and says HELLO again
with computer use. A chat's session checks through the same driver at its
start, and offers computer use from the first check that passes. The Mac
app has the connection look at once when its own window sees a permission
arrive (`local_state.ask_to_look_again`). The start waits five seconds for the
driver to be found, and five for it to start and answer; a slower one
doesn't hold the connection, and computer use is offered, with a
reconnect, once its check has passed. A connection that went without
computer use for a missing permission says HELLO again once a later
check finds it given. A
permission taken away while the
shim runs is found gone by the next chat's check: computer use is not
offered from then on, to that chat or a later one, and `status` says which
permission is missing.

Until 2026-12 a shim with computer use on and a permission missing exited
with code 78, and launchd started it again every ten seconds or so until
the permission was there. Computer use was off unless asked for then; now
that it is on from the start, that would keep every Mac nobody has
granted anything on from connecting at all.

## Windows

The shim must run in your desktop session (the installer's logon task does);
a service in session 0 has no desktop to drive. A shim that isn't elevated
can't drive the windows of apps running as Administrator. `doctor` says which
you have.

## Linux

Computer use needs a desktop session: an X11 display, or Wayland. On Wayland
cua-driver uses XWayland unless you set `CUA_DRIVER_RS_ENABLE_WAYLAND=1` in
the shim's environment for its native backend, whose support varies by
compositor (see cua-driver's Linux notes). The accessibility tree comes from
AT-SPI over the session bus, which a systemd user service already has.
`WAYLAND_DISPLAY` stands in for `DISPLAY` only with
`CUA_DRIVER_RS_ENABLE_WAYLAND=1`; without either, the shim doesn't offer
computer use. `doctor` runs cua-driver's own checks for the display server
and AT-SPI.

The systemd user service starts at login, before the desktop has exported
its display to the user manager, and a service keeps the environment it
started with. So when the service starts without `DISPLAY` or
`WAYLAND_DISPLAY`, the shim reads them from the manager
(`systemctl --user show-environment`, at most every 10 seconds) when it
decides whether to offer computer use and before each call, together with
`XAUTHORITY` and the other variables cua-driver reads (`XDG_SESSION_TYPE`,
`XDG_CURRENT_DESKTOP`, `XDG_SESSION_DESKTOP`, `DESKTOP_SESSION`, `SWAYSOCK`,
`HYPRLAND_INSTANCE_SIGNATURE`). It follows them when a new login brings a
new display (on GNOME, a new `XAUTHORITY` too) and restarts cua-driver with
them, and lets them go when the session ends. One read runs at a time, in a
thread of its own. While one stalls (`systemctl` looked up on a stalled
`PATH` mount, say), the shim waits for it 3 seconds at most when it decides
whether to offer computer use, and again when it starts cua-driver, then
goes on with the display as it is; a call waits for it until its own
deadline (`COMMAND_TIMEOUT` with `started: false`). The session's values
stand in for any the service started with, such as an `XAUTHORITY` an earlier session
left, which come back once it ends. A session without an `XAUTHORITY` takes
the service's away while it lasts, so Xlib reads `~/.Xauthority`, as it does
for the session's own programs. GNOME and KDE export them, as
do the Xsession and xinit scripts of most distributions. A session that
doesn't, such as some standalone window managers, needs
`dbus-update-activation-environment --systemd DISPLAY XAUTHORITY` (or
`WAYLAND_DISPLAY`) in its startup. HELLO is the only place the platform
learns that computer use is on offer, so a connection whose HELLO came
before the display (the service's, at login) closes once the display is up
and nothing is under way on it (on the machine's connection, nothing in
any chat either), and the reconnect's HELLO offers computer use. A shim
started by hand, or a service that started with a display, keeps its own.
The service has
`AUTOGPT_SHIM_SUPERVISOR=systemd` in its unit; an install from before
2026-11-09 picks it up with `autogpt-shim install`.

Apps the agent opens start in your home folder, as they do from your
desktop's launcher, whether the shim runs as the service or you started it
from a terminal in another folder: a terminal the agent opens is in your
home folder, and a save dialog starts there. See
[CUA_DRIVER.md](CUA_DRIVER.md#how-the-driver-runs).

The shim doesn't offer computer use under WSL2 at all, not even for Linux
apps WSLg shows; to drive your apps, run the shim on Windows itself.

## Clipboard

`--enable-clipboard` offers `clipboard_write` and `clipboard_read`. What a
read returns depends on a second setting:

- **Default:** only text the agent itself put on the clipboard in the last
  30 seconds, from any chat on this computer: the clipboard is the
  computer's, not one chat's. Anything else comes back as
  `CLIPBOARD_CONCEALED`. The shim compares the text, so a copy you make of
  the very same text reads back too.
- **With `--enable-clipboard-read-foreign`:** whatever is on the clipboard,
  except what a password manager marked private (many mark their copies,
  KeePassXC among them). Those come back as
  `CLIPBOARD_CONCEALED`. On Linux the shim checks with `xclip` (X11) or
  `wl-paste` (Wayland); without the tool it refuses rather than guess.

The agent can put a file or an image file on the clipboard only once that
call is approved: by you on its card, by a standing rule you set on one, or
by the platform in an Unsupervised chat (see
[Files on the disk](#files-on-the-disk)).

## Files on the disk

Three of cua-driver's tool arguments reach this computer's disk themselves:
saving a screenshot to a file, putting a file or image file on the
clipboard, and handing files to a web page's upload field. Otto asks you
first, on an approval card in the chat that shows the path; the shim runs
the call only once it's approved. Without an approval the shim answers
`APPROVAL_REQUIRED` and nothing happens.

A script (`run_script`) asks too, on a card that shows it: the
shim can't check the calls a script makes inside cua-driver, and one of
them can save a screenshot to a file or start a program.

So does a `launch_app` call that runs more than an app by its name: a
command line or a program's path, extra command-line arguments, links or
files to open, or an inspector port. cua-driver starts those out of sight,
with no window of their own, and opens a link in your own browser. Opening
an app by its name or id asks nothing.

Two things approve these calls without a card. In an Unsupervised chat none
of them ask. And an approval card can also set a standing rule ("from now
on", in the scope the card names): later calls of that kind then go ahead
without a card, whatever path, file or script they name, not just the one
the card showed. Either way the platform approves the call and tells the
shim so, and the shim, which can't tell that from your approval of that one
call, runs it.

The browser tools open web addresses only: pages at `http://` and
`https://` addresses, and `about:blank`. Otto can't point cua-driver's
browser at a file on this computer (`file:///...`), at a page's source, or
at one of the browser's own pages: the shim refuses such an address before
anything happens, and records the refusal. To open a file or another kind
of link, Otto uses `launch_app` with links to open, which asks you first,
as above.

These approvals cover those arguments, not the apps. An app Otto drives
reads and writes files with your access, outside the shared folders too: a
terminal or a file manager, say. See
[CUA_DRIVER.md](CUA_DRIVER.md#residual-risk).

## What leaves this computer

Everything a tool returns goes to the platform and the model: accessibility
trees, which can include the text of windows the agent reads, and
screenshots. Each call the computer-use handler takes, refused ones too, is
recorded in the audit log, without the text the agent typed or scripted
(see [AUDIT_LOG.md](AUDIT_LOG.md)). Recording is best effort: a call goes
ahead if its record can't be written, and a call refused before it reaches
the handler (computer use off on this machine, or not granted to the
session) is answered without one. cua-driver's own telemetry is off for the
driver the shim starts.

## Troubleshooting

Start with `autogpt-shim doctor`. Then:

| Symptom | Cause |
|---|---|
| The platform doesn't offer computer use for this computer | Computer use is turned off ([Turning it off](#turning-it-off)), or it can't work here: cua-driver isn't installed, it didn't start, macOS hasn't granted a permission, or on Linux there is no display in the shim's environment. `autogpt-shim status` says which, and so does the shim log (`Going on without computer use, for files and commands: ...`). Or looking for the driver stalled (`Looking for cua-driver took longer than ...`): a folder on PATH, or one Python imports from, may be on a mount that isn't answering. See [When it can't work](#when-it-cant-work). |
| Computer use still isn't offered after the driver was added or a permission granted | The shim looks when it starts and when it connects. Restart it (`launchctl kickstart -k gui/$(id -u)/co.agpt.shim`, `systemctl --user restart autogpt-shim`, or Quit and start the Windows app again). |
| `DEPENDENCY_MISSING` | No cua-driver, or one of another release. Add computer use's packages to the install ("Turning it on" above). With `cua_driver_path` set, the shim runs the driver that setting names and no other: the packages don't change which one that is, so correct the setting, or take it out to use the packages' driver. |
| Windows look empty to the agent (`degraded: true`) on Linux | AT-SPI unreachable: the session bus isn't in the shim's environment, or the app doesn't expose accessibility. |
| Results arrive without screenshots | The per-minute screenshot budget is spent; the result says so. |
| `FEATURE_NOT_SUPPORTED` | The agent asked for a tool this computer doesn't offer, or an argument it never accepts, such as `check_permissions` with `prompt: true`. |
| `APPROVAL_REQUIRED` | The call reaches the disk, or starts a program out of sight, and you haven't approved it. |
