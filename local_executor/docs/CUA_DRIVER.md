# Computer use through cua-driver

Computer use runs on [cua-driver](https://github.com/trycua/cua) (MIT), a
background GUI driver for macOS, Windows and Linux. The shim starts it, keeps
it to a reviewed set of tools, and relays those tools to the platform as they
are. The platform's agent then works the way cua-driver is built to be
driven: it picks a window, reads its accessibility tree, acts on elements by
token without taking focus, and checks the result, falling back to pixels or
foreground input only when it has to.

This replaced the shim's own backends (pyautogui, mss, pyobjc, pywin32),
which drove the whole screen by coordinates with foreground input and needed
a screenshot for every step.

[PROTOCOL.md](PROTOCOL.md#computer-use) has the wire messages and
[COMPUTER_USE.md](COMPUTER_USE.md) has setup and behavior per OS.

## How the driver runs

One `cua-driver mcp` process serves every session of a shim process. It
starts the first time it's needed, which is the first HELLO when computer
use is on, and stops with the shim. If it stops, the next call starts it
again, up to three starts in five minutes; after that, calls fail with the
driver's last error until the five minutes are up.

The shim speaks MCP to it over stdin and stdout
(`autogpt_local_executor/computer_use/mcp_client.py`): initialize, list
tools and call tools, one call at a time. cua-driver 0.38 runs one request
at a time and drops MCP's cancel notice, so a call can't be cancelled while
it runs: when one runs past its deadline, or its caller is cancelled, the
shim stops the driver to end it (that restart doesn't count toward the
three).

**Which binary.** `cua_driver_path` from the config, when it's set. If no
file is there, the shim doesn't fall back to another driver: with computer
use on, it doesn't start, as when no driver is installed. Without
`cua_driver_path`, the one in the `cua-driver` wheel the `computer-use` extra
installs (`cua-driver==0.38.0`), else `cua-driver` on PATH. It must be the
minor version this document reviews
(`REVIEWED_DRIVER_VERSION`); the shim refuses another, which could add tools
or arguments nobody has looked at.

**Which runtime.** The driver process the shim starts always owns the
runtime (`HELLO.computer_use_driver.runtime` is `direct`): it runs
`cua-driver mcp --direct` on every OS. Without `--direct`, cua-driver's
default on macOS relays to CuaDriver.app's service, and on Windows and Linux
it relays to a `cua-driver serve` daemon once the person has let the
driver's Computer History preview in (a preference file the driver reads at
start). The shim doesn't use that service:

- It is installed and updated by the person, not pinned with the shim, so it
  can be another release than the one this catalog was reviewed against,
  and the relay can't tell: the version it reports is the relay's own.
- It is shared with the person's other cua-driver clients, and runs with
  whatever permission mode and policy it was started with. The calls a
  script makes inside it wouldn't be bound by the shim's policy, and its
  telemetry follows its own setting.

So on macOS the Accessibility and Screen Recording grants belong to the app
that runs the shim (the terminal it was started from, or the Python that
runs the autostart service), as they did before cua-driver: the driver runs
as the shim's child and leaves prompting to its host. `autogpt-shim doctor`
requests them. The agent cursor overlay needs CuaDriver.app's AppKit host,
so it shows on Windows and Linux but not on macOS.

**Environment.** The driver gets the shim's environment (it and the apps it
launches need `DISPLAY`, the session bus and the rest), with these changes:

- The shim's own settings (`AUTOGPT_SHIM_*`, among them
  `AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE`) are dropped: nothing the driver starts
  needs them, and an app it launches would inherit them. That keeps them
  out of a terminal's `env`, not out of reach: any program running as the
  user can read the shim's own environment.
- Of cua's own settings (`CUA*`), only those cua's SDK hands a driver it
  embeds pass, but for the driver's home: `CUA_LOG`, the accessibility and
  Wayland switches (`CUA_DRIVER_RS_ENABLE_WAYLAND`,
  `CUA_DRIVER_RS_DISABLE_A11Y_ADVERTISE`, `CUA_DRIVER_RS_A11Y_ADVERTISE_MODE`)
  and the pacing knobs (`CUA_DRIVER_WINDOW_CHANGE_TIMEOUT_MS`,
  `CUA_DRIVER_WINDOW_CHANGE_POLL_MS`, `CUA_DRIVER_KEY_GAP_MS`,
  `CUA_DRIVER_BATCH_PACING`), plus an administrator's managed policy
  (`CUA_DRIVER_MANAGED_POLICY_FILE`), which can only narrow what the driver
  allows. The rest are dropped: among them are switches that turn a browser
  sandbox or the key-focus guard off, an HTTP MCP port,
  `CUA_DRIVER_DANGEROUSLY_BYPASS_APPROVALS`, and capability manifests and
  session policies with their approvals (approving one is the launcher's
  decision, and this launcher doesn't make it). So are the settings that
  say where a driver keeps what it owns: a value the person set is for a
  cua-driver of their own, and the shim sets these itself.
- `CUA_DRIVER_RS_HOME`, `CUA_DRIVER_TELEMETRY_HOME`,
  `CUA_DRIVER_BROWSER_PROFILE_ROOT` and `CUA_DRIVER_CURSOR_THEME_DIR`: a
  folder of the shim's own for what the driver keeps
  ([A cua-driver the person installed themselves](#a-cua-driver-the-person-installed-themselves)).
- `CUA_DRIVER_PERMISSION_MODE=standard`, and `CUA_DRIVER_DISABLE_UNRESTRICTED=1`
  so nothing can switch it to `unrestricted`.
- `CUA_DRIVER_POLICY_FILE`: the shim's tool policy (below), in a private
  temporary directory that lives as long as the driver.
- `DO_NOT_TRACK=1`, `CUA_DRIVER_RS_TELEMETRY_ENABLED=false` and
  `CUA_DRIVER_RS_UPDATE_CHECK=false`. cua-driver sends content-free product
  telemetry by default; the shim's driver sends none and never checks for
  updates.

**Working folder.** On Linux the driver starts in the person's home
folder, with `PWD` to match, however the shim was started: by the systemd
user service, or by `autogpt-shim start` in a terminal, whatever folder
that terminal was in. The apps cua-driver starts on Linux inherit its
folder, so a terminal opens in the home folder and a save dialog starts
there, as they do from the desktop's own launcher. The home folder is
`HOME`, or without one the account's own in the user database. Where it
can't be used (neither names one, or what is named isn't an absolute path
to a folder the shim can enter), the driver starts in the shim's own
folder instead, and the shim's log says so. So it does when looking at the
home folder takes more than 2 seconds (a home on a mount that isn't
answering): the look goes on in its worker thread, one look at a time, and
the driver's next start waits for that look again. On macOS and Windows
the driver starts in the shim's own folder. A relative path in an approved
argument is read from the driver's working folder, so give absolute paths.

cua-driver on Linux looks a `launch_app` `name` up in its working folder as
a last resort, and opens what it finds with `xdg-open`, so there the shim
sends it no name to look up: a launch by name goes as the matched app's own
command ([Residual risk](#residual-risk)).

## A cua-driver the person installed themselves

A person may have cua-driver on the computer already, for other tools. The
shim's driver leaves that install alone. It is a process of the shim's own,
run from the pinned binary unless `cua_driver_path` names another. It owns
its runtime and never talks to that install's daemon or CuaDriver.app
([How the driver runs](#how-the-driver-runs)). It never updates itself or
anything else, and sends no telemetry. And it keeps what it keeps in a
folder of the shim's.

**The shim's own.** cua-driver 0.38 takes four settings for where it keeps
its state. The shim sets each (`driver_state_settings` in
`computer_use/driver.py`) to a place in `cua-driver/` inside the shim's own
folder, `~/.autogpt-local-executor` (`%USERPROFILE%\.autogpt-local-executor`
on Windows). That folder is no part of an install, so the driver's outlives
a reinstall and an update of the shim. `AUTOGPT_SHIM_FALLBACK_DIR` moves
the shim's folder and the driver's with it; the driver's has no setting of
its own.

| Setting, and its place in `cua-driver/` | What cua-driver keeps there | Where a person's own cua-driver keeps it |
|---|---|---|
| `CUA_DRIVER_RS_HOME`: the folder itself | The Computer History store, whose `computer-history/admission.json` every `mcp` start reads; `extensions/`; `release-channel`; `skills/` | `~/.cua-driver`, and for the store `~/Library/Application Support/cua-driver` (macOS), `%LOCALAPPDATA%\cua-driver` (Windows), `~/.local/state/cua-driver` or `$XDG_STATE_HOME/cua-driver` (Linux) |
| `CUA_DRIVER_TELEMETRY_HOME`: the folder itself | The telemetry identity (`.telemetry_id`), its lock files, and the markers of what was reported | `~/.cua-driver` |
| `CUA_DRIVER_BROWSER_PROFILE_ROOT`: `browser-profiles/` | The profiles of the browsers the driver launches (`browser_prepare`) | `~/Library/Application Support/CuaDriver/BrowserProfiles`, `%LOCALAPPDATA%\CuaDriver\BrowserProfiles`, `~/.local/state/cua-driver/browser-profiles` |
| `CUA_DRIVER_CURSOR_THEME_DIR`: `cursor-themes/` | Installed cursor themes. The shim's driver uses the one built into it, and the tools that pick another aren't offered | `~/Library/Application Support/Cua Driver/cursor-themes`, `%LOCALAPPDATA%\Cua Driver\cursor-themes`, `~/.local/share/cua-driver/cursor-themes` |

With telemetry and the update check off, the driver writes nothing to its
folder until `browser_prepare` makes a profile, so the folder is not there
before that.

Without these settings a driver uses the person's places. Every start
reads their Computer History preference. A browser profile it makes by
name is one their own driver opens as well. And where a folder from before
cua-driver 0.2.16 is still on the computer (`~/.cua-driver-rs`), the
driver's `doctor` moves that install's telemetry identity and its install
marker into `~/.cua-driver`, under a lock file it makes there
(`.telemetry_identity.lock`), with telemetry off as well: `doctor` reports
whether there is an identity, and looking for one runs that move.

Two more settings name a home, and the shim neither sets them nor passes
them on. `CUA_HOME` is the home of cua's other programs. The driver reads
one file there, `config.toml`, for a telemetry switch those programs share,
and only when no environment variable has decided; `DO_NOT_TRACK=1` has.
`CUA_DRIVER_HOME` says where the driver's own install is, which it asks
only when Computer History is let in, and the shim's driver never lets it
in.

**What it still reaches of a person's install.** cua-driver 0.38 builds
these paths from the home folder (`HOME`, on Windows `USERPROFILE`), with no
setting to move them. The first two it only reads. The last it changes:

- `~/.cua-driver/config.json`, read at every start of the driver and never
  written. So a setting the person made there for their own driver applies
  to the shim's too: `max_image_dimension` (how large a screenshot may be),
  `capture_mode` (Windows and Linux), `cursor.motion.*` and `cursor.badges`
  (the agent cursor), and `disable_run_script` or the older
  `experimental_script`, which take `run_script` out of the tool list. Its
  `telemetry_enabled` and `update_check_enabled` are not read: the
  environment decides both first. Nothing the shim offers writes the file
  (`set_config` and the cursor tools are not offered).
- `~/.cua-driver` and `~/.cua-driver/packages/releases`: cua-driver's
  `doctor`, which `autogpt-shim doctor` runs on Windows and Linux, looks
  whether the first is there and counts the folders in the second. The
  shim's doctor doesn't print that probe.
- On Linux with `CUA_DRIVER_RS_ENABLE_WAYLAND=1`: the token the desktop's
  portal gave for input, `~/.config/cua-driver/libei-persistent.token` (or
  under `$XDG_CONFIG_HOME`). The driver reads it when input first starts,
  and writes the token the portal answers with in its place. A cua-driver
  of the person's own that runs in that mode shares the file, and with it
  the consent they gave.

The shim does not give the driver another home folder to get around these.
The driver and the apps it launches inherit its environment, and they go by
the home folder for what is the person's to use: the installed apps, a `~`
in an approved path, the folder a save dialog opens in.

**What the shim leaves out so as not to reach it.** On macOS,
cua-driver's `doctor` also cleans up after an updater that cua-driver
installs once set up: where
`~/Library/LaunchAgents/com.trycua.cua_driver_updater.plist` is there it
unloads and deletes it, and it deletes `/usr/local/bin/cua-driver-update`
where it may. That may be the updater of a cua-driver the person installed
themselves, and no setting turns the clean-up off. So on macOS
`autogpt-shim doctor` does not run cua-driver's `doctor`: it asks the
driver its version (`--version`, which changes nothing), and its own
checks give the screen and the permissions. What is not reported there as
a result: the other copies of CuaDriver.app that macOS knows of, and the
permission rows macOS holds under the driver's name.

**What would end it.** In cua-driver, one setting for the driver's home
that every reader goes by. `CUA_DRIVER_RS_HOME` moves the history store,
the extensions, the release channel and the skills. `config.json` is found
by five functions of its own (`cursor-overlay`'s `default_config_path`,
`pip-preview`'s, `script_tool::disabled_by`, `version_check`'s
`read_config_flag` and macOS's `config_file_path`), and `doctor`'s home
probe, the update check's cache and the Wayland token each by another. And
`doctor`'s removal of the old updater behind its `--fix`, as its other
repair is: with that, the shim's doctor can run it on macOS again. With a
release that has both, set the one setting and take this list out.

**How it is held.** `scripts/check_standalone.py` runs the real driver in
every build, on all five targets. In a home folder that holds a
cua-driver's `~/.cua-driver`, and in another with an older
`~/.cua-driver-rs` beside it, it starts the driver as the daemon does and
runs `autogpt-shim doctor` with computer use on. The person's folders must
come out as they went in, in their names, bytes and times, and nothing
named for cua may be made under the home folder outside the shim's own. A
read leaves no mark for the check to see: the list above is from
cua-driver's source at `cua-driver-rs-v0.38.0`.

## What the platform gets

`COMPUTER_TOOLS_REQUEST` returns the driver's own instructions with the
shim's notes for this machine appended, and the offered tools with the
driver's descriptions, input schemas and annotations. `COMPUTER_TOOL_CALL`
relays one call and returns what the driver said, its refusals and failed
actions included, as `COMPUTER_TOOL_RESULT`. The platform should give the
model the instructions and let it call the tools by name; it should not
translate them into another action vocabulary.

## The catalog

`autogpt_local_executor/computer_use/catalog.py` lists what is offered,
reviewed against cua-driver 0.38.0:

| Group | Tools | Notes |
|---|---|---|
| Observe | `list_apps`, `list_windows`, `get_window_state`, `get_desktop_state`, `zoom`, `verify_state`, `get_screen_size`, `get_cursor_position`, `check_permissions`, `get_guide` | Read-only. `check_permissions` only reports. |
| Act | `launch_app`, `click`, `double_click`, `right_click`, `type_text`, `press_key`, `hotkey`, `scroll`, `drag`, `set_value`, `invoke_menu`, `set_window_frame`, `bring_to_front`, `move_cursor`, `mouse_button_down`, `mouse_button_up`, `mouse_drag`, `run_steps`, `run_script` | `run_steps` batches input; `run_script` runs sandboxed JavaScript whose only API is the driver's, and every script needs approval (below). On macOS a `click` that saves a screenshot (`debug_image_out`) needs approval too. |
| Browser | `get_browser_state`, `browser_prepare`, `browser_navigate`, `browser_click`, `browser_type`, `browser_select`, `browser_pointer`, `browser_dialog`, `browser_set_input_files` | Typed control of Chromium pages. In `standard` mode, without a grant, which the shim never gives, the driver reaches only a browser it launched with its own profile, never the person's signed-in one. `browser_set_input_files` hands files from the disk to a page, so every call needs approval (below). |
| Clipboard | `clipboard_read`, `clipboard_write` | Only with `--enable-clipboard`; see [Clipboard](#clipboard). |

Not offered:

| Tool | Why |
|---|---|
| `get_config`, `set_config`, `check_for_update`, `install_extension`, `install_ffmpeg` | The driver's configuration and installation belong to the person at the machine. |
| `start_session`, `end_session`, `get_session`, `get_session_state`, `list_sessions`, `escalate_session` | The shim owns sessions: it sets one label per shim session. |
| `set_agent_cursor_enabled`, `set_agent_cursor_motion`, `set_agent_cursor_theme`, `get_agent_cursor_state` | On Windows and Linux the cursor overlay shows the person where the agent is working; the agent may not hide or restyle it. macOS has no overlay ([How the driver runs](#how-the-driver-runs)). |
| `start_recording`, `stop_recording`, `get_recording_state`, `replay_trajectory` | Write and read trajectories on disk. |
| `kill_app` | Ends processes. |
| `browser_download` | Writes downloads to the disk, and needs cua-driver's own host approval, which the shim doesn't relay yet. |
| `page` | Runs arbitrary JavaScript in pages (cua-driver allows it only in `unrestricted` mode anyway). |
| `parse_visual_regions` | Needs the `cua-perception` extension, which is AGPL. Never install it with the shim. |
| `parallel_mouse_drag`, `get_accessibility_tree`, `health_report` | Not needed: `drag` and `get_window_state` cover them, and `autogpt-shim doctor` reports health. |
| `debug_window_info` (Windows only) | A diagnostic for cua-driver's developers: `list_windows` and `get_window_state` cover what the agent needs. |

## Enforcement

Two layers, so neither is the only one.

**The driver.** The policy file allows exactly the offered tools
(`allow.tools`). cua-driver then lists only those, and refuses any other
call, including a call that `run_steps` or `run_script` makes inside the
driver, where the shim can't look. Those are narrower still: a `run_steps`
step can only be one of ten input tools, and a script can only reach
sixteen tools; all of them are in the catalog, which
`tests/test_cua_driver_contract.py` checks against the real driver.

**The shim** (`handlers.ComputerUseHandler`):

- Only an offered tool is relayed (`FEATURE_NOT_SUPPORTED` otherwise).
- Arguments that reach the disk need approval, call by call:
  `screenshot_out_file` on `get_window_state` and `get_desktop_state`
  (writes the screenshot to a file), `debug_image_out` on macOS `click`
  (writes a screenshot to a file before it clicks), `file_path` and
  `image_path` on `clipboard_write` (puts a file from anywhere on disk on
  the clipboard),
  `files` on `browser_set_input_files` (hands files to a page), and
  `script` on `run_script`, so every script: its calls run inside the
  driver, where the shim can't check them, and one can save a screenshot to
  a file or start any program. So do `launch_app`'s `launch_path`, `path`,
  `additional_arguments`, `urls` and `webkit_inspector_port`, which start a
  program out of sight (see Residual risk); `name`, `bundle_id` and `aumid`
  must name an app. The tool list names them in each tool's `approval_arguments`. The platform
  asks the person on an approval card that shows the path, and only then
  sends the call with the argument in `approved_arguments`; a chat that runs
  Unsupervised sends it without asking, and so does a standing rule the
  person set on an earlier card ("from now on"), for later calls of that
  kind whatever path they name. The shim, which can't tell these apart,
  trusts the field. Without it the shim answers
  `APPROVAL_REQUIRED` and nothing reaches the driver. A
  `run_steps` step may not use one at all, whatever tool it names (the
  driver runs a `press` with a target, and a `triple_click`, as a click),
  and neither may the `observe` that ends a batch, which the driver runs as
  a `get_window_state` call. Nor may a step be a `launch_app`, whose name
  the shim looks up among the installed apps only when it's called on its
  own; cua-driver 0.38 batches no launch anyway. A batch the shim can't
  look inside is refused: `steps` that isn't a list, or a step that isn't
  an object.
- An address for the driver's browser has to be a web address.
  `browser_navigate`'s `url` must start with `http://` or `https://`, in
  any letter case, or be exactly `about:blank`, and hold no space and no
  control or other invisible character anywhere (a browser strips those
  from an address's ends and drops tabs and newlines inside it, so the
  shim refuses them, and doesn't trim). Anything else is refused with
  `FEATURE_NOT_SUPPORTED` before the call waits for the computer, and
  recorded: a `file:` address, which the browser would load from outside
  the shared folders for `get_browser_state` to read back; `view-source:`,
  `javascript:`, `data:`, `blob:` and `ftp:`; the browser's own pages
  (`chrome:`, `edge:`, and every `about:` page but `about:blank`); and an
  address with no scheme. A `run_steps` step is held to the same rule,
  whatever tool it names. The refusal names the way to open a file or
  another kind of link: `launch_app`'s `urls`, which asks the person.
  cua-driver 0.38 has a check of its own, which takes `http://`,
  `https://` and any `about:` address; the shim's doesn't rely on it, and
  `about:` there includes the browser's own pages (`about:version`).
- `prompt: true` on `check_permissions` is refused: permission prompts are
  raised by the person, with `autogpt-shim doctor`.
- `session` is set to the shim session's label on every call that takes it,
  overriding the caller's.
- The clipboard rules, the screenshot budget and the frame limit below.
- One call at a time per machine, and one deadline per call (120 s unless
  the platform asks for 1-600 s), counted from when the shim receives it, so
  the wait for its turn counts, and so does the wait for the driver to start.
  A call still waiting at its deadline never reaches the driver (`started:
  false`); a start it waited for goes on for the calls after it, since
  stopping one part way would count toward the three restarts. Past the deadline of a running
  call, the shim stops the driver (`started: true`), and the next call
  starts a new one; its sessions, element tokens and launched browsers'
  pages start over too.
- An audit record, best effort, for every call the computer-use handler
  takes, refused ones too: a call goes ahead if its record can't be
  written, and a call refused before the handler (computer use off on this
  machine, or not granted to the session) gets no record. An approved
  call's record names the approved arguments and keeps their paths whole.

**Why a policy and not a capability manifest.** cua-driver's capability
manifest is its strongest control, but it makes every window, app, display
and file path a declared resource: with a manifest loaded, observing or
acting on anything undeclared is refused, in `standard` mode too. That suits
a task whose apps are known in advance. Computer use here is open-ended, so
the manifest would have to declare everything, or the shim would need a
per-app consent step it doesn't have. The policy limits which tools exist
without limiting where they act. A per-app grant on top, written into a
manifest, is the natural next step.

## Residual risk

Computer use acts with the person's own rights through their GUI. An agent
that can type can open a terminal. The shim doesn't claim otherwise: the
capability is off until the person turns it on, the platform must grant it
to each session, the calls it takes are audited (best effort, see Audit),
and on Windows and Linux the agent cursor shows where the agent works. On
macOS it doesn't (the overlay needs CuaDriver.app's AppKit host; see
[How the driver runs](#how-the-driver-runs)), so only what the agent does
on screen shows it working. The approval arguments keep disk access out of
side channels the person can't see: each one waits for the person to
approve it, unless the chat runs Unsupervised or a standing rule the person
set on an earlier card ("from now on") approves later calls of that kind,
whatever their arguments (see Enforcement). They are not a sandbox around
the GUI.

Known gaps:

- A `run_script` script can pass `screenshot_out_file` to
  `get_window_state` inside the driver, writing a PNG where the script says
  (on macOS `click`'s `debug_image_out` too), and can call `launch_app`
  there, where none of the shim's launch checks apply: its `launch_path`
  and `urls` start any program and open any file, and on Linux its `name`
  is run as a command line, or, when it matches no installed app, opened
  with `xdg-open` if a file of that name is in the driver's working folder,
  the person's home folder. A script can also call `browser_navigate`
  there, where the shim doesn't see the address: the driver's own rule
  applies (`http://`, `https://` and any `about:` address, so not a
  file's). The one thing the shim checks for a script is that the call
  was approved.
  cua-driver 0.38's policy can allow a tool but can't forbid one of its
  arguments, and the shim can't see into scripts, so every script needs
  approval instead: a card that shows it, unless the chat runs Unsupervised
  or a standing rule set on an earlier `run_script` card approves later
  scripts, whatever they hold, unasked. A policy rule that forbids an
  argument belongs upstream; with one that kept scripts from those
  arguments and from `launch_app`, scripts could run unasked safely.
- `launch_app` can start any program with any arguments: `launch_path` (on
  Linux the `Exec=` line of a `.desktop` file, run split at spaces), a
  Windows `path`, and `additional_arguments`, where a Chromium flag such as
  `--renderer-cmd-prefix` runs a command. `urls` open in whatever handles
  them, a web page in the person's own signed-in browser. The driver starts
  all of these in the background, with no window of their own, so unlike a
  terminal the agent types into, nobody sees them: each is an approval
  argument. On Linux the driver also runs `name` as a command line before
  it looks for an app of that name, and a `name` no installed app matches
  it then hands to `xdg-open` if a file or folder of that name is in its
  working folder, the person's home folder (`.bash_history` would open in
  an editor, for a screenshot to read, past the path jail and the approval
  `urls` needs). So on Linux the shim sends the driver no name to act on:
  - It refuses a `name` whose first word is a program, a program's own
    name included (`reboot`; an app goes by the name `list_apps` shows,
    such as `Firefox`).
  - For any other, where the driver would act on the `name` (no `urls`, no
    `launch_path`), it lists the installed apps and finds the one the name
    matches, as the driver itself matches it: the first, by display name,
    whose display name, desktop-file id or launcher's program is the name,
    ignoring ASCII case, else the only one whose display name contains it.
  - It sends the driver that app's own launch command as `launch_path`,
    with its program as an absolute path (the path the command gives, or
    the one a bare name has on `PATH`), and leaves the `name` out: beside a
    `launch_path`, cua-driver 0.38 only looks at a `name` for a
    remote-debugging flag. The words of the command from the first that
    holds `://` on go as `additional_arguments`, ahead of any the person
    approved.
  - If the program doesn't start when the driver runs it (it is gone, or
    is a script whose interpreter is), the string the driver was sent
    matches no installed app (the shim checks that none is called by it),
    holds no `://` and names no existing path, so the driver fails the call
    and opens nothing. A command that is a program alone would be that
    program's own path, which the driver hands to `xdg-open` when the file
    is there and yet doesn't start (a script whose interpreter is gone, or
    one with no `#!` line, which the driver doesn't run through a shell):
    the launcher would open in an editor. So the shim sends such a command
    with a space after it. The driver splits a command at whitespace, so it
    runs the same program, and it looks the string up as it is, where it
    names nothing; a contract test holds the pinned driver to that.
  - A name no app matches, or two do, is refused, and so is an app whose
    program the shim can't name by an absolute path for certain: no such
    program, a relative path, one found through a relative `PATH` entry, a
    path with a space in it. The model is told to pass the program as
    `launch_path`, which the person approves. The shim never sends the bare
    name instead.
  - The apps are listed, and the program looked up on `PATH` (in a worker
    thread, one lookup at a time for the machine), before the call takes
    the computer and inside its deadline; a launch refused there is
    answered without waiting for the computer.
  - The `launch_path` the shim fills in isn't one the call brought, so it
    needs no approval and is on record as neither argument nor approval:
    the audit record keeps the `name` the call asked for and adds
    `resolved_launch_path`, the command the shim has the driver run.

  Two things follow from the driver getting a command where it used to get
  a name. Its result names the command, not the app. And it looks for the
  new window by the command alone: where the launcher hands the request to
  another process (a wrapper, an instance already running), a window whose
  class matches the app's display name or id but not its command isn't
  found, and the call can come back unconfirmed
  (`launch_handoff_timeout`) or without its window, though the app
  started. On Windows
  the driver hands a `name` that matches no installed app, and a
  `bundle_id` that isn't an AUMID (`Package!App`), to ShellExecuteEx, which
  runs a program of that name from PATH (`logoff` would sign the person
  out), so the shim refuses such a `bundle_id`, and lets a `name` through
  only when an installed app, as `list_apps` lists it, would match it the
  way the driver matches: the exact name, ignoring case and a trailing
  `.exe`, or one that starts with it. There it lists the installed apps
  for each launch it checks, just before the launch, so an app removed
  since an earlier listing doesn't let its name through. An `aumid` the
  driver (0.38) activates as a packaged app whatever its text, with no look
  at the name or the installed apps; one that names no packaged app fails
  the call there, and isn't run as a program. The shim refuses an `aumid`
  that isn't an AUMID all the same, as it does a `bundle_id`, so that
  nothing rests on how the driver treats one. The name's check is left out
  only for a call that carries what the driver takes before a name and
  never falls back from: a `launch_path` or a `path`, which the person
  approves, or an AUMID as `aumid` or `bundle_id`. On every OS it refuses a `name`,
  `bundle_id` or `aumid` with a path, a URL scheme or a leading `-`. A plain launch, an app by its name or
  id, asks nothing, and a launched app can do whatever it does.
- `set_value` writes a field's value directly, without visible keystrokes.
  `type_text` does the same in the background through the accessibility
  API; the shim audits both.

## Clipboard

Off unless `--enable-clipboard`. Then `clipboard_write` takes exactly one
of `text`, `file_path` or `image_path`, the last two only once the call is
approved: by the person on its card, by a standing rule they set on an
earlier one, or in an Unsupervised chat (see Enforcement). `clipboard_read`
returns:

- by default, only text this shim wrote in the last 30 seconds, for any of
  its sessions: the clipboard is the computer's, so one record serves every
  chat on the machine. The shim keeps the hash of its last text write and
  compares it with what the driver reads, so the same text copied by the
  person matches too. Anything else is `CLIPBOARD_CONCEALED`
  (`writeback_only`, or `writeback_overwritten` if something replaced the
  shim's text, a file or image the shim put there included).
- with `--enable-clipboard-read-foreign`, whatever is there, except content a
  password manager marked private: macOS `org.nspasteboard.ConcealedType`,
  `TransientType` and `AutoGeneratedType`; Windows `CF_PRIVATE` formats and
  the `ExcludeClipboardContentFromMonitorProcessing` and
  `Clipboard Viewer Ignore` formats; Linux `x-kde-passwordManagerHint`
  (KeePassXC sets it too). cua-driver reads the clipboard without looking for
  these, so the shim checks the OS before the read
  (`computer_use/concealed.py`: AppKit, the Win32 API through ctypes, or
  `xclip`/`wl-paste`), checks the types the driver returned with the text,
  and checks the OS again after; a change counter that moved in between
  (macOS, Windows) refuses the read as `changed`. Linux keeps no such
  counter, and the driver reads the types and then the text, so a copy
  between the two would pass with another copy's types: there the shim
  reads through the driver a second time, and anything but the same text
  with no marker is refused as `changed`. A clipboard whose types can't be
  read counts as marked.

The text of a refused read never leaves the shim.

## Screenshots

Images come back inline, as the driver encoded them. At most
`max_screenshots_per_minute` (default 10) are sent a minute, across every
session on the machine; past that, results arrive without their images and
with a note saying so. The accessibility tree is the primary observation in
cua-driver's loop, so this budget rarely binds. A result that would exceed
the WebSocket frame limit loses its images first, then its structured
content, with a note either way.

## Audit

Every `COMPUTER_TOOL_CALL` the computer-use handler takes writes a
`COMPUTER_TOOL_CALL` record, best effort: a failed write doesn't stop the
call, and a call refused before the handler (computer use off, or not
granted to the session) has none. The record holds the tool, for a Linux
launch by name the command the shim has the driver run in the name's place
(`resolved_launch_path`),
the arguments with typed, set and scripted text (`text`, `value`, `script`,
`prompt_text`, a single character pressed with `press_key`, and the character
of a `hotkey` chord that types one: one that only holds Shift, or on macOS
also Option, or on Windows Ctrl with Alt, which Windows reads as AltGr. Only
names the driver holds as modifiers count, matched lowercased but not
trimmed as it matches them, so `[" shift ", "a"]` and `["capslock", "a"]`
hold none and type their character; a chord written as one string,
`press_key` key `shift+a` or `hotkey` keys `shift+a`, which the driver
splits at `+`, is redacted the same way)
replaced by its length and other long strings cut short, the
outcome, whether the driver reported an error, how many images were sent or
withheld, and the duration. A call cancelled by revocation is recorded as
`CANCELLED`: the shim stopped the driver to end it, but an action it
already made stays made. See [AUDIT_LOG.md](AUDIT_LOG.md).

## Permissions and preflight

Computer use is on unless a person turned it off, so the daemon checks
before it connects that a usable cua-driver is installed. If not, it
connects without computer use, for files and commands, and says why: in
its log (`Going on without computer use, for files and commands: ...`, with
how to add the driver), and in its state on this computer, which
`autogpt-shim status` and the tray program show
([COMPUTER_USE.md](COMPUTER_USE.md#when-it-cant-work)). It used to exit 78
for good there, when only a computer that had asked for computer use got
that far; now that would keep every computer without a driver from
connecting at all. Once the driver is installed, restart the service
(`launchctl kickstart -k gui/$(id -u)/co.agpt.shim`, or
`systemctl --user restart autogpt-shim`): the daemon also looks again each
time it connects. The look for the driver gets 5
seconds (a chat's session, 2): a folder on PATH, or one Python imports from,
on a mount that isn't answering holds it, and the shim wouldn't connect at
all, file and shell work included. Past that the session connects without
the rest of this check, and the look goes on for HELLO, which offers
computer use only once the look finds the driver, and on macOS only once a
session's check of the grants below has passed (the next chat's, say, or the
next start's). A restart of the driver looks for it afresh, so one that was
upgraded or moved is found, and waits for that look 5 seconds too: past
that the request that needed the driver fails, nothing is started, and the
next request waits for the same look. However many callers there are, the
look is one, in a thread the shim's stop doesn't wait for. An answer that
comes after a caller stopped waiting is kept for a minute, for the callers
of that minute: HELLO and the checks take it as it is, and the first start
uses it up, so the start after it looks afresh again. Without that, a look
that took longer than 5 seconds every time (a slow share among those
folders, not a dead one) never started a driver that was there: each
request gave up on its own look and the next began another.

On macOS the check before connecting then starts the driver, where one of
another release is said the same way, and asks
`check_permissions` for Accessibility and Screen Recording without
prompting; if either is missing, or the driver doesn't answer, the daemon
connects without computer use and says which, as above, and HELLO leaves
computer use out until a check has passed. Each chat's session checks
again when it starts,
through the same driver. The platform gives a new chat's session a few
seconds to connect, so the check, its run as well as its start, ends
within two of them: if another chat's call holds the driver that long, or
the driver takes the check and doesn't answer, the new session goes ahead
unchecked, without waiting for a driver that overran the check to be
stopped. The grants are the app's, checked when the shim started, and a
busy driver is a working one.
Its HELLO waits as briefly for the screen size, the call's run as well as
its start, and leaves it out instead, without waiting for a driver that
overran the call to be stopped (the stop keeps the driver's turn, so no
call starts another driver until the old one is gone),
and as briefly for a driver that is starting again (after another chat's
call overran, say), and then lists the tools the driver offered when it
last ran, which its next start offers again.

The connection never waits long for the driver. The platform closes a
connection whose HELLO hasn't come in ten seconds, and a computer's files
and commands wait for that connection, so everything HELLO waits for is
inside one deadline of seven seconds from when it begins. The first five
are for the look for the driver, the read of the desktop's display (a
Linux service that started before the desktop) and the driver's start,
together; the screen's size, asked of a driver that has started, has what
is left to seven. Each of these is given what is left, and none a time of
its own on top, and none is handed to the worker threads that file and
audit work share, where it would wait behind them. A driver that has
never started and isn't up by then (its
first start, on a slow disk or behind a virus scan) is left out of that
HELLO, which goes with files and commands. The start goes on by itself;
once it is done and nothing is under way, the shim closes the connection
to say HELLO again, and that HELLO offers computer use. The same for a
look that is still under way when HELLO has to go (a folder on `PATH` on
a slow mount): once it has found the driver, the driver is started, and
HELLO is said again. One watch does this, from what HELLO left computer
use out for: while the reason is one that can change (the look, the
start, the desktop's display on a Linux service, a macOS permission),
it waits, asks again what is in the way, and waits for that, until
nothing is. A start that fails, or a look that finds no driver,
brings no new HELLO: the log and `status` say why, and the next
connection tries again. A `cua_driver_path` that can't be read (a folder
this account can't search) is a driver that isn't there, with what the
OS said of it in the log and in `doctor`: it never keeps the computer
from connecting. The machine's start
on macOS waits five seconds, likewise, for the driver to start and answer
for the grants before it connects; past that it connects without computer
use, the check goes on, and HELLO is said again once it has passed. A
start that gave up on the look before any check was made has the check
made once the driver is found. A check that finds a permission missing
brings no new HELLO, and the connection goes on watching: once a later
check finds it given (every chat's session checks as it starts), HELLO
is said again.
`autogpt-shim doctor` runs cua-driver's own
`doctor` (on Windows and Linux; on macOS it asks the driver its version
instead, see "A cua-driver the person installed themselves"), starts the
driver as the daemon
does, reads the screen size, and on macOS reports both grants and, when one
is missing, asks macOS to show its prompt for the shim's app (the driver
leaves prompting to its host).

## Updating the driver

1. Bump the pin in `pyproject.toml` and `REVIEWED_DRIVER_VERSION`.
2. Diff the new release's `tools/list` against the old: new tools stay off
   until reviewed; new arguments on offered tools need the same review as
   the approval arguments and refusals above, file paths especially, on
   every OS: macOS's `click.debug_image_out` was missed in a review of the
   Linux list. The contract tests fail on any tool the catalog doesn't
   name, offered or in `NOT_OFFERED_TOOLS`, and, on the OS they run on, on
   an offered tool's argument named for a path (a `path`, `file`, `dir` or
   `out` word) that isn't an approval argument, and on one named for an
   address (a `url`, `uri`, `href` or `link` word) that is neither an
   approval argument nor held to a web address
   (`catalog.WEB_ADDRESS_ARGUMENTS`).
3. Check the new release's script and batch allowlists, its policy format,
   and its permission modes. If its policy can forbid an argument, forbid
   `screenshot_out_file` and `debug_image_out` inside scripts, and, once
   scripts can't reach `launch_app` either, drop `run_script` from
   `APPROVAL_ARGUMENTS`.
4. Look for where the new release keeps its state. A new setting that names
   a folder goes in `DRIVER_STATE_SETTINGS`; a new path it builds from the
   home folder goes in the list under
   [A cua-driver the person installed themselves](#a-cua-driver-the-person-installed-themselves),
   or comes off it where a setting now moves it.
5. Run `tests/test_cua_driver_contract.py` on macOS, Windows and Linux; CI
   does.
6. Update this document's tables.
