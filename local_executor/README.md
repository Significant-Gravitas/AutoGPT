# ⚠️ EXPERIMENTAL — AutoGPT Local PC Executor

> **DANGER: experimental software that can read and write local files and,
> when explicitly enabled, execute unrestricted user-level shell commands on
> instruction from a cloud LLM.** Do not run on any machine you care about.
> Do not run as root. `--allowed-root` protects `FILE_*` operations only; it
> does not sandbox the shell.

> This package lives in the [AutoGPT repository](https://github.com/Significant-Gravitas/AutoGPT/tree/dev/local_executor),
> next to the platform it connects to. It was developed in
> `Significant-Gravitas/autogpt-local-executor` until then.

---

## What Is This?

A daemon you install on your local machine that connects it to the [AutoGPT hosted platform](https://platform.agpt.co) as an execution backend — instead of an E2B cloud sandbox.

Once connected, AutoGPT can:
- Read and write files on your filesystem (jailed to the folder selected for that chat)
- *(Optional, disabled by default)* Execute shell commands as your user
  (per-OS shell selection — bash/zsh/pwsh/cmd)
- *(Optional)* Operate apps on this computer through [cua-driver](https://github.com/trycua/cua): read windows, click, type, fill forms, in the background where it can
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
curl --proto '=https' --tlsv1.2 -fsSL '<your AutoGPT address>/local-pc/install.sh' | sh
```

Windows, in PowerShell:

```powershell
irm '<your AutoGPT address>/local-pc/install.ps1' | iex
```

The address is the one you open AutoGPT at. `--proto '=https' --tlsv1.2`
keeps curl from following a redirect to plain HTTP. For a deployment you
open at this computer's own address over HTTP (`http://localhost:3000`,
say), leave those two options out, as the card does: with them curl refuses
that address.

```bash
curl -fsSL 'http://localhost:3000/local-pc/install.sh' | sh
```

The script does three things:

1. It downloads [uv](https://docs.astral.sh/uv/) from uv's GitHub release
   into a folder of its own (`~/.local/share/autogpt-local-executor/uv/`, or
   `%LOCALAPPDATA%\autogpt-local-executor\uv\` on Windows) and checks the
   download against a SHA-256 the script carries. A uv you already have is
   neither used nor changed.
2. It has that uv install the shim on a Python 3.12 that uv downloads for
   it, never the system's Python. The revision it installs is the one your
   deployment pins, whose protocol that deployment speaks, with the packages
   it needs as the package index had them at a moment the script pins too.
3. It puts the folder that holds `autogpt-shim` on your PATH (`~/.local/bin`,
   or `%USERPROFILE%\.local\bin` on Windows), prints the command's full
   path, and says whether you need a new terminal.

Run the same command again to update. It replaces the install with the
revision the script pins that day.

### Options

Computer use needs a few more packages, which the default install leaves
out. To include them:

```bash
curl --proto '=https' --tlsv1.2 -fsSL '<your AutoGPT address>/local-pc/install.sh' | sh -s -- --computer-use
```

```powershell
$env:AUTOGPT_SHIM_INSTALL_COMPUTER_USE = '1'; irm '<your AutoGPT address>/local-pc/install.ps1' | iex
```

Both scripts read `AUTOGPT_SHIM_INSTALL_COMPUTER_USE` (`1` or `0`), and
`install.sh` takes `--computer-use` and `--no-computer-use` as well. An
install that has computer use keeps it when you update with the plain
command. [COMPUTER_USE.md](docs/COMPUTER_USE.md#turning-it-on) has the rest
of the setup.

`AUTOGPT_SHIM_INSTALL_SPEC` installs another build of the shim in place of
the pinned one. It has to say where the build comes from: the package's
name, then ` @ ` and an address or a folder, such as
`autogpt-local-executor @ file:///path/to/AutoGPT/local_executor` for a
checkout. A bare name or a version is refused. Either would be fetched from
PyPI, and until the package has a release there its name is anyone's to
register. Neither variable is a setting of the shim itself.

The package's other extras (`hardware`, `local-llm`) have no option of
their own. With the script, name the extra in `AUTOGPT_SHIM_INSTALL_SPEC`:
the script's `COMPANION_SPEC` line with the extra after the package's name,
as in `autogpt-local-executor[hardware] @ https://...`. An update keeps
computer use and no other extra, so name the others again each time you run
the script. With pipx, add the extra's packages with
`pipx inject autogpt-local-executor <package>`.

### With pipx

The manual way, for a computer the script has no build for, or if you would
rather manage the install yourself. It needs Python 3.11 or later,
[pipx](https://pipx.pypa.io/latest/how-to/install-pipx.html) and Git.
`<commit>` is the revision your deployment pins: the 40-character ID in the
`COMPANION_SPEC` line of `<your AutoGPT address>/local-pc/install.sh`.

```bash
pipx install "git+https://github.com/Significant-Gravitas/AutoGPT.git@<commit>#subdirectory=local_executor"
```

A shim of another revision may speak another protocol version than the
platform, and the two then refuse each other (close code 4426).

An earlier install from the package's former repository
(`pipx install "git+https://github.com/Significant-Gravitas/autogpt-local-executor.git@<revision>"`)
is of code that is no longer updated there. Remove it with
`pipx uninstall autogpt-local-executor` before you install again, either
way, so that `autogpt-shim` names one install.

### Removing it

`autogpt-shim uninstall` stops the autostart service and removes its entry,
if you set one up. Then remove the install. One the script made:

```bash
~/.local/share/autogpt-local-executor/uv/*/uv tool uninstall autogpt-local-executor
rm -rf ~/.local/share/autogpt-local-executor
```

```powershell
& (Get-Item "$env:LOCALAPPDATA\autogpt-local-executor\uv\*\uv.exe").FullName tool uninstall autogpt-local-executor
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\autogpt-local-executor"
```

(`$XDG_DATA_HOME` stands in for `~/.local/share` where it is set.) On
Windows that folder also holds the shim's logs, its audit log among them:
copy the `logs` folder out first if you want to keep it. The Python that uv
downloaded stays in uv's own folder, where a uv of yours may be using it
too. One made with pipx: `pipx uninstall autogpt-local-executor`.

### Running it

```bash
# One-time: sign in. With no --platform-url this is the hosted AutoGPT
# platform (see "Which platform" below).
autogpt-shim auth

# Keep the paired machine online. This opens an outbound control connection;
# the platform's new-chat flow lets you browse and select a folder per chat.
autogpt-shim start

# High-risk capabilities are explicit start-command opt-ins:
autogpt-shim start --enable-shell

# Compatibility only: connect directly to one pre-existing copilot session.
# In this legacy mode --allowed-root remains the one session's file jail.
autogpt-shim \
  --allowed-root ~/autogpt-workspace \
  start --session-id "<copilot-session-id>"

# --enable-recording is reserved for the design preview. The daemon currently
# refuses this flag with EX_CONFIG because capture + interpretation aren't yet
# safe to expose end to end.
```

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
`https://platform.agpt.co/auth`. Those are the two URLs the platform's setup
card passes as `--platform-url` and `--platform-oauth-url`, so the card's
commands and the bare ones above use the same sign-in.

For a platform you host yourself, give its backend as `--platform-url` (or
`platform_url` in the config file) to every command. Its sign-in pages are
taken to be at `<platform-url>/auth`; where the frontend is on another host,
give their base as `--platform-oauth-url` too. The hosted platform's sign-in
pages are only ever the default for the hosted backend.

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
