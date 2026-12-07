# Release Runbook

> How the Local PC executor (`autogpt-shim`) is released, and what to do
> when a release's build goes wrong.
>
> The executor has no releases of its own. Its downloads, which run on a
> computer with no Python, are attached to every platform release
> (`autogpt-platform-beta-v<version>`) by
> `.github/workflows/local-executor-release.yml`, built from
> `local_executor/` at that release's commit. The platform's install
> scripts take them from the newest release. (The package was developed
> in `Significant-Gravitas/autogpt-local-executor`; nothing is released
> from there.) The package is not published to PyPI.

---

## What a release holds

One archive for each OS and processor, the Windows app's three files, and
`autogpt-shim-SHA256SUMS` with the SHA-256 of all eight:

| File | For |
|---|---|
| `autogpt-shim-linux-x86_64.tar.gz` | Linux on Intel and AMD processors (glibc 2.28 or later: Debian 10, Ubuntu 18.10, RHEL 8) |
| `autogpt-shim-linux-aarch64.tar.gz` | Linux on ARM (the same) |
| `autogpt-shim-macos-arm64.tar.gz` | Macs with Apple silicon |
| `autogpt-shim-macos-x86_64.tar.gz` | Macs with Intel processors |
| `autogpt-shim-windows-x86_64.zip` | Windows |
| `AutoGPTLocalPC-win-x64-Setup.exe` | Windows: the file a person downloads and opens ([The Windows app](#the-windows-app)) |
| `AutoGPTLocalPC-<version>-win-x64-full.nupkg` | Windows: the package an installed app updates itself from |
| `releases.win-x64.json` | Windows: the feed, which names that package, its size and its SHA-256 |
| `autogpt-shim-SHA256SUMS` | The SHA-256 of each file above, as `sha256sum` writes them |

The names are the same in every release, with no version in them (but the
package's, which only the feed points to), so the newest release's files
are always at
`https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/<file>`,
and a named release's at `.../releases/download/<tag>/<file>`. A platform
release has other things on its page, which is why each archive's name
begins with `autogpt-shim-` and each of the app's with its ID,
`AutoGPTLocalPC`, or names its channel, `win-x64`.

Each archive holds one folder, `autogpt-shim/`: the program
(`autogpt-shim`, `autogpt-shim.exe` on Windows), an `_internal` folder
with the packages it needs, a Python to run them and cua-driver, which
computer use runs, and the licences of everything inside. A download is
33 to 43 MB, about half of it the driver.

A release's build records the release's tag, and says it after its
version:

```console
$ autogpt-shim --version
autogpt-shim 0.0.1.dev0 (autogpt-platform-beta-v0.12.2)
```

`pyproject.toml`'s version does not move with the weekly release, so the
tag is what tells one release's build from the next. `autogpt-shim doctor`
gives the same in its first line. The tag is for people to read: it is not
sent to the platform, and no check compares it. A build that is for no
release (CI's, or one you make yourself) says its version alone.

The driver is the one the package's `computer-use` extra pins
(`packaging/standalone/driver.in`), and only its programs: they go in as
their maker built and signed them. Computer use is on for a connected
computer unless a person turns it off ([COMPUTER_USE.md](COMPUTER_USE.md)). On Linux the
driver needs more than the shim does: glibc 2.31 or later (Debian 11,
Ubuntu 20.04, RHEL 9) and the X11 libraries a desktop has. On an older
system the shim's file and command work runs, without computer use.

What is not inside:

- **A publisher's signature of ours.** The macOS builds are signed ad hoc, which
  Apple silicon needs to run a program at all, and the Windows build is
  not signed. A file fetched by a script (`curl`, PowerShell) runs as it
  is. One downloaded with a browser is held back by macOS Gatekeeper and
  Windows SmartScreen until the builds are signed
  ([Signing](#signing-not-set-up-yet) below).

The Windows download also holds the tray program, `autogpt-tray.exe`: a
windowed program, where `autogpt-shim.exe` is a console one, in the same
folder and on the same Python. The check below starts it on the build
machine, reads what it shows, and has it quit, and fails if a console
window appears meanwhile. Whether its icon and menu look right is for a
person at a Windows desktop to see: no build machine has one.

`scripts/build_standalone.py` makes a build and
`scripts/check_standalone.py` proves one
([Building a download yourself](#building-a-download-yourself)). Every
pull request that changes the companion builds all five and runs each
(`.github/workflows/local-executor-ci.yml`, the `standalone` jobs), so a
release builds nothing that wasn't already built and run.

---

## Before a release reaches a deployment

The downloads are no use on a deployment whose database lacks the
executor's sign-in app: `autogpt-shim auth` is refused there. Before the
first platform release that carries the downloads goes to a deployment, and
after anything that changes the app's definition
(`backend/api/features/local_executor/oauth_app.py`), an administrator opens
**Admin › OAuth Apps** on that deployment and checks that the **Local PC
sign-in** card says **Ready**. If it says **Not registered**, its button
registers the app, owned by the account that presses it: use one that will
stay. See
[OAUTH_FLOW.md → Operator setup](OAUTH_FLOW.md#operator-setup-per-environment).

## What happens at a release

Nothing has to be done for the executor. Publishing a platform release
starts `local-executor-release.yml`, which runs four kinds of job, one
after the other:

- `check the release` — goes on only for a platform release, one whose
  tag starts with `autogpt-platform-`. This repository publishes other
  releases too (the rolling `preview-seed-fixture`); for those every job
  is skipped, which is not a failure. A platform release's tag must also
  end in `v<major>.<minor>.<patch>`: the Windows app takes that number
  for its version, and a tag that gives none stops the run here, with a
  message that says so, before anything is built.
- `build` — builds each download from what
  `packaging/standalone/requirements.txt` and `driver.txt` pin by hash,
  with the release's tag recorded in it, runs it (the Linux ones also in
  container images with no Python), and gives its SHA-256.
- `attach the downloads to the release` — holds the files to the hashes
  the build jobs gave, then attaches the five archives with Setup and the
  package, then the feed, and last `autogpt-shim-SHA256SUMS`
  (`scripts/attach_release_downloads.py`). It changes nothing else of the
  release: not its title, its notes, or whether it is the latest.
- `install from the release (<runner>)` — on Linux, macOS and Windows,
  runs the setup card's command with the release named
  (`AUTOGPT_SHIM_INSTALL_RELEASE`). The scripts download the build from
  GitHub, check it and install it; then `autogpt-shim --version` and
  `autogpt-shim doctor` are run from the install, and it is removed. This
  is where the download from GitHub is proved: a pull request has no
  release to download from.

Watch it at
`https://github.com/Significant-Gravitas/AutoGPT/actions/workflows/local-executor-release.yml`.
The builds take a few minutes.

There is no approval step and no environment. Whoever may publish a
platform release deploys production by doing so, and the executor's
downloads go out under that same decision. The build is the one every
pull request already ran.

### How the downloads reach people

The platform's Local PC setup card gives one command, which runs
`install.sh` or `install.ps1` from
`autogpt_platform/frontend/public/local-pc/`. Each script:

1. downloads `autogpt-shim-SHA256SUMS` from the newest release
   (`releases/latest/download/`), or from the release
   `AUTOGPT_SHIM_INSTALL_RELEASE` names;
2. downloads the archive for the computer from the same release, unless
   the build that list names is installed already;
3. holds the archive to its line in the list, unpacks it, runs it once,
   and puts it in place.

The scripts carry no version and no checksum of their own, so nothing in
the platform has to change for a release to reach people. A fork that
makes its own releases changes one line in each script (`SHIM_RELEASES`,
`$ShimReleases`).

### In the minutes before the downloads arrive

From the moment a platform release is published until its run has
attached `autogpt-shim-SHA256SUMS`, GitHub's `latest` names a release
that has no downloads yet. A person who runs the setup card's command
then is told so, and nothing is installed or changed:

```text
AutoGPT install failed: the newest AutoGPT release has no download for this installer yet, so nothing was installed. A release's downloads arrive a few minutes after it is published: run the command again shortly. If it goes on saying this, that release was made before releases came with one: install with pipx instead (https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#with-pipx).
```

That is the line on macOS and Linux. On Windows the script says the same
with the part's name in it: `AutoGPT Local PC install failed: the newest
AutoGPT release has no Local PC executor download yet, ...`.

An install that is already there is not touched by a release: nothing
updates until its owner runs the command again.

The list is attached last, so a release that has it has every archive.
One request can still fall before a new release and the next after it,
giving the script one release's list and the next one's archive. The
archive then fails its checksum, the script reads the list once more, and
installs the archive if it matches now. If it still doesn't, nothing is
installed and the script says so.

While a release is without downloads, a person can install the release
before it by naming it:

```bash
curl -fsSL <your AutoGPT address>/install.sh | AUTOGPT_SHIM_INSTALL_RELEASE=autogpt-platform-beta-v<version> sh
```

```powershell
$env:AUTOGPT_SHIM_INSTALL_RELEASE = 'autogpt-platform-beta-v<version>'; irm -MaximumRedirection 0 '<your AutoGPT address>/local-pc/install.ps1' | iex
```

### A script that is newer than the build it installs

A deployment serves `install.sh` from its own code, and the script
installs the newest release's build. So the two are of different ages: a
change to the script reaches people with the next deploy, and a change to
the shim with the next release. Whatever the script asks of a build, it
must be able to meet a build that doesn't have it.

`connect` is the first such thing. On macOS and Linux the setup card's
command goes on from the install to connect the computer to the
deployment that served it: the command at the deployment's root hands the
installer the deployment's two addresses, and the installer hands on to
`autogpt-shim connect`, which signs the computer in, sets it to start at
login and starts it. A release from before that command (0.12.2 and
earlier) has no `connect`.

So the script asks first: `autogpt-shim connect --help`, with nothing
read and nothing printed. A build that has the command ends 0, having
done nothing else. One that doesn't ends 2, as the argument parser does
for any command it doesn't know. For 2 the install stands, nothing is
signed in or started, and the script prints the commands every build has
(`auth`, `start`, `install`), with the addresses it was given, and ends
with status 1:

```text
AutoGPT is installed on this computer, but it is not signed in and not started: the version that was installed (autogpt-shim 0.0.1.dev0 (autogpt-platform-beta-v0.12.2)) is from before this one command could do that. Until a newer version is released, these commands do it.
```

Any other status is a build that could not be asked, and is said as that.
Nothing has to be done at a release for this: the first release cut from
code that has `connect` carries it, and from then on the card's command
connects the computer. Until then a card that shows the `connect` command
gets people the install and those commands.

The addresses come from the command line of a `curl | sh`. The script
passes each to the build as one argument (`--platform-url=<as given>`)
and never reads one as shell. Whether an address is one AutoGPT can be
reached at is the build's to say (`config.py`), which names the option
and ends 78. The script itself refuses, before it downloads anything,
only what must not reach a terminal in a command it prints, which for a
build from before `connect` is each address three times: an empty one,
one with a space, a control character or a backslash in it, and one that
holds a user name or a password before the name, or anything after a `?`
or a `#`. The build refuses every one of those as well, so the script
turns away nothing the build would take
(`tests/test_install_script_connect.py` holds the two to each other).

Where the install took another version's place and the build was not
handed `connect`, the script adds that an AutoGPT that is running goes on
with the version it had until it next starts. A build that has `connect`
starts it again itself, as the version that was installed, so with one
the script says it only where the build ends with status 78: its status
for a setting it can't go by, which it ends with before it starts
anything. That is a promise of the build's that the script goes by
(`tests/test_install_script_connect.py` holds the program to it).

---

## When the build for a release fails

The run is red, the release has no `autogpt-shim-SHA256SUMS`, and for as
long as it is the newest release the setup card's command answers that
the downloads have not arrived. Installs that exist keep working. The
platform's own deploy is another workflow and is not held up.

- **A fault that passes** (a runner, the network, GitHub): run the
  failed jobs again from the run's page. Attaching is safe to repeat:
  what it does goes by what the release holds
  ([A second run for a release](#a-second-run-for-a-release)).
- **Installed Windows apps meanwhile:** where the run failed before the
  feed went up, the newest release has no feed, so each app's look for an
  update gets a 404, writes one line to its log, and looks again some
  hours later. Nobody is shown anything. Where it failed while attaching,
  after the feed and before the list, the release has its feed already:
  installed apps read it and update, while the setup card's command
  still answers that the downloads have not arrived.
- **A build that needs a fix:** fix it in a pull request to `dev`, whose
  `standalone` jobs run the same build. Once it is merged, attach to the
  release by hand from the fixed branch (next section: once a signing
  variable is set, that has to be the default branch, so the fix has to
  be there first). Those downloads
  are built from that branch and not from the release's own commit, and
  still say the release's tag. Where the release has its feed already,
  only the archives come from the fixed branch: the Windows app's files
  stay the ones the release has
  ([A second run for a release](#a-second-run-for-a-release)).
- **`install from the release` fails:** the downloads are on the release
  by then, and the setup card's command installs them. Read the job's
  log. If the build is at fault, take the list off the release, which
  puts the release back to "no downloads yet" for the setup card's
  command, and attach again from a fixed branch (the default branch,
  once a signing variable is set):

  ```bash
  gh release delete-asset autogpt-platform-beta-v<version> autogpt-shim-SHA256SUMS --repo Significant-Gravitas/AutoGPT
  ```

  That replaces the five archives. Installed Windows apps do not read
  the list: they have the release's feed all the while, and the next run
  keeps the Windows app's three files as they are.

## Attaching to a release by hand

The workflow can be started by hand for a release that exists. It builds
from the branch it is started on, records the release's tag in the
builds, attaches them to that release, and installs from it, as above:

```bash
gh workflow run local-executor-release.yml --repo Significant-Gravitas/AutoGPT --ref dev -f tag=autogpt-platform-beta-v<version>
```

- GitHub offers a run by hand only once the workflow file is on the
  default branch (`master`).
- **Once a signing variable is set** ([Signing](#signing-not-set-up-yet)),
  start it on the default branch, `--ref master`, and on no other. A run
  by hand is handed the signing settings only there. On any other
  branch, `dev` among them, the Windows build stops at the step that
  makes Setup and says to start the run on the default branch, and the
  run attaches nothing, the five archives included. Its Setup, package
  and feed would have gone onto the release unsigned, and once a feed is
  on a release every later run keeps the three files it finds there
  ([A second run for a release](#a-second-run-for-a-release)). So a fix
  has to be on the default branch before the run that needs it. With no
  signing variable set, which is how things are, a run from `dev` is
  built and attached unsigned, as every build is.
- The tag has to be a platform release's (`autogpt-platform-...`), and
  the release has to be published already. The workflow makes no
  release and no tag.
- A release that has `autogpt-shim-SHA256SUMS` already is left as it is:
  the run attaches nothing and says so, so that a download is never
  replaced under someone who is installing it. To replace a release's
  archives, delete that file from the release first (the command above),
  then start the run. The Windows app's files are not replaced that way
  (next section).
- Runs for one release go one at a time.

The job runs `scripts/attach_release_downloads.py <tag> --from <folder>`,
which takes a folder with the five archives, the Windows app's three
files and the list, and reaches GitHub through `gh`.

## A second run for a release

The files go up in the order they are read in: the archives, Setup and
the package; then the feed, which an installed Windows app reads first;
then the list, which the install scripts read first. An installed app
never reads the list. So from the moment the feed is on a release,
computers can have updated to the package it names, and an app takes a
release for newer by its version alone: a second package under the same
version would never reach them. A run that finds files on the release
therefore goes by which are there:

| The release holds | What a run does |
|---|---|
| `autogpt-shim-SHA256SUMS` | Nothing. The release has its downloads, and none is replaced. |
| The feed, and no list | Keeps Setup, the package and the feed as the release has them: it fetches the three, holds the package to the SHA-256 and the size the feed gives, and attaches none of its own three. It attaches its five archives, in the place of any that are there, and then a list that gives the release's own three files by their SHA-256 and its archives by theirs. |
| No feed and no list: nothing of the executor's, or archives, Setup or the package that a run left | Attaches everything it built, in the place of what is there, in the order above. |
| The feed, with Setup or the package missing, or a package that is not the file the feed names, or a feed that does not list that one package | Stops, says which, and changes nothing. |

- **The job run again by itself** (`Re-run failed jobs`) has the builds
  of the first try, so what it keeps and what it built are the same
  files. A whole run again, or one from another branch, builds anew, and
  no build is the same bytes twice: that is the case the second row is
  for. Its Windows files are made, proved and then left off the release.
- **The fourth row is not a state a run leaves.** It means a file was
  taken off the release, or put there, by hand. The run that attached
  the feed keeps its three files for seven days as the artifact
  `local-executor-standalone-windows-x86_64-setup`; a file that went
  missing can be put back from there (`gh run download`, then
  `gh release upload` without `--clobber`), and the run started again.
  Otherwise that version is spent, and the Windows app's next files come
  with the next release.
- **To replace the Windows app's files under the same version**, the
  list and the feed both have to come off the release first, and then
  every computer that updated from that feed keeps the build it has
  until the next release. Do it only where no computer can have read the
  feed: the release was never the newest, say.

  ```bash
  gh release delete-asset autogpt-platform-beta-v<version> autogpt-shim-SHA256SUMS --repo Significant-Gravitas/AutoGPT
  gh release delete-asset autogpt-platform-beta-v<version> releases.win-x64.json --repo Significant-Gravitas/AutoGPT
  ```

- **Setup with no feed is replaced.** Setup goes up before the feed, so a
  run that stopped between the two leaves a Setup that a person can
  download by its address, though no installed app is offered anything.
  The next run puts another build there under the same version. A
  computer that was set up from the first one keeps that build until the
  next release, whose higher version it takes like any other.

## Trying a release's download

On a computer of each OS you can reach, the setup card's command with the
release named installs it as a person would. To look at an archive
itself:

```bash
# macOS / Linux
curl -fsSLO https://github.com/Significant-Gravitas/AutoGPT/releases/download/autogpt-platform-beta-v<version>/autogpt-shim-<target>.tar.gz
shasum -a 256 autogpt-shim-<target>.tar.gz   # compare with autogpt-shim-SHA256SUMS
tar -xzf autogpt-shim-<target>.tar.gz
./autogpt-shim/autogpt-shim --version   # must end in (autogpt-platform-beta-v<version>)
# With computer use asked for by name, so that doctor fails (78) where it can't work
# and doesn't only warn, as it does for a computer that has it on by default.
AUTOGPT_SHIM_ENABLE_COMPUTER_USE=true ./autogpt-shim/autogpt-shim doctor   # confirms permissions / TCC consent
./autogpt-shim/autogpt-shim auth
./autogpt-shim/autogpt-shim start       # opens the persistent outbound machine connection
```

On Windows, download the `.zip` in PowerShell (`Invoke-WebRequest`),
compare `Get-FileHash` with `autogpt-shim-SHA256SUMS`, `Expand-Archive`
it, and run `.\autogpt-shim\autogpt-shim.exe` the same way.

---

## The Windows app

The Windows build is also released as an app: `scripts/pack_windows_setup.py`
hands the build's folder, as `check_standalone.py` ran it, to Velopack's
packer (`vpk`, MIT), which makes Setup, the package and the feed. Setup
installs for one account, with no administrator, in
`%LOCALAPPDATA%\AutoGPTLocalPC`, and the installed app then keeps itself
up to date from the newest release's feed
([README](../README.md#the-windows-app)). Linux keeps the command. The
Mac's app, its installer and its update files are built and checked with
every change and attached to no release yet ([The Mac app](#the-mac-app)).

- **Its ID is `AutoGPTLocalPC` and never changes.** Windows finds an
  install by it (the folder, the entry in the list of installed apps), and
  an app built under another ID would install beside the old one, which
  would never be offered an update again. A test fails if it changes.
- **Windows lists it as "AutoGPT Local PC"**: in the Start menu, in the
  list of installed apps and among what starts at login. The first two
  are the packer's title (`TITLE` in `scripts/pack_windows_setup.py`), the
  third the app's own entry, and a test holds them to one name. Not
  "AutoGPT" alone, which the app's own dialogs say: AutoGPT's desktop app
  has that name for its shortcut and its entry in the list.
- **Its version is the release's.** `autogpt-platform-beta-v0.12.1` gives
  `0.12.1`, and an installed app takes a release for newer by that number
  alone, so the weekly tag must move forward. A build that is for no
  release (a pull request's) is `0.0.1-dev.<run number>`, which is below
  every release's: an app a release installed is never offered it, and it
  looks for updates nowhere unless told where.
- **Whole packages only.** A release holds its own files and no earlier
  release's, and an app reads the newest release's feed alone. A part
  package (a delta) is made against the release before it; an app two
  releases behind would be handed one for a package it doesn't have. So
  no delta is made, and the app asks for none. An update is a download
  of the whole package.
- **Sizes.** Setup is about 59 MB and the package about 51 MB, beside
  the `.zip`'s 47 MB. A release's files for the executor come to about
  310 MB with them, from about 200 MB.
- **A second run for a release** never replaces what an app can have
  updated to. Once the feed is on a release, Setup, the package and the
  feed stay as they are, whether or not the list is there yet. While the
  list is not there, a later run attaches its own five archives beside
  them, in the place of any that are there (so one from another branch
  replaces archives the release already holds, which nothing took while
  there was no list), and then the list. Once the list is there, a run
  attaches nothing and replaces nothing
  ([A second run for a release](#a-second-run-for-a-release)).

`scripts/check_windows_setup.py` opens Setup on the Windows build machine,
in that machine's own account, after every build. It installs, and holds
what is then on the computer to the build in two steps:

- every file Setup installed is the package's byte for byte: the app's
  folder, and the updater and the starter beside it;
- every file of the package is the build's, byte for byte as the `.zip`
  holds it. Where the pack step was told how to sign
  ([Signing](#signing-not-set-up-yet)), that leaves out the programs and
  libraries the packer signed, which are no longer the `.zip`'s bytes: each
  of those must carry a signature Windows calls valid, by the signer that
  is expected, and so must Setup. A program that carried a valid signature
  in the build already (cua-driver's) is not among them, and is still the
  `.zip`'s byte for byte.

It reads and answers the first start's dialog, and has five looks for an
update fail quietly. It then updates the app from folders laid out as
releases are:

- to the next version, once the app's own daemon, asked, says that
  nothing is using the computer;
- two releases on;
- held back while the daemon says no (a request under way, then one that
  ended inside the five minutes the app asks for), and put in place once
  it says yes;
- held back while another program of the app is open from the install,
  which is left running;
- left waiting at a start while a daemon runs that the app did not start;
- put in place at the next start;
- held back while the app is looking for a newer version, at an address
  of the check's that takes the connection and never answers: nothing is
  handed over and nothing is stopped, and about a minute after the look
  ends the version goes in;
- and held back while the first start's dialog is up, for a version that
  was fetched meanwhile, then put in place once the dialog is answered.
  That first start is made one by the app's start for an install's
  moment, run with the app's log held open by another program: it leaves
  its note all the same.

It gives the removal's start by its name alone, which removes nothing,
and then removes the app through Windows' own command, with the config
file that named its address deleted first: the sign-in is still revoked
and deleted from the keychain. The state folders of the two addresses
the app was started for go with it, and the one a daemon for a third
address keeps its pause in is left. No console window may appear at any point,
and no window of the app's or of Velopack's but the first start's dialog:
the check looks at the desktop twenty times a second, all the while.

The check stands in for three things, and its top says how: the app's
own daemon, where it has to say no and then yes (a real daemon's answer
is held by its own tests, which run on Windows too, and the real one is
asked once here); the keychain, which is a file of the check's, so that
the account's Credential Manager is neither read nor written; and the
address AutoGPT is asked at to end a sign-in.

It leaves the account as it found it: a log of Velopack's that was there
before is put back, a Start menu entry of the app's name that was there
before is put back byte for byte, and what a Setup that stopped part way
left in the list of installed apps and in the Start menu is taken away. Whether
Setup's own window, the dialog and the icon look right is for a person at
a Windows desktop to see.

To try an update by hand, from a pull request's run: its artifacts hold
`local-executor-standalone-windows-x86_64-setup` (Setup) and
`local-executor-try-an-update-windows-x86_64` (a later version of the same
build: a package and its feed). Install with Setup, unpack the second
into a folder, and name the folder in the app's config file
(`%APPDATA%\autogpt-local-executor\config.toml`):

```toml
update_source = 'C:\Users\<you>\Downloads\try-an-update'
```

Quit the app from its menu and start it from the Start menu (**AutoGPT
Local PC**). Within a minute the menu has **An update is ready: install now**, or, with nothing
using the computer, the app has already started again as the later
version. `tray.log` (the menu's **Open logs**) says which.

---

## The Mac app

On a Mac with Apple silicon the build is also the app in the menu bar,
and `scripts/pack_macos_app.py` makes it into what a person installs, with
the same packer at the same version as Windows:

| File | What it is |
|---|---|
| `AutoGPTLocalPC-osx-arm64-Setup.pkg` | The one file a person opens. macOS's Installer puts `AutoGPT.app` into the account's `Applications` folder, with no administrator, and opens it. |
| `AutoGPTLocalPC-<version>-osx-arm64-full.nupkg` | The same app as a package, which an installed app fetches to update itself. |
| `releases.osx-arm64.json` | The feed: the package's name, size and SHA-256. |

`scripts/check_macos_install.py` proves them on the build machine, in the
machine's own account, so run it only on an account that doesn't have the
app: macOS's Installer installs the app, the app starts, fetches a later
version from a folder laid out as a release is, waits for its first
window to be answered, updates itself, comes back as the later version in
the same place, and is removed. It holds that the app was opened only
after macOS's Installer had ended each install (the order that keeps macOS
from asking "Installer.app would like to modify apps on your Mac"), and
that macOS's privacy log has no word of that question. The question itself
comes up only where System Integrity Protection is on, which a build
machine's is not: on one's own Mac the same check would see it. It takes
pictures as it goes. CI runs both
scripts on every change and keeps the three files
(`local-executor-app-installer-macos-arm64`) and the pictures
(`local-executor-app-installer-pictures-macos-arm64`) with the run.

- **A release's build takes the release's version**, and any other is
  `0.0.1-dev.<run number>`, as for Windows.
- **The channel is `osx-arm64`**, so the Mac's feed and package stand
  beside Windows' on a release, and neither app reads the other's.
- **Nothing is signed.** The identities are settings the packer takes
  (`AUTOGPT_SHIM_MAC_SIGN_APP_IDENTITY`, `AUTOGPT_SHIM_MAC_SIGN_INSTALLER_IDENTITY`)
  and the workflow gives no build.
- **The app's ID and its bundle identifier never change.** Velopack finds
  what it fetched by the ID (`AutoGPTLocalPC`), and macOS's Installer keeps
  its receipt by the bundle identifier.

### Not attached to a release yet

The three files are kept under a name the release's job does not fetch.
An installed app that was built for a release looks for
`releases.osx-arm64.json` among the newest release's files, finds none,
says so in `tray.log` and looks again later. Attaching them is a change of
its own:

1. `local-executor-standalone.yml` keeps the three files under a name the
   release's fetch takes (`local-executor-standalone-macos-arm64-setup`),
   and gives their hashes to the workflow that called, as the Windows
   build's step does (`macos-arm64-setup`, `macos-arm64-package`,
   `macos-arm64-feed`).
2. `local-executor-release.yml` takes those three lines into the check
   that writes `autogpt-shim-SHA256SUMS`, so each file is held to the hash
   its build job gave.
3. `scripts/attach_release_downloads.py` attaches the Mac's feed after the
   Mac's package, as it does Windows', and keeps both at a second run.
4. The setup card offers the installer, and this page's steps for trying a
   release's download and for attaching by hand name the Mac's files.

## Signing (not set up yet)

The builds carry no publisher's signature. Until they do, the archives
are for fetching with a script (`curl`, PowerShell), as the setup card's
install command does. The Windows Setup is made to be downloaded and
opened, and a person who downloads it with a browser gets Windows' "Windows
protected your PC" warning, and has to choose **More info** and **Run
anyway**: the README says so.

An update of the Windows app carries no signature of ours either. The app
asks github.com for the newest release's feed and package over https,
checks the feed's entry before it fetches (the file's name, a SHA-256, a
size), and Velopack holds the package to the size and the SHA-256 in that
feed ([SECURITY.md](SECURITY.md#how-the-windows-app-is-installed-and-updated)
has all of it).

- **macOS:** an Apple Developer Program membership covers it. Its
  account holder makes a "Developer ID Application" certificate; the
  workflow would sign each file of the build with it and have Apple
  notarize the archive. Without a stable signature, macOS also asks
  again for Accessibility and Screen Recording after every update of a
  shim that runs as a service, since it knows an ad hoc signed program
  by its exact contents.
- **Windows:** a code-signing certificate, or Microsoft's Artifact
  Signing, which signs from a workflow with no hardware token.
  `scripts/pack_windows_setup.py` passes the job's signing settings on to
  `vpk`, which signs the build's programs, Setup and the updater, and
  leaves alone a file that already carries a signature Windows trusts
  (cua-driver's programs). The settings are three variables of the
  repository: `LOCAL_EXECUTOR_WINDOWS_SIGN_PARAMS` (arguments for
  `signtool sign`), `LOCAL_EXECUTOR_WINDOWS_SIGN_TEMPLATE` (a whole
  signing command, with `{{file}}` for the file) and
  `LOCAL_EXECUTOR_WINDOWS_TRUSTED_SIGNING_FILE` (a `metadata.json` for
  Artifact Signing). None is set. The build workflow hands them to a
  build for a release, and only in a run that a published release started
  or that was started by hand on the default branch: never in a pull
  request's run, whatever that passes for a release. A test works the
  workflow's own condition out for each kind of run. A signing service
  that needs a sign-in step in the job needs that step added to the
  workflow as well.

  Every build is told one more thing: whether any of the three is set,
  as `true` or `false`, and nothing of what one holds. A build for a
  release that is told `true` and was handed no settings is a run by hand
  on a branch that is not the default one. It stops at the step that
  makes Setup, before anything is made, and says to start the run on the
  default branch
  ([Attaching to a release by hand](#attaching-to-a-release-by-hand)):
  the release would otherwise get an unsigned Setup, package and feed,
  which every later run keeps. A build for no release is never signed and
  never stopped for it.

  With a setting made, the check of Setup changes with it, by itself. The
  pack step writes down which of the packer's signing options it was
  given (their names, in `build/windows-setup/signing-options.json`, and
  never what a setting holds), and the check reads that. It then sorts
  every `.exe`, `.dll` and `.node` of the package into two groups, by
  what Windows says of the file in the build, before the packer had it:

  - One that carried a valid signature there (cua-driver's programs) is
    one the packer leaves alone. It is still the build's byte for byte.
  - Every other one, the updater and the starter that Velopack adds among
    them, is one the packer signed. It must carry a signature Windows
    calls valid, made by the signer that is expected, and so must Setup.

  The signer that is expected is Setup's own, so that everything the
  packer signed is signed by one certificate. A fourth variable,
  `LOCAL_EXECUTOR_WINDOWS_SIGNER_THUMBPRINT`, names it outright: the
  thumbprint of the certificate, 40 hex digits as Windows shows it, which
  is no secret (anyone can read it off a signed file) and signs nothing.
  Where it is set, Setup and every file the packer signed must be signed
  with that certificate. It is for a certificate that lasts: set it with
  `LOCAL_EXECUTOR_WINDOWS_SIGN_PARAMS` or
  `LOCAL_EXECUTOR_WINDOWS_SIGN_TEMPLATE`, when the certificate those sign
  with is one you hold for months. **Leave it unset with Artifact Signing**
  (`LOCAL_EXECUTOR_WINDOWS_TRUSTED_SIGNING_FILE`): that service signs with
  a certificate it makes anew about every day, good for three, so a
  thumbprint that is right on the day it is set fails the check, and with
  it the release's downloads, one release later. The check stops at once
  where it is given both, and says so; the files are held to Setup's own
  signer either way. One that is not a thumbprint stops the check too. The
  check also holds how many files
  are in each group to what is known of a build: the app's two programs,
  the updater and the starter are the packer's to sign, and the driver's
  program carried its maker's signature already.

  Every other file is still the build's byte for byte, and what Setup
  installs is the package's byte for byte either way. So a signature the
  build machine does not accept (a certificate made for a trial, a root
  it does not have), or one by another signer, stops the release there.
  The later versions the check makes to update to are never signed.

  That part of the check has never been run: there is no certificate.
  Tests hold it with stand-ins for the files and for Windows' answers. At
  every build Windows is asked about two programs of the build, cua-driver's,
  which carries its maker's signature, and the tray program, which
  carries none, so the question and the reading of its answer are run for
  real: whether each signature is valid, and who signed. The first release
  with a setting made is the first time the rest is.

  That condition is a line of the workflow, and a pull request made from
  a branch of this repository runs its own copy of the workflow, which it
  can change. So before any of the three signing settings is set, the signing identity
  needs a gate that is not in the workflow file: an environment that only
  the default branch and release tags may use, or a signing service that
  checks the run's branch and event itself. The variables are for
  settings, and must hold nothing that signs by itself.

The certificates and keys belong in the repository's secrets or the
signing service, entered by the person who holds them. They are never
committed, and never created or exported by a coding agent.

---

## Building a download yourself

With [uv](https://docs.astral.sh/uv/) on `PATH`, in `local_executor/`:

```bash
python scripts/build_standalone.py --out dist
python scripts/check_standalone.py dist/autogpt-shim-*.tar.gz
```

On Windows the archive is a `.zip`, and neither `cmd.exe` nor PowerShell
fills in a `*`, so name the file:

```powershell
python scripts\check_standalone.py dist\autogpt-shim-windows-x86_64.zip
```

The archive is `autogpt-shim-<target>.tar.gz` (`.zip` on Windows), with
no version in its name. `--release <tag>`, given to both commands, makes
and checks a build that names that release after its version, as a
release's does; without it the build names none.

The first builds for the computer it runs on: uv makes an environment
on a Python it downloads, with the packages
`packaging/standalone/requirements.txt` pins by hash, PyInstaller puts
them in one folder, and cua-driver's programs are copied in from the
wheel `packaging/standalone/driver.txt` pins. The second unpacks the
archive and runs the program inside it, and the driver. On Linux, add
`--container <image>` to run it in a container image as well.

To change what a build holds, edit `pyproject.toml` or
`packaging/standalone/requirements.in` and resolve the pins again; the
command is at the top of `requirements.in`. The driver moves in
`pyproject.toml`'s `computer-use` extra and `driver.in` together, with
its licence text under `packaging/standalone/notices/`. The pins are
what goes onto people's computers, so the change is reviewed like code.

Code that starts the shim again, or a short script in a process of its
own, asks `autogpt_local_executor/packaged.py` for the command. A
standalone shim has no `python` to start.

---

## Homebrew and Scoop (on hold)

The Homebrew formula and the Scoop manifest in `packaging/` install the
package from PyPI, where it is not published. They stay as a starting
point, and the steps below are what they would need after a PyPI
release. Either could be changed to install a release's archive
instead; neither has been.

### Tap and bucket

Operator decision: which repositories hold them?

- Homebrew: `Significant-Gravitas/homebrew-tap`
  (`Formula/autogpt-local-executor.rb`), installed with
  `brew install Significant-Gravitas/tap/autogpt-local-executor`.
- Scoop: `Significant-Gravitas/scoop-bucket`
  (`bucket/autogpt-local-executor.json`), installed with
  `scoop bucket add autogpt https://github.com/Significant-Gravitas/scoop-bucket`
  and `scoop install autogpt/autogpt-local-executor`.

### Refresh the stubs

The Homebrew formula + Scoop manifest in `packaging/` still have
`PLACEHOLDER-` URLs and hashes. The script fetches the dists from
PyPI and patches them in place. Running it again replaces the values
from the previous run:

```bash
scripts/update_packaging.sh 0.0.1
```

Output:

```
Fetching sdist: https://files.pythonhosted.org/.../autogpt_local_executor-0.0.1.tar.gz
Fetching wheel: https://files.pythonhosted.org/.../autogpt_local_executor-0.0.1-py3-none-any.whl
sdist sha256 = 7f3b8a91...
wheel sha256 = 9c81f4a2...

Updated:
  /repo/packaging/homebrew/autogpt-local-executor.rb
  /repo/packaging/scoop/autogpt-local-executor.json

WARNING: /repo/packaging/homebrew/autogpt-local-executor.rb has no resource blocks.
  Without them, brew install leaves out pydantic, websockets, httpx,
  keyring and the rest, and autogpt-shim fails to start.
  Do step 2 below before you copy the formula to the tap.

Next:
  1. Review the diffs.
  2. Generate the formula's resource blocks (needs Homebrew). Do this
     on every release, because the dependencies change:
       brew update-python-resources /repo/packaging/homebrew/autogpt-local-executor.rb
  3. Copy the files into the tap / bucket repos:
     - Significant-Gravitas/homebrew-tap → Formula/autogpt-local-executor.rb
     - Significant-Gravitas/scoop-bucket → bucket/autogpt-local-executor.json
  4. Open PRs against those repos.
```

Then generate the formula's `resource` blocks. This is required.
Homebrew installs the package with `pip --no-deps`, so a formula
without them leaves out pydantic, websockets, httpx, keyring and the
rest, and `autogpt-shim` fails to start. It needs Homebrew, so run it
on a Mac or on Linux with Homebrew:

```bash
brew update-python-resources packaging/homebrew/autogpt-local-executor.rb
```

Homebrew builds every resource from source, and pydantic-core needs
Rust, so also add `depends_on "rust" => :build` to the formula. Do
this on every release, because the dependencies change. Don't copy the
formula to the tap until it has resource blocks.

### Tap + bucket PRs

```bash
# Homebrew (the formula must already have its resource blocks, see "Refresh the stubs" above,
# and have passed the check below)
cd ~/code/Significant-Gravitas/homebrew-tap
cp /path/to/AutoGPT/local_executor/packaging/homebrew/autogpt-local-executor.rb Formula/
git checkout -b bump-autogpt-local-executor-v0.0.1
git add Formula/autogpt-local-executor.rb
git commit -m "autogpt-local-executor v0.0.1"
git push -u origin bump-autogpt-local-executor-v0.0.1
gh pr create --title "autogpt-local-executor v0.0.1" --body "..."

# Scoop — same pattern in the bucket repo, after the check below.
```

The Scoop manifest has never been installed from a real bucket: until the
first release its `url` and `hash` are placeholders, so nothing could run
it. Before the manifest goes to the bucket, install from the file itself on
a Windows machine, with the release's `url` and `hash` filled in, and run
what it installed:

```powershell
scoop install .\packaging\scoop\autogpt-local-executor.json
autogpt-shim --version
scoop uninstall autogpt-local-executor
```

The same goes for the Homebrew formula on a Mac, before its pull request to
the tap is opened: install it from the file, then run its test.

```bash
brew install --build-from-source ./packaging/homebrew/autogpt-local-executor.rb
brew test autogpt-local-executor
```

Installing doesn't run the formula's `test do` block; `brew test` does. That
block checks the version the installed `autogpt-shim` reports and imports
each runtime dependency, so both commands have to pass.

Both can be self-reviewed and merged immediately for v0.0.1; once the
release cadence picks up, an "auto-update" workflow in the tap/bucket
repos (pattern: https://github.com/scoopinstaller/scoop-bucket
checker) becomes worth the time.

---

## What goes wrong (recoveries)

- **The run is skipped for a release** — its tag does not start with
  `autogpt-platform-`, so it is not a platform release and gets no
  downloads. Nothing to do.
- **`check the release` fails on a run started by hand** — the tag given
  is not a platform release's, or the repository has no published
  release of that tag. Publish the release first, or give its tag.
- **A `build` job fails** — the download for that OS didn't build, or
  didn't pass when it was run; the job's log names the check. Nothing is
  attached. See
  [When the build for a release fails](#when-the-build-for-a-release-fails).
- **`attach the downloads to the release` fails on `Check the archives
  are the ones the build jobs hashed`** — an archive is not the file its
  build job hashed, or one is missing. Nothing is attached. Run the whole
  workflow again, which builds them afresh.
- **It fails while attaching** — some files may be on the release,
  without the list, so the install scripts take nothing from it. Run the
  failed job again: it attaches its archives, in the place of any that
  are there, and then the list. If the feed went up, the Windows app's
  files are kept as they are, and nothing of them is attached again
  ([A second run for a release](#a-second-run-for-a-release)).
- **It stops with "Nothing was attached, and nothing on the release was
  replaced"** — the release has its feed, and Setup, the package and the
  feed can't be held to each other, or could not be fetched. The message
  says which. See the fourth row of
  [A second run for a release](#a-second-run-for-a-release); for a fetch
  that failed, run the job again.
- **It says the release has its list already** — an earlier run attached
  the downloads. Nothing was replaced. To replace them, see
  [Attaching to a release by hand](#attaching-to-a-release-by-hand).
- **`install from the release` fails** — see
  [When the build for a release fails](#when-the-build-for-a-release-fails).
- **The setup card's command says the newest release has no download
  yet, long after the release** — the release's run failed or never
  started. Open the workflow's runs, and attach by hand if there is none
  for the release.
- **Homebrew's `autogpt-shim` fails with `ModuleNotFoundError`** for
  pydantic or another dependency — the formula reached the tap without
  its resource blocks. Generate them ("Refresh the stubs"), add a
  `revision` line to the formula so Homebrew rebuilds it, and open a new
  tap PR.
