# Packaging

## The standalone download (`standalone/`)

How the companion is released: as a download that runs on a computer with
no Python, one for each OS and processor, attached to every platform
release ([RELEASE_RUNBOOK.md](../docs/RELEASE_RUNBOOK.md)).

- `standalone/autogpt-shim.spec` — what PyInstaller builds: one folder
  with the shim, the packages it needs and a Python to run them. The
  build script adds computer use's driver to it.
- `standalone/entry.py` — the program's entry point.
- `standalone/tray_entry.py` — the entry point of the tray program, which
  the Windows build holds as a second, windowed program in the same
  folder (`autogpt-tray.exe`). On a Mac with Apple silicon it is the
  program of the app, `AutoGPT.app`, which the build makes beside the
  folder. The folders of the other builds hold none.
- `standalone/macos/AutoGPT.icns` — the Mac app's icon: a stand-in, which
  `scripts/make_macos_icon.py` packs from pictures given to it.
- `standalone/requirements.in` and `requirements.txt` — everything that
  goes into a build or makes it, pinned by hash. The command that
  resolves the pins again is at the top of `requirements.in`.
- `standalone/driver.in` and `driver.txt` — cua-driver, pinned the same
  way, at the version the package's `computer-use` extra names. Only its
  programs go into a build, as its maker built and signed them.
- `standalone/notices/` — the licence text of each package whose wheel
  ships none (cua-driver, two of pyobjc's, Velopack's), by name and
  version. A build stops for a package with neither.
- PyInstaller, which makes the build, leaves a part of itself in every
  program: its bootloader at the start, its loader and its run-time
  hooks inside. Its licence is the GPL, version 2 or later, with an
  exception for exactly that part ("unlimited permission to link or
  embed compiled bootloader and related files into combinations with
  other programs, and to distribute those combinations without any
  restriction coming from the use of those files"), and Apache 2.0 for
  the run-time hooks. Its wheel ships the text (`COPYING.txt`), which
  the build puts among the licences as `licenses/pyinstaller-<version>/`
  (`BUILD_TOOLS` in `scripts/build_standalone.py`). A new version of
  PyInstaller needs that text read again.
- `standalone/tools.in` and `tools.txt` — uv, which makes the build's
  environment, pinned the same way.
- `standalone/vpk.txt` — `vpk`, Velopack's packer, which makes the Windows
  Setup: pinned by version and by the SHA-256 of its file on nuget.org,
  at the version `requirements.in` pins of Velopack's Python package,
  which the Windows app calls. The two move together.

`scripts/build_standalone.py` makes a build for the computer it runs on,
and `scripts/check_standalone.py` unpacks one and runs it. CI does both
for every change to the companion, on each OS and processor. On a Mac
with Apple silicon the build script also writes the app, as
`AutoGPT-macos-arm64.zip` beside the archive, and
`scripts/check_macos_app.py` opens it on that Mac's desktop, reads it as
VoiceOver does and takes pictures of it. `scripts/pack_macos_app.py` then
makes the app into what a person installs (an installer for macOS's own
Installer, the package an installed app updates from and the feed that
names it), and `scripts/check_macos_install.py` installs, updates and
removes it on that Mac, in the account it runs as. None of it is attached
to a release yet.
`scripts/prove_install_script.py` then installs a build with the setup
card's own command, on Linux, macOS and Windows.
`scripts/pack_windows_setup.py` makes the Windows build into the app a
person installs (Setup, the package an installed app updates from and
the feed that names it), and `scripts/check_windows_setup.py` opens that
Setup on the Windows build machine and installs, updates and removes the
app there. `scripts/attach_release_downloads.py` is what the release
workflow attaches the five builds and the app's three files to a platform
release with, the list of their checksums last.

## Homebrew and Scoop stubs (on hold)

These are starting-point manifests for two third-party package managers:

- `homebrew/autogpt-local-executor.rb` — Homebrew formula
- `scoop/autogpt-local-executor.json` — Scoop manifest

Both install the package from PyPI, where it is not published, so they are
on hold. They are NOT wired up to a live tap / bucket — that is a
repo-org-level decision (which GitHub org, which tap name, who has push
access). Either could be changed to install a release's standalone
download instead; neither has been.

Neither can be run today. Both name placeholder downloads, so the Scoop
manifest has never been installed from a real bucket, and the Homebrew
formula has never been installed from a real tap. They were read against
Scoop's and Homebrew's documentation, not run: installing from each, on
Windows and on a Mac, is a step to take before either is published
([RELEASE_RUNBOOK.md](../docs/RELEASE_RUNBOOK.md)). The Scoop manifest
installs the wheel Scoop downloaded and checked into a virtual environment
of its own; pip then fetches the package's dependencies from PyPI, which
the manifest's `hash` doesn't cover.

People install with their deployment's install script, which fetches the
newest platform release's standalone download for their computer
([the README](../README.md#install-alpha)). To install the package on a
Python instead, use pipx with the main repository at the tag of the
platform release the deployment runs, as
[the README](../README.md#with-pipx) does:

```bash
pipx install "git+https://github.com/Significant-Gravitas/AutoGPT.git@autogpt-platform-beta-v<version>#subdirectory=local_executor"
```

A release's downloads reach people as soon as they are attached to it:
the install scripts name no release, and take the newest
([RELEASE_RUNBOOK.md](../docs/RELEASE_RUNBOOK.md#how-the-downloads-reach-people)).
See the "Packaging & install" table in `docs/CROSS_PLATFORM.md`.

## What the stubs would need after a PyPI release

1. Fill in the `PLACEHOLDER-*` `url` / `sha256` / `hash` values from the
   PyPI release: `scripts/update_packaging.sh 0.0.1`
   fetches the published dists from PyPI, computes SHAs, and edits both
   files in place. Running it again replaces the values from the previous
   run.
2. Generate the formula's `resource` blocks. This step is required:
   Homebrew installs the package with `pip --no-deps`, so without them
   pydantic, websockets, httpx, keyring and the rest are missing and
   `autogpt-shim` fails to start. It needs Homebrew:

   ```bash
   brew update-python-resources packaging/homebrew/autogpt-local-executor.rb
   ```

   Homebrew builds every resource from source, and pydantic-core needs
   Rust, so also add `depends_on "rust" => :build` to the formula. Redo
   this step on every release. The script warns while the formula has no
   resource blocks.
3. Copy the rendered files into the tap / bucket repos (paths printed
   by the script) and open PRs there.
