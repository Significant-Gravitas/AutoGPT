# Release Runbook

> One-time setup and the steps of each release of the Local PC executor
> (`autogpt-shim`).
>
> A release is a set of downloads that run on a computer with no Python,
> attached to a GitHub pre-release in the AutoGPT repository. They are
> built from `local_executor/`, which is the package's only source, by
> `.github/workflows/local-executor-release.yml`. (The package was
> developed in `Significant-Gravitas/autogpt-local-executor`; nothing is
> released from there.) The package is not published to PyPI.

---

## What a release holds

One archive for each OS and processor, and `SHA256SUMS` with each
archive's SHA-256:

| File | For |
|---|---|
| `autogpt-shim-<version>-linux-x86_64.tar.gz` | Linux on Intel and AMD processors (glibc 2.28 or later: Debian 10, Ubuntu 18.10, RHEL 8) |
| `autogpt-shim-<version>-linux-aarch64.tar.gz` | Linux on ARM (the same) |
| `autogpt-shim-<version>-macos-arm64.tar.gz` | Macs with Apple silicon |
| `autogpt-shim-<version>-macos-x86_64.tar.gz` | Macs with Intel processors |
| `autogpt-shim-<version>-windows-x86_64.zip` | Windows |

Each archive holds one folder, `autogpt-shim/`: the program
(`autogpt-shim`, `autogpt-shim.exe` on Windows), an `_internal` folder
with the packages it needs, a Python to run them and cua-driver, which
computer use runs, and the licences of everything inside. A download is
33 to 43 MB, about half of it the driver.

The driver is the one the package's `computer-use` extra pins
(`packaging/standalone/driver.in`), and only its programs: they go in as
their maker built and signed them. Computer use is still off until a
person turns it on ([COMPUTER_USE.md](COMPUTER_USE.md)). On Linux the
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

`scripts/build_standalone.py` makes a build and
`scripts/check_standalone.py` proves one
([Building a download yourself](#building-a-download-yourself)). Every
pull request that changes the companion builds all five and runs each
(`.github/workflows/local-executor-ci.yml`, the `standalone` jobs), so a
release builds nothing that wasn't already built and run.

---

## First-time setup (one-time, ~15 min)

### GitHub: the `local-executor-release` environment and the tag rule

Do this before the first tag. GitHub makes an environment that a workflow
names and that doesn't exist yet, with no protection at all. The workflow
checks for the environment and its reviewers before it builds anything
for a tag, and stops without them.

1. In the AutoGPT repository's settings → Environments → create a
   `local-executor-release` environment. It needs no secrets. Set these
   on it:
   - **Required reviewers:** the people who may release. The release
     job waits for one of them, so a pushed tag alone publishes nothing.
   - **Prevent self-review:** on, so the person who pushed the tag
     can't be the one who approves it.
   - **Allow administrators to bypass configured protection rules:**
     off.
   - **Deployment branches and tags:** "Selected branches and tags",
     with the tag pattern `local-executor-v*` only.
2. In the repository's settings → Rules → Rulesets, add a tag ruleset
   for `local-executor-v*` that restricts creating, updating and
   deleting those tags to the people who may release.

These two are what decides whether a release goes out. A tag's run
reads the workflow from the tagged commit, so the workflow's own checks
(that the tag names the version, that the commit is on `dev` or
`master`, that the environment has reviewers) are there for mistakes:
someone who may push the tag could tag a commit that leaves them out.
The reviewer of the environment is the gate, and checks the commit
before approving (step 2 of a release, below).

### Signing (not set up yet)

The builds carry no publisher's signature. Until they do, the downloads
are for fetching with a script (`curl`, PowerShell), as the setup card's
install command does (step 4 of a release), and not for a download button
in a browser.

- **macOS:** an Apple Developer Program membership covers it. Its
  account holder makes a "Developer ID Application" certificate; the
  workflow would sign each file of the build with it and have Apple
  notarize the archive. Without a stable signature, macOS also asks
  again for Accessibility and Screen Recording after every update of a
  shim that runs as a service, since it knows an ad hoc signed program
  by its exact contents.
- **Windows:** a code-signing certificate, or Microsoft's Artifact
  Signing, which signs from a workflow with no hardware token.

The certificates and keys belong in the repository's secrets or the
signing service, entered by the person who holds them. They are never
committed, and never created or exported by a coding agent.

---

## Per-release steps

### Pre-flight

- The release commit is on `dev` (or `master`), where it was reviewed.
  The workflow refuses a commit neither branch holds, which catches a
  tag put on the wrong commit.
- All CI green on that commit (`.github/workflows/local-executor-ci.yml`:
  the tests on macOS, Linux and Windows, and the five `standalone`
  builds).
- `pyproject.toml` `version` field bumped to the target version, in a
  pull request merged before you tag — the release workflow's
  `Check the tag names that version` step will fail loudly if not —
  and `SOURCE_TREE_VERSION` in `autogpt_local_executor/_version.py`
  with it, which `tests/test_packaging.py` checks. A shim reports the
  distribution's version (`--version`, HELLO, the audit log); the
  constant is for a source tree that isn't installed.

To rehearse, run the workflow by hand. A run by hand never publishes:
it builds every download, runs each one and lists their hashes, and
stops there, before the release job. So the first tag is also that
job's first run. GitHub offers a run by hand only once the workflow file
is on the default branch (`master`):

```bash
gh workflow run local-executor-release.yml --repo Significant-Gravitas/AutoGPT --ref dev
```

### 1. Tag + push

The tag is `local-executor-v` and the version. A bare `v<version>` tag
is the platform's.

```bash
git fetch origin dev
git tag local-executor-v0.0.1 origin/dev  # or the dev commit to release
git push origin local-executor-v0.0.1
```

`local-executor-release.yml` triggers automatically on the tag push. Watch
`https://github.com/Significant-Gravitas/AutoGPT/actions/workflows/local-executor-release.yml`.

Push the tag and nothing else: the workflow makes the GitHub release
itself. It is a pre-release that is never marked the latest, so the
repository's latest release stays the platform's. The platform's own
release workflows act only on their own tags (`autogpt-platform-`,
`autogpt-v`). People who watch the repository's releases are notified of
it, as of any release.

### 2. Approve and verify

The workflow does three things, one after the other:

- `check the tag and the commit` — checks the tag against
  `pyproject.toml`'s version, the commit against `dev` and `master`, and
  that the `local-executor-release` environment has reviewers.
- `build` — builds each download from what
  `packaging/standalone/requirements.txt` and `driver.txt` pin by hash,
  runs it (the Linux ones also in container images with no Python), and
  gives its SHA-256.
- `publish the GitHub release` — waits for a reviewer of the
  environment, holds the archives to the hashes the build jobs gave,
  then makes the pre-release with the archives and `SHA256SUMS`.

Before approving, the reviewer opens the run and confirms two things:
the commit it runs on is one of `dev`'s or `master`'s (the run's page
names the commit; `git branch -r --contains <commit>` lists `origin/dev`
or `origin/master`), and
the `check` and `build` jobs are this repository's own and green.
Approving is what publishes.

Once green, the release is at
`https://github.com/Significant-Gravitas/AutoGPT/releases/tag/local-executor-v<version>`.
Its `SHA256SUMS` holds the hashes in the run's summary.

### 3. Try a download

On a computer of each OS you can reach, with the archive for it:

```bash
# macOS / Linux
curl -fsSLO https://github.com/Significant-Gravitas/AutoGPT/releases/download/local-executor-v<version>/autogpt-shim-<version>-<target>.tar.gz
shasum -a 256 autogpt-shim-<version>-<target>.tar.gz   # compare with SHA256SUMS
tar -xzf autogpt-shim-<version>-<target>.tar.gz
./autogpt-shim/autogpt-shim --version   # must print <version>
# With computer use asked for, or doctor passes over the driver and the permissions.
AUTOGPT_SHIM_ENABLE_COMPUTER_USE=true ./autogpt-shim/autogpt-shim doctor   # confirms permissions / TCC consent
./autogpt-shim/autogpt-shim auth
./autogpt-shim/autogpt-shim start       # opens the persistent outbound machine connection
```

On Windows, download the `.zip` in PowerShell (`Invoke-WebRequest`),
compare `Get-FileHash` with `SHA256SUMS`, `Expand-Archive` it, and run
`.\autogpt-shim\autogpt-shim.exe` the same way.

### 4. Point the platform's install at the release

The platform's Local PC setup card gives one command, which runs
`install.sh` or `install.ps1` from
`autogpt_platform/frontend/public/local-pc/`. Each script names the
release it installs and carries that release's `SHA256SUMS`, and fetches
the archive for the computer it runs on. A release is put in front of
people by moving that pin, in a pull request:

```bash
cd local_executor
python scripts/pin_install_release.py <version>
```

It fetches the release's `SHA256SUMS`, stops unless that names exactly the
five archives of the version, and writes the version and the five lines
into both scripts. (`--sums FILE` reads a `SHA256SUMS` you downloaded
yourself.) Commit the two scripts and open the pull request.

Two kinds of job in `local-executor-ci.yml` then try the scripts:

- `install script (pinned release)` runs the setup card's command with
  nothing overridden, so it installs the release from GitHub as a
  person's computer would, and then holds the pin to the release's own
  `SHA256SUMS` (`pin_install_release.py --check`).
- `install script (<runner>)` installs the pull request's own build with
  that command on Linux, macOS and Windows, updates it, and removes it.

Pin a release whose protocol the platform at that commit speaks: the
deployment serves the scripts, so the pin and the platform's code go out
together. Until the pull request merges and deploys, people install the
release the scripts named before.

While the scripts pin no release, as before the first one, the setup
card's command stops with "this AutoGPT has no release of the Local PC
executor to install yet", and `install script (pinned release)` fails.
That is deliberate: it keeps scripts with nothing to install from merging.

---

## Building a download yourself

With [uv](https://docs.astral.sh/uv/) on `PATH`, in `local_executor/`:

```bash
python scripts/build_standalone.py --out dist
python scripts/check_standalone.py dist/autogpt-shim-*.tar.gz
```

On Windows the archive is a `.zip`, and neither `cmd.exe` nor PowerShell
fills in a `*`, so name the file the first command printed:

```powershell
python scripts\check_standalone.py dist\autogpt-shim-<version>-windows-x86_64.zip
```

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
scripts/update_packaging.sh local-executor-v0.0.1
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

- **`check the tag and the commit` fails on `Check the tag names that
  version`** — you tagged before the version bump merged. Delete the tag
  (`git tag -d local-executor-v0.0.1 && git push --delete origin
  local-executor-v0.0.1`), merge the bump, re-tag, push.
- **It fails on `Check the commit is on dev or master`** — the tag is on
  a commit of another branch. Delete the tag, merge the work, and tag
  the merged commit.
- **It fails on `Check the release environment has reviewers`** — the
  `local-executor-release` environment is missing, or has no required
  reviewers. Set it up (First-time setup, above) and run the workflow's
  failed jobs again.
- **A `build` job fails** — the download for that OS didn't build, or
  didn't pass when it was run; the job's log names the check. Nothing
  is released. Fix it in a pull request, whose `standalone` jobs run the
  same build, and release the next version.
- **`publish the GitHub release` fails on `Check the tag still names
  the commit that was built`** — the tag was deleted and pushed again on
  another commit while this run waited. Nothing was published. The run
  the tag's later push started is the one to approve.
- **`publish the GitHub release` fails fetching the archives** — the
  approval came after the run's artifacts had gone (they are kept 30
  days). Running that job again can't bring them back: run the whole
  workflow again from the run's page, which builds them afresh.
- **`publish the GitHub release` never starts** — it is waiting for a
  reviewer of the environment, or the environment's "Deployment
  branches and tags" rule doesn't allow the tag (it should allow
  `local-executor-v*`).
- **`publish the GitHub release` fails because the release exists** — a
  release is never replaced, so that the files behind a published
  SHA-256 can't change. Release the next version. (To take a release
  back, delete it and its tag by hand.)
- **Homebrew's `autogpt-shim` fails with `ModuleNotFoundError`** for
  pydantic or another dependency — the formula reached the tap without
  its resource blocks. Generate them ("Refresh the stubs"), add a
  `revision` line to the formula so Homebrew rebuilds it, and open a new
  tap PR.
