# Release Runbook

> One-time setup + per-release steps for publishing
> `autogpt-local-executor` to PyPI, Homebrew, and Scoop.
>
> Releases are built by `.github/workflows/local-executor-release.yml`
> in the AutoGPT repository, from `local_executor/`, which is the
> package's only source. (It was developed in
> `Significant-Gravitas/autogpt-local-executor`; nothing is released
> from there.) `scripts/update_packaging.sh` and the formula and
> manifest stubs in `packaging/` are here too. This doc is the "who
> does what" so the first publisher doesn't have to reverse-engineer it.

---

## First-time setup (one-time, ~30 min)

### 1. GitHub: the `pypi` environment and the tag rule (first)

Do this before anything on PyPI. GitHub makes an environment that a
workflow names and that doesn't exist yet, with no protection at all.
From the moment PyPI trusts the workflow (section 2), a pushed
`local-executor-v*` tag would then publish with nobody asked.

1. In the AutoGPT repository's settings → Environments → create a
   `pypi` environment. It needs no secrets. Set these on it:
   - **Required reviewers:** the people who may release. The publish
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
`master`) are there for mistakes: someone who may push the tag could
tag a commit that leaves them out. The reviewer of the `pypi`
environment is the gate, and checks the commit before approving (step 2
of a release, below).

### 2. PyPI trusted publisher (after section 1)

Trusted-publisher OIDC means the release workflow can publish without
a long-lived `PYPI_API_TOKEN` secret in the repo. PyPI trusts one
workflow file, in one repository, running in one environment. Set it
up once:

1. Sign in to https://pypi.org with an account that owns (or will
   own) the `autogpt-local-executor` package name.
2. https://pypi.org/manage/account/publishing/ → **Add a new pending
   publisher**. To have a PyPI organization own the project instead of
   your own account, add the pending publisher on the organization's
   publishing page.
3. Fill in:
   - **PyPI project name:** `autogpt-local-executor`
   - **Owner:** `Significant-Gravitas`
   - **Repository name:** `AutoGPT`
   - **Workflow filename:** `local-executor-release.yml`
   - **Environment name:** `pypi`
4. Save. The "pending" state resolves automatically on first publish.
   A pending publisher does not reserve the name: until the first
   release is published, anyone can register `autogpt-local-executor`
   on PyPI, and the pending publisher is then void. Publish the first
   release soon after this setup.

Renaming the workflow file or the environment breaks publishing until
the publisher on PyPI names the new one. `tests/test_release_workflow.py`
keeps the names in this section and in the workflow the same.

### 3. Homebrew tap

Operator decision: which repo holds the tap?

- Recommended: `Significant-Gravitas/homebrew-tap` (one tap for all
  Significant-Gravitas formulae; `autogpt-local-executor` lives at
  `Formula/autogpt-local-executor.rb`).
- Alternative: dedicated tap repo `Significant-Gravitas/homebrew-autogpt-local-executor`.

Create the tap repo (whichever you pick), drop in an empty
`Formula/` directory, commit, push. End-user install will be
`brew install Significant-Gravitas/tap/autogpt-local-executor` after
the first publish.

### 4. Scoop bucket

Same decision shape:

- Recommended: `Significant-Gravitas/scoop-bucket`
  (`bucket/autogpt-local-executor.json`).
- Alternative: dedicated bucket.

End-user install: `scoop bucket add autogpt https://github.com/Significant-Gravitas/scoop-bucket` then `scoop install autogpt/autogpt-local-executor`.

---

## Per-release steps

### Pre-flight

- The release commit is on `dev` (or `master`), where it was reviewed.
  The workflow refuses a commit neither branch holds, which catches a
  tag put on the wrong commit.
- All CI green on that commit (`.github/workflows/local-executor-ci.yml`
  passes on mac/Linux/Windows × py3.11/py3.12).
- `pyproject.toml` `version` field bumped to the target version, in a
  pull request merged before you tag — the release workflow's
  `Check the tag names that version` step will fail loudly if not —
  and `SOURCE_TREE_VERSION` in `autogpt_local_executor/_version.py`
  with it, which `tests/test_packaging.py` checks. An installed shim
  reports the distribution's version (`--version`, HELLO, the audit
  log); the constant is for a source tree that isn't installed.
- `CHANGELOG.md` (if/when added) updated.

To rehearse, run the workflow by hand. A run by hand never publishes:
it builds the package, checks it and lists the files' hashes, and stops
there. GitHub offers a run by hand only once the workflow file is on
the default branch (`master`):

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

Push the tag and nothing else: don't publish a GitHub release for it.
A published release in this repository notifies everyone watching it
and starts the platform's release workflows. The workflow makes none.

### 2. Verify PyPI publish

The workflow does three jobs, one after the other:

- `build and check` — checks the tag against `pyproject.toml`'s version
  and the commit against `dev` and `master`, builds sdist + wheel with
  the tools pinned in `release-requirements.txt`, runs `twine check`,
  and lists the files' SHA-256 hashes in the run's summary.
- `smoke test` — installs the wheel and compares the version it
  reports. It has a job of its own because the install brings the
  package's dependencies at whatever versions PyPI has.
- `publish to PyPI` — waits for a reviewer of the `pypi` environment,
  holds the files to the hashes the build job gave, then uploads via
  trusted-publisher OIDC. If the "pending publisher" was set up
  correctly, the first run resolves it to a real publisher in the PyPI
  dashboard.

Before approving, the reviewer opens the run and confirms two things:
the commit it runs on is one of `dev`'s (the run's page names the
commit; `git branch -r --contains <commit>` lists `origin/dev`), and
the `build and check` job is this repository's own, with its tag and
branch checks green. Approving is what publishes.

Once green, https://pypi.org/project/autogpt-local-executor/ shows
the version. Its files' hashes there are the ones in the run's summary.

### 3. Point the platform's install at the release

The platform's Local PC setup names one revision of the package to
install, the one whose protocol that deployment speaks. Change what it
installs to `autogpt-local-executor==<version>` in a pull request, with
the README's install section. Until that merges and deploys, people
still install the earlier revision.

### 4. Refresh packaging stubs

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

### 5. Tap + bucket PRs

```bash
# Homebrew (the formula must already have its resource blocks, see step 4,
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

### 6. Smoke test

Either side of merge to the tap/bucket:

```bash
# macOS / Linux: the version this release published, by its number.
# --force, so that a shim pipx already has is replaced: without it pipx
# leaves that one in place, and everything below would test the old one.
pipx install --force "autogpt-local-executor==<version>"
autogpt-shim --version  # must print <version>, the release being tested
autogpt-shim doctor      # confirms permissions / TCC consent
autogpt-shim auth
autogpt-shim start       # opens the persistent outbound machine connection

# Homebrew (after tap merge)
brew install Significant-Gravitas/tap/autogpt-local-executor
autogpt-shim --version

# Windows / Scoop (after bucket merge)
scoop bucket add autogpt https://github.com/Significant-Gravitas/scoop-bucket
scoop install autogpt/autogpt-local-executor
autogpt-shim --version
```

### 7. Announce

When everything is green:

- Post in the relevant Slack channel: "v0.0.1 of autogpt-local-executor
  is on PyPI / brew / scoop. Gated behind the PostHog flag
  `local-pc-executor`. Install instructions at <repo README>."

---

## What goes wrong (recoveries)

- **`build and check` fails on `Check the tag names that version`** —
  you tagged before the version bump merged. Delete the tag
  (`git tag -d local-executor-v0.0.1 && git push --delete origin
  local-executor-v0.0.1`), merge the bump, re-tag, push.
- **`build and check` fails on `Check the commit is on dev or master`** —
  the tag is on a commit of another branch. Delete the tag, merge the
  work, and tag the merged commit.
- **`publish to PyPI` never starts** — it is waiting for a reviewer of
  the `pypi` environment, or the environment's "Deployment branches and
  tags" rule doesn't allow the tag (it should allow `local-executor-v*`).
- **`publish to PyPI` fails with "OIDC trusted publisher not
  configured"** — the pending publisher at pypi.org/manage/account/
  publishing/ doesn't match. Compare its repository (`AutoGPT`),
  workflow filename (`local-executor-release.yml`) and environment
  name (`pypi`) against the workflow.
- **`publish to PyPI` fails with "package already exists"** — a prior
  run uploaded the dists for this version. Either bump the version
  and re-release, or delete the version from PyPI (only possible if
  it was published in the last few minutes; otherwise yank-only).
- **Homebrew's `autogpt-shim` fails with `ModuleNotFoundError`** for
  pydantic or another dependency — the formula reached the tap without
  its resource blocks. Generate them (step 4), add a `revision` line to
  the formula so Homebrew rebuilds it, and open a new tap PR.
- **Smoke test pipx install fails** — confirm the wheel uploaded
  correctly: https://pypi.org/project/autogpt-local-executor/0.0.1/
  Files tab. If the wheel is missing but the sdist is there, the
  build job had a problem isolated to the wheel job.

---

## Future: auto-bump tap + bucket

Currently steps 4+5 are manual. A future enhancement: a separate
workflow in the tap / bucket repos that polls PyPI for
autogpt-local-executor on a daily cron, runs `update_packaging.sh`
inside the tap/bucket, and auto-opens a PR. Pattern:
https://github.com/dawidd6/action-homebrew-bump-formula for Homebrew;
hand-rolled for Scoop. Not worth the complexity until release
cadence justifies it (probably >1 release per month).
