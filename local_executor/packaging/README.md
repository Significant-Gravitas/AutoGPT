# Packaging stubs

These are starting-point manifests for the two third-party package managers
we plan to support post-PyPI-publish:

- `homebrew/autogpt-local-executor.rb` — Homebrew formula
- `scoop/autogpt-local-executor.json` — Scoop manifest

They are NOT wired up to a live tap / bucket yet — that is a repo-org-level
decision (which GitHub org, which tap name, who has push access).

Neither can be run today. Both name placeholder downloads until a release
is on PyPI, so the Scoop manifest has never been installed from a real
bucket, and the Homebrew formula has never been installed from a real tap.
They were read against Scoop's and Homebrew's documentation, not run:
installing from each, on Windows and on a Mac, is a step of the release
([RELEASE_RUNBOOK.md](../docs/RELEASE_RUNBOOK.md)), before either is
published. The Scoop manifest installs the wheel Scoop downloaded and
checked into a virtual environment of its own; pip then fetches the
package's dependencies from PyPI, which the manifest's `hash` doesn't cover.

When the project is ready:

1. Publish `autogpt-local-executor` to PyPI.
2. Fill in the `PLACEHOLDER-*` `url` / `sha256` / `hash` values from the
   live PyPI release (`scripts/update_packaging.sh` does this).
3. Generate the Homebrew formula's `resource` blocks (see step 5 of
   "Release flow" below). The formula does not work without them.
4. Copy these files into the chosen tap / bucket repo.
5. Tag a release (`local-executor-v<version>` in the AutoGPT repository);
   CI in the tap/bucket repo should be wired to bump these manifests
   automatically on every new release.

The package is not on PyPI yet. Until its first PyPI release, install it
from the git repository at the revision your deployment's setup card names,
as [the README](../README.md) does:

```bash
pipx install "git+https://github.com/Significant-Gravitas/autogpt-local-executor.git@<revision>"
```

After the first PyPI release, `pipx install autogpt-local-executor==<version>`
works too. See the "Packaging & install" table in `docs/CROSS_PLATFORM.md`.

## Release flow

`.github/workflows/local-executor-release.yml` in the AutoGPT repository
handles PyPI publish, from `local_executor/`
([RELEASE_RUNBOOK.md](../docs/RELEASE_RUNBOOK.md) has every step):

1. Bump `version` in `pyproject.toml` to match the tag you're about to push,
   and `SOURCE_TREE_VERSION` in `autogpt_local_executor/_version.py` with it
   (a test checks that they match), in a pull request merged to `dev`.
2. Tag + push: `git tag local-executor-v0.0.1 origin/dev && git push origin local-executor-v0.0.1`.
3. The workflow builds sdist + wheel and publishes to PyPI via
   trusted-publisher OIDC (no `PYPI_API_TOKEN` secret needed — register the
   `AutoGPT` repo + the `local-executor-release.yml` workflow + the `pypi`
   environment once at https://pypi.org/manage/account/publishing/). It
   makes no GitHub release: one in this repository notifies everyone
   watching it and starts the platform's release workflows.
4. After release lands, run `scripts/update_packaging.sh local-executor-v0.0.1` locally
   to refresh the Homebrew formula + Scoop manifest in this repo with
   real url+sha256+version. The script fetches the published dists from
   PyPI, computes SHAs, and edits both files in place. Running it again
   replaces the values from the previous run.
5. Generate the formula's `resource` blocks. This step is required:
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
6. Copy the rendered files into the tap / bucket repos (paths printed
   by the script) and open PRs there.

Once a tap / bucket exists and we're publishing regularly, steps 4 and 5
can be moved into a separate workflow that auto-bumps the tap repo via a
cross-repo PAT. Not worth the complexity for v0.
