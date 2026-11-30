# Local Executor

This file guides coding agents working in `local_executor/`. It holds `autogpt-shim`, the companion people install on their own computers so Otto can work in a folder there (the Local PC execution target). It is a standalone Python package, not part of `autogpt_platform/`. It has its own tooling and is under the MIT license, like everything outside `autogpt_platform/` (see the root `LICENSE`).

## Tooling

- Python 3.11+, packaged with hatchling from `pyproject.toml`. It is not a Poetry project, so the platform's `poetry run` commands don't apply here.
- Set up: `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
- Test: `.venv/bin/python -m pytest tests/`. CI (`.github/workflows/local-executor-ci.yml`) runs the tests on Linux, macOS and Windows with Python 3.11 and 3.12.
- Lint and format with Ruff: `ruff check .` and `ruff format .`. Black does not run here. Types: `mypy autogpt_local_executor`.
- Releases are standalone downloads that run with no Python on the computer (`docs/RELEASE_RUNBOOK.md`). With uv on `PATH`, `python scripts/build_standalone.py --out dist` builds one for this machine and `python scripts/check_standalone.py dist/autogpt-shim-*.tar.gz` runs it. On Windows the archive is a `.zip`, and neither `cmd.exe` nor PowerShell fills in a `*`, so name the file: `python scripts\check_standalone.py dist\autogpt-shim-<version>-windows-x86_64.zip`. CI builds and runs all five on every change. Each comes with cua-driver: `packaging/standalone/driver.in` pins the version the `computer-use` extra in `pyproject.toml` names, so move the two together, with the driver's licence text in `packaging/standalone/notices/`.

## How it fits with the platform

- The wire protocol is `docs/PROTOCOL.md`. The platform's side lives in `autogpt_platform/backend/backend/copilot/tools/local_pc_*` and `autogpt_platform/backend/backend/api/features/local_executor/`. A protocol change updates both sides in the same pull request. Protocol 2.0 is the one exception: its platform side is pull request #13050, which lands first, and no platform speaking 1.x was ever released.
- Sign-in is OAuth with PKCE for the `CONNECT_LOCAL_EXECUTOR` scope (`docs/OAUTH_FLOW.md`). Each computer signs in on its own.
- The platform's install scripts install a pinned release of the standalone download: its version and its `SHA256SUMS`, in `autogpt_platform/frontend/public/local-pc/install.sh` and the same in `install.ps1` beside it. `python scripts/pin_install_release.py <version>` writes both, so don't edit them by hand. The setup card (`LocalExecutorSetup.tsx`) shows the commands that run the scripts. A change only reaches users once a release holds it and that pin moves. `python scripts/prove_install_script.py --archive dist/autogpt-shim-<version>-<target>.tar.gz` runs the card's command for real with a build you made, in home folders of its own (on Windows it also changes the account's Path in the registry, and puts it back); CI runs it on Linux, macOS and Windows.

## Rules

- It runs on people's computers with their permissions. Read `docs/SECURITY.md` before changing anything that touches files, commands, credentials or the network.
- Keep it working on Windows, macOS and Linux (`docs/CROSS_PLATFORM.md`).
- Keep it working with no Python to start. In the standalone download `sys.executable` is the shim itself, so code that starts the shim again, or a short script in a process of its own, gets the command from `autogpt_local_executor/packaged.py` (`shim_command`, `script_command`), never from `sys.executable` with `-m` or `-c`. A package the shim imports by a name PyInstaller can't see (through a string, or only inside a script's text) is named in `packaging/standalone/autogpt-shim.spec`, and a new requirement is resolved into `packaging/standalone/requirements.txt`.
- Text that reaches the platform UI or Otto follows the root `AGENTS.md` "User-facing copy" rules.
