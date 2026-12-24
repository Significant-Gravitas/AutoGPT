#!/usr/bin/env bash
# Install one version of Poetry with its official installer, and try again
# when the network fails.
#
# The installer reads Poetry's metadata from PyPI with no retry and no timeout
# of its own, so one dropped or stalled connection fails the install or hangs
# it. A run that fails removes its partial install, so another run is safe.
#
# The installer is saved to a file first, never piped into Python: with a pipe,
# a download that fails runs an empty script, which passes and leaves no Poetry.
#
# Usage: install_poetry.sh <version>
set -euo pipefail

version="${1:?usage: install_poetry.sh <poetry version>}"

# Seconds to wait before each further attempt, after the first one fails.
RETRY_DELAYS=(10 30 60)
# The longest one installer run may take. A normal run takes well under a
# minute; the tests set a shorter limit.
ATTEMPT_SECONDS="${POETRY_INSTALL_ATTEMPT_SECONDS:-180}"

# A directory of its own: Python puts a script's directory first on sys.path.
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
installer="$workdir/install-poetry.py"

curl --fail --silent --show-error --location --proto '=https' \
  --connect-timeout 15 --max-time 60 \
  --retry 5 --retry-all-errors --retry-delay 5 \
  --output "$installer" https://install.python-poetry.org

run_installer() {
  if command -v timeout >/dev/null; then
    POETRY_VERSION="$version" timeout "$ATTEMPT_SECONDS" python3 "$installer"
  else
    POETRY_VERSION="$version" python3 "$installer"
  fi
}

for delay in "${RETRY_DELAYS[@]}"; do
  if run_installer; then
    exit 0
  fi
  echo "Installing Poetry ${version} failed. Trying again in ${delay} seconds..."
  sleep "$delay"
done

# The last attempt, outside the loop: its exit status is the step's.
run_installer
