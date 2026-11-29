#!/usr/bin/env bash
# Install one version of Poetry with its official installer, and try again
# when the network drops.
#
# The installer reads Poetry's metadata from PyPI once, with no retry of its
# own. A TLS handshake to PyPI that hangs and then drops (ssl.SSLEOFError,
# UNEXPECTED_EOF_WHILE_READING) failed CI jobs here before any test ran, and
# took pull requests out of the merge queue. A failed run removes its partial
# install, so running it again is safe.
#
# The installer is saved to a file first, never piped into Python: with a pipe,
# a download that fails runs an empty script, which passes and leaves no Poetry.
#
# Usage: install_poetry.sh <version>
set -euo pipefail

version="${1:?usage: install_poetry.sh <poetry version>}"

# Seconds to wait before each further attempt, after the first one fails.
RETRY_DELAYS=(10 30 60)

installer="$(mktemp)"
trap 'rm -f "$installer"' EXIT

curl --fail --silent --show-error --location \
  --retry 5 --retry-all-errors --retry-delay 5 \
  --output "$installer" https://install.python-poetry.org

for delay in "${RETRY_DELAYS[@]}"; do
  if POETRY_VERSION="$version" python3 "$installer"; then
    exit 0
  fi
  echo "Installing Poetry ${version} failed. Trying again in ${delay} seconds..."
  sleep "$delay"
done

POETRY_VERSION="$version" python3 "$installer"
