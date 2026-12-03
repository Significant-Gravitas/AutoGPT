#!/usr/bin/env bash
# Install one version of Poetry in a dedicated venv from hash-pinned wheels
# resolved out of poetry.lock, and try again when the network fails.
#
# Never fetches or runs an unverified remote bootstrap script: every wheel in
# Poetry's dependency closure is installed via `pip --require-hashes --only-binary :all:`
# against the SHA-256 digests recorded in poetry.lock.
#
# Usage: install_poetry.sh <version>
set -euo pipefail

version="${1:?usage: install_poetry.sh <poetry version>}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${GITHUB_WORKSPACE:-$(cd "$script_dir/../../.." && pwd)}"
lockfile="${POETRY_LOCKFILE:-$repo_root/autogpt_platform/backend/poetry.lock}"
fallback_requirements=""
if [ -z "${POETRY_LOCKFILE:-}" ]; then
  fallback_requirements="$script_dir/poetry-${version}-requirements.txt"
fi
venv_dir="${POETRY_VENV_DIR:-$HOME/.local/share/pypoetry/venv}"
bin_dir="${POETRY_BIN_DIR:-$HOME/.local/bin}"

if [ ! -f "$lockfile" ] && [ ! -f "$fallback_requirements" ]; then
  echo "Error: Poetry lockfile not found at ${lockfile}." >&2
  exit 1
fi

# Seconds to wait before each further attempt, after the first one fails.
RETRY_DELAYS=(10 30 60)
# The longest one pip install attempt may take. A normal run takes well under
# a minute; the tests set a shorter limit.
ATTEMPT_SECONDS="${POETRY_INSTALL_ATTEMPT_SECONDS:-180}"

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
requirements="$workdir/poetry-requirements.txt"

python3 - "$version" "$lockfile" "$fallback_requirements" > "$requirements" <<'PY'
import pathlib
import re
import sys
import tomllib

if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or higher is required to parse poetry.lock")

version, lock_path, fallback_path = sys.argv[1], sys.argv[2], sys.argv[3]


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def strip_extra_marker(marker: str, active_extras: set[str]) -> str | None:
    if not marker:
        return ""
    matched = re.findall(r'\bextra\s*==\s*["\']([^"\']+)["\']', marker)
    if not any(extra in active_extras for extra in matched):
        return None
    cleaned = re.sub(r'\s*\band\s+\bextra\s*==\s*["\'][^"\']+["\']', "", marker)
    cleaned = re.sub(r'\bextra\s*==\s*["\'][^"\']+["\']\s+and\s+', "", cleaned)
    cleaned = re.sub(r'\bextra\s*==\s*["\'][^"\']+["\']', "", cleaned).strip()
    if "extra" in cleaned:
        raise SystemExit(f"Unsupported extra marker in {lock_path}: {marker!r}")
    return cleaned


lock_file = pathlib.Path(lock_path)
data = tomllib.loads(lock_file.read_text(encoding="utf-8")) if lock_file.is_file() else {}
by_name: dict[str, list[dict]] = {}
for pkg in data.get("package", []):
    by_name.setdefault(normalize(pkg["name"]), []).append(pkg)

poetry_entries = [p for p in by_name.get("poetry", []) if p.get("version") == version]
if len(poetry_entries) != 1:
    if fallback_path and pathlib.Path(fallback_path).is_file():
        sys.stdout.write(pathlib.Path(fallback_path).read_text(encoding="utf-8"))
        raise SystemExit(0)
    found = ", ".join(p.get("version", "?") for p in by_name.get("poetry", [])) or "none"
    raise SystemExit(
        f"Error: poetry=={version} not found in {lock_path} (found: {found}); "
        "set POETRY_LOCKFILE to the matching lockfile."
    )

selected: dict[str, dict] = {"poetry": poetry_entries[0]}
paths: dict[str, list[str]] = {"poetry": [""]}
queue: list[tuple[str, frozenset[str], str, tuple[str, ...]]] = [
    ("poetry", frozenset(), "", ("poetry",))
]
seen_states = {("poetry", frozenset(), "")}

while queue:
    name, req_extras, cur_marker, trail = queue.pop(0)
    pkg = selected[name]
    for dep, raw_spec in pkg.get("dependencies", {}).items():
        dname = normalize(dep)
        if dname in trail:
            continue
        specs = raw_spec if isinstance(raw_spec, list) else [raw_spec]
        for spec in specs:
            dep_marker = ""
            d_extras: frozenset[str] = frozenset()
            if isinstance(spec, dict):
                if spec.get("optional"):
                    dep_marker = strip_extra_marker(
                        spec.get("markers", ""), set(req_extras)
                    )
                    if dep_marker is None:
                        continue
                else:
                    dep_marker = spec.get("markers", "")
                d_extras = frozenset(spec.get("extras", []))
            next_marker = (
                f"({cur_marker}) and ({dep_marker})"
                if (cur_marker and dep_marker)
                else (cur_marker or dep_marker)
            )
            paths.setdefault(dname, []).append(next_marker)
            if dname not in selected:
                entries = by_name.get(dname, [])
                if len(entries) != 1:
                    raise SystemExit(
                        f"Error: expected 1 entry for {dname} in {lock_path}, found {len(entries)}"
                    )
                selected[dname] = entries[0]
            state = (dname, d_extras, next_marker)
            if state not in seen_states:
                seen_states.add(state)
                queue.append((dname, d_extras, next_marker, trail + (dname,)))

for name in sorted(selected):
    pkg = selected[name]
    source_type = (pkg.get("source") or {}).get("type")
    if source_type not in (None, "legacy"):
        raise SystemExit(
            f"Error: unsupported source type {source_type!r} for {pkg['name']} in {lock_path}"
        )
    hashes = sorted(
        {
            file["hash"]
            for file in pkg.get("files", [])
            if file.get("file", "").endswith(".whl")
            and file.get("hash", "").startswith("sha256:")
        }
    )
    if not hashes:
        raise SystemExit(
            f"Error: no .whl sha256 hashes for {pkg['name']}=={pkg['version']} in {lock_path}"
        )
    exprs = list(dict.fromkeys(paths[name]))
    marker_part = "" if "" in exprs else " ; " + " or ".join(f"({e})" for e in exprs)
    print(f"{pkg['name']}=={pkg['version']}{marker_part} \\")
    for idx, digest in enumerate(hashes):
        suffix = " \\" if idx + 1 < len(hashes) else ""
        print(f"    --hash={digest}{suffix}")
PY

run_installer() {
  rm -rf "$venv_dir"
  python3 -m venv "$venv_dir"
  local pip_args=(
    -m pip install
    --disable-pip-version-check
    --no-cache-dir
    --no-input
    --require-hashes
    --only-binary :all:
    --retries 5
    --timeout 30
    -r "$requirements"
  )
  if command -v timeout >/dev/null; then
    timeout "$ATTEMPT_SECONDS" "$venv_dir/bin/python" "${pip_args[@]}"
  else
    "$venv_dir/bin/python" "${pip_args[@]}"
  fi
}

link_poetry() {
  mkdir -p "$bin_dir"
  ln -sf "$venv_dir/bin/poetry" "$bin_dir/poetry"
  if [ -n "${GITHUB_PATH:-}" ]; then
    printf '%s\n' "$bin_dir" >> "$GITHUB_PATH"
  fi
}

cleanup_failed_install() {
  rm -rf "$venv_dir"
  if [ -L "$bin_dir/poetry" ] && [ ! -e "$bin_dir/poetry" ]; then
    rm -f "$bin_dir/poetry"
  fi
}

for delay in "${RETRY_DELAYS[@]}"; do
  if run_installer; then
    link_poetry
    exit 0
  fi
  cleanup_failed_install
  echo "Installing Poetry ${version} failed. Trying again in ${delay} seconds..."
  sleep "$delay"
done

# The last attempt, outside the loop: its exit status is the step's.
if run_installer; then
  link_poetry
else
  status=$?
  cleanup_failed_install
  exit "$status"
fi
