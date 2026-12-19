#!/usr/bin/env bash
# Tests the GitHub App step of setup-autogpt.sh: the env-file helpers and
# configure_github_app, without running the rest of the installer.
set -Eeuo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/setup-autogpt.sh"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

# Load only the functions under test; sourcing the script would run main.
for fn in set_env_value get_env_value configure_github_app; do
	eval "$(awk -v fn="${fn}" 'index($0, fn "() {") == 1 { on = 1 } on { print } on && $0 == "}" { exit }' "${script}")"
done
print_color() { printf '%s\n' "$2"; }
handle_error() {
	printf 'handle_error: %s\n' "$1" >&2
	return 1
}

failures=0
check() {
	local name="$1" expected="$2" actual="$3"
	if [ "${expected}" == "${actual}" ]; then
		printf 'ok   %s\n' "${name}"
	else
		printf 'FAIL %s\n  expected: %s\n  actual:   %s\n' "${name}" "${expected}" "${actual}" >&2
		failures=$((failures + 1))
	fi
}

new_repo() {
	REPO_DIR="${work}/repo-$1"
	mkdir -p "${REPO_DIR}/autogpt_platform/backend"
	ENV_FILE="${REPO_DIR}/autogpt_platform/backend/.env"
	printf 'A=1\nGITHUB_CLIENT_ID=\nGITHUB_CLIENT_SECRET=\nGITHUB_APP_SLUG=\nB=2\n' >"${ENV_FILE}"
	GITHUB_CLIENT_ID_ARG=""
	GITHUB_CLIENT_SECRET_ARG=""
	GITHUB_APP_SLUG_ARG=""
}

# set_env_value replaces a blank line in place and leaves the rest alone.
new_repo replace
set_env_value "${ENV_FILE}" GITHUB_CLIENT_ID "Iv1.abc"
check "replaces a blank value in place" \
	$'A=1\nGITHUB_CLIENT_ID="Iv1.abc"\nGITHUB_CLIENT_SECRET=\nGITHUB_APP_SLUG=\nB=2' "$(cat "${ENV_FILE}")"

# ...appends a key that is missing...
set_env_value "${ENV_FILE}" NEW_KEY "x"
check "appends a missing key" 'NEW_KEY="x"' "$(tail -n1 "${ENV_FILE}")"

# ...and does not mistake a longer key for the one asked for.
printf 'GITHUB_CLIENT_ID_OLD=keep\n' >>"${ENV_FILE}"
set_env_value "${ENV_FILE}" GITHUB_CLIENT_ID "second"
check "matches the whole key" 'GITHUB_CLIENT_ID_OLD=keep' "$(tail -n1 "${ENV_FILE}")"
check "reads the value back" 'second' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"

# A secret with characters that are special to sed, awk and the shell is kept as is.
tricky='p&ss\w/ord$1 "q" #x'
set_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET "${tricky}"
check "keeps awkward characters" "\"${tricky}\"" "$(grep '^GITHUB_CLIENT_SECRET=' "${ENV_FILE}" | cut -d= -f2-)"

# Flags wire all three settings in.
new_repo flags
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_ARG="s3cret"
GITHUB_APP_SLUG_ARG="my-autogpt"
configure_github_app </dev/null >/dev/null
check "flags set the client id" 'Iv1.abc' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"
check "flags set the client secret" 's3cret' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET)"
check "flags set the app slug" 'my-autogpt' "$(get_env_value "${ENV_FILE}" GITHUB_APP_SLUG)"

# A re-run never overwrites what is already there.
GITHUB_CLIENT_ID_ARG="other"
GITHUB_CLIENT_SECRET_ARG="other"
GITHUB_APP_SLUG_ARG="other"
configure_github_app </dev/null >/dev/null
check "an existing setup is left alone" 'Iv1.abc' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"

# Nothing is asked, and nothing written, when there is no terminal.
new_repo quiet
before="$(cat "${ENV_FILE}")"
configure_github_app </dev/null >/dev/null
check "no terminal and no flags writes nothing" "${before}" "$(cat "${ENV_FILE}")"

# Two of the three is not enough to sign anyone in.
new_repo partial
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_ARG="s3cret"
before="$(cat "${ENV_FILE}")"
configure_github_app </dev/null >/dev/null
check "a partial set writes nothing" "${before}" "$(cat "${ENV_FILE}")"

if [ "${failures}" -ne 0 ]; then
	printf '%s check(s) failed\n' "${failures}" >&2
	exit 1
fi
printf 'all checks passed\n'
