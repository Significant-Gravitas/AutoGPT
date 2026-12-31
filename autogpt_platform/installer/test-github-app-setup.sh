#!/usr/bin/env bash
# Tests the GitHub App step of setup-autogpt.sh: the env-file helpers and
# configure_github_app, without running the rest of the installer.
set -Eeuo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/setup-autogpt.sh"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

# Load only the functions under test; sourcing the script would run main.
for fn in env_awk_lib set_env_value get_env_value configure_github_app; do
	eval "$(awk -v fn="${fn}" 'index($0, fn "() {") == 1 { on = 1 } on { print } on && $0 == "}" { exit }' "${script}")"
done
print_color() { printf '%s\n' "$2"; }
handle_error() {
	printf 'handle_error: %s\n' "$1" >&2
	exit 1 # like the installer's, which stops the run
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
	# Exported because configure_github_app, loaded through eval above, reads them.
	export GITHUB_CLIENT_ID_ARG="" GITHUB_CLIENT_SECRET_FILE_ARG="" GITHUB_APP_SLUG_ARG=""
}

# The secret is only ever passed as a file, never on the command line.
secret_file() {
	printf '%s\n' "$1" >"${work}/secret-$1"
	printf '%s' "${work}/secret-$1"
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

# A secret with quotes, backslashes and other awkward characters reads back as
# the same text, from a line a dotenv reader decodes the same way.
tricky='p&ss\w/ord "q" \\n #x'
set_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET "${tricky}"
check "keeps awkward characters" "${tricky}" "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET)"
check "escapes quotes and backslashes" 'GITHUB_CLIENT_SECRET="p&ss\\w/ord \"q\" \\\\n #x"' \
	"$(grep '^GITHUB_CLIENT_SECRET=' "${ENV_FILE}")"

# A value that cannot be stored faithfully is refused and the file is left alone.
before="$(cat "${ENV_FILE}")"
if set_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET 'has$dollar' 2>/dev/null; then rc=0; else rc=1; fi
check "a dollar sign is refused" 1 "${rc}"
check "a refused value changes nothing" "${before}" "$(cat "${ENV_FILE}")"
check "no temporary file is left behind" 1 "$(find "$(dirname "${ENV_FILE}")" -type f | wc -l | tr -d ' ')"

# Empty quotes are an empty value, whichever quote is used.
printf "ONE=''\nTWO=\"\"\nTHREE='x y'\n" >"${ENV_FILE}"
check "single-quoted empty is empty" '' "$(get_env_value "${ENV_FILE}" ONE)"
check "double-quoted empty is empty" '' "$(get_env_value "${ENV_FILE}" TWO)"
check "single-quoted value is unwrapped" 'x y' "$(get_env_value "${ENV_FILE}" THREE)"

# Assignments are read as a dotenv reader would: blanks around the `=`, an
# `export` prefix and trailing comments.
printf 'ONE = Iv1.spaced\nexport TWO=Iv1.exported # note\nTHREE="" # optional\nFOUR=a#b\nFIVE="q # not a comment" # c\n' >"${ENV_FILE}"
check "blanks around the equals sign" 'Iv1.spaced' "$(get_env_value "${ENV_FILE}" ONE)"
check "an export prefix and a comment" 'Iv1.exported' "$(get_env_value "${ENV_FILE}" TWO)"
check "empty quotes then a comment are empty" '' "$(get_env_value "${ENV_FILE}" THREE)"
check "a hash without a blank before it stays" 'a#b' "$(get_env_value "${ENV_FILE}" FOUR)"
check "a hash inside quotes stays" 'q # not a comment' "$(get_env_value "${ENV_FILE}" FIVE)"
set_env_value "${ENV_FILE}" ONE "replaced"
check "a spaced assignment is replaced in place" 'replaced' "$(get_env_value "${ENV_FILE}" ONE)"
check "and not appended again" 1 "$(grep -c '^ *\(export \)\{0,1\}ONE *=' "${ENV_FILE}")"

# Compose takes the last assignment of a key, so that is the one read, and a
# write leaves no other assignment behind to override it.
printf 'ONE=\nA=1\nONE=Iv1.last\n' >"${ENV_FILE}"
check "the last assignment wins" 'Iv1.last' "$(get_env_value "${ENV_FILE}" ONE)"
set_env_value "${ENV_FILE}" ONE "new"
check "a write replaces every assignment" $'ONE="new"\nA=1' "$(cat "${ENV_FILE}")"

# GNU awk in POSIX mode does not read \x escapes.
printf "ONE=''\n" >"${ENV_FILE}"
check "single quotes are read in POSIX mode" '' "$(POSIXLY_CORRECT=1 get_env_value "${ENV_FILE}" ONE)"
check "awk programs use no hex escapes" 0 "$(grep -c '\\x[0-9a-fA-F][0-9a-fA-F]' "${script}")"

# Flags wire all three settings in.
new_repo flags
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_FILE_ARG="$(secret_file s3cret)"
GITHUB_APP_SLUG_ARG="my-autogpt"
configure_github_app </dev/null >/dev/null
check "flags set the client id" 'Iv1.abc' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"
check "flags set the client secret" 's3cret' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET)"
check "flags set the app slug" 'my-autogpt' "$(get_env_value "${ENV_FILE}" GITHUB_APP_SLUG)"

check "no flag takes the secret itself" 0 "$(grep -c -e '--github-client-secret=' "${script}")"

# A secret file without a trailing newline, or saved on Windows, reads the same.
new_repo crlf
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_APP_SLUG_ARG="my-autogpt"
printf 'w1nd\r\n' >"${work}/secret-crlf"
GITHUB_CLIENT_SECRET_FILE_ARG="${work}/secret-crlf"
configure_github_app </dev/null >/dev/null
check "a CRLF secret file is read" 'w1nd' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET)"

new_repo nonewline
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_APP_SLUG_ARG="my-autogpt"
printf 'bare' >"${work}/secret-bare"
GITHUB_CLIENT_SECRET_FILE_ARG="${work}/secret-bare"
configure_github_app </dev/null >/dev/null
check "an unterminated secret file is read" 'bare' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET)"

# A relative path is the user's, though the installer changes directory before
# it reads the file. This runs the installer's own flag loop.
new_repo relative
mkdir -p "${work}/invoked-from"
printf 'rel\n' >"${work}/invoked-from/secret"
flags="$(awk '$0 == "for arg in \"$@\"; do" { on = 1 } on { print } on && $0 == "done" { exit }' "${script}")"
(
	cd "${work}/invoked-from"
	set -- --github-client-id=Iv1.abc --github-client-secret-file=secret --github-app-slug=my-autogpt
	eval "${flags}"
	cd "${REPO_DIR}"
	configure_github_app </dev/null >/dev/null
) || true
check "a relative secret file path is read" 'rel' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_SECRET)"

new_repo missingfile
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_APP_SLUG_ARG="my-autogpt"
GITHUB_CLIENT_SECRET_FILE_ARG="${work}/nope"
before="$(cat "${ENV_FILE}")"
if (configure_github_app </dev/null >/dev/null 2>&1); then rc=0; else rc=1; fi
check "an unreadable secret file is reported" 1 "${rc}"
check "and writes nothing" "${before}" "$(cat "${ENV_FILE}")"

# A re-run never overwrites what is already there.
new_repo rerun
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_FILE_ARG="$(secret_file s3cret)"
GITHUB_APP_SLUG_ARG="my-autogpt"
configure_github_app </dev/null >/dev/null
GITHUB_CLIENT_ID_ARG="other"
GITHUB_CLIENT_SECRET_FILE_ARG="$(secret_file other)"
GITHUB_APP_SLUG_ARG="other"
configure_github_app </dev/null >/dev/null
check "an existing setup is left alone" 'Iv1.abc' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"

# Empty quotes in the file do not count as already set up.
new_repo emptyquotes
printf "GITHUB_CLIENT_ID=''\n" >"${ENV_FILE}"
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_FILE_ARG="$(secret_file s3cret)"
GITHUB_APP_SLUG_ARG="my-autogpt"
configure_github_app </dev/null >/dev/null
check "empty quotes are filled in" 'Iv1.abc' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"

# If the last of the three cannot be written, none of them is.
new_repo atomic
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_FILE_ARG="$(secret_file s3cret)"
GITHUB_APP_SLUG_ARG='bad$slug'
before="$(cat "${ENV_FILE}")"
if (configure_github_app </dev/null >/dev/null 2>&1); then rc=0; else rc=1; fi
check "a failed write is reported" 1 "${rc}"
check "a failed write leaves the old file" "${before}" "$(cat "${ENV_FILE}")"
check "so a retry is still possible" '' "$(get_env_value "${ENV_FILE}" GITHUB_CLIENT_ID)"

# Nothing is asked, and nothing written, when there is no terminal.
new_repo quiet
before="$(cat "${ENV_FILE}")"
configure_github_app </dev/null >/dev/null
check "no terminal and no flags writes nothing" "${before}" "$(cat "${ENV_FILE}")"

# Two of the three is not enough to sign anyone in.
new_repo partial
GITHUB_CLIENT_ID_ARG="Iv1.abc"
GITHUB_CLIENT_SECRET_FILE_ARG="$(secret_file s3cret)"
before="$(cat "${ENV_FILE}")"
configure_github_app </dev/null >/dev/null
check "a partial set writes nothing" "${before}" "$(cat "${ENV_FILE}")"

if [ "${failures}" -ne 0 ]; then
	printf '%s check(s) failed\n' "${failures}" >&2
	exit 1
fi
printf 'all checks passed\n'
