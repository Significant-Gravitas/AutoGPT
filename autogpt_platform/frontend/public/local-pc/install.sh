#!/bin/sh
# Installs the AutoGPT Local PC executor (`autogpt-shim`) on macOS and Linux:
#
#     curl --proto '=https' --tlsv1.2 -fsSL '<your AutoGPT address>/local-pc/install.sh' | sh
#
# (The setup card shows it with the deployment's address, and without --proto
# and --tlsv1.2 only for an address on this computer itself over plain HTTP.)
#
# Nothing has to be installed first. The script keeps a pinned copy of uv
# (https://docs.astral.sh/uv/) in a folder of its own, checks the download
# against the SHA-256 below, and has it install the executor on a Python
# that uv downloads. A uv or a Python you already have is left alone. Run
# the command again to update.
#
# Computer use needs more packages. Either of these includes them:
#
#     curl ... '<address>/local-pc/install.sh' | sh -s -- --computer-use
#     curl ... '<address>/local-pc/install.sh' | AUTOGPT_SHIM_INSTALL_COMPUTER_USE=1 sh
#
# An update keeps them. --no-computer-use, or the variable set to 0, leaves
# them out again. AUTOGPT_SHIM_INSTALL_SPEC installs another build of the
# executor: the package's name, then " @ " and where the build comes from.
#
# install.ps1 beside this file does the same on Windows. The two pin the
# same uv, the same checksums and the same executor, which
# local_executor/tests/test_install_scripts.py checks.

set -eu

# What this deployment installs. A release changes this line, and the moment
# under it: the packages the executor needs are taken as the package index
# had them then, so that what is installed is what was tried with this pin.
COMPANION_SPEC='autogpt-local-executor @ https://github.com/Significant-Gravitas/AutoGPT/archive/bc661985c58cbadf785fd07fb0936550d0f0942d.zip#subdirectory=local_executor'
COMPANION_PACKAGES_AS_OF='2026-11-29T00:00:00Z'
COMPANION_PYTHON='3.12'

UV_VERSION='0.13.10'
# Each archive of that release, from its sha256.sum.
UV_SHA256SUMS='
e419bf07533bdbf48795fc793601c834dd79db57a8c49ce8e25cfe3a8639958d  uv-aarch64-apple-darwin.tar.gz
153e03197588204c04fc4c81cc4bafbfa4280222a385e4ee36a87aeec0ae63b4  uv-x86_64-apple-darwin.tar.gz
14590f644805a6234ffe071154340669e38137f38e60aa9629690119704107d2  uv-aarch64-unknown-linux-gnu.tar.gz
bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c  uv-x86_64-unknown-linux-gnu.tar.gz
68174084fe40b6300361c5b2038066120dc62c92920c22a0f31f6fc74b066b57  uv-aarch64-unknown-linux-musl.tar.gz
5597970380083a340b7983af05a84824b4db1c62b7059c796935b7fd6dc95fd2  uv-x86_64-unknown-linux-musl.tar.gz
f223bcd3fa010174ffeeb885cc1d5334bb81388640c65baa5b8b42b47017337e  uv-aarch64-pc-windows-msvc.zip
297b3881fe1adfb922becc2c1613202abb41dc83ea5ff43d472aa087ca1f8683  uv-x86_64-pc-windows-msvc.zip
'
UV_RELEASES='https://github.com/astral-sh/uv/releases/download'

COMPANION='autogpt-local-executor'
MANUAL_INSTALL='https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#install-alpha'

work=''

say() {
    printf '%s\n' "$*"
}

fail() {
    printf '\nAutoGPT Local PC install failed: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [ -n "$work" ]; then
        rm -rf "$work" 2>/dev/null || true
    fi
}

read_options() {
    computer_use=keep
    case "$(printf '%s' "${AUTOGPT_SHIM_INSTALL_COMPUTER_USE:-}" | tr '[:upper:]' '[:lower:]')" in
        '') ;;
        1 | true | yes | on) computer_use=yes ;;
        0 | false | no | off) computer_use=no ;;
        *) fail "AUTOGPT_SHIM_INSTALL_COMPUTER_USE is \"$AUTOGPT_SHIM_INSTALL_COMPUTER_USE\", which says neither yes nor no. Set it to 1 or 0 and run the command again." ;;
    esac
    for option in "$@"; do
        case "$option" in
            --computer-use) computer_use=yes ;;
            --no-computer-use) computer_use=no ;;
            *) fail "\"$option\" is not an option of this installer. Its options are --computer-use and --no-computer-use." ;;
        esac
    done
    spec=${AUTOGPT_SHIM_INSTALL_SPEC:-$COMPANION_SPEC}
    # No release is on PyPI yet, so a bare name there could be anyone's package: relax this when one is.
    case "$spec" in
        "$COMPANION"*) from=${spec#"$COMPANION"} ;;
        *) from='' ;;
    esac
    spec_extras=''
    case "$from" in
        "["?*"] @ "?*)
            spec_extras=${from#"["}
            spec_extras=${spec_extras%%"]"*}
            from=${from#*"]"}
            ;;
    esac
    case "$spec_extras" in
        *[!A-Za-z0-9._,-]*) from='' ;;
    esac
    case "$from" in
        " @ "?*) ;;
        *) fail "AUTOGPT_SHIM_INSTALL_SPEC is \"$spec\", but it has to be the package's name, then \" @ \" and where the package comes from, as in \"$COMPANION @ <address or folder>\". Correct it and run the command again." ;;
    esac
}

unsupported() {
    fail "this installer has no build for $(uname -s) on $(uname -m). Install the Local PC executor with pipx instead: $MANUAL_INSTALL"
}

uses_musl() {
    # musl's ldd names itself; glibc's names GNU libc.
    case "$(ldd --version 2>&1 || true)" in
        *musl*) return 0 ;;
    esac
    return 1
}

find_target() {
    case "$(uname -m)" in
        x86_64 | amd64) cpu=x86_64 ;;
        aarch64 | arm64) cpu=aarch64 ;;
        *) unsupported ;;
    esac
    case "$(uname -s)" in
        Darwin)
            # A shell under Rosetta reports x86_64 on an Apple silicon Mac.
            if [ "$cpu" = x86_64 ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
                cpu=aarch64
            fi
            target=$cpu-apple-darwin
            ;;
        Linux)
            # Neither build runs on Android, or on a 32-bit system under a
            # 64-bit kernel.
            if [ "$(uname -o 2>/dev/null || true)" = Android ] || [ "$(getconf LONG_BIT 2>/dev/null || echo 64)" != 64 ]; then
                unsupported
            fi
            if uses_musl; then
                target=$cpu-unknown-linux-musl
            else
                target=$cpu-unknown-linux-gnu
            fi
            ;;
        MINGW* | MSYS* | CYGWIN*)
            fail "this is the installer for macOS and Linux. On Windows, run the PowerShell command from AutoGPT's Local PC setup instead."
            ;;
        *) unsupported ;;
    esac
}

download() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --proto '=https' --tlsv1.2 --retry 3 -o "$2" "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$2" "$1"
    else
        fail "this computer has neither curl nor wget to download with. Install one of them and run the command again."
    fi
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d ' ' -f 1
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 -r "$1" | cut -d ' ' -f 1
    fi
}

pinned_sha256() {
    printf '%s\n' "$UV_SHA256SUMS" | while read -r sum name; do
        if [ "$name" = "$1" ]; then
            printf '%s\n' "$sum"
        fi
    done
}

uv_runs() {
    [ -x "$uv" ] && [ "$("$uv" --version 2>/dev/null | cut -d ' ' -f 2)" = "$UV_VERSION" ]
}

fetch_uv() {
    archive=uv-$1.tar.gz
    url=$UV_RELEASES/$UV_VERSION/$archive
    expected=$(pinned_sha256 "$archive")
    say "Downloading uv $UV_VERSION ($1)..."
    download "$url" "$work/$archive" ||
        fail "could not download $url. Check that this computer can reach github.com, then run the command again."
    actual=$(sha256_of "$work/$archive")
    if [ -z "$actual" ]; then
        fail "this computer has no sha256sum, shasum or openssl to check the download with. Install one of them and run the command again."
    fi
    if [ -z "$expected" ] || [ "$actual" != "$expected" ]; then
        fail "the uv download does not match its pinned checksum (expected ${expected:-none}, got $actual), so nothing was installed. Run the command again, and if it fails the same way, tell whoever runs your AutoGPT."
    fi
    tar -xzf "$work/$archive" -C "$work" ||
        fail "could not unpack $archive. Check that tar and gzip are installed and that the disk is not full, then run the command again."
    if uv_runs; then
        # Another run put its copy in place while this one was downloading:
        # that one is used, and this one goes with the working folder.
        return
    fi
    # File by file, each put in place in one step, so that a uv another run
    # is executing is never removed from under it.
    if ! mkdir -p "$uv_dir" || ! mv -f "$work/uv-$1"/* "$uv_dir"/; then
        fail "could not write to $uv_root. Check its permissions and that the disk is not full, then run the command again."
    fi
}

ensure_uv() {
    if uv_runs; then
        return
    fi
    fetch_uv "$target"
    if uv_runs; then
        return
    fi
    case "$target" in
        *-unknown-linux-gnu)
            # A C library older than that build needs. The musl build is
            # static, so it runs here too.
            say "That build does not run on this system. Trying the static one."
            fetch_uv "${target%-gnu}-musl"
            if uv_runs; then
                return
            fi
            ;;
    esac
    rm -rf "$uv_dir" 2>/dev/null || true
    fail "the uv that was downloaded does not run on this computer. Install the Local PC executor with pipx instead: $MANUAL_INSTALL"
}

is_there() {
    # Whether process $1 exists. kill can only ask about this account's own
    # processes; another account's shows in /proc, or to ps.
    kill -0 "$1" 2>/dev/null || [ -e "/proc/$1" ] || ps -p "$1" >/dev/null 2>&1
}

clear_working_folders() {
    # What runs that were killed left behind. Each run's folder says which
    # process made it. A folder whose process is still there is left,
    # however old it is: its run may be at work in another terminal. One
    # whose process has gone is removed. One that names no process, from a
    # run killed before it could, is removed once it is an hour old.
    for left in "$base"/.install.*; do
        [ -d "$left" ] || continue
        owner=''
        if [ -f "$left/pid" ]; then
            read -r owner <"$left/pid" || true
        fi
        case "$owner" in
            '' | 0* | *[!0-9]* | ???????????*)
                find "$left" -prune -mmin +60 -exec rm -rf {} \; 2>/dev/null || true
                ;;
            *)
                is_there "$owner" || rm -rf "$left" 2>/dev/null || true
                ;;
        esac
    done
}

with_computer_use() {
    case ",$spec_extras," in
        *,computer-use,*) printf '%s\n' "$spec" ;;
        ,,) printf '%s\n' "${COMPANION}[computer-use]${spec#"$COMPANION"}" ;;
        *) printf '%s\n' "${COMPANION}[computer-use,${spec#"${COMPANION}["}" ;;
    esac
}

real_folder() {
    (cd "$1" 2>/dev/null && pwd -P)
}

report() {
    say ""
    say "Installed $version:"
    say "  $shim"
    if [ "$computer_use" = yes ]; then
        say "It includes the packages computer use needs."
    fi
    if [ "$had_companion" = yes ]; then
        say "If the executor is running, restart it to use this install."
    fi
    say ""
    found=$(command -v autogpt-shim 2>/dev/null || true)
    if [ -z "$found" ]; then
        if profile=$("$uv" tool update-shell 2>&1); then
            say "Open a new terminal for the next step: $bin_dir was just added to your PATH, and this terminal does not have it yet."
        else
            case "$profile" in
                *up-to-date*)
                    say "Open a new terminal for the next step: your shell's profile already adds $bin_dir to your PATH, and this terminal does not have it yet."
                    ;;
                *)
                    say "$bin_dir is not on your PATH, and your shell's profile could not be changed to add it. Add this line to that profile, then open a new terminal:"
                    say "  export PATH=\"$bin_dir:\$PATH\""
                    say "(uv's reason: $(printf '%s' "$profile" | tr '\n' ' '))"
                    ;;
            esac
        fi
    elif [ "$(real_folder "$(dirname "$found")")" = "$(real_folder "$bin_dir")" ]; then
        say "autogpt-shim is on your PATH, so no new terminal is needed."
    else
        say "Another autogpt-shim comes first on your PATH: $found. Remove that one, or the commands AutoGPT shows will run it and not this install."
    fi
    say "Next, go back to AutoGPT and run the sign-in command it shows."
}

main() {
    read_options "$@"
    find_target
    if [ -z "${HOME:-}" ]; then
        fail "HOME is not set, so there is no folder to install into. Set it to your home folder and run the command again."
    fi
    case "${XDG_DATA_HOME:-}" in
        /*) data_home=$XDG_DATA_HOME ;;
        *) data_home=$HOME/.local/share ;;
    esac
    base=$data_home/$COMPANION
    uv_root=$base/uv
    uv_dir=$uv_root/$UV_VERSION
    uv=$uv_dir/uv

    trap cleanup EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    mkdir -p "$uv_root" ||
        fail "could not create $uv_root. Check its permissions and run the command again."
    clear_working_folders
    work=$(mktemp -d "$base/.install.XXXXXX") ||
        fail "could not create a working folder in $base. Check its permissions and that the disk is not full, then run the command again."
    printf '%s\n' "$$" >"$work/pid" ||
        fail "could not write to $work. Check its permissions and that the disk is not full, then run the command again."
    # A cache of this run's own, removed with the working folder: uv's shared
    # one would keep everything downloaded here.
    UV_CACHE_DIR=$work/cache
    export UV_CACHE_DIR
    # A setting of the person's own uv, beside which uv refuses --managed-python.
    unset UV_PYTHON_PREFERENCE

    ensure_uv
    for other in "$uv_root"/*; do
        if [ "$other" != "$uv_dir" ]; then
            rm -rf "$other" 2>/dev/null || true
        fi
    done

    listed=$("$uv" tool list --show-extras 2>/dev/null || true)
    had_companion=no
    if printf '%s\n' "$listed" | grep -q "^$COMPANION "; then
        had_companion=yes
    fi
    if [ "$computer_use" = keep ]; then
        computer_use=no
        if printf '%s\n' "$listed" | grep -q "^$COMPANION .*\[extras:.*computer-use"; then
            computer_use=yes
            say "Keeping computer use, which this install already has."
        fi
    fi
    requirement=$spec
    if [ "$computer_use" = yes ]; then
        requirement=$(with_computer_use)
    fi
    bin_dir=$("$uv" tool dir --bin) ||
        fail "uv could not say where it installs commands; its own message is above. Run the command again, or install with pipx instead: $MANUAL_INSTALL"

    say "Installing the Local PC executor. This downloads it, its packages and a Python for it, and can take a few minutes."
    # Copied out of the cache, which goes with the working folder, and resolved
    # as uv does by default. The person's own uv may be set to link into its
    # cache, which would leave an install of dangling links, or to take
    # pre-releases, which the executor's packages have not been run with.
    # With the commands' folder on PATH, uv has no advice to give about it.
    PATH="$bin_dir:$PATH" "$uv" tool install \
        --python "$COMPANION_PYTHON" --managed-python --force --reinstall \
        --link-mode copy --resolution highest --prerelease if-necessary-or-explicit \
        --exclude-newer "$COMPANION_PACKAGES_AS_OF" \
        "$requirement" ||
        fail "uv could not install the Local PC executor, and its own message above says why. If that is something you can put right, run the command again; otherwise install with pipx instead: $MANUAL_INSTALL"

    shim=$bin_dir/autogpt-shim
    version=$("$shim" --version 2>&1) ||
        fail "the Local PC executor was installed but does not start: \"$shim --version\" said \"$version\". Run the command again, or install with pipx instead: $MANUAL_INSTALL"
    report
}

main "$@"
