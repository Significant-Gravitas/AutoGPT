#!/bin/sh
# Installs the AutoGPT Local PC executor (`autogpt-shim`) on macOS and Linux:
#
#     curl --proto '=https' --tlsv1.2 -fsSL '<your AutoGPT address>/local-pc/install.sh' | sh
#
# The setup card shows it with the deployment's address. For an address on
# this computer itself over plain HTTP, which --proto and --tlsv1.2 would
# refuse, the card's command follows no redirect instead:
#
#     curl -fsSL --max-redirs 0 '<your AutoGPT address>/local-pc/install.sh' | sh
#
# Nothing has to be installed first, not even a Python. The script downloads
# one release of the executor for this computer: a folder that holds the
# program, a Python of its own and cua-driver for computer use. It checks
# the download against the SHA-256 below and runs it once before it changes
# anything. Each build gets a folder of its own under
# ~/.local/share/autogpt-local-executor/standalone/, and
# ~/.local/bin/autogpt-shim is a link to the one in use. Run the command
# again to update.
#
# AUTOGPT_SHIM_INSTALL_ARCHIVE installs a build that is not released, in
# place of the pinned download: the path of an archive that
# local_executor/scripts/build_standalone.py made for this computer.
#
# install.ps1 beside this file does the same on Windows. The two pin the
# same release, which local_executor/tests/test_install_scripts.py checks.

set -eu

# The release this deployment installs: its version, where its downloads
# are, and its SHA256SUMS. local_executor/scripts/pin_install_release.py
# writes these lines, the same in install.ps1. While no version is named
# here there is nothing to install.
SHIM_VERSION=''
SHIM_RELEASES='https://github.com/Significant-Gravitas/AutoGPT/releases/download'
SHIM_SHA256SUMS='
'

COMPANION='autogpt-local-executor'
MANUAL_INSTALL='https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#with-pipx'
# Where a build keeps computer use's driver (DRIVER_FOLDER in
# local_executor/scripts/build_standalone.py). An install without it is
# damaged, and is put in place again.
DRIVER='_internal/cua_driver/bin/cua-driver'
# Ends the line this script adds to a shell's profile, so that a second run
# finds it and adds nothing.
PROFILE_MARK='# Added by the AutoGPT Local PC installer'

work=''
new_link=''

say() {
    printf '%s\n' "$*"
}

fail() {
    printf '\nAutoGPT Local PC install failed: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [ -n "$new_link" ]; then
        rm -f "$new_link" 2>/dev/null || true
    fi
    if [ -n "$work" ]; then
        rm -rf "$work" 2>/dev/null || true
    fi
}

read_options() {
    for option in "$@"; do
        fail "\"$option\" is not an option of this installer, which has none. Run the command again without it."
    done
}

unsupported() {
    fail "this installer has no build for ${1:-$(uname -s) on $(uname -m)}. Install the Local PC executor with pipx instead: $MANUAL_INSTALL"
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
            if [ "$cpu" = aarch64 ]; then
                target=macos-arm64
            else
                target=macos-x86_64
            fi
            ;;
        Linux)
            # No build runs on Android, or on a 32-bit system under a 64-bit
            # kernel.
            if [ "$(uname -o 2>/dev/null || true)" = Android ] || [ "$(getconf LONG_BIT 2>/dev/null || echo 64)" != 64 ]; then
                unsupported
            fi
            # The builds are made for glibc.
            if uses_musl; then
                unsupported "Linux with the musl C library on $(uname -m)"
            fi
            target=linux-$cpu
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
        # wget can't be held to HTTPS past a redirect as curl is: GNU wget's
        # --https-only is for recursive downloads and lets a redirect to
        # plain HTTP through, and BusyBox wget stops at the option. The
        # pinned SHA-256 is what holds the download.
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
    else
        fail "this computer has no sha256sum, shasum or openssl to check the download with. Install one of them and run the command again."
    fi
}

pinned_sha256() {
    printf '%s\n' "$SHIM_SHA256SUMS" | while read -r sum name; do
        if [ "$name" = "$1" ]; then
            printf '%s\n' "$sum"
        fi
    done
}

choose_build() {
    # What to install: its archive's name, its version and its SHA-256.
    local_archive=${AUTOGPT_SHIM_INSTALL_ARCHIVE:-}
    if [ -n "$local_archive" ]; then
        if [ ! -f "$local_archive" ]; then
            fail "AUTOGPT_SHIM_INSTALL_ARCHIVE is \"$local_archive\", which is not a file on this computer. Set it to the path of an archive that build_standalone.py made, or unset it, and run the command again."
        fi
        archive=${local_archive##*/}
        version=${archive#autogpt-shim-}
        version=${version%"-$target.tar.gz"}
        case "$version" in
            *[!A-Za-z0-9.+]*) version='' ;;
        esac
        if [ -z "$version" ] || [ "$archive" != "autogpt-shim-$version-$target.tar.gz" ]; then
            fail "AUTOGPT_SHIM_INSTALL_ARCHIVE names \"$archive\", but a build for this computer is named autogpt-shim-<version>-$target.tar.gz. Give it that build, or unset it, and run the command again."
        fi
        sha=$(sha256_of "$local_archive") || exit 1
        if [ -z "$sha" ]; then
            fail "could not read $local_archive to take its SHA-256. Check the file and run the command again."
        fi
    else
        if [ -z "$SHIM_VERSION" ]; then
            fail "this AutoGPT has no release of the Local PC executor to install yet. Tell whoever runs your AutoGPT."
        fi
        version=$SHIM_VERSION
        archive=autogpt-shim-$version-$target.tar.gz
        sha=$(pinned_sha256 "$archive")
        if [ -z "$sha" ]; then
            fail "this AutoGPT's install script pins no checksum for $archive, so nothing was installed. Tell whoever runs your AutoGPT."
        fi
        # Before the download, which needs one of them.
        sha256_of /dev/null >/dev/null
    fi
    # One folder for each build, by its version and the start of its SHA-256.
    build=$builds/$version-$(printf '%s' "$sha" | cut -c 1-12)
    program=$build/autogpt-shim/autogpt-shim
}

check_command() {
    # $link is this installer's to replace only when it made it: a link to
    # a build of its own. $previous is that build's folder.
    had_install=no
    previous=''
    if [ -L "$link" ]; then
        names=$(readlink "$link" 2>/dev/null || true)
        case "$names" in
            "$builds"/?*/autogpt-shim/autogpt-shim)
                had_install=yes
                previous=${names#"$builds"/}
                previous=${previous%%/*}
                return
                ;;
            */"$COMPANION"/standalone/?*/autogpt-shim/autogpt-shim)
                # Its own as well, made while XDG_DATA_HOME named another
                # folder. That folder's builds are left where they are.
                had_install=yes
                return
                ;;
        esac
        fail "$link is a link to $names, which is not an install this command made, and installing would replace it. Remove the install it belongs to (pipx uninstall $COMPANION, for one made with pipx) or the link itself, then run the command again."
    fi
    if [ -e "$link" ]; then
        fail "$link is already there and is not an install this command made, and installing would replace it. Remove the install it belongs to (pipx uninstall $COMPANION, for one made with pipx) or the file itself, then run the command again."
    fi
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

is_whole() {
    # Whether the build in place starts and still has its driver.
    [ -f "$build/autogpt-shim/$DRIVER" ] && "$program" --version >/dev/null 2>&1
}

fetch_build() {
    # Leaves the build unpacked in $work/new, checked and run once. Nothing
    # that is installed has been touched yet.
    if [ -n "$local_archive" ]; then
        packed=$local_archive
        say "Installing the build in $local_archive..."
    else
        packed=$work/$archive
        url=$SHIM_RELEASES/local-executor-v$version/$archive
        say "Downloading the Local PC executor $version ($target)..."
        download "$url" "$packed" ||
            fail "could not download $url. Check that this computer can reach github.com, then run the command again."
        actual=$(sha256_of "$packed") || exit 1
        if [ "$actual" != "$sha" ]; then
            fail "the download does not match its pinned checksum (expected $sha, got ${actual:-none}), so it was removed and nothing was installed. Run the command again, and if it fails the same way, tell whoever runs your AutoGPT."
        fi
    fi
    if ! mkdir "$work/new" || ! tar -xzf "$packed" -C "$work/new"; then
        fail "could not unpack $archive. Check that tar and gzip are installed and that the disk is not full, then run the command again."
    fi
    for part in autogpt-shim "$DRIVER"; do
        if [ ! -f "$work/new/autogpt-shim/$part" ]; then
            fail "$archive does not hold the Local PC executor as this installer knows it (no autogpt-shim/$part inside), so nothing was installed. Tell whoever runs your AutoGPT."
        fi
    done
    # Before anything already installed is touched: a C library older than
    # the build needs, say, stops it here.
    if ! said=$("$work/new/autogpt-shim/autogpt-shim" --version 2>&1); then
        fail "the Local PC executor in $archive does not start on this computer (\"autogpt-shim --version\" said \"$said\"), so nothing was installed and nothing that was here has changed. Install it with pipx instead: $MANUAL_INSTALL"
    fi
}

place_build() {
    mkdir -p "$builds" ||
        fail "could not create $builds. Check its permissions and run the command again."
    if is_whole; then
        # Another run put the same build in place while this one was
        # downloading: that one is used, and this one goes with the working
        # folder.
        return
    fi
    if ! mkdir "$build" 2>/dev/null; then
        # The folder is there. If another run filled it this moment, that
        # copy is used. Otherwise what it held when this run looked is
        # damaged: that goes out in one step, and the new copy in. A folder
        # that held nothing then has nothing taken out of it, so a copy
        # another run puts there after the look is never moved away.
        held=no
        if [ -e "$build/autogpt-shim" ] || [ -L "$build/autogpt-shim" ]; then
            held=yes
        fi
        if is_whole; then
            return
        fi
        if [ "$held" = yes ]; then
            mv "$build/autogpt-shim" "$work/damaged" 2>/dev/null || true
        fi
    fi
    # In one step. Where another run's copy has landed since, mv would put
    # this one inside that folder, at the name of the program that is
    # there, and so fails: that run's copy stays as it is.
    if mv "$work/new/autogpt-shim" "$build/autogpt-shim" 2>/dev/null; then
        placed=yes
    fi
}

named_build() {
    # The folder, by its name under $builds, of the build $link names now.
    # Nothing where it names none of them.
    names=$(readlink "$link" 2>/dev/null || true)
    case "$names" in
        "$builds"/?*/autogpt-shim/autogpt-shim)
            names=${names#"$builds"/}
            printf '%s\n' "${names%%/*}"
            ;;
    esac
}

point_command() {
    # Makes $link name this build, and removes the builds no shim can be
    # running from.
    if [ "$(readlink "$link" 2>/dev/null || true)" = "$program" ]; then
        return
    fi
    mkdir -p "$bin_dir" ||
        fail "could not create $bin_dir. Check its permissions and run the command again."
    # Made beside the command and moved over it, which replaces it in one
    # step: there is no moment at which autogpt-shim is not a command.
    new_link=$bin_dir/.autogpt-shim.$$
    rm -f "$new_link" 2>/dev/null || true
    if ! ln -s "$program" "$new_link" || ! mv -f "$new_link" "$link"; then
        fail "could not write to $bin_dir. Check its permissions and run the command again."
    fi
    new_link=''
    moved=yes
    # The build the command named until now stays, since a shim may still
    # be running from it. The ones before it go, but never the one the
    # command names: it is read again at each, since another run may have
    # moved the command to a build of its own after this one did.
    for other in "$builds"/*; do
        case "${other##*/}" in
            "${build##*/}" | "$previous") continue ;;
        esac
        if [ "${other##*/}" != "$(named_build)" ]; then
            rm -rf "$other" 2>/dev/null || true
        fi
    done
}

absolute_or() {
    # $1 if it is an absolute path, as the XDG specification asks of its
    # variables; otherwise $2.
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "$2" ;;
    esac
}

find_profile() {
    # The file the person's shell reads when a terminal opens, and the line
    # that puts the commands' folder on PATH there.
    profile=''
    line="export PATH=\"\$HOME/.local/bin:\$PATH\""
    their_shell=${SHELL:-}
    case "${their_shell##*/}" in
        zsh) profile=${ZDOTDIR:-$HOME}/.zshrc ;;
        bash)
            profile=$HOME/.bashrc
            if [ "$(uname -s)" = Darwin ]; then
                # A terminal's bash is a login shell on macOS: it reads the
                # first of these that exists, and not .bashrc.
                profile=$HOME/.bash_profile
                for login in .bash_profile .bash_login .profile; do
                    if [ -f "$HOME/$login" ]; then
                        profile=$HOME/$login
                        break
                    fi
                done
            fi
            ;;
        fish)
            profile=$(absolute_or "${XDG_CONFIG_HOME:-}" "$HOME/.config")/fish/config.fish
            line="contains -- \"\$HOME/.local/bin\" \$PATH; or set -gx PATH \"\$HOME/.local/bin\" \$PATH"
            ;;
    esac
}

add_to_profile() {
    # Whether new terminals get the commands' folder on PATH: because the
    # profile already has this script's line, or has it now.
    added=no
    if [ -f "$profile" ] && grep -F -q -- "$PROFILE_MARK" "$profile" 2>/dev/null; then
        return 0
    fi
    folder=$(dirname "$profile")
    mkdir -p "$folder" 2>/dev/null || return 1
    if [ -e "$profile" ]; then
        [ -w "$profile" ] || return 1
    else
        [ -w "$folder" ] || return 1
    fi
    # On a line of its own, also after a last line that has no end.
    before=''
    if [ -s "$profile" ] && [ -n "$(tail -c 1 "$profile" 2>/dev/null)" ]; then
        before='
'
    fi
    printf '%s%s %s\n' "$before" "$line" "$PROFILE_MARK" 2>/dev/null >>"$profile" || return 1
    added=yes
}

real_folder() {
    (cd "$1" 2>/dev/null && pwd -P)
}

report() {
    say ""
    if [ "$placed" = yes ] || [ "$moved" = yes ]; then
        say "Installed $said:"
    else
        say "$said is already installed:"
    fi
    say "  $link"
    if [ -n "$local_archive" ]; then
        say "It is the build in $local_archive (SHA-256 $sha)."
    fi
    if [ "$had_install" = yes ] && { [ "$placed" = yes ] || [ "$moved" = yes ]; }; then
        say "If the executor is running, restart it to use this install."
    fi
    say ""
    found=$(command -v autogpt-shim 2>/dev/null || true)
    if [ -z "$found" ]; then
        find_profile
        if [ -z "$profile" ]; then
            say "$bin_dir is not on your PATH, and this installer does not know the profile of your shell (${their_shell:-SHELL is not set}). Add the folder to your PATH there, then open a new terminal. In sh, bash and zsh the line is:"
            say "  $line"
            say "Run that line in this terminal as well, and you can go on in it."
        elif ! add_to_profile; then
            say "$bin_dir is not on your PATH, and $profile could not be changed to add it. Add this line to that file, then open a new terminal:"
            say "  $line"
            say "Run that line in this terminal as well, and you can go on in it."
        else
            if [ "$added" = yes ]; then
                say "Open a new terminal for the next step: $bin_dir was just added to your PATH in $profile, and this terminal does not have it yet."
            else
                say "Open a new terminal for the next step: $profile already adds $bin_dir to your PATH, and this terminal does not have it yet."
            fi
            # Whatever a new terminal reads: a login shell may pass the
            # profile over.
            say "Or go on in this terminal, after running this line in it:"
            say "  $line"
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
    base=$(absolute_or "${XDG_DATA_HOME:-}" "$HOME/.local/share")/$COMPANION
    builds=$base/standalone
    bin_dir=$HOME/.local/bin
    link=$bin_dir/autogpt-shim
    choose_build
    check_command

    trap cleanup EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    mkdir -p "$base" ||
        fail "could not create $base. Check its permissions and run the command again."
    clear_working_folders
    work=$(mktemp -d "$base/.install.XXXXXX") ||
        fail "could not create a working folder in $base. Check its permissions and that the disk is not full, then run the command again."
    printf '%s\n' "$$" >"$work/pid" ||
        fail "could not write to $work. Check its permissions and that the disk is not full, then run the command again."

    placed=no
    moved=no
    if ! is_whole; then
        fetch_build
        place_build
    fi
    said=$("$program" --version 2>&1) ||
        fail "the Local PC executor could not be put into $build, or does not start from there (\"autogpt-shim --version\" said \"$said\"). Check the folder's permissions and that the disk is not full, then run the command again."
    point_command
    report
}

main "$@"
