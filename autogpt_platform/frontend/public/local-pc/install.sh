#!/bin/sh
# Installs the AutoGPT Local PC executor (`autogpt-shim`) on macOS and Linux.
# A deployment serves this file at /local-pc/install.sh, and people come to
# it through the one command the deployment gives:
#
#     curl -fsSL <your AutoGPT address>/install.sh | sh
#
# The setup card shows it with the deployment's address. For an address on
# this computer itself over plain HTTP, the card's command follows no
# redirect:
#
#     curl -fsSL --max-redirs 0 <your AutoGPT address>/install.sh | sh
#
# What answers at /install.sh is not this file. The deployment writes it,
# with its own two addresses in it
# (autogpt_platform/frontend/src/app/install.sh/): it fetches this file,
# holds it to its last line, and hands it those two.
#
# Nothing has to be installed first, not even a Python. The script downloads
# the executor for this computer from the newest AutoGPT release: a folder
# that holds the program, a Python of its own and cua-driver for computer
# use. It checks the download against the SHA-256 that release lists for it
# and runs it once before it changes anything. Each build gets a folder of
# its own under ~/.local/share/autogpt-local-executor/standalone/, and
# ~/.local/bin/autogpt-shim is a link to the one in use. Run the command
# again to update.
#
# This script never chooses which AutoGPT a computer is connected to. With
# nothing after it, it installs and does no more. Handed an AutoGPT's
# addresses, it goes on from the install and connects the computer to that
# AutoGPT: the build signs it in, sets AutoGPT to start at login and starts
# it (`autogpt-shim connect`).
#
#     ... | sh -s -- --platform-url <backend> --platform-oauth-url <address>/auth
#
# The addresses reach the build as arguments of its own, and it is the build
# that says whether each is one it can use. A build from before `connect` is
# installed all the same, and the script then prints the commands that build
# has for the rest, with the addresses it was handed, and ends with status 1.
#
# The word `connect` may come before the addresses, and says what they do
# anyway. With no address it is refused: it names no AutoGPT. `install-only`
# says what nothing does anyway, and takes no address.
#
# AUTOGPT_SHIM_INSTALL_RELEASE installs the download of another release than
# the newest: that release's tag, as in autogpt-platform-beta-v0.12.2.
#
# AUTOGPT_SHIM_INSTALL_ARCHIVE installs a build that is not released, in
# place of a download: the path of an archive that
# local_executor/scripts/build_standalone.py made for this computer. Where
# both are set, this one is what is installed.
#
# install.ps1 beside this file does the same on Windows.

set -eu

# Where the downloads are: the releases of this repository on GitHub. Every
# AutoGPT release has the executor attached to it
# (.github/workflows/local-executor-release.yml). A fork that makes releases
# of its own changes this one line, the same in install.ps1.
SHIM_RELEASES='https://github.com/Significant-Gravitas/AutoGPT/releases'
# The file of a release that lists the SHA-256 of each of its downloads, as
# `sha256sum` writes them. It is attached last, so a release that has it
# has every download.
SUMS='autogpt-shim-SHA256SUMS'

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
    printf '\nAutoGPT install failed: %s\n' "$*" >&2
    exit 1
}

warn_of_root() {
    # Run as root, this says so before anything else, and goes on as for
    # anybody: nothing is refused, left out or ended differently for it.
    # Whose computer it is decides whether AutoGPT is set up as root.
    [ "$(id -u 2>/dev/null || true)" = 0 ] || return 0
    warning='Warning: you are running this as root, so AutoGPT will run as root on this computer, and so will anything a chat does on it.'
    # sudo names the account it was run from, by its number, and that
    # account can run the command by itself. Somebody logged in as root may
    # have no other, and root can run sudo too.
    case "${SUDO_UID:-}" in
        '' | *[!0-9]*) ;;
        *[1-9]*) warning="$warning To set it up for your own account instead, run this again without sudo." ;;
    esac
    printf '%s\n\n' "$warning" >&2
    # The build says the same before it signs a computer in, where it is
    # run as root by itself (`autogpt-shim connect`). It is told that this
    # run has said it by this run's own process ID, and takes that from the
    # process that started it and from no other.
    export AUTOGPT_SHIM_WARNED_OF_ROOT_BY=$$
}

belongs_to_another() {
    # Whether the folder $1 belongs to another account than root: the
    # folder itself, or, where it is not there yet, the nearest one above
    # it that is, which is where it would be made. Asked by root alone. A
    # path that is not absolute, and a folder nothing can be learned of,
    # belong to nobody else.
    case "$1" in
        /*) asked=$1 ;;
        *) return 1 ;;
    esac
    while [ ! -e "$asked" ] && [ "$asked" != / ]; do
        asked=$(dirname "$asked") || return 1
    done
    # `find` names the folder where its owner is another than the account
    # numbered 0, and with -L it is asked of the folder a link leads to.
    [ -n "$(find -L "$asked" -prune ! -user 0 2>/dev/null)" ]
}

go_by_roots_own_home() {
    # A run as root writes into no home folder that belongs to another
    # account. sudo can be set to hand a command the home folder of whoever
    # ran it (a Mac's is, and `sudo -E` does it anywhere). Installed there,
    # AutoGPT was root's, in that person's own folders, and their next run,
    # without sudo, failed on them.
    #
    # So where root's HOME is another account's, this goes by root's own
    # home, as the account database has it, and by none of the folders
    # that account's environment names: each is left to its default, under
    # that home. A home folder that root owns is left as it is. The build
    # is started with what is left, and does the same for what it reads
    # itself (autogpt_local_executor/as_root.py).
    [ "$(id -u 2>/dev/null || true)" = 0 ] || return 0
    if belongs_to_another "${HOME:-}"; then
        own=$(getent passwd 0 2>/dev/null | cut -d : -f 6) || own=''
        # Where there is no getent (a Mac): as a shell reads `~root`.
        [ -n "$own" ] || own=~root
        case "$own" in
            /*)
                HOME=$own
                export HOME
                ;;
        esac
    fi
    if belongs_to_another "${XDG_DATA_HOME:-}"; then
        unset XDG_DATA_HOME
    fi
    if belongs_to_another "${XDG_CONFIG_HOME:-}"; then
        unset XDG_CONFIG_HOME
    fi
    if belongs_to_another "${ZDOTDIR:-}"; then
        unset ZDOTDIR
    fi
}

cleanup() {
    if [ -n "$new_link" ]; then
        rm -f "$new_link" 2>/dev/null || true
    fi
    if [ -n "$work" ]; then
        rm -rf "$work" 2>/dev/null || true
    fi
}

take_address() {
    # $1 is the option and $2 the address it was given. Whether the address
    # is one AutoGPT can be reached at is for the build to say, which knows
    # (`autogpt-shim connect`). What is refused here, before anything is
    # downloaded, is what must not reach a terminal when this script prints
    # a command with the address in it, for a build from before `connect`:
    # what no address holds, and where a password or a key is written. The
    # build refuses each of these as well, so nothing it would take is
    # turned away here.
    case "$2" in
        '' | *[[:space:][:cntrl:]]* | *\\*)
            fail "$1 was given what is no address: it is empty, or has a space, a control character or a backslash in it. Run the command again as AutoGPT shows it."
            ;;
    esac
    # What names the computer AutoGPT is on: after the two slashes, up to
    # the next slash, question mark or hash. A user name and a password
    # are written there, before an @.
    named=${2#*://}
    named=${named%%[/?#]*}
    case "$named" in
        *@*)
            fail "$1 was given an address with a user name or a password in it, which AutoGPT does not take. Run the command again as AutoGPT shows it."
            ;;
    esac
    # Anything after a question mark, up to a hash, and anything after a
    # hash. A "?" or a "#" with nothing after it holds nothing, and the
    # build takes such an address: this turns away none the build takes.
    case "$2" in
        *\?[!#]* | *\#?*)
            fail "$1 was given an address with something after a \"?\" or a \"#\" in it, which AutoGPT does not take. Run the command again as AutoGPT shows it."
            ;;
    esac
    case "$1" in
        --platform-url)
            if [ -n "$platform_url" ]; then
                fail "$1 is there twice. Run the command again as AutoGPT shows it."
            fi
            platform_url=$2
            ;;
        *)
            if [ -n "$oauth_url" ]; then
                fail "$1 is there twice. Run the command again as AutoGPT shows it."
            fi
            oauth_url=$2
            ;;
    esac
}

read_options() {
    # What follows `sh -s --`. Nothing: install, and no more. An AutoGPT's
    # addresses: install, and go on to connect the computer to the AutoGPT
    # at them. `connect` before them says what they do anyway.
    # `install-only` says what nothing does anyway.
    #
    # Which AutoGPT is never this script's to choose: with no address there
    # is none it connects to, the hosted one included. The command at a
    # deployment's root hands this script that deployment's addresses.
    connect=no
    said_connect=no
    install_only=no
    platform_url=''
    oauth_url=''
    while [ $# -gt 0 ]; do
        case "$1" in
            connect)
                said_connect=yes
                ;;
            install-only)
                install_only=yes
                ;;
            --platform-url | --platform-oauth-url)
                if [ $# -lt 2 ]; then
                    fail "$1 has no address after it. Run the command again as AutoGPT shows it."
                fi
                take_address "$1" "$2"
                shift
                ;;
            --platform-url=* | --platform-oauth-url=*)
                take_address "${1%%=*}" "${1#*=}"
                ;;
            *)
                fail "\"$1\" is not an option of this installer. It takes --platform-url and --platform-oauth-url, each with an address, and \"install-only\" to install AutoGPT without connecting this computer. Run the command again as AutoGPT shows it."
                ;;
        esac
        shift
    done
    if [ "$install_only" = yes ] && [ "$said_connect" = yes ]; then
        fail "\"connect\" and \"install-only\" are both there, and only one can be meant: the first connects this computer after the install, and the second does not. Run the command again with one of them."
    fi
    if [ "$install_only" = yes ] && [ -n "$platform_url$oauth_url" ]; then
        fail "--platform-url and --platform-oauth-url say which AutoGPT to connect this computer to, and \"install-only\" leaves the connecting out. Run the command again without one or the other."
    fi
    if [ -n "$platform_url$oauth_url" ]; then
        connect=yes
    elif [ "$said_connect" = yes ]; then
        fail "\"connect\" needs to be told which AutoGPT: --platform-url and --platform-oauth-url, each with an address. Run the command again as AutoGPT shows it."
    fi
}

unsupported() {
    fail "this installer has no build for ${1:-$(uname -s) on $(uname -m)}. Install it with pipx instead: $MANUAL_INSTALL"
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
    # Fetches the address $1 into the file $2. Where it fails because the
    # server has no such file (HTTP 404), $not_there is "yes" afterwards.
    #
    # A connection that is not made within 30 seconds, or over which nothing
    # arrives for 60, is given up. One that never answers then ends in this
    # script's message, and not in a terminal that says nothing for good.
    not_there=no
    if command -v curl >/dev/null 2>&1; then
        # Held to HTTPS, redirects included. A failure that may pass (the
        # server is busy, the connection dropped) is tried again while the
        # first minute lasts.
        # What curl says of a failure is shown unless the failure is a file
        # that is not there, which this script says in its own words.
        code=$(curl -fsSL --proto '=https' --tlsv1.2 \
            --connect-timeout 30 --speed-limit 1 --speed-time 60 \
            --retry 3 --retry-max-time 60 \
            -o "$2" -w '%{http_code}' "$1" 2>"$work/download-said") || {
            case "$code" in
                *404) not_there=yes ;;
                *) cat "$work/download-said" >&2 || true ;;
            esac
            return 1
        }
    elif command -v wget >/dev/null 2>&1; then
        # wget can't be held to HTTPS past a redirect as curl is: GNU wget's
        # --https-only is for recursive downloads and lets a redirect to
        # plain HTTP through, and BusyBox wget stops at the option. What
        # holds the download is the address itself, which is an HTTPS one,
        # and GitHub's redirect from it: that arrives over the same TLS
        # connection and names another HTTPS address.
        address=$1
        to=$2
        # The time limits each wget has options for. BusyBox wget has one
        # for a stalled download, where it was built with it.
        if wget --version 2>/dev/null | grep 'GNU Wget' >/dev/null; then
            set -- -nv --connect-timeout=30 --read-timeout=60 --tries=3
        elif wget --help 2>&1 | grep -e '-T SEC' >/dev/null; then
            set -- -q -T 60
        else
            set -- -q
        fi
        if ! wget "$@" -O "$to" "$address" 2>"$work/download-said"; then
            # As GNU wget, wget2 and BusyBox wget each put it.
            if grep -e 'ERROR 404' -e 'response 404' -e 'HTTP/[0-9.]* 404' "$work/download-said" >/dev/null 2>&1; then
                not_there=yes
            else
                cat "$work/download-said" >&2 || true
            fi
            return 1
        fi
    else
        fail "this computer has neither curl nor wget to download with. Install one of them and run the command again."
    fi
}

fetch() {
    # Downloads the file named $1 of the release into the working folder.
    url=$from/$1
    if download "$url" "$work/$1"; then
        return
    fi
    if [ "$not_there" != yes ]; then
        fail "could not download $url. Check that this computer can reach github.com, then run the command again."
    fi
    # The server answered, and has no such file.
    what="no download for this installer"
    if [ "$1" != "$SUMS" ]; then
        what="no download for this computer ($1)"
    fi
    if [ -n "$release" ]; then
        fail "the release $release has $what, so nothing was installed. Check the tag in AUTOGPT_SHIM_INSTALL_RELEASE, or unset it to install from the newest release, and run the command again."
    fi
    # The second half is for a release from before the executor came with
    # releases, which stays without one however long a person waits.
    fail "the newest AutoGPT release has $what yet, so nothing was installed. A release's downloads arrive a few minutes after it is published: run the command again shortly. If it goes on saying this, that release was made before releases came with one: install with pipx instead ($MANUAL_INSTALL)."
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

choose_build() {
    # What to install: a file on this computer, or a release's download.
    archive=autogpt-shim-$target.tar.gz
    release=${AUTOGPT_SHIM_INSTALL_RELEASE:-}
    case "$release" in
        *[!A-Za-z0-9._-]* | [!A-Za-z0-9]*)
            fail "AUTOGPT_SHIM_INSTALL_RELEASE is \"$release\", which is not a release's tag: a tag here is letters, digits, \".\", \"-\" and \"_\", as in autogpt-platform-beta-v0.12.2. Set it to the tag of the release to install from, or unset it to install from the newest, and run the command again."
            ;;
    esac
    local_archive=${AUTOGPT_SHIM_INSTALL_ARCHIVE:-}
    sha=''
    if [ -n "$local_archive" ]; then
        if [ ! -f "$local_archive" ]; then
            fail "AUTOGPT_SHIM_INSTALL_ARCHIVE is \"$local_archive\", which is not a file on this computer. Set it to the path of an archive that build_standalone.py made, or unset it, and run the command again."
        fi
        if [ "${local_archive##*/}" != "$archive" ]; then
            fail "AUTOGPT_SHIM_INSTALL_ARCHIVE names \"${local_archive##*/}\", but a build for this computer is named $archive. Give it that build, or unset it, and run the command again."
        fi
        sha=$(sha256_of "$local_archive") || exit 1
        if [ -z "$sha" ]; then
            fail "could not read $local_archive to take its SHA-256. Check the file and run the command again."
        fi
    else
        # Before the download, which needs one of them.
        sha256_of /dev/null >/dev/null
        if [ -n "$release" ]; then
            from=$SHIM_RELEASES/download/$release
            where="the release $release"
        else
            from=$SHIM_RELEASES/latest/download
            where="the newest AutoGPT release"
        fi
    fi
}

listed_sha256() {
    # Downloads the release's list of checksums and leaves in $sha the
    # SHA-256 it gives for this computer's archive.
    fetch "$SUMS"
    sha=''
    lines=0
    # A last line with no end is read as well.
    while read -r sum name || [ -n "$sum" ]; do
        # `sha256sum` marks a file it read as binary with a star.
        if [ "${name#\*}" = "$archive" ]; then
            sha=$sum
            lines=$((lines + 1))
        fi
    done <"$work/$SUMS"
    case "$sha" in
        *[!0-9a-f]*) sha='' ;;
    esac
    if [ "$lines" -ne 1 ] || [ "${#sha}" -ne 64 ]; then
        fail "$where lists no SHA-256 for $archive in its $SUMS, so there is nothing to check a download against and nothing was installed. Tell whoever runs your AutoGPT."
    fi
}

name_build() {
    # One folder for each build, named by the start of its SHA-256: an
    # archive's name is the same in every release.
    build=$builds/$(printf '%s' "$sha" | cut -c 1-12)
    program=$build/autogpt-shim/autogpt-shim
}

note_builds() {
    # The builds that are here as this run starts, one name a line. Only
    # these may be removed at its end: one that appears later is another
    # run's, which may have unpacked it and not yet moved the command to it.
    there_at_start=''
    for other in "$builds"/*; do
        if [ -e "$other" ] || [ -L "$other" ]; then
            there_at_start="$there_at_start${other##*/}
"
        fi
    done
}

was_there_at_start() {
    case "
$there_at_start" in
        *"
$1
"*) return 0 ;;
    esac
    return 1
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
    # Whether the build in place still has its driver and starts. What it
    # then says of itself is kept in $in_place, so that it is not run a
    # second time to be asked.
    in_place=''
    [ -f "$build/autogpt-shim/$DRIVER" ] || return 1
    in_place=$("$program" --version 2>&1)
}

fetch_build() {
    # Leaves the build unpacked in $work/new, checked and run once. Nothing
    # that is installed has been touched yet.
    if [ -n "$local_archive" ]; then
        packed=$local_archive
        say "Installing the build in $local_archive..."
    else
        packed=$work/$archive
        say "Downloading AutoGPT for this computer ($target)..."
        fetch "$archive"
        actual=$(sha256_of "$packed") || exit 1
        if [ "$actual" != "$sha" ]; then
            # The two downloads can fall either side of a new release: the
            # checksums of one, and the archive of the next. So the list is
            # read once more, and the archive held to what it says now.
            listed_sha256
            if [ "$actual" != "$sha" ]; then
                fail "the download does not match the SHA-256 that $where lists for it (expected $sha, got ${actual:-none}; the list was read twice), so it was removed and nothing was installed. Run the command again, and if it fails the same way, tell whoever runs your AutoGPT."
            fi
            name_build
        fi
    fi
    if ! mkdir "$work/new" || ! tar -xzf "$packed" -C "$work/new"; then
        fail "could not unpack $archive. Check that tar and gzip are installed and that the disk is not full, then run the command again."
    fi
    for part in autogpt-shim "$DRIVER"; do
        if [ ! -f "$work/new/autogpt-shim/$part" ]; then
            fail "$archive does not hold AutoGPT as this installer knows it (no autogpt-shim/$part inside), so nothing was installed. Tell whoever runs your AutoGPT."
        fi
    done
    # Before anything already installed is touched: a C library older than
    # the build needs, say, stops it here.
    if ! said=$("$work/new/autogpt-shim/autogpt-shim" --version 2>&1); then
        fail "the AutoGPT build in $archive does not start on this computer (\"autogpt-shim --version\" said \"$said\"), so nothing was installed and nothing that was here has changed. Install it with pipx instead: $MANUAL_INSTALL"
    fi
}

use_in_place() {
    # The build in place, if it is whole, is the one this run reports.
    if is_whole; then
        said=$in_place
        return 0
    fi
    return 1
}

place_build() {
    mkdir -p "$builds" ||
        fail "could not create $builds. Check its permissions and run the command again."
    if use_in_place; then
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
        if use_in_place; then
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
    # Whichever copy is in place now is run from there, once. What it says
    # is what the report gives.
    use_in_place ||
        fail "AutoGPT could not be put into $build, or does not start from there (\"autogpt-shim --version\" said \"$in_place\"). Check the folder's permissions and that the disk is not full, then run the command again."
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
    # moved the command to a build of its own after this one did. And never
    # one that was not here when this run started: another run has unpacked
    # it since, and may be about to move the command to it.
    for other in "$builds"/*; do
        case "${other##*/}" in
            "${build##*/}" | "$previous") continue ;;
        esac
        was_there_at_start "${other##*/}" || continue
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
        if [ -n "$release" ]; then
            say "AUTOGPT_SHIM_INSTALL_RELEASE is set as well ($release) and was not used: AUTOGPT_SHIM_INSTALL_ARCHIVE names the build to install."
        fi
    fi
    found=$(command -v autogpt-shim 2>/dev/null || true)
    if [ "$connect" = yes ]; then
        report_before_connecting
        return
    fi
    if [ "$had_install" = yes ] && { [ "$placed" = yes ] || [ "$moved" = yes ]; }; then
        say "If AutoGPT is running on this computer, restart it to use this install."
    fi
    say ""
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
    elif [ "$install_only" = yes ]; then
        say "Another autogpt-shim comes first on your PATH: $found. Remove that one, or the autogpt-shim command will run it and not this install."
    else
        say "Another autogpt-shim comes first on your PATH: $found. Remove that one, or the commands AutoGPT shows will run it and not this install."
    fi
    # What comes next. With nothing after the command, what the setup card
    # that gives this script's own address goes on to show. Told
    # `install-only`, nothing: how to connect is for the command that was
    # run to say, and the one at a deployment's root says it.
    if [ "$install_only" = no ]; then
        say "Next, go back to AutoGPT and run the sign-in command it shows."
    fi
}

report_before_connecting() {
    # What `report` says after the install where the command goes on to
    # connect the computer, which it does where it was handed an AutoGPT's
    # address: there is no next step to send the person to, and no command
    # for them to type, so only what they may want later.
    # Nothing of an AutoGPT that is running: the build starts it again as
    # this install, where it has `connect` (still_the_version_it_had).
    if [ -z "$found" ]; then
        find_profile
        if [ -z "$profile" ]; then
            say "To use the autogpt-shim command in a terminal later, add $bin_dir to your PATH in the profile of your shell (${their_shell:-SHELL is not set}), which this installer does not know. In sh, bash and zsh the line is:"
            say "  $line"
        elif ! add_to_profile; then
            say "To use the autogpt-shim command in a terminal later, add this line to $profile, which could not be changed:"
            say "  $line"
        elif [ "$added" = yes ]; then
            say "$bin_dir was added to your PATH in $profile, so that new terminals have the autogpt-shim command."
        fi
    elif [ "$(real_folder "$(dirname "$found")")" != "$(real_folder "$bin_dir")" ]; then
        say "Another autogpt-shim comes first on your PATH: $found. Remove that one, or the autogpt-shim command will run it and not this install."
    fi
}

still_the_version_it_had() {
    # Where this run put a version in place of another and the build was
    # not handed `connect`, which starts a running AutoGPT again as the
    # version that was installed: nothing did, so what runs is the other.
    if [ "$had_install" = yes ] && { [ "$placed" = yes ] || [ "$moved" = yes ]; }; then
        say "If AutoGPT is already running on this computer, it goes on with the version it had until it next starts."
    fi
}

quoted() {
    # $1 as one word of a command a person may paste: as it is where every
    # character of it is plain, else in single quotes, with a single quote
    # of its own written as '\''. (What serves the one command quotes by the
    # same rule, and every word, plain or not: nobody reads the script it
    # writes. shellWord, src/app/install.sh/helpers.ts.)
    case "$1" in
        '' | *[!A-Za-z0-9@%+=:,./_-]*) ;;
        *)
            printf '%s' "$1"
            return
            ;;
    esac
    rest=$1
    out=''
    while :; do
        case "$rest" in
            *\'*)
                out="$out${rest%%\'*}'\\''"
                rest=${rest#*\'}
                ;;
            *) break ;;
        esac
    done
    printf "'%s'" "$out$rest"
}

typed() {
    # A command of the install as a person types it in this terminal: by
    # its name where that name runs this install here, else by its path.
    # $@ are its arguments.
    typed_as=$(quoted "$link")
    if [ -n "$found" ] && [ "$(real_folder "$(dirname "$found")")" = "$(real_folder "$bin_dir")" ]; then
        typed_as=autogpt-shim
    fi
    for word in "$@"; do
        typed_as="$typed_as $(quoted "$word")"
    done
    printf '%s\n' "$typed_as"
}

connect_this_computer() {
    # The addresses, each as one argument of the build's own, whatever it
    # holds: nothing of them is read as shell, here or there.
    set --
    if [ -n "$platform_url" ]; then
        set -- "$@" "--platform-url=$platform_url"
    fi
    if [ -n "$oauth_url" ]; then
        set -- "$@" "--platform-oauth-url=$oauth_url"
    fi
    # Whether the build has `connect`, asked before anything is signed in,
    # written or started: a build takes a request for a command's help and
    # does nothing else, and ends with 2 for a command it does not have.
    known=0
    "$link" connect --help </dev/null >/dev/null 2>&1 || known=$?
    case "$known" in
        0) ;;
        2)
            {
                say ""
                say "AutoGPT is installed on this computer, but it is not signed in and not started: the version that was installed ($said) is from before this one command could do that. Until a newer version is released, these commands do it."
                say "Sign this computer in:"
                say "  $(typed "$@" auth)"
                say "Start AutoGPT, which stays connected for as long as this runs:"
                say "  $(typed "$@" start)"
                say "Or have it start at each login instead, with this and then the command it prints:"
                say "  $(typed "$@" install)"
                still_the_version_it_had
            } >&2
            exit 1
            ;;
        *)
            {
                say ""
                say "AutoGPT is installed on this computer, but it is not signed in and not started: the version that was installed ($said) could not be asked to (\"autogpt-shim connect --help\" ended with status $known). Run the command again, and if it ends the same way, tell whoever runs your AutoGPT."
                still_the_version_it_had
            } >&2
            exit 1
            ;;
    esac
    # The download is done with, and the sign-in may wait for minutes.
    cleanup
    work=''
    say ""
    status=0
    "$link" "$@" connect </dev/null || status=$?
    if [ "$status" = 78 ]; then
        # The build's status for a setting it can't go by (an address it
        # refuses, say), which it ends with before it signs anything in or
        # starts anything: so nothing started AutoGPT again. With any other
        # status it may have, and its own lines say how the computer is left.
        still_the_version_it_had >&2
    fi
    exit "$status"
}

main() {
    # Before anything is read, downloaded or written.
    warn_of_root
    go_by_roots_own_home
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
    note_builds

    if [ -z "$local_archive" ]; then
        say "Looking for AutoGPT in $where..."
        listed_sha256
    fi
    name_build
    placed=no
    moved=no
    # $said is what the build says of itself, from the one time it is run in
    # its place.
    said=''
    if ! use_in_place; then
        fetch_build
        place_build
    fi
    point_command
    report
    if [ "$connect" = yes ]; then
        connect_this_computer
    fi
}

main "$@"
