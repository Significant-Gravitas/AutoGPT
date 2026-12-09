import { localExecutorDeployment } from "@/app/(platform)/copilot/components/EmptySession/components/ExecutionTargetPicker/components/LocalExecutorSetup/helpers";
import { getAuthBaseURL } from "@/lib/auth/base-url";
import { environment } from "@/services/environment";

// What the setup card says where it gives no command, word for word (a test
// holds the two together). The script says it to whoever runs the command
// anyway.
export const HTTPS_NEEDED =
  "This AutoGPT deployment is reached over plain HTTP, which the Local PC executor refuses unless AutoGPT runs on that same computer. Serve it over HTTPS to connect a computer.";

// Said after a run that was told `install-only`. The installer can't say it:
// run by its own address, it connects to nothing with the word left out.
export const THEN_CONNECT =
  'To connect this computer to AutoGPT, run the command again without "install-only".';

// The last line of /local-pc/install.sh, which starts it. A download that
// does not end with it is not the whole installer.
export const INSTALLER_ENDS_WITH = 'main "$@"';

// `value` as one word of a POSIX shell, whatever it holds: in single quotes,
// with a quote of its own written as '\''. Two more helpers quote for a
// shell, each for another reader. The setup card's shellArgument writes
// addresses into a command a person copies, and writes a quote in one as %27,
// which is the same address and nothing a shell has to read. The installer's
// quoted() is this rule in sh, and leaves a plain word bare, since a person
// reads the commands it prints.
function shellWord(value: string) {
  return `'${value.replaceAll("'", `'\\''`)}'`;
}

// Which AutoGPT this is comes from the deployment's own settings and from
// nothing a request carries: its public address is the one its sign-in is
// set up for (BETTER_AUTH_URL), and its backend's the one its pages give a
// browser. A Host or X-Forwarded-Host header names neither, so nobody who
// can send a request, or put a proxy's cache between, chooses the AutoGPT a
// computer is connected to.
export function installScriptOfThisDeployment() {
  return installScriptFor(
    environment.getPublicAGPTServerApiUrl(),
    getAuthBaseURL(),
  );
}

// The setup card works the two addresses out, and whether a deployment at
// that origin is given a command at all (localExecutorDeployment). This
// writes them into the text a shell runs.
export function installScriptFor(apiURL: string, frontendOrigin: string) {
  const origin = new URL(frontendOrigin).origin;
  const deployment = localExecutorDeployment(apiURL, origin);
  if (deployment.installCommands === null) return refusal(origin);

  const installer = new URL("/local-pc/install.sh", origin).toString();
  // Held to HTTPS, redirects included, as the installer holds its own
  // downloads. Over plain HTTP, which is this computer only, no redirect is
  // followed.
  const curl = origin.startsWith("https:")
    ? "curl --proto '=https' --tlsv1.2 -fsSL"
    : "curl -fsSL --max-redirs 0";

  return `#!/bin/sh
# AutoGPT's one command for a Mac or a Linux computer, as the AutoGPT at
# ${origin} serves it:
#
#     curl -fsSL ${origin}/install.sh | sh
#
# It installs AutoGPT on this computer and connects the computer to that
# AutoGPT, the one this text came from. The install is that AutoGPT's
# installer (/local-pc/install.sh there), which connects a computer to no
# AutoGPT it was not handed the addresses of: this fetches it, and hands it
# the two below.
#
# What follows "sh -s --" is handed on to the installer. With "install-only"
# it installs and connects nothing. With an address of your own
# (--platform-url, --platform-oauth-url) it is handed yours in place of the
# one below, and where you give only one of the two, the other is still this
# AutoGPT's.
#
# A deployment writes this text from its own settings
# (autogpt_platform/frontend/src/app/install.sh/). Nothing of the request
# that fetched it is in it.

# One block: a shell reads all of it before it runs any of it, so a download
# that was cut short runs nothing.
{
    set -eu

    origin=${shellWord(origin)}
    installer=${shellWord(installer)}
    platform_url=${shellWord(deployment.platformURL)}
    oauth_url=${shellWord(deployment.oauthURL)}
    # The installer's last line, as it is written there.
    # shellcheck disable=SC2016
    ends_with=${shellWord(INSTALLER_ENDS_WITH)}

    fail() {
        printf '\\nAutoGPT install failed: %s\\n' "$*" >&2
        exit 1
    }

    # What the person said themselves stands: an install and no more, or an
    # address of an AutoGPT. Each of the two addresses they did not give is
    # this AutoGPT's, so the installer is always handed both: an address left
    # out would be the program's own choice of one, which is the hosted
    # AutoGPT's and may be neither theirs nor this one.
    install_only=no
    their_platform_url=no
    their_oauth_url=no
    for word in "$@"; do
        case "$word" in
            install-only) install_only=yes ;;
            --platform-url | --platform-url=*) their_platform_url=yes ;;
            --platform-oauth-url | --platform-oauth-url=*) their_oauth_url=yes ;;
        esac
    done
    if [ "$install_only" = no ]; then
        [ "$their_platform_url" = yes ] || set -- "$@" --platform-url "$platform_url"
        [ "$their_oauth_url" = yes ] || set -- "$@" --platform-oauth-url "$oauth_url"
    fi

    folder=\${TMPDIR:-/tmp}
    work=$(mktemp -d "$folder/autogpt-install.XXXXXX") ||
        fail "could not create a working folder in $folder. Check its permissions and that the disk is not full, then run the command again."
    trap 'rm -rf "$work"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM

    # To a file, and run only once all of it is there.
    fetched=$work/install.sh
    if command -v curl >/dev/null 2>&1; then
        ${curl} --connect-timeout 30 --speed-limit 1 --speed-time 60 -o "$fetched" "$installer" || rm -f "$fetched"
    elif command -v wget >/dev/null 2>&1; then
        # Held as curl is: no redirect is followed. The deployment serves the
        # installer itself, so none is needed, and one could lead to plain
        # HTTP, where what arrives is anybody's to change before it is run.
        # A wget that can't be told so (BusyBox's follows every redirect, and
        # has no option for it) is not used: nothing checks what was fetched
        # but its last line.
        if wget --help 2>&1 | grep -e '--max-redirect' >/dev/null; then
            wget -q --max-redirect=0 --connect-timeout=30 --read-timeout=60 --tries=3 -O "$fetched" "$installer" || rm -f "$fetched"
        else
            fail "this computer has no curl, and the wget it has can't be kept from following a redirect. Install curl and run the command again."
        fi
    else
        fail "this computer has neither curl nor wget to download with. Install one of them and run the command again."
    fi
    if [ ! -s "$fetched" ] || [ "$(tail -n 1 "$fetched")" != "$ends_with" ]; then
        fail "could not download $installer. Check that this computer can reach $origin, then run the command again."
    fi

    status=0
    sh "$fetched" "$@" </dev/null || status=$?
    if [ "$status" = 0 ] && [ "$install_only" = yes ]; then
        printf '%s\\n' ${shellWord(THEN_CONNECT)}
    fi
    exit "$status"
}
`;
}

function refusal(origin: string) {
  return `#!/bin/sh
# The AutoGPT at ${origin} gives no command that connects a computer: it is
# reached over plain HTTP, and is not on the computer the command is run on.
{
    printf '\\nAutoGPT install failed: %s\\n' ${shellWord(HTTPS_NEEDED)} >&2
    exit 1
}
`;
}
