import {
  WINDOWS_APP_NEWEST,
  WINDOWS_APP_STATUS_PATH,
  windowsAppFrom,
  type WindowsApp,
} from "@/app/api/local-pc/windows-app/helpers";

const LOOPBACK_HOSTS = ["localhost", "127.0.0.1", "[::1]"];

// What the Local PC app connects to when no settings file names another
// AutoGPT (HOSTED_PLATFORM_URL and HOSTED_PLATFORM_OAUTH_URL in
// local_executor/autogpt_local_executor/config.py).
const HOSTED_PLATFORM_URL = "https://backend.agpt.co";
const HOSTED_OAUTH_URL = "https://platform.agpt.co/auth";

const WINDOWS_SETTINGS_FOLDER = "$env:APPDATA\\autogpt-local-executor";

// Why a deployment over plain HTTP gives no command and no download. The
// card says it, and /install.sh says it to whoever runs the command anyway.
export const HTTPS_NEEDED =
  "This AutoGPT is reached over plain HTTP. A computer can only connect over HTTPS, unless AutoGPT runs on that same computer.";

export const COMPUTER_SYSTEMS = ["windows", "macos", "linux"] as const;

export type ComputerSystem = (typeof COMPUTER_SYSTEMS)[number];

export function isComputerSystem(value: string): value is ComputerSystem {
  return COMPUTER_SYSTEMS.some((system) => system === value);
}

// The card opens on the tab for the computer it is read on. A phone or a
// tablet is not the computer to connect, and says nothing about which is.
// Safari on an iPad says it is a Mac, word for word, so that one is taken
// for a Mac.
export function computerSystemFrom(userAgent: string): ComputerSystem {
  if (/Android|iPhone|iPad|iPod/i.test(userAgent)) return "windows";
  if (/Macintosh|Mac OS X/i.test(userAgent)) return "macos";
  if (/Linux|X11|CrOS/i.test(userAgent)) return "linux";
  return "windows";
}

// What the install script itself leaves unquoted when it prints a command to
// paste. Any other character may mean something to a shell: zsh, a Mac's,
// reads the brackets of an IPv6 address as a pattern.
const PLAIN_IN_A_SHELL = /^[A-Za-z0-9@%+=:,./_-]+$/;

function shellArgument(value: string) {
  if (PLAIN_IN_A_SHELL.test(value)) return value;
  return `'${value.replaceAll("'", "%27")}'`;
}

function powerShellText(value: string) {
  return `'${value.replaceAll("'", "''")}'`;
}

// The lines of the app's settings file that say which AutoGPT it connects to,
// the name in quotes or not, as TOML has it. The line below takes those out and
// puts this deployment's in; every other line of the file is the person's own
// and is kept.
const ADDRESS_LINES = '^\\s*["\\x27]?platform_(ws_|oauth_)?url["\\x27]?\\s*=';

// The addresses go first: TOML reads a key as a table's once a table has
// begun. The file is read and written through .NET, as UTF-8 with no
// byte-order mark, which is what the app reads: Windows PowerShell's own
// Get-Content and Set-Content go by the PC's legacy code page. In a block of
// its own that stops at the first error, so a file that can't be read is
// never written over without its other lines, and one that can't be written
// in full never takes the old one's place.
function windowsSettingsCommand(lines: string[]) {
  return `& { ${[
    "$ErrorActionPreference = 'Stop'",
    `$folder = "${WINDOWS_SETTINGS_FOLDER}"`,
    `$file = "$folder\\config.toml"`,
    `$rest = @(if (Test-Path -LiteralPath $file) { [IO.File]::ReadAllLines($file) | Where-Object { $_ -notmatch ${powerShellText(ADDRESS_LINES)} } })`,
    "New-Item -ItemType Directory -Force $folder | Out-Null",
    `[IO.File]::WriteAllLines("$file.new", [string[]](@(${lines.map(powerShellText).join(", ")}) + $rest))`,
    `Move-Item -Force -LiteralPath "$file.new" -Destination $file`,
  ].join("; ")} }`;
}

// A script piped to a shell is only as sound as the connection it came over,
// and the executor refuses to sign in over plain HTTP to another computer.
function installCommandsFrom(frontendOrigin: string) {
  const page = new URL(frontendOrigin);
  if (page.protocol !== "https:" && !LOOPBACK_HOSTS.includes(page.hostname)) {
    return null;
  }
  const script = new URL("/install.sh", page).toString();
  // Over plain HTTP from this computer curl follows no redirect:
  // --max-redirs 0 fails at one, where leaving -L out would pipe the
  // redirect's empty body to sh and say nothing.
  const curl =
    page.protocol === "https:" ? "curl -fsSL" : "curl -fsSL --max-redirs 0";
  return {
    // Nothing follows `sh`: the deployment writes the script at its root,
    // which installs, then connects the computer to that deployment.
    unix: `${curl} ${shellArgument(script)} | sh`,
  };
}

export function localExecutorDeployment(
  apiURL: string,
  frontendOrigin: string,
) {
  const backend = new URL(apiURL, frontendOrigin);
  backend.pathname = backend.pathname
    .replace(/\/api\/?$/, "")
    .replace(/\/$/, "");
  backend.search = "";
  backend.hash = "";
  const platformURL = backend.toString().replace(/\/$/, "");
  const oauthURL = new URL("/auth", frontendOrigin).toString();
  // The Windows app is given no address, and with none it connects to the
  // hosted AutoGPT: only there does it find this deployment by itself.
  const isWhereTheAppConnects =
    platformURL === HOSTED_PLATFORM_URL && oauthURL === HOSTED_OAUTH_URL;

  return {
    oauthURL,
    platformURL,
    isWhereTheAppConnects,
    windowsSettingsCommand: windowsSettingsCommand([
      `platform_url = ${JSON.stringify(platformURL)}`,
      `platform_oauth_url = ${JSON.stringify(oauthURL)}`,
    ]),
    installCommands: installCommandsFrom(frontendOrigin),
  };
}

export type LocalExecutorDeployment = ReturnType<
  typeof localExecutorDeployment
>;

// Whether the newest release has the app is asked only where the answer is
// shown: on the Windows tab of a deployment that is known and offers it.
// Over plain HTTP from another computer the card offers no download.
export function offersTheWindowsApp(
  system: ComputerSystem,
  deployment: LocalExecutorDeployment | null,
) {
  return system === "windows" && Boolean(deployment?.installCommands);
}

export async function fetchWindowsApp(signal: AbortSignal) {
  const response = await fetch(WINDOWS_APP_STATUS_PATH, { signal });
  if (!response.ok) return windowsAppFrom(null);
  return windowsAppFrom(await response.json());
}

// "checking": the deployment has not said yet whether the newest release has
// the app, and a link shown meanwhile is one GitHub may have no file for.
export type WindowsAppOffer =
  | { kind: "checking" }
  | { kind: "none" }
  | { kind: "download"; url: string };

// Once the question has an answer that is not a yes or a no (GitHub could
// not be asked, or the deployment's own answer failed), the link is the
// newest release's, which GitHub sends on to the file: a deployment that
// can't reach GitHub may be read in a browser that can.
export function windowsAppOffer(
  app: WindowsApp | undefined,
  askingFailed: boolean,
): WindowsAppOffer {
  if (!app && !askingFailed) return { kind: "checking" };
  if (app?.state === "not-yet") return { kind: "none" };
  return {
    kind: "download",
    url: app?.state === "available" ? app.url : WINDOWS_APP_NEWEST,
  };
}
