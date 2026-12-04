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

export const COMPUTER_SYSTEMS = ["windows", "macos", "linux"] as const;

export type ComputerSystem = (typeof COMPUTER_SYSTEMS)[number];

export function isComputerSystem(value: string): value is ComputerSystem {
  return COMPUTER_SYSTEMS.some((system) => system === value);
}

// The card opens on the steps for the computer it is read on. A phone or a
// tablet is not the computer to connect, and says nothing about which is.
export function computerSystemFrom(userAgent: string): ComputerSystem {
  if (/Android|iPhone|iPad|iPod/i.test(userAgent)) return "windows";
  if (/Macintosh|Mac OS X/i.test(userAgent)) return "macos";
  if (/Linux|X11|CrOS/i.test(userAgent)) return "linux";
  return "windows";
}

function shellArgument(value: string) {
  return `'${value.replaceAll("'", "%27")}'`;
}

function powerShellText(value: string) {
  return `'${value.replaceAll("'", "''")}'`;
}

// Set-Content writes each value as a line. Its own encoding is left alone:
// Windows PowerShell's "utf8" puts a byte-order mark first, and these lines
// are plain ASCII in every encoding it would choose.
function windowsSettingsCommand(lines: string[]) {
  return `New-Item -ItemType Directory -Force "${WINDOWS_SETTINGS_FOLDER}" | Out-Null; Set-Content -LiteralPath "${WINDOWS_SETTINGS_FOLDER}\\config.toml" -Value ${lines.map(powerShellText).join(", ")}`;
}

// A script piped to a shell is only as sound as the connection it came over,
// and the executor refuses to sign in over plain HTTP to another computer.
function installCommandsFrom(frontendOrigin: string) {
  const page = new URL(frontendOrigin);
  if (page.protocol !== "https:" && !LOOPBACK_HOSTS.includes(page.hostname)) {
    return null;
  }
  const script = new URL("/local-pc/install.sh", page).toString();
  const powerShellScript = new URL("/local-pc/install.ps1", page).toString();
  // -L follows a redirect to plain HTTP too, unless curl is held to HTTPS.
  // Over plain HTTP from this computer it can't be, so it follows none:
  // --max-redirs 0 fails at a redirect, where leaving -L out would pipe the
  // redirect's empty body to sh and say nothing.
  const curl =
    page.protocol === "https:"
      ? "curl --proto '=https' --tlsv1.2 -fsSL"
      : "curl -fsSL --max-redirs 0";
  // Windows PowerShell follows a redirect to plain HTTP, and irm has no way
  // to hold it to HTTPS: the deployment serves the script itself, so none is
  // followed.
  return {
    unix: `${curl} ${shellArgument(script)} | sh`,
    powerShell: `irm -MaximumRedirection 0 ${shellArgument(powerShellScript)} | iex`,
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

  // The executor binds stored credentials to both URLs, so `start` must name
  // the same deployment `auth` signed in to, or it finds no credentials.
  const deploymentArguments = `--platform-url ${shellArgument(platformURL)} --platform-oauth-url ${shellArgument(oauthURL)}`;
  const settings = [
    `platform_url = ${JSON.stringify(platformURL)}`,
    `platform_oauth_url = ${JSON.stringify(oauthURL)}`,
  ];

  return {
    platformURL,
    // The app a person downloads is given no arguments: it finds this
    // AutoGPT by itself only where this is the one it connects to anyway.
    isWhereTheAppConnects:
      platformURL === HOSTED_PLATFORM_URL && oauthURL === HOSTED_OAUTH_URL,
    windowsSettingsCommand: windowsSettingsCommand(settings),
    installCommands: installCommandsFrom(frontendOrigin),
    authCommand: `autogpt-shim ${deploymentArguments} auth`,
    startCommand: `autogpt-shim ${deploymentArguments} start`,
    config: settings.join("\n"),
  };
}

export async function fetchWindowsApp(signal: AbortSignal) {
  const response = await fetch(WINDOWS_APP_STATUS_PATH, { signal });
  if (!response.ok) return windowsAppFrom(null);
  return windowsAppFrom(await response.json());
}

// Without an answer the link is the newest release's, which GitHub sends on
// to the file: a deployment that can't reach GitHub may be read in a browser
// that can.
export function windowsAppDownload(app: WindowsApp | undefined) {
  if (app?.state === "not-yet") return null;
  return app?.state === "available" ? app.url : WINDOWS_APP_NEWEST;
}
