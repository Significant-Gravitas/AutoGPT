const LOOPBACK_HOSTS = ["localhost", "127.0.0.1", "[::1]"];

function shellArgument(value: string) {
  return `'${value.replaceAll("'", "%27")}'`;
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

  return {
    oauthURL,
    platformURL,
    installCommands: installCommandsFrom(frontendOrigin),
    authCommand: `autogpt-shim ${deploymentArguments} auth`,
    startCommand: `autogpt-shim ${deploymentArguments} start`,
    config: `platform_url = ${JSON.stringify(platformURL)}\nplatform_oauth_url = ${JSON.stringify(oauthURL)}`,
  };
}
