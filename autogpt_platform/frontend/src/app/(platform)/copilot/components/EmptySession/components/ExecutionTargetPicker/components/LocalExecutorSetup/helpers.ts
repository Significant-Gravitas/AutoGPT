function shellArgument(value: string) {
  return `'${value.replaceAll("'", "%27")}'`;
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
  const installScript = new URL("/local-pc/install.sh", frontendOrigin);
  const installPowerShellScript = new URL(
    "/local-pc/install.ps1",
    frontendOrigin,
  );

  // The executor binds stored credentials to both URLs, so `start` must name
  // the same deployment `auth` signed in to, or it finds no credentials.
  const deploymentArguments = `--platform-url ${shellArgument(platformURL)} --platform-oauth-url ${shellArgument(oauthURL)}`;

  return {
    platformURL,
    installCommand: `curl -fsSL ${shellArgument(installScript.toString())} | sh`,
    installPowerShellCommand: `irm ${shellArgument(installPowerShellScript.toString())} | iex`,
    authCommand: `autogpt-shim ${deploymentArguments} auth`,
    startCommand: `autogpt-shim ${deploymentArguments} start`,
    config: `platform_url = ${JSON.stringify(platformURL)}\nplatform_oauth_url = ${JSON.stringify(oauthURL)}`,
  };
}
