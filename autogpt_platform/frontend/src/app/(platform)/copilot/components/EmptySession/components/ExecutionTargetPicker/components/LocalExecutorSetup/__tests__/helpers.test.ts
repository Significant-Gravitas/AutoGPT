import { describe, expect, it } from "vitest";
import { localExecutorDeployment } from "../helpers";

describe("localExecutorDeployment", () => {
  it("uses the configured backend and this frontend for authorization", () => {
    const deployment = localExecutorDeployment(
      "https://api.example.com/api",
      "https://app.example.com",
    );
    expect(deployment.authCommand).toBe(
      "autogpt-shim --platform-url 'https://api.example.com' --platform-oauth-url 'https://app.example.com/auth' auth",
    );
    // `start` must name the same deployment `auth` stored credentials for.
    expect(deployment.startCommand).toBe(
      "autogpt-shim --platform-url 'https://api.example.com' --platform-oauth-url 'https://app.example.com/auth' start",
    );
    expect(deployment.config).toBe(
      'platform_url = "https://api.example.com"\nplatform_oauth_url = "https://app.example.com/auth"',
    );
  });

  it("installs with the scripts this frontend serves, whatever the backend", () => {
    const deployment = localExecutorDeployment(
      "https://api.example.com/api",
      "https://app.example.com",
    );
    expect(deployment.installCommands).toEqual({
      unix: "curl --proto '=https' --tlsv1.2 -fsSL 'https://app.example.com/local-pc/install.sh' | sh",
      powerShell:
        "irm -MaximumRedirection 0 'https://app.example.com/local-pc/install.ps1' | iex",
    });
  });

  it("holds curl to HTTPS wherever the page is on HTTPS, this computer too", () => {
    expect(
      localExecutorDeployment("/api", "https://localhost:3000").installCommands
        ?.unix,
    ).toBe(
      "curl --proto '=https' --tlsv1.2 -fsSL 'https://localhost:3000/local-pc/install.sh' | sh",
    );
  });

  it.each([
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://[::1]:3000",
  ])(
    "installs over plain HTTP from this computer's own address %s, following no redirect",
    (origin) => {
      expect(localExecutorDeployment("/api", origin).installCommands).toEqual({
        unix: `curl -fsSL --max-redirs 0 '${origin}/local-pc/install.sh' | sh`,
        powerShell: `irm -MaximumRedirection 0 '${origin}/local-pc/install.ps1' | iex`,
      });
    },
  );

  it.each([
    "http://autogpt.lan:3000",
    "http://192.168.1.20:3000",
    "http://localhost.example.com",
    "http://127.0.0.1.example.com",
  ])("pipes no script to a shell over plain HTTP from %s", (origin) => {
    const deployment = localExecutorDeployment("/api", origin);

    expect(deployment.installCommands).toBeNull();
    expect(deployment.authCommand).toContain(
      `--platform-oauth-url '${origin}/auth'`,
    );
  });

  it("preserves a self-hosted backend path prefix", () => {
    expect(
      localExecutorDeployment("/backend/api/", "https://my-autogpt.example")
        .platformURL,
    ).toBe("https://my-autogpt.example/backend");
  });

  it("quotes command arguments without exposing URL shell metacharacters", () => {
    expect(
      localExecutorDeployment(
        "https://api.example.com/it's/api",
        "https://app.example.com",
      ).startCommand,
    ).toBe(
      "autogpt-shim --platform-url 'https://api.example.com/it%27s' --platform-oauth-url 'https://app.example.com/auth' start",
    );
  });
});
