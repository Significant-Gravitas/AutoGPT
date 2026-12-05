import { windowsAppFrom } from "@/app/api/local-pc/windows-app/helpers";
import { describe, expect, it } from "vitest";
import {
  computerSystemFrom,
  localExecutorDeployment,
  windowsAppDownload,
} from "../helpers";

const NEWEST_WINDOWS_APP =
  "https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/AutoGPTLocalPC-win-x64-Setup.exe";
const RELEASED_WINDOWS_APP =
  "https://github.com/Significant-Gravitas/AutoGPT/releases/download/autogpt-platform-beta-v0.12.3/AutoGPTLocalPC-win-x64-Setup.exe";

describe("localExecutorDeployment", () => {
  it("names the configured backend, and this frontend for authorization", () => {
    expect(
      localExecutorDeployment(
        "https://api.example.com/api",
        "https://app.example.com",
      ).installCommands?.unix,
    ).toBe(
      "curl --proto '=https' --tlsv1.2 -fsSL 'https://app.example.com/local-pc/install.sh' | sh -s -- connect --platform-url 'https://api.example.com' --platform-oauth-url 'https://app.example.com/auth'",
    );
  });

  it("names no address on the hosted AutoGPT, which is where a computer connects by itself", () => {
    expect(
      localExecutorDeployment(
        "https://backend.agpt.co/api",
        "https://platform.agpt.co",
      ).installCommands,
    ).toEqual({
      unix: "curl --proto '=https' --tlsv1.2 -fsSL 'https://platform.agpt.co/local-pc/install.sh' | sh -s -- connect",
    });
  });

  it.each([
    [
      "another backend",
      "https://dev-server.agpt.co/api",
      "https://platform.agpt.co",
      "--platform-url 'https://dev-server.agpt.co' --platform-oauth-url 'https://platform.agpt.co/auth'",
    ],
    [
      "another frontend",
      "https://backend.agpt.co/api",
      "https://dev-builder.agpt.co",
      "--platform-url 'https://backend.agpt.co' --platform-oauth-url 'https://dev-builder.agpt.co/auth'",
    ],
  ])(
    "names both addresses on a deployment with %s",
    (_case, apiURL, origin, addresses) => {
      expect(localExecutorDeployment(apiURL, origin).installCommands).toEqual({
        unix: `curl --proto '=https' --tlsv1.2 -fsSL '${origin}/local-pc/install.sh' | sh -s -- connect ${addresses}`,
      });
    },
  );

  it("installs with the script this frontend serves, whatever the backend, and gives one command", () => {
    const deployment = localExecutorDeployment(
      "https://api.example.com/api",
      "https://app.example.com",
    );
    expect(Object.keys(deployment.installCommands ?? {})).toEqual(["unix"]);
    expect(deployment.installCommands?.unix).toMatch(
      /^curl --proto '=https' --tlsv1\.2 -fsSL 'https:\/\/app\.example\.com\/local-pc\/install\.sh' \| sh -s -- connect /,
    );
  });

  it("holds curl to HTTPS wherever the page is on HTTPS, this computer too", () => {
    expect(
      localExecutorDeployment("/api", "https://localhost:3000").installCommands
        ?.unix,
    ).toBe(
      "curl --proto '=https' --tlsv1.2 -fsSL 'https://localhost:3000/local-pc/install.sh' | sh -s -- connect --platform-url 'https://localhost:3000' --platform-oauth-url 'https://localhost:3000/auth'",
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
        unix: `curl -fsSL --max-redirs 0 '${origin}/local-pc/install.sh' | sh -s -- connect --platform-url '${origin}' --platform-oauth-url '${origin}/auth'`,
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
    expect(deployment.platformURL).toBe(origin);
  });

  it("preserves a self-hosted backend path prefix", () => {
    const deployment = localExecutorDeployment(
      "/backend/api/",
      "https://my-autogpt.example",
    );

    expect(deployment.platformURL).toBe("https://my-autogpt.example/backend");
    expect(deployment.installCommands?.unix).toContain(
      "connect --platform-url 'https://my-autogpt.example/backend' --platform-oauth-url 'https://my-autogpt.example/auth'",
    );
  });

  it("quotes command arguments without exposing URL shell metacharacters", () => {
    expect(
      localExecutorDeployment(
        "https://api.example.com/it's/api",
        "https://app.example.com",
      ).installCommands?.unix,
    ).toBe(
      "curl --proto '=https' --tlsv1.2 -fsSL 'https://app.example.com/local-pc/install.sh' | sh -s -- connect --platform-url 'https://api.example.com/it%27s' --platform-oauth-url 'https://app.example.com/auth'",
    );
  });
});

describe("computerSystemFrom", () => {
  it.each([
    [
      "Chrome on Windows",
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "windows",
    ],
    [
      "Edge on Windows",
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
      "windows",
    ],
    [
      "Firefox on Windows",
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
      "windows",
    ],
    [
      "Safari on macOS",
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15",
      "macos",
    ],
    [
      "Chrome on macOS",
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "macos",
    ],
    [
      "Chrome on Linux",
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "linux",
    ],
    [
      "Firefox on Linux",
      "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
      "linux",
    ],
    [
      "Chrome on ChromeOS",
      "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "linux",
    ],
  ] as const)(
    "reads %s as the computer it is",
    (_browser, userAgent, system) => {
      expect(computerSystemFrom(userAgent)).toBe(system);
    },
  );

  // Each of these names macOS or Linux in passing, and is neither.
  it.each([
    [
      "an iPhone",
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    ],
    [
      "an iPad",
      "Mozilla/5.0 (iPad; CPU OS 17_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.7 Mobile/15E148 Safari/604.1",
    ],
    [
      "an Android phone",
      "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    ],
    ["a browser that says nothing", ""],
  ])("opens on Windows for %s", (_device, userAgent) => {
    expect(computerSystemFrom(userAgent)).toBe("windows");
  });
});

describe("the deployment the Windows app connects to by itself", () => {
  it("is the hosted AutoGPT", () => {
    expect(
      localExecutorDeployment(
        "https://backend.agpt.co/api",
        "https://platform.agpt.co",
      ).isWhereTheAppConnects,
    ).toBe(true);
  });

  it.each([
    [
      "another backend",
      "https://dev-server.agpt.co/api",
      "https://platform.agpt.co",
    ],
    [
      "another frontend",
      "https://backend.agpt.co/api",
      "https://dev-builder.agpt.co",
    ],
    [
      "the hosted backend over plain HTTP",
      "http://backend.agpt.co/api",
      "https://platform.agpt.co",
    ],
    [
      "the hosted backend under a path",
      "https://backend.agpt.co/v2/api",
      "https://platform.agpt.co",
    ],
    ["a self-hosted AutoGPT", "/api", "https://autogpt.example.com"],
    ["this computer", "http://localhost:8006/api", "http://localhost:3000"],
  ])("is not a deployment with %s", (_case, apiURL, origin) => {
    expect(localExecutorDeployment(apiURL, origin).isWhereTheAppConnects).toBe(
      false,
    );
  });
});

describe("the PowerShell line that points the Windows app at a deployment", () => {
  it("writes both addresses to the settings file the app reads", () => {
    expect(
      localExecutorDeployment(
        "https://api.example.com/api",
        "https://app.example.com",
      ).windowsSettingsCommand,
    ).toBe(
      String.raw`New-Item -ItemType Directory -Force "$env:APPDATA\autogpt-local-executor" | Out-Null; Set-Content -LiteralPath "$env:APPDATA\autogpt-local-executor\config.toml" -Value 'platform_url = "https://api.example.com"', 'platform_oauth_url = "https://app.example.com/auth"'`,
    );
  });

  it("keeps a quote in an address inside PowerShell's quotes", () => {
    expect(
      localExecutorDeployment(
        "https://api.example.com/it's/api",
        "https://app.example.com",
      ).windowsSettingsCommand,
    ).toBe(
      String.raw`New-Item -ItemType Directory -Force "$env:APPDATA\autogpt-local-executor" | Out-Null; Set-Content -LiteralPath "$env:APPDATA\autogpt-local-executor\config.toml" -Value 'platform_url = "https://api.example.com/it''s"', 'platform_oauth_url = "https://app.example.com/auth"'`,
    );
  });
});

describe("windowsAppDownload", () => {
  it("is the release's own address once the newest release has the app", () => {
    expect(
      windowsAppDownload({ state: "available", url: RELEASED_WINDOWS_APP }),
    ).toBe(RELEASED_WINDOWS_APP);
  });

  it("is nothing while the newest release has no Windows app", () => {
    expect(windowsAppDownload({ state: "not-yet" })).toBeNull();
  });

  it.each([
    ["GitHub could not be asked", { state: "unknown" } as const],
    ["no answer has come", undefined],
  ])("is the newest release's address when %s", (_case, app) => {
    expect(windowsAppDownload(app)).toBe(NEWEST_WINDOWS_APP);
  });
});

describe("windowsAppFrom", () => {
  it("keeps an answer that names a release's own file", () => {
    expect(
      windowsAppFrom({ state: "available", url: RELEASED_WINDOWS_APP }),
    ).toEqual({ state: "available", url: RELEASED_WINDOWS_APP });
  });

  it("keeps only the state of a not-yet answer", () => {
    expect(
      windowsAppFrom({ state: "not-yet", url: "https://example.com" }),
    ).toEqual({ state: "not-yet" });
  });

  it.each([
    ["another host", "https://example.com/AutoGPTLocalPC-win-x64-Setup.exe"],
    [
      "another repository",
      "https://github.com/someone-else/AutoGPT/releases/download/v1/AutoGPTLocalPC-win-x64-Setup.exe",
    ],
    [
      "another file",
      "https://github.com/Significant-Gravitas/AutoGPT/releases/download/v1/setup.exe",
    ],
    ["a script", "javascript:alert(1)"],
    [
      "an address that only ends as a release's own file does",
      `https://example.com/?to=${RELEASED_WINDOWS_APP}`,
    ],
    [
      "an address that only starts as a release's own file does",
      `${RELEASED_WINDOWS_APP}?to=https://example.com`,
    ],
    ["the newest release's address", NEWEST_WINDOWS_APP],
    ["no address", undefined],
    ["an address that is not text", 7],
  ])("refuses an available answer with %s", (_case, url) => {
    expect(windowsAppFrom({ state: "available", url })).toEqual({
      state: "unknown",
    });
  });

  it.each([
    ["nothing", null],
    ["text", "available"],
    ["a list", [RELEASED_WINDOWS_APP]],
    ["a state it doesn't know", { state: "soon" }],
    ["no state", { url: RELEASED_WINDOWS_APP }],
  ])("reads %s as unknown", (_case, body) => {
    expect(windowsAppFrom(body)).toEqual({ state: "unknown" });
  });
});
