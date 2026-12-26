import { windowsAppFrom } from "@/app/api/local-pc/windows-app/helpers";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  computerSystemFrom,
  localExecutorDeployment,
  offersTheWindowsApp,
  windowsAppOffer,
} from "../helpers";

const NEWEST_WINDOWS_APP =
  "https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/AutoGPTLocalPC-win-x64-Setup.exe";
const RELEASED_WINDOWS_APP =
  "https://github.com/Significant-Gravitas/AutoGPT/releases/download/autogpt-platform-beta-v0.12.3/AutoGPTLocalPC-win-x64-Setup.exe";

describe("localExecutorDeployment", () => {
  it.each([
    [
      "the hosted AutoGPT",
      "https://backend.agpt.co/api",
      "https://platform.agpt.co",
    ],
    [
      "a self-hosted AutoGPT",
      "https://api.autogpt.example.com/api",
      "https://autogpt.example.com",
    ],
    [
      "the hosted pages before another backend",
      "https://dev-server.agpt.co/api",
      "https://platform.agpt.co",
    ],
    [
      "the hosted backend behind other pages",
      "https://backend.agpt.co/api",
      "https://dev-builder.agpt.co",
    ],
    ["a backend under a path", "/backend/api/", "https://my-autogpt.example"],
    ["this computer over HTTPS", "/api", "https://localhost:3000"],
  ])(
    "gives %s the one command, from the address its pages are at, with nothing after sh",
    (_case, apiURL, origin) => {
      expect(localExecutorDeployment(apiURL, origin).installCommands).toEqual({
        unix: `curl -fsSL ${origin}/install.sh | sh`,
      });
    },
  );

  it.each(["http://localhost:3000", "http://127.0.0.1:3000"])(
    "installs over plain HTTP from this computer's own address %s, following no redirect",
    (origin) => {
      expect(
        localExecutorDeployment("http://localhost:8006/api", origin)
          .installCommands,
      ).toEqual({
        unix: `curl -fsSL --max-redirs 0 ${origin}/install.sh | sh`,
      });
    },
  );

  it("puts an IPv6 address in quotes, where a Mac's shell would read its brackets as a pattern", () => {
    expect(
      localExecutorDeployment("http://localhost:8006/api", "http://[::1]:3000")
        .installCommands,
    ).toEqual({
      unix: "curl -fsSL --max-redirs 0 'http://[::1]:3000/install.sh' | sh",
    });
  });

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

  it("leaves the script's address bare when every character of it is plain to a shell", () => {
    expect(
      localExecutorDeployment("/api", "https://my_auto-gpt.example.com:8443")
        .installCommands?.unix,
    ).toBe("curl -fsSL https://my_auto-gpt.example.com:8443/install.sh | sh");
  });

  it.each(["~", "&", "$", "!", "*", "(", ")", ";"])(
    "puts the script's address in quotes when it holds %s, so a shell reads nothing into it",
    (character) => {
      const origin = `https://a${character}b.example.com`;

      expect(
        localExecutorDeployment("/api", origin).installCommands?.unix,
      ).toBe(`curl -fsSL '${origin}/install.sh' | sh`);
    },
  );

  it("writes a quote in the script's address as %27, inside the quotes", () => {
    expect(
      localExecutorDeployment("/api", "https://it's.example.com")
        .installCommands?.unix,
    ).toBe("curl -fsSL 'https://it%27s.example.com/install.sh' | sh");
  });

  it("names no address after sh, no word for the script, and no HTTPS options for curl", () => {
    for (const [apiURL, origin] of [
      ["https://backend.agpt.co/api", "https://platform.agpt.co"],
      ["https://api.example.com/api", "https://app.example.com"],
      ["http://localhost:8006/api", "http://localhost:3000"],
    ]) {
      expect(
        localExecutorDeployment(apiURL, origin).installCommands?.unix,
      ).not.toMatch(
        /connect|--proto|--tlsv1\.2|local-pc|sh -s|--platform-|api\.|8006|'/,
      );
    }
  });

  it("preserves a self-hosted backend path prefix, for the Windows app's settings", () => {
    const deployment = localExecutorDeployment(
      "/backend/api/",
      "https://my-autogpt.example",
    );

    expect(deployment.platformURL).toBe("https://my-autogpt.example/backend");
    expect(deployment.windowsSettingsCommand).toContain(
      `'platform_url = "https://my-autogpt.example/backend"'`,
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
      "a browser that says it is on an iPad",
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

  it("takes Safari on an iPad for the Mac it says it is, word for word, and opens on macOS", () => {
    // What iPadOS Safari sends unless a person asks for the mobile site:
    // nothing in it says iPad.
    const safariOnAnIPad =
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15";

    expect(safariOnAnIPad).not.toMatch(/iPad|Mobile/);
    expect(computerSystemFrom(safariOnAnIPad)).toBe("macos");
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
  it("puts both addresses first in the settings file the app reads, and keeps the file's other lines", async () => {
    const command = localExecutorDeployment(
      "https://api.autogpt.example.com/api",
      "https://autogpt.example.com",
    ).windowsSettingsCommand;

    expect(command).toBe(
      String.raw`& { $ErrorActionPreference = 'Stop'; $folder = "$env:APPDATA\autogpt-local-executor"; $file = "$folder\config.toml"; $rest = @(if (Test-Path -LiteralPath $file) { [IO.File]::ReadAllLines($file) | Where-Object { $_ -notmatch '^\s*["\x27]?platform_(ws_|oauth_)?url["\x27]?\s*=' } }); New-Item -ItemType Directory -Force $folder | Out-Null; [IO.File]::WriteAllLines("$file.new", [string[]](@('platform_url = "https://api.autogpt.example.com"', 'platform_oauth_url = "https://autogpt.example.com/auth"') + $rest)); Move-Item -Force -LiteralPath "$file.new" -Destination $file }`,
    );
    // Run for real on Windows, in both of its PowerShells, by
    // local_executor/tests/test_windows_settings_line.py, which reads the
    // line from this file.
    await expect(`${command}\n`).toMatchFileSnapshot(
      join(__dirname, "served", "windows-settings.ps1"),
    );
  });

  it("is, on the hosted AutoGPT, the same line with the two addresses the app connects to by itself", async () => {
    const hosted = localExecutorDeployment(
      "https://backend.agpt.co/api",
      "https://platform.agpt.co",
    );
    const elsewhere = localExecutorDeployment(
      "https://api.autogpt.example.com/api",
      "https://autogpt.example.com",
    );

    expect(hosted.isWhereTheAppConnects).toBe(true);
    expect(hosted.windowsSettingsCommand).toBe(
      elsewhere.windowsSettingsCommand
        .replace("https://api.autogpt.example.com", "https://backend.agpt.co")
        .replace(
          "https://autogpt.example.com/auth",
          "https://platform.agpt.co/auth",
        ),
    );
    // Run for real on Windows as the line above is, and held there to the
    // addresses the app has when no settings file names any.
    await expect(`${hosted.windowsSettingsCommand}\n`).toMatchFileSnapshot(
      join(__dirname, "served", "windows-settings-hosted.ps1"),
    );
  });

  it("keeps what PowerShell would read into an address inside single quotes", () => {
    expect(
      localExecutorDeployment(
        "https://user@api.example.com:8443/a$b;c&d|e,f+g=h/api",
        "https://app.example.com",
      ).windowsSettingsCommand,
    ).toContain(
      `@('platform_url = "https://user@api.example.com:8443/a$b;c&d|e,f+g=h"', 'platform_oauth_url = "https://app.example.com/auth"')`,
    );
  });

  it("keeps a quote in an address inside PowerShell's quotes", () => {
    expect(
      localExecutorDeployment(
        "https://api.example.com/it's/api",
        "https://app.example.com",
      ).windowsSettingsCommand,
    ).toContain(
      `@('platform_url = "https://api.example.com/it''s"', 'platform_oauth_url = "https://app.example.com/auth"')`,
    );
  });

  it("is the same line for every deployment but for the two addresses", () => {
    const one = localExecutorDeployment(
      "https://api.example.com/api",
      "https://app.example.com",
    ).windowsSettingsCommand;
    const other = localExecutorDeployment(
      "https://dev-server.agpt.co/api",
      "https://dev-builder.agpt.co",
    ).windowsSettingsCommand;

    expect(
      one
        .replace("https://api.example.com", "https://dev-server.agpt.co")
        .replace(
          "https://app.example.com/auth",
          "https://dev-builder.agpt.co/auth",
        ),
    ).toBe(other);
  });
});

describe("offersTheWindowsApp", () => {
  const overHTTPS = localExecutorDeployment(
    "https://backend.agpt.co/api",
    "https://platform.agpt.co",
  );
  const overPlainHTTP = localExecutorDeployment(
    "http://autogpt.lan:8006/api",
    "http://autogpt.lan:3000",
  );

  it("asks about the app on the Windows tab of a deployment that offers it", () => {
    expect(offersTheWindowsApp("windows", overHTTPS)).toBe(true);
  });

  it.each([
    ["on the macOS tab", "macos", overHTTPS],
    ["on the Linux tab", "linux", overHTTPS],
    ["of a deployment over plain HTTP", "windows", overPlainHTTP],
    ["before the deployment is known", "windows", null],
  ] as const)("asks nothing %s", (_case, system, deployment) => {
    expect(offersTheWindowsApp(system, deployment)).toBe(false);
  });
});

describe("windowsAppOffer", () => {
  it("is the release's own file once the newest release has the app", () => {
    expect(
      windowsAppOffer({ state: "available", url: RELEASED_WINDOWS_APP }, false),
    ).toEqual({ kind: "download", url: RELEASED_WINDOWS_APP });
  });

  it("is no download while the newest release has no Windows app", () => {
    expect(windowsAppOffer({ state: "not-yet" }, false)).toEqual({
      kind: "none",
    });
  });

  it("is nothing to press, and no word that there is none, until an answer has come", () => {
    expect(windowsAppOffer(undefined, false)).toEqual({ kind: "checking" });
  });

  it.each([
    ["GitHub could not be asked", { state: "unknown" } as const, false],
    ["the deployment's own answer failed", undefined, true],
  ])("is the newest release's address when %s", (_case, app, askingFailed) => {
    expect(windowsAppOffer(app, askingFailed)).toEqual({
      kind: "download",
      url: NEWEST_WINDOWS_APP,
    });
  });

  it.each([
    [
      "the release's own file",
      { state: "available", url: RELEASED_WINDOWS_APP } as const,
      { kind: "download", url: RELEASED_WINDOWS_APP },
    ],
    ["no download", { state: "not-yet" } as const, { kind: "none" }],
  ])(
    "stays %s when a later look fails after that answer",
    (_case, app, offer) => {
      expect(windowsAppOffer(app, true)).toEqual(offer);
    },
  );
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
