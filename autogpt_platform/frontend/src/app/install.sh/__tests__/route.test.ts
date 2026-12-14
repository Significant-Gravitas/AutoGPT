// @vitest-environment node
import { spawnSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  HTTPS_NEEDED,
  INSTALLER_ENDS_WITH,
  THEN_CONNECT,
  installScriptFor,
} from "../helpers";
import { GET, dynamic } from "../route";

// A self-hosted AutoGPT, whose backend is at another address than its pages.
const ORIGIN = "https://autogpt.example.com";
const API = "https://api.autogpt.example.com/api";
const BACKEND = "https://api.autogpt.example.com";
const SIGN_IN_PAGES = "https://autogpt.example.com/auth";
const INSTALLER = "https://autogpt.example.com/local-pc/install.sh";

// An address that is one word as it is written, and would be more to a
// shell that read it again: it would make a file where it is run.
const AWKWARD = "https://api.example.com/a'$(touch$IFS$PWD/RAN)'b";

const posix = process.platform !== "win32";
const SEPARATOR = "\x1f";

// Next hands a route its request. This one is written to take none of it.
const handler: (request: Request) => Response = GET;

function served(script: string, name: string) {
  return expect(script).toMatchFileSnapshot(join(__dirname, "served", name));
}

let folder: string;

beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), "install-sh-"));
  vi.stubEnv("BETTER_AUTH_URL", ORIGIN);
  vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "");
  vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", API);
  // Where this frontend's own server reaches the backend, inside the
  // deployment: no address for a computer outside it.
  vi.stubEnv("AGPT_SERVER_URL", "http://rest_server:8006/api");
});

afterEach(() => {
  vi.unstubAllEnvs();
  rmSync(folder, { recursive: true, force: true });
});

// An installer that writes down what it was started with and what it was
// given to read, and ends as it is told to.
const STAND_IN_INSTALLER = `#!/bin/sh
main() {
    { printf '%s\\037' "$@"; printf '\\n'; } >> "$STAND_IN_LOG.installer"
    cat > "$STAND_IN_LOG.read"
    echo "the installer's own lines"
    exit "\${STAND_IN_STATUS:-0}"
}

${INSTALLER_ENDS_WITH}
`;

// curl, as far as the script uses it: it writes down what it was started
// with, and writes the file STAND_IN_DOWNLOAD names where -o says.
const STAND_IN_CURL = `#!/bin/sh
{ printf '%s\\037' "$@"; printf '\\n'; } >> "$STAND_IN_LOG.curl"
[ -n "\${STAND_IN_DOWNLOAD:-}" ] || { echo "curl: (7) Failed to connect" >&2; exit 7; }
while [ $# -gt 0 ]; do
    case "$1" in
        -o) cat "$STAND_IN_DOWNLOAD" > "$2"; exit 0 ;;
    esac
    shift
done
exit 2
`;

// wget, the two kinds a computer with no curl may have. Each writes down
// what it was started with. Asked for its help, GNU Wget names the option
// that keeps it from following a redirect, and BusyBox's wget has none
// (measured: GNU Wget 1.21.4, BusyBox 1.36.1). Asked for a file, each
// writes STAND_IN_DOWNLOAD where -O says; GNU Wget ends as
// STAND_IN_WGET_STATUS says where that is set, having written nothing, as
// it does at a redirect it was told not to follow (8).
const STAND_IN_WGETS = {
  "GNU wget": `#!/bin/sh
{ printf '%s\\037' "$@"; printf '\\n'; } >> "$STAND_IN_LOG.wget"
if [ "$1" = --help ]; then
    echo "GNU Wget 1.21.4, a non-interactive network retriever."
    echo "       --max-redirect              maximum redirections allowed per page"
    exit 0
fi
while [ $# -gt 1 ]; do if [ "$1" = -O ]; then to=$2; fi; shift; done
if [ -n "\${STAND_IN_WGET_STATUS:-}" ]; then
    : > "$to"
    exit "$STAND_IN_WGET_STATUS"
fi
cat "$STAND_IN_DOWNLOAD" > "$to"
`,
  "BusyBox wget": `#!/bin/sh
{ printf '%s\\037' "$@"; printf '\\n'; } >> "$STAND_IN_LOG.wget"
if [ "$1" = --help ]; then
    echo "BusyBox v1.36.1 (Ubuntu 1:1.36.1-6ubuntu3.1) multi-call binary." >&2
    echo "Usage: wget [-cqS] [--spider] [-O FILE] [-o LOGFILE] [--header STR]" >&2
    echo "        [--no-check-certificate] [-P DIR] [-U AGENT] [-T SEC] URL..." >&2
    exit 1
fi
while [ $# -gt 1 ]; do if [ "$1" = -O ]; then to=$2; fi; shift; done
cat "$STAND_IN_DOWNLOAD" > "$to"
`,
};

// What the script runs besides the program it downloads with.
const BESIDES = ["sh", "mktemp", "rm", "tail", "grep", "cat"];

interface Run {
  words?: string[];
  download?: string | null;
  status?: number;
  with?: "curl" | keyof typeof STAND_IN_WGETS | "neither";
  wgetStatus?: number;
}

// The script, piped to a shell as the command pipes it.
function run(
  script: string,
  {
    words = [],
    download,
    status = 0,
    with: fetcher = "curl",
    wgetStatus,
  }: Run = {},
) {
  const programs = join(folder, "programs");
  mkdirSync(programs, { recursive: true });
  mkdirSync(join(folder, "tmp"), { recursive: true });
  // With curl, the rest of the computer's programs as they are. Without
  // it, only what the script runs: this computer's own curl is no part of
  // a computer that has none.
  let path = `${programs}:/usr/bin:/bin`;
  if (fetcher === "curl") {
    writeFileSync(join(programs, "curl"), STAND_IN_CURL, { mode: 0o755 });
  } else {
    path = programs;
    for (const name of BESIDES) {
      const found = ["/usr/bin", "/bin"]
        .map((where) => join(where, name))
        .find((candidate) => existsSync(candidate));
      if (!found) throw new Error(`this computer has no ${name}`);
      symlinkSync(found, join(programs, name));
    }
    if (fetcher !== "neither") {
      writeFileSync(join(programs, "wget"), STAND_IN_WGETS[fetcher], {
        mode: 0o755,
      });
    }
  }
  const downloaded = join(folder, "downloaded.sh");
  if (download !== null) {
    writeFileSync(downloaded, download ?? STAND_IN_INSTALLER);
  }
  const log = join(folder, "log");
  const ended = spawnSync("/bin/sh", ["-s", "--", ...words], {
    input: script,
    encoding: "utf8",
    cwd: folder,
    env: {
      // Next types a process's environment as one that has this.
      NODE_ENV: "test",
      PATH: path,
      TMPDIR: join(folder, "tmp"),
      STAND_IN_LOG: log,
      STAND_IN_STATUS: String(status),
      ...(download === null ? {} : { STAND_IN_DOWNLOAD: downloaded }),
      ...(wgetStatus === undefined
        ? {}
        : { STAND_IN_WGET_STATUS: String(wgetStatus) }),
    },
  });
  function written(name: string) {
    const file = `${log}.${name}`;
    if (!existsSync(file)) return null;
    return readFileSync(file, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((line) => line.split(SEPARATOR).slice(0, -1));
  }
  return {
    status: ended.status,
    stdout: ended.stdout,
    stderr: ended.stderr,
    curl: written("curl"),
    wget: written("wget"),
    installer: written("installer"),
    left: readdirSync(join(folder, "tmp")),
  };
}

describe("/install.sh, the one command at a deployment's root", () => {
  it("is this deployment's command, as text a shell reads, and is never stored", async () => {
    const response = handler(new NextRequest(`${ORIGIN}/install.sh`));

    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toBe("application/x-sh");
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(response.headers.get("location")).toBeNull();
    const script = await response.text();
    expect(script.startsWith("#!/bin/sh\n")).toBe(true);
    expect(script).toContain(`    installer='${INSTALLER}'\n`);
    expect(script).toContain(`    platform_url='${BACKEND}'\n`);
    expect(script).toContain(`    oauth_url='${SIGN_IN_PAGES}'\n`);
    // The backend's address is the one a browser is given, never the one
    // the frontend's server uses inside the deployment.
    expect(script).not.toContain("rest_server");
    await served(script, "https.sh");
  });

  it("is written when it is asked for, not when the frontend is built", () => {
    // One image is built once and told its address when it starts
    // (BETTER_AUTH_URL): a script written at build time would name the
    // address the build had.
    expect(dynamic).toBe("force-dynamic");
  });

  it("names this deployment whatever host a request claims", async () => {
    const asked = await handler(new NextRequest(`${ORIGIN}/install.sh`)).text();

    // What somebody else can put into a request: the host it asks for, and
    // the headers a proxy would add, for a deployment of their own.
    const forged = await handler(
      new NextRequest("http://evil.example/install.sh", {
        headers: {
          host: "evil.example",
          "x-forwarded-host": "evil.example",
          "x-forwarded-proto": "http",
          "x-forwarded-port": "80",
          forwarded: "host=evil.example;proto=http",
          origin: "http://evil.example",
          referer: "http://evil.example/",
        },
      }),
    ).text();

    expect(forged).toBe(asked);
    expect(forged).not.toContain("evil.example");
  });

  it("takes the deployment's address from where its sign-in takes it", async () => {
    vi.stubEnv("BETTER_AUTH_URL", "");
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "https://other.example.com/");

    const script = await handler(
      new NextRequest(`${ORIGIN}/install.sh`),
    ).text();

    expect(script).toContain(
      "    installer='https://other.example.com/local-pc/install.sh'\n",
    );
    expect(script).toContain(
      "    oauth_url='https://other.example.com/auth'\n",
    );
    expect(script).not.toContain(ORIGIN);
  });

  it("resolves a backend address given relative to the pages", () => {
    const script = installScriptFor("/_agpt/api", ORIGIN);

    expect(script).toContain(`    platform_url='${ORIGIN}/_agpt'\n`);
  });

  it("is the command for a deployment on this computer over plain HTTP", async () => {
    const script = installScriptFor(
      "http://localhost:8006/api",
      "http://localhost:3000",
    );

    expect(script).toContain("    curl -fsSL --max-redirs 0 ");
    expect(script).not.toContain("--proto");
    await served(script, "this-computer.sh");
    // The addresses are written into it and nothing else of it follows from
    // them: the same deployment at another port is the same text with that
    // port. (The package's own tests run this file at an address of theirs.)
    expect(
      installScriptFor("http://localhost:8006/api", "http://127.0.0.1:41234"),
    ).toBe(
      script.replaceAll("http://localhost:3000", "http://127.0.0.1:41234"),
    );
  });

  it("refuses for a deployment over plain HTTP that is not this computer, as the card does", async () => {
    const script = installScriptFor(
      "http://192.168.1.20:8006/api",
      "http://192.168.1.20:3000",
    );

    expect(script).not.toContain("curl");
    expect(script).not.toContain("platform_url");
    await served(script, "plain-http.sh");
    // The sentence is the setup card's own.
    const card = join(
      process.cwd(),
      "src/app/(platform)/copilot/components/EmptySession/components/ExecutionTargetPicker/components/LocalExecutorSetup",
    );
    const said = readdirSync(card, { recursive: true, encoding: "utf8" })
      .filter((file) => file.endsWith(".tsx"))
      .map((file) => readFileSync(join(card, file), "utf8"))
      .join("\n")
      .replace(/\s+/g, " ");
    expect(said).toContain(HTTPS_NEEDED);
  });

  it("holds the installer to the last line the installer really has", () => {
    const installer = readFileSync(
      join(process.cwd(), "public", "local-pc", "install.sh"),
      "utf8",
    );

    expect(installer.trimEnd().split("\n").at(-1)).toBe(INSTALLER_ENDS_WITH);
    expect(installScriptFor(API, ORIGIN)).toContain(
      `    ends_with='${INSTALLER_ENDS_WITH}'\n`,
    );
  });

  it("writes an address into the script as one word, whatever it holds", () => {
    const script = installScriptFor(`${AWKWARD}/api`, ORIGIN);

    expect(script).toContain(
      "    platform_url='https://api.example.com/a'\\''$(touch$IFS$PWD/RAN)'\\''b'\n",
    );
  });
});

describe.skipIf(!posix)("the command, run", () => {
  it("fetches the deployment's installer over HTTPS alone and hands it the deployment's two addresses", () => {
    const ended = run(installScriptFor(API, ORIGIN));

    expect(ended.status).toBe(0);
    expect(ended.curl).toEqual([
      [
        "--proto",
        "=https",
        "--tlsv1.2",
        "-fsSL",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1",
        "--speed-time",
        "60",
        "-o",
        expect.stringMatching(/\/tmp\/autogpt-install\.[^/]+\/install\.sh$/),
        INSTALLER,
      ],
    ]);
    expect(ended.installer).toEqual([
      ["--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES],
    ]);
    expect(ended.stdout).toBe("the installer's own lines\n");
    expect(ended.stderr).toBe("");
    // Nothing of the download is left behind.
    expect(ended.left).toEqual([]);
  });

  it("hands on the words after `sh -s --`, before the addresses", () => {
    const ended = run(installScriptFor(API, ORIGIN), { words: ["connect"] });

    expect(ended.installer).toEqual([
      [
        "connect",
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
      ],
    ]);
  });

  it("told to install only, hands the installer no address and says how to connect", () => {
    const ended = run(installScriptFor(API, ORIGIN), {
      words: ["install-only"],
    });

    expect(ended.status).toBe(0);
    expect(ended.installer).toEqual([["install-only"]]);
    expect(ended.stdout).toBe(`the installer's own lines\n${THEN_CONNECT}\n`);
  });

  it("says nothing of connecting after an install that failed", () => {
    const ended = run(installScriptFor(API, ORIGIN), {
      words: ["install-only"],
      status: 1,
    });

    expect(ended.status).toBe(1);
    expect(ended.stdout).toBe("the installer's own lines\n");
  });

  // An address left out would be the program's own choice of one: the hosted
  // AutoGPT's, beside an address of the person's own that is another's.
  it.each([
    [
      ["--platform-url", "https://theirs.example"],
      ["--platform-oauth-url", SIGN_IN_PAGES],
    ],
    [
      ["--platform-url=https://theirs.example"],
      ["--platform-oauth-url", SIGN_IN_PAGES],
    ],
    [
      ["--platform-oauth-url", "https://theirs.example/auth"],
      ["--platform-url", BACKEND],
    ],
    [
      ["connect", "--platform-oauth-url=https://theirs.example/auth"],
      ["--platform-url", BACKEND],
    ],
    [
      [
        "--platform-oauth-url=https://theirs.example/auth",
        "--platform-url",
        "https://api.theirs.example",
      ],
      [],
    ],
  ])(
    "handed an address by the person, adds only the one they left out: %j",
    (words, added) => {
      const ended = run(installScriptFor(API, ORIGIN), { words });

      expect(ended.installer).toEqual([[...words, ...added]]);
    },
  );

  it.each([78, 1, 130])("ends as the installer ended: %i", (status) => {
    const ended = run(installScriptFor(API, ORIGIN), { status });

    expect(ended.status).toBe(status);
    expect(ended.left).toEqual([]);
  });

  it("gives the installer nothing to read, piped as it is", () => {
    const script = installScriptFor(API, ORIGIN);

    run(`${script}${"# What follows the script.\n".repeat(40_000)}`);

    expect(readFileSync(join(folder, "log.read"), "utf8")).toBe("");
  });

  it("ends 1 and says so where the installer can't be fetched, and runs nothing", () => {
    const ended = run(installScriptFor(API, ORIGIN), { download: null });

    expect(ended.status).toBe(1);
    expect(ended.installer).toBeNull();
    expect(ended.stderr).toBe(
      "curl: (7) Failed to connect\n" +
        "\n" +
        `AutoGPT install failed: could not download ${INSTALLER}. Check that this computer can reach ${ORIGIN}, then run the command again.\n`,
    );
    expect(ended.stdout).toBe("");
    expect(ended.left).toEqual([]);
  });

  it("with no curl, has wget follow no redirect either", () => {
    const ended = run(installScriptFor(API, ORIGIN), { with: "GNU wget" });

    expect(ended.status).toBe(0);
    // Asked first whether it can be told so, then told.
    expect(ended.wget).toEqual([
      ["--help"],
      [
        "-q",
        "--max-redirect=0",
        "--connect-timeout=30",
        "--read-timeout=60",
        "--tries=3",
        "-O",
        expect.stringMatching(/\/tmp\/autogpt-install\.[^/]+\/install\.sh$/),
        INSTALLER,
      ],
    ]);
    expect(ended.installer).toEqual([
      ["--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES],
    ]);
    expect(ended.left).toEqual([]);
  });

  it("runs nothing where wget was sent on by a redirect it does not follow", () => {
    // GNU Wget ends 8 there, and leaves the file it was to write empty.
    const ended = run(installScriptFor(API, ORIGIN), {
      with: "GNU wget",
      wgetStatus: 8,
    });

    expect(ended.status).toBe(1);
    expect(ended.installer).toBeNull();
    expect(ended.stderr).toBe(
      `\nAutoGPT install failed: could not download ${INSTALLER}. Check that this computer can reach ${ORIGIN}, then run the command again.\n`,
    );
    expect(ended.left).toEqual([]);
  });

  it("does not use a wget that can't be kept from following a redirect", () => {
    // BusyBox's follows every redirect and has no option for it. What it
    // fetched would be run, and nothing but its last line is checked.
    const ended = run(installScriptFor(API, ORIGIN), { with: "BusyBox wget" });

    expect(ended.status).toBe(1);
    expect(ended.stderr).toBe(
      "\nAutoGPT install failed: this computer has no curl, and the wget it has can't be kept from following a redirect. Install curl and run the command again.\n",
    );
    expect(ended.stdout).toBe("");
    // It was asked what it can do, and never for the installer.
    expect(ended.wget).toEqual([["--help"]]);
    expect(ended.installer).toBeNull();
    expect(ended.left).toEqual([]);
  });

  it("says so where there is neither curl nor wget", () => {
    const ended = run(installScriptFor(API, ORIGIN), { with: "neither" });

    expect(ended.status).toBe(1);
    expect(ended.stderr).toBe(
      "\nAutoGPT install failed: this computer has neither curl nor wget to download with. Install one of them and run the command again.\n",
    );
    expect(ended.installer).toBeNull();
    expect(ended.left).toEqual([]);
  });

  it.each([
    ["half of it", STAND_IN_INSTALLER.slice(0, 60)],
    [
      "all but its last line",
      STAND_IN_INSTALLER.split("\n").slice(0, -2).join("\n") + "\n",
    ],
    ["a page that is no installer", "<!doctype html><title>Sign in</title>\n"],
    ["nothing", ""],
  ])(
    "runs nothing of a download that is not the whole installer: %s",
    (_, download) => {
      const ended = run(installScriptFor(API, ORIGIN), { download });

      expect(ended.status).toBe(1);
      expect(ended.installer).toBeNull();
      expect(ended.stderr).toContain(`could not download ${INSTALLER}.`);
    },
  );

  it.each([
    ["the command", API, ORIGIN],
    ["the refusal", "http://192.168.1.20:8006/api", "http://192.168.1.20:3000"],
  ])("%s, cut short anywhere, runs and says nothing", (_, api, origin) => {
    const script = installScriptFor(api, origin);
    const lines = script.split("\n");
    // Every prefix that ends at a line's end, and some that end inside one.
    const cuts = lines
      .map((_, index) => lines.slice(0, index).join("\n") + "\n")
      .slice(0, -1);
    cuts.push(script.slice(0, -2), script.slice(0, script.length / 2));

    for (const cut of cuts) {
      const ended = run(cut);

      expect([ended.curl, ended.installer, ended.stdout, cut.length]).toEqual([
        null,
        null,
        "",
        cut.length,
      ]);
      expect(ended.stderr).not.toContain("AutoGPT");
    }
  });

  // By each name a browser may have for this computer, the last of which
  // has what a shell reads as a pattern in it.
  it.each(["localhost", "127.0.0.1", "[::1]"])(
    "over plain HTTP on this computer, as %s, follows no redirect",
    (host) => {
      const ended = run(
        installScriptFor(`http://${host}:8006/api`, `http://${host}:3000`),
      );

      expect(ended.status).toBe(0);
      expect(ended.curl?.[0].slice(0, 3)).toEqual([
        "-fsSL",
        "--max-redirs",
        "0",
      ]);
      expect(ended.curl?.[0].at(-1)).toBe(
        `http://${host}:3000/local-pc/install.sh`,
      );
      expect(ended.installer).toEqual([
        [
          "--platform-url",
          `http://${host}:8006`,
          "--platform-oauth-url",
          `http://${host}:3000/auth`,
        ],
      ]);
    },
  );

  it("an address with a quote in it reaches the installer as it is, and nothing in it is run", () => {
    const ended = run(installScriptFor(`${AWKWARD}/api`, ORIGIN));

    expect(ended.installer).toEqual([
      ["--platform-url", AWKWARD, "--platform-oauth-url", SIGN_IN_PAGES],
    ]);
    expect(existsSync(join(folder, "RAN"))).toBe(false);
  });

  it("says the deployment's address as it is, and runs nothing in it", () => {
    // A host may hold what a shell would run, where the address is read
    // again inside double quotes. Here that is a program this computer has.
    const programs = join(folder, "programs");
    mkdirSync(programs, { recursive: true });
    writeFileSync(join(programs, "mark"), "#!/bin/sh\n: > RAN\n", {
      mode: 0o755,
    });
    const theirs = "https://a$(mark).example.com";

    const ended = run(installScriptFor(API, theirs), { download: null });

    expect(new URL(theirs).origin).toBe(theirs);
    expect(ended.status).toBe(1);
    // After whatever the program that fetches said of it.
    expect(
      ended.stderr.endsWith(
        `\nAutoGPT install failed: could not download ${theirs}/local-pc/install.sh. Check that this computer can reach ${theirs}, then run the command again.\n`,
      ),
    ).toBe(true);
    expect(existsSync(join(folder, "RAN"))).toBe(false);
  });

  it("for a deployment over plain HTTP elsewhere, says the card's sentence and ends 1", () => {
    const ended = run(
      installScriptFor(
        "http://192.168.1.20:8006/api",
        "http://192.168.1.20:3000",
      ),
    );

    expect(ended.status).toBe(1);
    expect(ended.stderr).toBe(`\nAutoGPT install failed: ${HTTPS_NEEDED}\n`);
    expect(ended.stdout).toBe("");
    expect(ended.curl).toBeNull();
  });
});
