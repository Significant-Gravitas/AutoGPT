// Every platform release carries the Local PC downloads
// (local_executor/docs/RELEASE_RUNBOOK.md). A fork that makes its own
// releases changes this line, as it does SHIM_RELEASES in the install scripts.
const LOCAL_PC_RELEASES =
  "https://github.com/Significant-Gravitas/AutoGPT/releases";

const WINDOWS_APP_FILE = "AutoGPTLocalPC-win-x64-Setup.exe";
const CHECKSUMS_FILE = "autogpt-shim-SHA256SUMS";

// GitHub sends this address on to the newest release's own file.
export const WINDOWS_APP_NEWEST = `${LOCAL_PC_RELEASES}/latest/download/${WINDOWS_APP_FILE}`;

export const WINDOWS_APP_STATUS_PATH = "/api/local-pc/windows-app";

// A release's downloads arrive a few minutes after it is published, so an
// answer is not kept for long: a minute by the deployment itself, and no
// longer than that by a browser or by a cache in front of it.
export const WINDOWS_APP_KEPT_FOR_MS = 60 * 1000;

export const WINDOWS_APP_CACHE_CONTROL = "public, max-age=60, s-maxage=60";

// "unknown" is a look that failed. Nothing keeps it, so the next card to ask
// gets a look of its own.
export const WINDOWS_APP_NOT_KEPT = "no-store";

export const WINDOWS_APP_LOOK_TIMEOUT_MS = 4000;

// "not-yet": the newest release has no Windows app. "unknown": GitHub could
// not be asked, which says nothing about the file.
export type WindowsApp =
  | { state: "available"; url: string }
  | { state: "not-yet" }
  | { state: "unknown" };

const RELEASE_TAG = "[A-Za-z0-9][A-Za-z0-9._-]*";

const WINDOWS_APP_OF_A_RELEASE = new RegExp(
  `^${escapeForPattern(LOCAL_PC_RELEASES)}/download/${RELEASE_TAG}/${escapeForPattern(WINDOWS_APP_FILE)}$`,
);

function escapeForPattern(text: string) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// Only a release's own file is followed, or handed to a browser as a link.
export function windowsAppOfARelease(address: unknown) {
  return typeof address === "string" && WINDOWS_APP_OF_A_RELEASE.test(address)
    ? address
    : null;
}

// A release's list of checksums is attached last, and taken off again where a
// build is at fault, so without it the release's downloads are not to be
// offered. The install scripts go by it too.
export function checksumsBeside(windowsApp: string) {
  return new URL(CHECKSUMS_FILE, windowsApp).toString();
}

export function windowsAppFrom(body: unknown): WindowsApp {
  if (typeof body !== "object" || body === null) return { state: "unknown" };
  const { state, url } = body as { state?: unknown; url?: unknown };
  if (state === "not-yet") return { state };
  const file = windowsAppOfARelease(url);
  if (state === "available" && file) return { state, url: file };
  return { state: "unknown" };
}
