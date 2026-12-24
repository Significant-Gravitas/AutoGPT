import { HOUR, log, type Deps } from "./env";

// GitHub's public API. The app only reads, and sends GitHub nothing about
// anyone on Reddit.
const API = "https://api.github.com";
const USER_AGENT = "autogpt-reddit-app";

// The repository the app reads, outside test mode.
export const REPOSITORY = "Significant-Gravitas/AutoGPT";
export const REPOSITORY_RE = /^[A-Za-z0-9-]+\/[A-Za-z0-9._-]+$/;

export class GitHubError extends Error {
  constructor(
    readonly status: number | null,
    what: string,
    // When GitHub said to try again, as a Unix time in milliseconds.
    readonly retryAt: number | null = null,
  ) {
    super(`GitHub ${what} failed: ${status === null ? "no answer" : `HTTP ${status}`}`);
  }
}

// The longest the app waits when GitHub says to. A time far ahead, right or
// wrong, would otherwise hold up the schedule and Check releases now.
const LONGEST_WAIT = HOUR;

function retryAtOf(response: Response, now: number): number | null {
  const after = Number(response.headers.get("retry-after"));
  if (Number.isFinite(after) && after > 0) return Math.min(now + after * 1000, now + LONGEST_WAIT);
  if (response.headers.get("x-ratelimit-remaining") === "0") {
    const reset = Number(response.headers.get("x-ratelimit-reset"));
    if (Number.isFinite(reset) && reset > 0) return Math.min(reset * 1000, now + LONGEST_WAIT);
  }
  return null;
}

// A GET of `path` under the API, with the token when there is one. A 404
// comes back as a status with no data; any other failure throws a
// GitHubError. A token GitHub rejects is dropped, and the read made without it.
export async function get(
  deps: Deps,
  path: string,
  what: string,
  token = "",
): Promise<{ status: number; data: unknown }> {
  let response: Response;
  try {
    response = await deps.fetch(`${API}${path}`, {
      headers: {
        Accept: "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
    });
  } catch {
    throw new GitHubError(null, what);
  }
  if (response.status === 401 && token) {
    log("github_token_rejected");
    return get(deps, path, what);
  }
  if (response.status === 404) return { status: 404, data: null };
  if (!response.ok) throw new GitHubError(response.status, what, retryAtOf(response, deps.now()));
  try {
    return { status: response.status, data: await response.json() };
  } catch {
    throw new GitHubError(response.status, what);
  }
}
