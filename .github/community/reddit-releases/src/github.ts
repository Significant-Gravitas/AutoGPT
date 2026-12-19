import type { Deps } from "./env";

// GitHub's public API, without a token. The app only reads, and sends GitHub
// nothing about anyone on Reddit.
const API = "https://api.github.com";
const USER_AGENT = "autogpt-reddit-releases";

export const REPOSITORY_RE = /^[A-Za-z0-9-]+\/[A-Za-z0-9._-]+$/;

export class GitHubError extends Error {
  constructor(
    readonly status: number | null,
    what: string,
  ) {
    super(`GitHub ${what} failed: ${status === null ? "no answer" : `HTTP ${status}`}`);
  }
}

// A GET of `path` under the API. A 404 comes back as a status with no data;
// any other failure throws a GitHubError.
export async function get(deps: Deps, path: string, what: string): Promise<{ status: number; data: unknown }> {
  let response: Response;
  try {
    response = await deps.fetch(`${API}${path}`, {
      headers: {
        Accept: "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
      },
    });
  } catch {
    throw new GitHubError(null, what);
  }
  if (response.status === 404) return { status: 404, data: null };
  if (!response.ok) throw new GitHubError(response.status, what);
  try {
    return { status: response.status, data: await response.json() };
  } catch {
    throw new GitHubError(response.status, what);
  }
}
