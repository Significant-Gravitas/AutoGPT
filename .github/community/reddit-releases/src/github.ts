import type { Deps } from "./env";

// GitHub's public API, without a token. The app only reads releases and sends
// GitHub nothing about anyone on Reddit.
const API = "https://api.github.com";
const USER_AGENT = "autogpt-reddit-releases";
// The releases the app follows: the newest page. GitHub leaves drafts out of
// it for a request without a token.
export const PAGE_SIZE = 30;

export const REPOSITORY_RE = /^[A-Za-z0-9-]+\/[A-Za-z0-9._-]+$/;

export interface Release {
  id: number;
  tag: string;
  notes: string | null;
  draft: boolean;
  prerelease: boolean;
  createdAt: string;
  publishedAt: string | null;
}

export class GitHubError extends Error {
  constructor(
    readonly status: number | null,
    what: string,
  ) {
    super(`GitHub ${what} failed: ${status === null ? "no answer" : `HTTP ${status}`}`);
  }
}

function parseRelease(item: unknown): Release | null {
  if (typeof item !== "object" || item === null) return null;
  const data = item as Record<string, unknown>;
  if (typeof data.id !== "number" || typeof data.tag_name !== "string" || typeof data.created_at !== "string") {
    return null;
  }
  return {
    id: data.id,
    tag: data.tag_name,
    notes: typeof data.body === "string" ? data.body : null,
    draft: data.draft === true,
    prerelease: data.prerelease === true,
    createdAt: data.created_at,
    publishedAt: typeof data.published_at === "string" ? data.published_at : null,
  };
}

async function get(deps: Deps, path: string, what: string): Promise<{ status: number; data: unknown }> {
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

// The newest releases, newest first.
export async function listReleases(deps: Deps, repository: string): Promise<Release[]> {
  const { data } = await get(deps, `/repos/${repository}/releases?per_page=${PAGE_SIZE}`, "release list");
  if (!Array.isArray(data)) throw new GitHubError(404, "release list");
  return data.map(parseRelease).filter((release): release is Release => release !== null);
}

// The release on a tag, or null when there is none or it is a draft.
export async function releaseByTag(deps: Deps, repository: string, tag: string): Promise<Release | null> {
  const { status, data } = await get(deps, `/repos/${repository}/releases/tags/${encodeURIComponent(tag)}`, "release read");
  if (status === 404) return null;
  const release = parseRelease(data);
  if (!release) throw new GitHubError(status, "release read");
  return release;
}
