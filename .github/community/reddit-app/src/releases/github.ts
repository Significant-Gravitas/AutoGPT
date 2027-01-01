import type { Deps } from "../env";
import { GitHubError, get } from "../github";

// The releases the app follows: the newest page. GitHub leaves drafts out of
// it for a request that can't see them.
export const PAGE_SIZE = 30;

export interface Release {
  id: number;
  tag: string;
  notes: string | null;
  draft: boolean;
  prerelease: boolean;
  createdAt: string;
  publishedAt: string | null;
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

// The newest releases, newest first.
export async function listReleases(deps: Deps, repository: string, token: string): Promise<Release[]> {
  const { data } = await get(deps, `/repos/${repository}/releases?per_page=${PAGE_SIZE}`, "release list", token);
  if (!Array.isArray(data)) throw new GitHubError(404, "release list");
  return data.map(parseRelease).filter((release): release is Release => release !== null);
}

// The release on a tag, or null when there is none or it is a draft.
export async function releaseByTag(deps: Deps, repository: string, tag: string, token: string): Promise<Release | null> {
  const { status, data } = await get(deps, `/repos/${repository}/releases/tags/${encodeURIComponent(tag)}`, "release read", token);
  if (status === 404) return null;
  const release = parseRelease(data);
  if (!release) throw new GitHubError(status, "release read");
  return release;
}
