import { apiRequest } from "./client";

/** The buckets `GET /api/search/global` can be narrowed to with `types`. */
export type SearchBucket = "agents" | "files" | "chats";

/** `SearchResultItem` in backend/api/features/search/model.py. */
export interface SearchResultItem {
  id: string;
  type: "library_agent" | "store_agent" | "workspace_file" | "chat_session";
  title: string;
  subtitle: string | null;
  /** For a file: `path`, `mime_type` and `size_bytes`. */
  metadata: Record<string, unknown>;
  score: number | null;
  updated_at: string | null;
}

/** `GlobalSearchResponse`: a bucket left out of `types` comes back empty. */
export interface GlobalSearchResponse {
  agents: SearchResultItem[];
  files: SearchResultItem[];
  chats: SearchResultItem[];
}

// The route's largest page per bucket.
const PER_TYPE_LIMIT = 10;

export const searchKeys = {
  global: (bucket: SearchBucket, query: string) =>
    ["search", "global", bucket, query] as const,
};

/**
 * One bucket of the global search. A non-empty query is paid for and rate
 * limited on the server, so callers wait for the typing to settle first.
 */
export function searchBucket(
  bucket: SearchBucket,
  query: string,
  { signal }: { signal?: AbortSignal } = {},
) {
  return apiRequest<GlobalSearchResponse>("/api/search/global", {
    query: { q: query, per_type_limit: PER_TYPE_LIMIT, types: bucket },
    signal,
  });
}
