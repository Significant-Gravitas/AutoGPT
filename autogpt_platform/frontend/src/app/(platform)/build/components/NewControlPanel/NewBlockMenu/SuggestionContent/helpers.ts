import type { SearchEntry } from "@/app/api/__generated__/models/searchEntry";

// One chip per query: the same words searched twice (in any case) show once,
// where the newest search put them. The list arrives newest first.
export function dedupeRecentSearches(entries: SearchEntry[]) {
  const seen = new Set<string>();
  return entries.filter((entry) => {
    const key = (entry.search_query ?? "").trim().toLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}
