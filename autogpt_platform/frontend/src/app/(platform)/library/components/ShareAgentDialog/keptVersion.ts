import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import { formatDayInSentence } from "@/lib/utils/time";

export type Version = Pick<GraphModel, "version" | "is_active" | "created_at">;
export type Terms = Pick<
  GrantResponse,
  "agent_graph_version" | "follow_latest" | "created_at"
>;

/** What a team has of a workflow. `words` say it: "gets every change", "as it
 *  is today", "as it was on Dec 11"; `since` is that day alone, "Dec 11". The
 *  server lists only a workflow's newest 50 versions, so the current one can
 *  be missing after a return to an old one, and so can the one the team has:
 *  then no day is named. One newer than the list, saved since it was read, is
 *  unknown until the list is read again. */
export type Kept =
  | { kind: "every-change"; words: string }
  | { kind: "today"; words: string }
  | { kind: "older"; words: string; since: string | null }
  /** The workflow's history isn't known, or not yet read that far. */
  | { kind: "unknown"; words: null };

export function describeKept(
  terms: Terms,
  versions: Version[],
  now: Date,
): Kept {
  if (terms.follow_latest)
    return { kind: "every-change", words: "gets every change" };
  if (versions.length === 0) return { kind: "unknown", words: null };
  const kept = versions.find((v) => v.version === terms.agent_graph_version);
  if (!kept) {
    const isOlder = versions.every(
      (v) => (v.version ?? 0) > terms.agent_graph_version,
    );
    return isOlder
      ? { kind: "older", words: "as it was earlier", since: null }
      : { kind: "unknown", words: null };
  }
  if (kept.is_active) return { kind: "today", words: "as it is today" };
  const day = formatDayInSentence(dayToName(terms, kept, versions), now);
  if (day === "today")
    return {
      kind: "older",
      words: "as it was earlier today",
      since: "earlier today",
    };
  return {
    kind: "older",
    words: day === "yesterday" ? "as it was yesterday" : `as it was on ${day}`,
    since: day,
  };
}

/** What "keeps it" stands for in the choice against every change: what the
 *  team has, or coming from every change, the workflow as it is today. */
export function keptIfNotEveryChange(kept: Kept) {
  return kept.kind === "older" ? kept.words : "as it is today";
}

export function sendChangesWords(since: string | null) {
  return since
    ? `Send them the changes since ${since}`
    : "Send them the changes";
}

export function currentVersion<V extends Version>(
  versions: V[],
): V | undefined {
  return versions.find((version) => version.is_active) ?? versions[0];
}

/** The day it was shared, if it had that version then, else the day that
 *  version was saved. Sending a team the changes or undoing a stop leaves the
 *  two days apart. */
export function dayToName(terms: Terms, kept: Version, versions: Version[]) {
  return new Date(
    isFromSharing(terms, kept, versions) ? terms.created_at : kept.created_at,
  );
}

/** Whether the workflow was at that version when it was shared. */
export function isFromSharing(
  terms: Terms,
  saved: Version,
  versions: Version[],
) {
  const sharedAt = new Date(terms.created_at);
  const wasReplaced = versions.some(
    (v) =>
      (v.version ?? 0) > (saved.version ?? 0) &&
      new Date(v.created_at) <= sharedAt,
  );
  return sharedAt >= new Date(saved.created_at) && !wasReplaced;
}
