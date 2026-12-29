import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import { formatDayInSentence } from "@/lib/utils/time";

type Version = Pick<GraphModel, "version" | "is_active" | "created_at">;
type Kept = Pick<
  GrantResponse,
  "agent_graph_version" | "follow_latest" | "created_at"
>;

/** What a team's row says it has: "gets every change", "as it is today", "as
 *  it was on Dec 11". Null while the workflow's history isn't known. */
export function describeKept(kept: Kept, versions: Version[], now: Date) {
  if (kept.follow_latest) return "gets every change";
  const current = currentVersion(versions);
  if (!current) return null;
  if (current.version === kept.agent_graph_version) return "as it is today";
  const day = keptDay(kept, versions, now);
  return day && `as it was ${day}`;
}

export function currentVersion(versions: Version[]) {
  return versions.find((version) => version.is_active) ?? versions[0];
}

/** The day to name for what a team keeps: the day it was shared, if it had
 *  that version then, else the day that version was saved. Sending a team the
 *  changes or undoing a stop leaves the two days apart. */
function keptDay(kept: Kept, versions: Version[], now: Date) {
  const version = versions.find((v) => v.version === kept.agent_graph_version);
  if (!version) return null;
  const savedAt = new Date(version.created_at).getTime();
  const sharedAt = new Date(kept.created_at).getTime();
  const replacedAt = versions
    .filter((v) => (v.version ?? 0) > kept.agent_graph_version)
    .map((v) => new Date(v.created_at).getTime());
  const wasCurrentWhenShared =
    sharedAt >= savedAt && replacedAt.every((time) => sharedAt < time);
  const day = formatDayInSentence(
    new Date(wasCurrentWhenShared ? sharedAt : savedAt),
    now,
  );
  if (day === "today") return "earlier today";
  return day === "yesterday" ? day : `on ${day}`;
}
