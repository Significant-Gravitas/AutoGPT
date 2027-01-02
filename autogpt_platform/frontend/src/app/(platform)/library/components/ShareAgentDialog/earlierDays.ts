import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { formatDayInSentence } from "@/lib/utils/time";

import {
  describeKept,
  type Kept,
  type Terms,
  type Version,
} from "./keptVersion";

/** The server lists no more than a workflow's newest 50 versions:
 *  `MAX_GRAPH_VERSIONS_FETCH` in the backend's `data/graph.py`. */
const MOST_LISTED = 50;

type SavedVersion = Version & { created_by_user_id?: string | null };

/** A state of the workflow that a team can be put on. */
export interface EarlierDay {
  /** For "Today", the one that was the workflow's when the list was read. Null
   *  when the list doesn't say. */
  version: number | null;
  /** "Today": as the workflow is when the server hears of it. */
  isToday: boolean;
  label: string;
  /** Who saved it, when that is known. */
  savedBy: string | null;
  /** What the team has now. */
  isKept: boolean;
  /** How a sentence says it: "as it was on Dec 3". */
  words: string;
}

export interface EarlierDays {
  days: EarlierDay[];
  /** Whether the workflow has older versions than the server lists. */
  isCut: boolean;
}

/** "Today" and the days the workflow was saved, newest first, one row a day.
 *  Null when there is no earlier day to put the team on. Each day is named as
 *  the team's row will name it, so the day pressed is the day shown. */
export function listEarlierDays(args: {
  terms: Terms;
  versions: SavedVersion[];
  members: OrgMemberResponse[];
  now: Date;
}): EarlierDays | null {
  const { terms, versions, members, now } = args;
  const kept = describeKept(terms, versions, now);
  if (kept.kind === "unknown") return null;

  const byDay = new Map<string, EarlierDay & { at: Date }>();
  for (const saved of newestFirst(versions)) {
    if (saved.is_active || !saved.version) continue;
    const isKept =
      kept.kind === "older" && saved.version === terms.agent_graph_version;
    const at = new Date(saved.created_at);
    const day = formatDayInSentence(at, now);
    // Other times of today aren't offered, only what the team has from it.
    if (day === "today" && !isKept) continue;
    // A day's one row is what the team has now, or else the day's last save.
    if (byDay.has(day) && !isKept) continue;
    byDay.set(day, {
      at,
      version: saved.version,
      isToday: false,
      label: labelOf(day),
      savedBy: nameOf(saved.created_by_user_id, members),
      isKept,
      words: wordsOf(
        describeKept(
          { agent_graph_version: saved.version, follow_latest: false },
          versions,
          now,
        ),
      ),
    });
  }

  const days = [...byDay.values()].sort(
    (a, b) => b.at.getTime() - a.at.getTime(),
  );
  if (days.every(({ isKept }) => isKept)) return null;
  return {
    days: [
      {
        version: versions.find((each) => each.is_active)?.version ?? null,
        isToday: true,
        label: "Today",
        savedBy: null,
        isKept: kept.kind !== "older",
        words: "as it is today",
      },
      ...days,
    ],
    isCut:
      versions.length >= MOST_LISTED &&
      versions.every(({ version }) => version !== 1),
  };
}

function newestFirst(versions: SavedVersion[]) {
  return [...versions].sort((a, b) => (b.version ?? 0) - (a.version ?? 0));
}

function labelOf(day: string) {
  if (day === "today") return "Earlier today";
  return day === "yesterday" ? "Yesterday" : day;
}

function wordsOf(kept: Kept) {
  return kept.words ?? "as it was earlier";
}

/** The first name, or the full one where two people share the first. */
function nameOf(
  userId: string | null | undefined,
  members: OrgMemberResponse[],
) {
  const person = members.find(({ user_id }) => user_id === userId);
  if (!person) return null;
  const first = firstNameOf(person);
  const isShared = members.some(
    (other) => other !== person && firstNameOf(other) === first,
  );
  return isShared ? person.name?.trim() || person.email : first;
}

function firstNameOf({ name, email }: OrgMemberResponse) {
  return name?.trim().split(/\s+/)[0] || email.split("@")[0];
}
