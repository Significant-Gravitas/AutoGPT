import type { SessionSummary } from "@/lib/api/chat";
import type { Expert } from "@/lib/api/experts";
import type { Routine } from "@/lib/api/routines";
import type { SearchResultItem } from "@/lib/api/search";
import type { WorkspaceFile } from "@/lib/api/workspace";
import { palette } from "@/lib/expertPalette";
import { OTTO_AVATAR_URL, OTTO_NAME, OTTO_ROLE, OTTO_TINT } from "@/lib/otto";
import { avatarSource, avatarTint, roleLine } from "@/features/team/helpers";

// The list route's maximum page size.
export const DRAWER_SESSION_LIMIT = 100;

export interface ChatGroup {
  key: string;
  label: string;
  role: string | null;
  avatar: string | null;
  tint: string;
  isOtto: boolean;
  sessions: SessionSummary[];
  /** The group's most recently updated chat. */
  latest: SessionSummary;
  isBusy: boolean;
}

export interface ChatMatch {
  session: SessionSummary;
  group: ChatGroup;
}

// Same order as the web sidebar: Otto first, then each expert in the order
// their most recent chat appears in the list.
export function groupChatsByExpert(
  sessions: SessionSummary[],
  experts: Expert[],
): ChatGroup[] {
  const byExpert = new Map<string | null, SessionSummary[]>();
  for (const session of sessions) {
    const key = session.expert_id ?? null;
    const bucket = byExpert.get(key);
    if (bucket) bucket.push(session);
    else byExpert.set(key, [session]);
  }

  const expertsByID = new Map(experts.map((expert) => [expert.id, expert]));
  const groups = [...byExpert.entries()].map(([expertID, grouped]) =>
    toGroup(expertID, grouped, expertsByID),
  );
  return [
    ...groups.filter((group) => group.isOtto),
    ...groups.filter((group) => !group.isOtto),
  ];
}

// Past the first page the drawer can't know a group's real count.
export function chatCountLabel(count: number, isTruncated: boolean) {
  return isTruncated ? `${count}+` : String(count);
}

export function chatTitle(session: SessionSummary) {
  return session.title || "New chat";
}

/** Loaded chats whose title or expert name holds the query, newest first. */
export function searchChats(groups: ChatGroup[], query: string): ChatMatch[] {
  const needle = query.trim().toLowerCase();
  if (!needle) return [];
  return groups
    .flatMap((group) => group.sessions.map((session) => ({ session, group })))
    .filter(
      ({ session, group }) =>
        (session.title ?? "").toLowerCase().includes(needle) ||
        group.label.toLowerCase().includes(needle),
    )
    .sort((a, b) => updatedAt(b.session) - updatedAt(a.session));
}

function updatedAt(session: SessionSummary) {
  const time = Date.parse(session.updated_at);
  return Number.isNaN(time) ? 0 : time;
}

function latestOf(sessions: SessionSummary[]) {
  return sessions.reduce((latest, session) =>
    updatedAt(session) > updatedAt(latest) ? session : latest,
  );
}

function toGroup(
  expertID: string | null,
  sessions: SessionSummary[],
  expertsByID: Map<string, Expert>,
): ChatGroup {
  const shared = {
    sessions,
    latest: latestOf(sessions),
    isBusy: sessions.some((session) => session.is_processing),
  };
  if (!expertID) {
    return {
      key: "otto",
      label: OTTO_NAME,
      role: OTTO_ROLE,
      avatar: OTTO_AVATAR_URL,
      tint: OTTO_TINT,
      isOtto: true,
      ...shared,
    };
  }
  const expert = expertsByID.get(expertID);
  return {
    key: expertID,
    label: expert?.name || "Expert",
    role: expert ? roleLine(expert) : null,
    avatar: expert ? avatarSource(expert) : null,
    tint: expert ? avatarTint(expert) : palette.general.hex,
    isOtto: false,
    ...shared,
  };
}

export type SearchScope = "all" | "chats" | "experts" | "files" | "routines";
export type SearchSectionKey = Exclude<SearchScope, "all">;

export const SEARCH_SCOPES: { key: SearchScope; label: string }[] = [
  { key: "all", label: "All" },
  { key: "chats", label: "Chats" },
  { key: "experts", label: "Experts" },
  { key: "files", label: "Files" },
  { key: "routines", label: "Routines" },
];

const SECTION_TITLES: Record<SearchSectionKey, string> = {
  chats: "Chats",
  experts: "Experts",
  files: "Files",
  routines: "Routines",
};

export interface RoutineMatch {
  routine: Routine;
  expert: Expert;
}

export type SearchRow =
  | { kind: "chat"; key: string; match: ChatMatch }
  | { kind: "expert"; key: string; expert: Expert }
  | { kind: "file"; key: string; file: WorkspaceFile }
  | { kind: "routine"; key: string; match: RoutineMatch };

export interface SearchSection {
  key: SearchSectionKey;
  title: string;
  data: SearchRow[];
}

export interface SearchResults {
  chats: ChatMatch[];
  experts: Expert[];
  files: WorkspaceFile[];
  routines: RoutineMatch[];
}

export function includesScope(scope: SearchScope, section: SearchSectionKey) {
  return scope === "all" || scope === section;
}

/** Experts whose name, job title or area holds the query, in team order. */
export function searchExperts(experts: Expert[], query: string) {
  const needle = query.trim().toLowerCase();
  if (!needle) return [];
  return experts.filter((expert) =>
    [expert.name, expert.job_title, expert.role].some((field) =>
      (field ?? "").toLowerCase().includes(needle),
    ),
  );
}

/** Routines whose title holds the query, grouped by expert in team order. */
export function searchRoutines(
  routinesByExpert: { expert: Expert; routines: Routine[] }[],
  query: string,
): RoutineMatch[] {
  const needle = query.trim().toLowerCase();
  if (!needle) return [];
  return routinesByExpert.flatMap(({ expert, routines }) =>
    routines
      .filter((routine) => routine.title.toLowerCase().includes(needle))
      .map((routine) => ({ routine, expert })),
  );
}

/** A file search hit in the shape the file viewer opens. */
export function toWorkspaceFile(item: SearchResultItem): WorkspaceFile {
  const { metadata } = item;
  return {
    id: item.id,
    name: item.title,
    path: typeof metadata.path === "string" ? metadata.path : "",
    mime_type: typeof metadata.mime_type === "string" ? metadata.mime_type : "",
    size_bytes: typeof metadata.size_bytes === "number" ? metadata.size_bytes : 0,
    folder_id: null,
    metadata: null,
    origin: null,
    created_at: item.updated_at ?? "",
    expert_id: null,
    is_internal: false,
  };
}

/** The scope's sections that found something, chats first. */
export function searchSections(
  scope: SearchScope,
  results: SearchResults,
): SearchSection[] {
  const rows: Record<SearchSectionKey, SearchRow[]> = {
    chats: results.chats.map((match) => ({
      kind: "chat",
      key: `chat:${match.session.id}`,
      match,
    })),
    experts: results.experts.map((expert) => ({
      kind: "expert",
      key: `expert:${expert.id}`,
      expert,
    })),
    files: results.files.map((file) => ({ kind: "file", key: `file:${file.id}`, file })),
    routines: results.routines.map((match) => ({
      kind: "routine",
      key: `routine:${match.expert.id}:${match.routine.id}`,
      match,
    })),
  };
  return (Object.keys(SECTION_TITLES) as SearchSectionKey[])
    .filter((key) => includesScope(scope, key) && rows[key].length > 0)
    .map((key) => ({ key, title: SECTION_TITLES[key], data: rows[key] }));
}

export function noMatchText(scope: SearchScope) {
  if (scope === "all") return "Nothing matches.";
  return `No ${SECTION_TITLES[scope].toLowerCase()} match.`;
}
