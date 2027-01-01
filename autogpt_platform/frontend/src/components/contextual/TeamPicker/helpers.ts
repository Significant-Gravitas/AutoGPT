import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import { Key, storage } from "@/services/storage/local-storage";

// Sentinel Select value for the "Organization" (org-home) choice. The Select
// atom only handles string values, so null teamId maps to this sentinel.
export const ORG_HOME_OPTION_VALUE = "__org_home__";

// What a remembered team is for. Everything that makes work shares one, so a
// team picked on one screen is the team on the next. An API key has its own:
// it holds no work, and a team only limits what it may do. New work is stored
// under the name Home's picker had when each screen remembered its own.
export type TeamMemory = "new-work" | "api-key";

const STORED_NAMES: Record<TeamMemory, string> = {
  "new-work": "copilot",
  "api-key": "api-key",
};

// Stored marker for "org-home was the last choice".
const ORG_HOME_STORED = "org-home";
const CONTEXT_LOADING_TEAM_ID = "__org_context_loading__";

function readMap(): Record<string, string> {
  const raw = storage.get(Key.CREATE_SURFACE_TEAMS);
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function storageKey(orgId: string, memory: TeamMemory) {
  return `${orgId}:${STORED_NAMES[memory]}`;
}

interface RememberedTeam {
  orgId: string;
  teamId: string | null;
  memory: TeamMemory;
}

const listeners = new Set<(remembered: RememberedTeam) => void>();

// Tells every form on the page about a pick, so none keeps showing, or using,
// the team from before it. Returns the unsubscribe.
export function onTeamRemembered(
  listener: (remembered: RememberedTeam) => void,
) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

// The team last picked in an organization (null == org-home, or never picked).
export function getLastUsedTeam(
  orgId: string,
  memory: TeamMemory = "new-work",
): string | null {
  const value = readMap()[storageKey(orgId, memory)];
  return value && value !== ORG_HOME_STORED ? value : null;
}

export function setLastUsedTeam(
  orgId: string,
  teamId: string | null,
  memory: TeamMemory = "new-work",
): void {
  const map = readMap();
  map[storageKey(orgId, memory)] = teamId ?? ORG_HOME_STORED;
  storage.set(Key.CREATE_SURFACE_TEAMS, JSON.stringify(map));
  listeners.forEach((listener) => listener({ orgId, teamId, memory }));
}

// Sentinel X-Team-Id value that tells customMutator to force org-home scope:
// it drops the store-derived active-team context header so a create lands in
// org-home even when a team is active in the nav. Empty string is never sent
// to the backend — the mutator strips it.
export const ORG_HOME_TEAM_SENTINEL = "";

// Per-request Orval options (second arg to customMutator) that stamp the
// chosen team via the X-Team-Id header. For org-home (null) it sends the
// org-home sentinel so the mutator suppresses the active-team context rather
// than silently inheriting the nav team.
export function getTeamRequestInit(
  teamId: string | null,
  isReady = true,
): RequestInit {
  return {
    headers: {
      [TEAM_HEADER_NAME]: isReady
        ? (teamId ?? ORG_HOME_TEAM_SENTINEL)
        : CONTEXT_LOADING_TEAM_ID,
    },
  };
}

export function getTenantRequestInit(
  organizationId: string | null | undefined,
  teamId: string | null | undefined,
  isReady = true,
): RequestInit {
  return {
    headers: {
      [ORG_HEADER_NAME]: isReady
        ? (organizationId ?? "")
        : CONTEXT_LOADING_TEAM_ID,
      [TEAM_HEADER_NAME]: isReady
        ? (teamId ?? ORG_HOME_TEAM_SENTINEL)
        : CONTEXT_LOADING_TEAM_ID,
    },
  };
}

export function getTeamScopedQueryKey(
  queryKey: readonly unknown[],
  organizationId: string | null | undefined,
  teamId: string | null | undefined,
) {
  return [
    ...queryKey,
    {
      organizationId: organizationId ?? null,
      teamId: teamId ?? ORG_HOME_OPTION_VALUE,
    },
  ] as const;
}
