import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import { Key, storage } from "@/services/storage/local-storage";

// Sentinel Select value for the "Organization" (org-home) choice. The Select
// atom only handles string values, so null teamId maps to this sentinel.
export const ORG_HOME_OPTION_VALUE = "__org_home__";

interface ActiveOrgScope {
  activeOrgID: string | null;
  orgs: { id: string; isPersonal: boolean }[];
}

// Teams are a team organization's: a personal organization keeps everything
// in its one default team.
export function isTeamOrgActive(state: ActiveOrgScope): boolean {
  return state.orgs.some(
    (org) => org.id === state.activeOrgID && !org.isPersonal,
  );
}

// Stable per-surface keys for last-used-team storage. One key per distinct
// create surface so each remembers its own default.
export const CreateSurface = {
  BuilderSave: "builder-save",
  BuilderDuplicate: "builder-duplicate",
  BuilderSchedule: "builder-schedule",
  LibraryFolder: "library-folder",
  LibraryUpload: "library-upload",
  ScheduleAgent: "schedule-agent",
  ApiKey: "api-key",
  MarketplaceAdd: "marketplace-add",
  Copilot: "copilot",
} as const;

// Stored marker for "org-home was the last-used choice on this surface".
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

// Last team the user picked on a given create surface (null == org-home, or
// never used). Callers seed the picker's default from this.
function storageKey(orgId: string, surfaceKey: string) {
  return `${orgId}:${surfaceKey}`;
}

export function getLastUsedTeam(
  orgId: string,
  surfaceKey: string,
): string | null {
  const value = readMap()[storageKey(orgId, surfaceKey)];
  return value && value !== ORG_HOME_STORED ? value : null;
}

export function setLastUsedTeam(
  orgId: string,
  surfaceKey: string,
  teamId: string | null,
): void {
  const map = readMap();
  map[storageKey(orgId, surfaceKey)] = teamId ?? ORG_HOME_STORED;
  storage.set(Key.CREATE_SURFACE_TEAMS, JSON.stringify(map));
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
