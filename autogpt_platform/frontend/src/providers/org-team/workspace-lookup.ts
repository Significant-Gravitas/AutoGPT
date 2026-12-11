import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { normalizeOrg } from "@/services/org-team/normalize";
import type { Org, Team } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { handleIfAccountRefused } from "./helpers";

interface TeamApiShape {
  id: string;
  name: string;
  slug: string | null;
  is_default: boolean;
  join_policy: string;
  org_id: string;
  is_member: boolean;
}

// A lookup's answer, or that it failed, and whether because the API refused
// the account itself (closed or banned), which has no workspace to load.
export type Lookup<T> =
  | { ok: true; value: T }
  | { ok: false; refused: boolean };

const JSON_HEADERS = { "Content-Type": "application/json" };

async function lookUp<T>(
  url: string,
  init: RequestInit,
  read: (data: unknown) => T,
): Promise<Lookup<T>> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    return { ok: false, refused: false };
  }
  // A refusal gets the handling every request gets (the account-closed
  // screen, or signing a banned account out), once: an answer can be read
  // again by a later effect run, its body can't.
  if (!res.ok) return { ok: false, refused: await handleIfAccountRefused(res) };
  try {
    return { ok: true, value: read(await res.json()) };
  } catch {
    return { ok: false, refused: false };
  }
}

// The API answers in snake_case, under `data` or bare.
function unwrap(data: unknown) {
  const body = data as { data?: unknown } | null;
  return body?.data ?? body;
}

/** The caller's own personal organization (`GET /api/orgs/default`). */
export function fetchPersonalOrg() {
  return lookUp(
    "/api/proxy/api/orgs/default",
    { headers: JSON_HEADERS },
    (data) => normalizeOrg(unwrap(data) as OrgResponse),
  );
}

/** Every organization the caller belongs to (`GET /api/orgs`). */
export function fetchOrgList() {
  return lookUp("/api/proxy/api/orgs", { headers: JSON_HEADERS }, (data) =>
    (unwrap(data) as OrgResponse[]).map(normalizeOrg),
  );
}

/** The teams of `orgID` the caller is a member of. */
export function fetchMemberTeams(orgID: string) {
  return lookUp(
    `/api/proxy/api/orgs/${orgID}/workspaces`,
    {
      headers: {
        ...JSON_HEADERS,
        [ORG_HEADER_NAME]: orgID,
        [TEAM_HEADER_NAME]: "",
      },
    },
    (data) =>
      (unwrap(data) as TeamApiShape[])
        .filter((team) => team.is_member)
        .map(mapTeam),
  );
}

function mapTeam(team: TeamApiShape): Team {
  return {
    id: team.id,
    name: team.name,
    slug: team.slug,
    isDefault: team.is_default,
    joinPolicy: team.join_policy,
    orgId: team.org_id,
  };
}

/**
 * The organization to open from the server's list: the one already open, else
 * the saved choice, else the personal one. A saved id the list doesn't hold is
 * never used.
 */
export function chooseOrg(
  orgs: Org[],
  current: string | null,
  saved: string | null,
) {
  const listed = (id: string | null): id is string =>
    id !== null && orgs.some((org) => org.id === id);
  if (listed(current)) return current;
  if (listed(saved)) return saved;
  return (orgs.find((org) => org.isPersonal) ?? orgs[0]).id;
}

/**
 * Whether requests sent with no organization (which the server answers from
 * the caller's own personal organization) were sent as `orgID`. Only certain
 * when the list holds exactly one personal organization: a member can also
 * belong to somebody else's.
 */
export function isUnscopedOrg(orgs: Org[], orgID: string) {
  const personal = orgs.filter((org) => org.isPersonal);
  return personal.length === 1 && personal[0].id === orgID;
}

/** The saved organization and team, read only with organizations on. */
export function readSavedOrg() {
  return storage.get(Key.ACTIVE_ORG) || null;
}

export function forgetSavedScope() {
  storage.clean(Key.ACTIVE_ORG);
  storage.clean(Key.ACTIVE_TEAM);
}

/**
 * Refetches everything loaded so far, flags aside. resetQueries, not clear():
 * clear() leaves mounted observers pending for good. Flags belong to the
 * account: dropping them would start the provider over.
 */
export function resetScopedQueries() {
  const flagQueryKey = getGetFeatureFlagsQueryKey();
  void getQueryClient().resetQueries({
    predicate: (query) => query.queryKey[0] !== flagQueryKey[0],
  });
}
