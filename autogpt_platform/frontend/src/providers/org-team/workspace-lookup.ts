import type { DefaultOrgResponse } from "@/app/api/__generated__/models/defaultOrgResponse";
import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  getGetV2ListWorkspacesQueryKey,
  type getV2GetPersonalOrganizationContextResponse,
  type getV2ListWorkspacesResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { transformDates } from "@/app/api/mutators/date-transformer";
import { getSystemHeaders } from "@/lib/impersonation";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { toMemberTeams } from "@/services/org-team/member-teams";
import { normalizeOrg, normalizeTeam } from "@/services/org-team/normalize";
import type { Org, Team } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { watchForRefusal } from "@/services/org-team/lost-organization";
import { handleRefusedLookup } from "./helpers";

// A lookup's answer, or that it failed, and whether because the API refused
// the account itself (closed or banned), which has no workspace to load.
export type Lookup<T> =
  | { ok: true; value: T }
  | { ok: false; refused: boolean };

const JSON_HEADERS = { "Content-Type": "application/json" };

async function lookUp<T>(
  url: string,
  init: { headers: Record<string, string> },
  read: (data: unknown) => T,
): Promise<Lookup<T>> {
  const handleRefusedScope = watchForRefusal(
    init.headers[ORG_HEADER_NAME],
    init.headers[TEAM_HEADER_NAME],
  );
  let res: Response;
  try {
    // With the headers every request carries, so an admin acting as someone
    // opens that person's workspace: every other request goes out as them,
    // and the server refuses one that names an organization they aren't in.
    res = await fetch(url, {
      ...init,
      headers: { ...init.headers, ...getSystemHeaders() },
    });
  } catch {
    return { ok: false, refused: false };
  }
  // A refusal gets the handling every request gets (the account-closed
  // screen, signing a banned account out, or leaving an organization or team
  // the caller lost), once: an answer can be read again by a later effect
  // run, its body can't.
  if (!res.ok) {
    return {
      ok: false,
      refused: await handleRefusedLookup(res, handleRefusedScope),
    };
  }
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

export interface PersonalWorkspace {
  org: Org;
  // Its default team, when the caller is a member of it, as the team list
  // would show it.
  defaultTeam: Team | null;
  // The team organization whose plan covers the caller, the one they joined
  // last if several do: where a device with nothing saved opens.
  coveringOrgID: string | null;
  // The whole answer, for the screens that read more of it.
  answer: DefaultOrgResponse;
}

/**
 * The caller's own personal organization and its default team
 * (`GET /api/orgs/default`): all it takes to open the personal workspace.
 */
export async function fetchPersonalWorkspace(): Promise<
  Lookup<PersonalWorkspace>
> {
  const answer = await lookUp(
    "/api/proxy/api/orgs/default",
    { headers: JSON_HEADERS },
    (data) => toPersonalWorkspace(unwrap(data) as DefaultOrgResponse),
  );
  if (!answer.ok) return answer;
  const { defaultTeam, ...workspace } = answer.value;
  if (defaultTeam !== undefined) {
    return { ok: true, value: { ...workspace, defaultTeam } };
  }
  // A server from before this answer carried the default team sends no
  // `default_team` at all, where a current one sends null for none: the team
  // list has it then, as before. Remove once every server sends it.
  const teams = await fetchMemberTeams(workspace.org.id);
  if (!teams.ok) return teams;
  const team = teams.value.find((member) => member.isDefault) ?? null;
  return { ok: true, value: { ...workspace, defaultTeam: team } };
}

function toPersonalWorkspace(body: DefaultOrgResponse) {
  return {
    org: normalizeOrg(body),
    defaultTeam: toDefaultTeam(body.default_team),
    coveringOrgID: body.covering_org_id ?? null,
    answer: transformDates(body),
  };
}

// Undefined when the answer has no `default_team` at all.
function toDefaultTeam(team: DefaultOrgResponse["default_team"]) {
  if (team === undefined) return undefined;
  return team?.is_member ? normalizeTeam(team) : null;
}

/** Every organization the caller belongs to (`GET /api/orgs`). */
export function fetchOrgList() {
  return lookUp("/api/proxy/api/orgs", { headers: JSON_HEADERS }, (data) =>
    (unwrap(data) as OrgResponse[]).map(normalizeOrg),
  );
}

/** The teams of `orgID` the caller is a member of. */
async function fetchMemberTeams(orgID: string): Promise<Lookup<Team[]>> {
  const teams = await fetchTeams(orgID);
  return teams.ok ? { ok: true, value: toMemberTeams(teams.value) } : teams;
}

/** Every team of `orgID` the caller may see, their own or not. */
export function fetchTeams(orgID: string) {
  return lookUp(
    `/api/proxy/api/orgs/${orgID}/workspaces`,
    {
      headers: {
        ...JSON_HEADERS,
        [ORG_HEADER_NAME]: orgID,
        [TEAM_HEADER_NAME]: "",
      },
    },
    (data) => transformDates(unwrap(data)) as TeamResponse[],
  );
}

// As the generated hooks keep a successful answer.
function asAnswer<T>(data: T) {
  return { data, status: 200 as const, headers: new Headers() };
}

/**
 * Leaves the team list the provider loaded where the screens that show it
 * read it (the sidebar's count of teams), so opening an organization asks for
 * it once. A list one of them read after `askedAt`, when the provider's
 * request went out, is newer (they may have just joined or deleted a team), so
 * it stays. Answers with the list that stands.
 */
export function shareTeamList(
  orgID: string,
  teams: TeamResponse[],
  askedAt: number,
) {
  const queryKey = getGetV2ListWorkspacesQueryKey(orgID);
  const queryClient = getQueryClient();
  const read = queryClient.getQueryState<getV2ListWorkspacesResponse>(queryKey);
  if (read?.data?.status === 200 && read.dataUpdatedAt > askedAt) {
    return read.data.data;
  }
  queryClient.setQueryData<getV2ListWorkspacesResponse>(
    queryKey,
    asAnswer(teams),
  );
  return teams;
}

/**
 * Leaves the answer about the caller's own organization where the screens that
 * show more of it read it (the plan gate, the account menu), so they don't ask
 * again. As old as the request, sent at `askedAt`: who needs to know of a company
 * joined since then asks anew, and a newer answer stays.
 */
export function sharePersonalWorkspace(
  answer: DefaultOrgResponse,
  askedAt: number,
) {
  const queryKey = getGetV2GetPersonalOrganizationContextQueryKey();
  const queryClient = getQueryClient();
  const read = queryClient.getQueryState(queryKey);
  if (read?.data && read.dataUpdatedAt > askedAt) return;
  queryClient.setQueryData<getV2GetPersonalOrganizationContextResponse>(
    queryKey,
    asAnswer(answer),
    { updatedAt: askedAt },
  );
}

/**
 * The organization to open from the server's list: the one already open, else
 * the saved choice, else the one whose plan covers the caller, else their own
 * personal one as the server names it, else the first personal one listed. An
 * id the list doesn't hold is never used.
 */
export function chooseOrg(
  orgs: Org[],
  current: string | null,
  saved: string | null,
  covering: string | null = null,
  personal: string | null = null,
) {
  if (isListed(orgs, current)) return current;
  if (isListed(orgs, saved)) return saved;
  if (isListed(orgs, covering)) return covering;
  if (isListed(orgs, personal)) return personal;
  return (orgs.find((org) => org.isPersonal) ?? orgs[0]).id;
}

/**
 * Where to open when nothing open or saved on this device is in the list: the
 * organization whose plan covers the caller (a company's member works there),
 * else their own personal one, which the list can't tell apart from someone
 * else's. The personal lookup, asked for as the page loads, names both;
 * without it they open as before.
 */
export async function fallbackOrgs(
  orgs: Org[],
  current: string | null,
  saved: string | null,
  lookUpPersonal: () => Promise<Lookup<PersonalWorkspace>>,
) {
  if (isListed(orgs, current) || isListed(orgs, saved)) return NO_FALLBACK;
  const workspace = await lookUpPersonal();
  if (!workspace.ok) return NO_FALLBACK;
  return {
    covering: workspace.value.coveringOrgID,
    personal: workspace.value.org.id,
  };
}

const NO_FALLBACK = { covering: null, personal: null };

function isListed(orgs: Org[], id: string | null): id is string {
  return id !== null && orgs.some((org) => org.id === id);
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
