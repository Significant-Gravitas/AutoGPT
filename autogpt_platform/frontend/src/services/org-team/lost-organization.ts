import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "./header-names";
import { useOrgTeamStore } from "./store";

// The backend's refusals of a request in an organization the caller can no
// longer act in (`get_request_context`, autogpt_libs/auth/dependencies.py,
// whose words the paid-feature check reuses), each with what a person reads:
// their membership is suspended or gone (removal suspends it first), or the
// organization was deleted. The backend's words are only the match key.
const DELETED_DETAIL = "This organization has been deleted";
const LOST_ORGANIZATION_COPY = new Map([
  [
    "User is not an active member of this organization",
    "You aren't an active member of this organization",
  ],
  [DELETED_DETAIL, DELETED_DETAIL],
]);

// The paid-feature check's refusal in an archived organization
// (backend/data/entitlement.py), and what a person reads. It stays open to
// read, so the refusal is shown and the organization stays open. The two
// differ only by the final period, which the copy drops: none here has one.
const ARCHIVED_ORGANIZATION_DETAIL =
  "This organization is archived, so nothing new can start in it.";
const ARCHIVED_ORGANIZATION_COPY =
  "This organization is archived, so nothing new can start in it";

// The backend's refusal of a request naming a team the caller is no longer an
// active member of (`get_request_context`, step 4): they left it or were
// taken out of it, or it was archived. The organization is still theirs, so
// it stays open, at its home.
const LOST_TEAM_DETAIL = "User is not an active member of this workspace";
const LOST_TEAM_COPY = "You aren't an active member of this team";

export function isLostOrganizationResponse(status: number, body: unknown) {
  const detail = refusalDetail(status, body);
  return detail !== undefined && LOST_ORGANIZATION_COPY.has(detail);
}

/** Why the person can no longer act in the organization a refused request
 *  named; null when the refusal says something else. */
export function lostOrganizationReason(status: number, body: unknown) {
  if (!isLostOrganizationResponse(status, body)) return null;
  return refusalDetail(status, body) === DELETED_DETAIL ? "deleted" : "removed";
}

export function isLostTeamResponse(status: number, body: unknown) {
  return refusalDetail(status, body) === LOST_TEAM_DETAIL;
}

/** What a person reads for a refusal of work in an organization: one they
 *  can no longer act in, an archived one, or a team of it they left. */
export function organizationRefusalMessage(status: number, body: unknown) {
  const detail = refusalDetail(status, body);
  if (detail === undefined) return undefined;
  if (detail === ARCHIVED_ORGANIZATION_DETAIL)
    return ARCHIVED_ORGANIZATION_COPY;
  if (detail === LOST_TEAM_DETAIL) return LOST_TEAM_COPY;
  return LOST_ORGANIZATION_COPY.get(detail);
}

/**
 * Asked as a request goes out: whether a refusal of it may close the
 * organization it names. Not while another one is open: the person can be
 * back in this one, and have it open, before the answer comes. Before any is
 * open, the first requests name the one that opens.
 */
export function isSentFromOpenOrganization(orgID: string | undefined) {
  const { activeOrgID } = useOrgTeamStore.getState();
  return activeOrgID === null || activeOrgID === orgID;
}

/**
 * A refused request from the browser, with the organization and team it
 * named. When the server no longer lets the caller act in that organization
 * and it is the open one, the personal one opens in its place at once, before
 * the request's caller sees the error: a retry, a poll or a refetch goes out
 * there, never to the organization again. When it no longer lets them act in
 * that team and it is the open one, the organization's home opens in its
 * place the same way.
 */
export function handleRefusedScope(
  status: number,
  body: unknown,
  orgID: string | undefined,
  teamID?: string,
) {
  if (!orgID) return;
  const reason = lostOrganizationReason(status, body);
  if (reason) {
    useOrgTeamStore.getState().loseOrg(orgID, reason === "deleted");
  } else if (teamID && isLostTeamResponse(status, body)) {
    useOrgTeamStore.getState().loseTeam(orgID, teamID);
  }
}

/**
 * `fetch` with the API client's handling of a refused request
 * (`handleRefusedScope`), for requests made outside it, such as a
 * chat's stream: the organization and team refused are the ones the request
 * named.
 */
export function withRefusedScopeHandling(inner: typeof fetch): typeof fetch {
  return async (input, init) => {
    const response = await inner(input, init);
    if (response.status === 403) {
      const body: unknown = await response
        .clone()
        .json()
        .catch(() => null);
      const sent = new Headers(init?.headers);
      handleRefusedScope(
        response.status,
        body,
        sent.get(ORG_HEADER_NAME) ?? undefined,
        sent.get(TEAM_HEADER_NAME) ?? undefined,
      );
    }
    return response;
  };
}

function refusalDetail(status: number, body: unknown) {
  if (status !== 403 || typeof body !== "object" || body === null) {
    return undefined;
  }
  const detail = (body as { detail?: unknown }).detail;
  return typeof detail === "string" ? detail : undefined;
}
