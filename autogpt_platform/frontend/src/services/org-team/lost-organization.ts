import { ORG_HEADER_NAME } from "./header-names";
import { useOrgTeamStore } from "./store";

// The backend's refusals of a request in an organization the caller can no
// longer act in (`get_request_context`, autogpt_libs/auth/dependencies.py,
// whose words the paid-feature check reuses), each with what a person reads:
// their membership is suspended or gone (removal suspends it first), or the
// organization was deleted. The backend's words are only the match key.
const LOST_ORGANIZATION_COPY = new Map([
  [
    "User is not an active member of this organization",
    "You aren't an active member of this organization",
  ],
  ["This organization has been deleted", "This organization has been deleted"],
]);

// The paid-feature check's refusal in an archived organization
// (backend/data/entitlement.py), and what a person reads. It stays open to
// read, so the refusal is shown and the organization stays open. The two
// differ only by the final period, which the copy drops: none here has one.
const ARCHIVED_ORGANIZATION_DETAIL =
  "This organization is archived, so nothing new can start in it.";
const ARCHIVED_ORGANIZATION_COPY =
  "This organization is archived, so nothing new can start in it";

export function isLostOrganizationResponse(status: number, body: unknown) {
  const detail = refusalDetail(status, body);
  return detail !== undefined && LOST_ORGANIZATION_COPY.has(detail);
}

/** What a person reads for a refusal of work in an organization: one they
 *  can no longer act in, or an archived one. */
export function organizationRefusalMessage(status: number, body: unknown) {
  const detail = refusalDetail(status, body);
  if (detail === undefined) return undefined;
  if (detail === ARCHIVED_ORGANIZATION_DETAIL)
    return ARCHIVED_ORGANIZATION_COPY;
  return LOST_ORGANIZATION_COPY.get(detail);
}

/**
 * A refused request from the browser, with the organization it named. When
 * the server no longer lets the caller act there and that organization is the
 * open one, the personal one opens in its place at once, before the request's
 * caller sees the error: a retry, a poll or a refetch goes out there, never to
 * the organization again.
 */
export function handleRefusedOrganization(
  status: number,
  body: unknown,
  orgID: string | undefined,
) {
  if (!orgID || !isLostOrganizationResponse(status, body)) return;
  useOrgTeamStore.getState().loseOrg(orgID);
}

/**
 * `fetch` with the API client's handling of a refused request
 * (`handleRefusedOrganization`), for requests made outside it, such as a
 * chat's stream: the organization refused is the one the request named.
 */
export function withLostOrganizationHandling(
  inner: typeof fetch,
): typeof fetch {
  return async (input, init) => {
    const response = await inner(input, init);
    if (response.status === 403) {
      const body: unknown = await response
        .clone()
        .json()
        .catch(() => null);
      handleRefusedOrganization(
        response.status,
        body,
        new Headers(init?.headers).get(ORG_HEADER_NAME) ?? undefined,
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
