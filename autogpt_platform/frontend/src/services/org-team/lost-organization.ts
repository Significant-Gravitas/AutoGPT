import { useOrgTeamStore } from "./store";

// The backend's refusals of a request in an organization the caller can no
// longer act in (`get_request_context`, autogpt_libs/auth/dependencies.py):
// their membership is suspended or gone (removal suspends it first), or the
// organization was deleted.
const LOST_ORGANIZATION_DETAILS = [
  "User is not an active member of this organization",
  "This organization has been deleted",
];

export function isLostOrganizationResponse(status: number, body: unknown) {
  if (status !== 403 || typeof body !== "object" || body === null) {
    return false;
  }
  const detail = (body as { detail?: unknown }).detail;
  return (
    typeof detail === "string" && LOST_ORGANIZATION_DETAILS.includes(detail)
  );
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
