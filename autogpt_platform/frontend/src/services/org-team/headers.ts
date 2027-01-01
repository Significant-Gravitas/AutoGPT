import { useOrgTeamStore } from "./store";

export { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "./header-names";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "./header-names";

export function getOrgContextHeaders(): Record<string, string> {
  const { activeOrgID, activeTeamID } = useOrgTeamStore.getState();
  const headers: Record<string, string> = {};
  if (activeOrgID) {
    headers[ORG_HEADER_NAME] = activeOrgID;
    if (activeTeamID) {
      headers[TEAM_HEADER_NAME] = activeTeamID;
    }
  }
  return headers;
}

/** Request options that keep a request in the organization and team open now,
 *  for one that is sent only after something else was waited for. Somebody who
 *  opens another organization meanwhile doesn't take it along. */
export function pinToOpenOrg(request?: RequestInit): RequestInit {
  const headers = new Headers(getOrgContextHeaders());
  new Headers(request?.headers).forEach((value, key) =>
    headers.set(key, value),
  );
  const organizationID = headers.get(ORG_HEADER_NAME) ?? "";
  const teamID = headers.get(TEAM_HEADER_NAME) ?? "";
  headers.delete(ORG_HEADER_NAME);
  headers.delete(TEAM_HEADER_NAME);
  return {
    ...request,
    headers: {
      ...Object.fromEntries(headers),
      [ORG_HEADER_NAME]: organizationID,
      [TEAM_HEADER_NAME]: teamID,
    },
  };
}

/** The organization such a request goes to, null for the person's own place. */
export function pinnedOrgOf(request: RequestInit) {
  return new Headers(request.headers).get(ORG_HEADER_NAME) || null;
}
