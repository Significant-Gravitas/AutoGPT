import {
  getV1ListCredentials,
  getV1ListSharedCredentials,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface Args {
  credentialID: string;
  orgID: string;
  // Whom it was given to; null for the whole organization.
  teamID: string | null;
}

/** After the answer to a give got lost: "theirs" only when it stands among what
 *  the receiver has. One that is gone from the person's own list may have been
 *  removed meanwhile, or given to somebody else, so then it isn't known. */
export async function whoseIsIt({ credentialID, orgID, teamID }: Args) {
  const [received, kept] = await Promise.all([
    hasReceived({ credentialID, orgID, teamID }),
    isOnOwnList(credentialID, orgID),
  ]);
  if (received) return "theirs";
  return kept ? "own" : null;
}

/** False also when it can't be read. */
async function hasReceived({ credentialID, orgID, teamID }: Args) {
  try {
    const response = await getV1ListSharedCredentials(
      teamID ? { team_id: teamID } : undefined,
      getTenantRequestInit(orgID, null),
    );
    return (
      response.status === 200 &&
      response.data.some(
        ({ id, owner_type, team_id }) =>
          id === credentialID &&
          (teamID ? team_id === teamID : owner_type === "ORG"),
      )
    );
  } catch {
    return false;
  }
}

/** False also when it can't be read. */
async function isOnOwnList(credentialID: string, orgID: string) {
  try {
    const response = await getV1ListCredentials(
      getTenantRequestInit(orgID, null),
    );
    return (
      response.status === 200 &&
      response.data.some(({ id }) => id === credentialID)
    );
  } catch {
    return false;
  }
}
