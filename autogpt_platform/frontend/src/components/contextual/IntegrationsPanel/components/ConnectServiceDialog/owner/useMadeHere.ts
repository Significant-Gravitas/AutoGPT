import { useEffect, useRef } from "react";

import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { ConnectedResponse } from "@/app/api/__generated__/models/connectedResponse";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface Args {
  // Null where connections are only for the person themselves.
  orgID: string | null;
  isOpen: boolean;
}

/** Tells a connection made while the dialog is open from one the person had
 *  before: signing in with an account they had connected gives that connection
 *  back, and one to an MCP server they had connected takes the old one's place.
 *  The server has to say that it is new, and their own list has to agree. */
export function useMadeHere({ orgID, isOpen }: Args) {
  const before = useRef<Promise<Own[] | null>>(Promise.resolve(null));
  useEffect(() => {
    before.current = isOpen && orgID ? readOwn(orgID) : Promise.resolve(null);
  }, [isOpen, orgID]);

  /** Null when it can't be told: a list can't be read, something else the
   *  person had is gone meanwhile, or the server doesn't say that it is new. */
  async function wasMadeHere(credential: Connected) {
    if (!orgID) return null;
    const [had, has] = await Promise.all([before.current, readOwn(orgID)]);
    if (!had || !has) return null;
    if (credential.made_new === false) return false;
    if (had.some(({ id }) => id === credential.id)) return false;
    const gone = had.filter(({ id }) => !has.some((own) => own.id === id));
    if (gone.some(({ provider }) => provider === credential.provider))
      return false;
    return gone.length === 0 && credential.made_new ? true : null;
  }

  return {
    wasMadeHere,
    /** Until what they had is known. A connection made sooner could be on that
     *  list already, and look like one from before. */
    ownListRead: async () => {
      await before.current;
    },
  };
}

type Own = Pick<CredentialsMetaResponse, "id" | "provider">;

// `made_new` left out: the server didn't say, so it can't be told.
type Connected = Own & Pick<ConnectedResponse, "made_new">;

/** Whether it is on the person's own list. Null when that can't be read. */
export async function isOnOwnList(credentialID: string, orgID: string) {
  const own = await readOwn(orgID);
  return own && own.some(({ id }) => id === credentialID);
}

async function readOwn(orgID: string): Promise<Own[] | null> {
  try {
    const response = await getV1ListCredentials(
      getTenantRequestInit(orgID, null),
    );
    return response.status === 200 ? response.data : null;
  } catch {
    return null;
  }
}
