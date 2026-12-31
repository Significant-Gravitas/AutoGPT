import { useEffect, useRef } from "react";

import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface Args {
  // Null where connections are only for the person themselves.
  orgID: string | null;
  isOpen: boolean;
}

/** Tells a connection made while the dialog is open from one the person had
 *  before. The server doesn't: signing in with an account they had connected
 *  gives that connection back, and one to an MCP server they had connected
 *  takes the old one's place. */
export function useMadeHere({ orgID, isOpen }: Args) {
  const before = useRef<Promise<Own[] | null>>(Promise.resolve(null));
  useEffect(() => {
    before.current = isOpen && orgID ? readOwn(orgID) : Promise.resolve(null);
  }, [isOpen, orgID]);

  /** Null when it can't be told: a list can't be read, or something else the
   *  person had is gone meanwhile. */
  async function wasMadeHere(credential: Own) {
    if (!orgID) return null;
    const [had, has] = await Promise.all([before.current, readOwn(orgID)]);
    if (!had || !has) return null;
    if (had.some(({ id }) => id === credential.id)) return false;
    const gone = had.filter(({ id }) => !has.some((own) => own.id === id));
    if (gone.some(({ provider }) => provider === credential.provider))
      return false;
    return gone.length === 0 ? true : null;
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
