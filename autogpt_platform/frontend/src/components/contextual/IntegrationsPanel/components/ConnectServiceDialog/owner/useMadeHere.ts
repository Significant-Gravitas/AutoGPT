import { useEffect, useRef } from "react";

import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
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
  const before = useRef<Promise<string[] | null>>(Promise.resolve(null));
  useEffect(() => {
    before.current =
      isOpen && orgID ? readOwnIDs(orgID) : Promise.resolve(null);
  }, [isOpen, orgID]);

  /** Null when it can't be told. */
  return async function wasMadeHere(credentialID: string) {
    if (!orgID) return null;
    const [had, has] = await Promise.all([before.current, readOwnIDs(orgID)]);
    if (!had || !has) return null;
    return !had.includes(credentialID) && had.every((id) => has.includes(id));
  };
}

async function readOwnIDs(orgID: string) {
  try {
    const response = await getV1ListCredentials(
      getTenantRequestInit(orgID, null),
    );
    return response.status === 200 ? response.data.map(({ id }) => id) : null;
  } catch {
    return null;
  }
}
