import { useQueryClient } from "@tanstack/react-query";
import { useContext } from "react";

import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";

import { CredentialsActionsContext } from "./credentials-provider";

/** For when it isn't known what our server has by now: reads the connections
 *  again, for the pickers and for every list. */
export function useReadConnectionsAgain() {
  const queryClient = useQueryClient();
  const actions = useContext(CredentialsActionsContext);
  return () => {
    void invalidateConnectionQueries(queryClient);
    actions?.reload();
  };
}
