import type { QueryClient } from "@tanstack/react-query";

import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";

/** A give whose answer got lost, and of which it still isn't known what became.
 *  Kept with what was read from the server, so that it outlives the dialog and
 *  goes with the page, as its words say. */
interface LostGive {
  owner: ConnectOwner;
  words: string;
}

const LOST = "lost-gives";

export function lostGive(queryClient: QueryClient, credentialID: string) {
  return (
    queryClient.getQueryData<LostGive | null>([LOST, credentialID]) ?? null
  );
}

export function rememberLostGive(
  queryClient: QueryClient,
  credentialID: string,
  lost: LostGive,
) {
  queryClient.setQueryDefaults([LOST], { gcTime: Infinity });
  queryClient.setQueryData([LOST, credentialID], lost);
}

export function forgetLostGive(queryClient: QueryClient, credentialID: string) {
  queryClient.removeQueries({ queryKey: [LOST, credentialID] });
}
