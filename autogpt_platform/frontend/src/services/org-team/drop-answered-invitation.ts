import {
  getGetV2ListPendingInvitationsForCurrentUserQueryKey,
  type getV2ListPendingInvitationsForCurrentUserResponse,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import { okData } from "@/app/api/helpers";
import type { QueryClient } from "@tanstack/react-query";

/** Takes an invitation the person has just answered out of every list at once,
 *  and reads the list again: answered twice, the server would refuse. */
export function dropAnsweredInvitation(
  queryClient: QueryClient,
  invitationID: string,
) {
  const queryKey = getGetV2ListPendingInvitationsForCurrentUserQueryKey();
  queryClient.setQueryData<getV2ListPendingInvitationsForCurrentUserResponse>(
    queryKey,
    (response) => {
      const waiting = okData(response);
      if (!response || !waiting) return response;
      const data = waiting.filter(({ id }) => id !== invitationID);
      return { ...response, data } as typeof response;
    },
  );
  void queryClient.invalidateQueries({ queryKey });
}
