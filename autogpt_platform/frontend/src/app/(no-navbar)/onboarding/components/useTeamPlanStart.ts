import { useQueryClient } from "@tanstack/react-query";
import { parseAsString, useQueryState } from "nuqs";

import { getGetV2GetPersonalOrganizationContextQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { INVITATION_PARAM } from "@/components/contextual/InvitationSheet/helpers";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

export function useTeamPlanStart() {
  const queryClient = useQueryClient();
  const [, setParam] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations } = useWaitingInvitations();

  // Having joined, the company's plan may cover them, so this page gives way.
  function handleAnswered() {
    void setParam(null);
    void queryClient.invalidateQueries({
      queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
    });
  }

  return {
    invitations,
    handleView: (invitation: UserInvitationResponse) =>
      void setParam(invitation.id),
    handleAnswered,
  };
}
