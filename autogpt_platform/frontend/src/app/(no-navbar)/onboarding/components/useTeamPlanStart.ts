import { parseAsString, useQueryState } from "nuqs";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { INVITATION_PARAM } from "@/components/contextual/InvitationSheet/helpers";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

interface Args {
  onAnswered: () => void;
}

export function useTeamPlanStart({ onAnswered }: Args) {
  const [, setParam] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations } = useWaitingInvitations();

  function handleAnswered() {
    void setParam(null);
    onAnswered();
  }

  return {
    invitations,
    handleView: (invitation: UserInvitationResponse) =>
      void setParam(invitation.id),
    handleAnswered,
  };
}
