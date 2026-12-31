import { useEffect, useRef, useState } from "react";

import {
  getGetV2ListPendingInvitationsForCurrentUserQueryKey,
  type getV2ListPendingInvitationsForCurrentUserResponse,
  usePostV2DeclineInvitationById,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import { okData } from "@/app/api/helpers";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invitationRefusal } from "@/services/org-team/invitation-refusal";
import { useQueryClient } from "@tanstack/react-query";

export function useInvitationRow(invitation: UserInvitationResponse) {
  const queryClient = useQueryClient();
  const decline = usePostV2DeclineInvitationById();
  const [isDeclining, setIsDeclining] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const declineRef = useRef<HTMLDivElement>(null);
  const wasDeclining = useRef(false);

  // The confirmation goes with the button that had the focus, so the focus
  // returns to where it was opened from.
  useEffect(() => {
    if (wasDeclining.current && !isDeclining) {
      declineRef.current?.querySelector("button")?.focus();
    }
    wasDeclining.current = isDeclining;
  }, [isDeclining]);

  async function handleDecline() {
    try {
      await decline.mutateAsync({ invitationId: invitation.id });
    } catch (error) {
      setIsDeclining(false);
      setRefusal(invitationRefusal(error));
      return;
    }
    toast({
      title: `Invitation to ${invitation.org_name} declined`,
      variant: "success",
    });
    // Gone at once: answered again, the server would refuse.
    const queryKey = getGetV2ListPendingInvitationsForCurrentUserQueryKey();
    queryClient.setQueryData<getV2ListPendingInvitationsForCurrentUserResponse>(
      queryKey,
      (response) => {
        const waiting = okData(response);
        if (!response || !waiting) return response;
        const data = waiting.filter(({ id }) => id !== invitation.id);
        return { ...response, data } as typeof response;
      },
    );
    void queryClient.invalidateQueries({ queryKey });
  }

  return {
    isDeclining,
    isSendingDecline: decline.isPending,
    refusal,
    declineRef,
    askToDecline: () => {
      setRefusal(null);
      setIsDeclining(true);
    },
    handleDecline,
    keepInvitation: () => setIsDeclining(false),
  };
}
