"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import {
  useDeleteV2RevokeInvitation,
  usePostV2ResendInvitation,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import {
  hourlyLimitReached,
  INVITATIONS_PER_HOUR,
} from "@/services/org-team/invitation-words";

import { refreshPeople } from "../../../../refreshPeople";
import { isExpired } from "../../helpers";
import { sentInvitation, type SentInvitation } from "../../invitationLink";
import { seatCount } from "../../plan";

interface Args {
  org: OrgResponse;
  invitation: InvitationResponse;
  plan: OrgPlanResponse | undefined;
  onTakenBack: () => void;
}

export function useInvitationPanel({
  org,
  invitation,
  plan,
  onTakenBack,
}: Args) {
  const queryClient = useQueryClient();
  const [sent, setSent] = useState<SentInvitation | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const isShown = useRef(false);
  useEffect(() => {
    isShown.current = true;
    return () => {
      isShown.current = false;
    };
  }, []);
  // The answer holds the link, so nothing keeps it after the panel.
  const { mutateAsync: resend, isPending: isSending } =
    usePostV2ResendInvitation({ mutation: { gcTime: 0 } });
  const { mutateAsync: revoke, isPending: isTakingBack } =
    useDeleteV2RevokeInvitation();

  async function handleSendAgain() {
    setRefusal(null);
    try {
      const response = await resend({
        orgId: org.id,
        invitationId: invitation.id,
      });
      if (response.status === 200) setSent(sentInvitation(response.data));
    } catch (error) {
      setRefusal(resendRefusal(error, org.name));
    }
    void refreshPeople(queryClient, org.id);
  }

  async function handleTakeBack() {
    setRefusal(null);
    try {
      await revoke({ orgId: org.id, invitationId: invitation.id });
    } catch (error) {
      setRefusal(errorText(error));
      return;
    }
    const isOver = isExpired(invitation);
    toast({
      title: isOver
        ? `Removed ${invitation.email} from the list`
        : `Invitation to ${invitation.email} taken back`,
      description:
        !isOver && seatCount(plan) ? "A seat is free again." : undefined,
      variant: "success",
    });
    // Another invitation's panel may be open by now.
    if (isShown.current) onTakenBack();
    void refreshPeople(queryClient, org.id);
  }

  return {
    sent,
    refusal,
    isSending,
    isTakingBack,
    handleSendAgain,
    handleTakeBack,
  };
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : "Please try again.";
}

// Two limits answer 429: three times for one invitation, and sixty for the
// organization, which the message names.
function resendRefusal(error: unknown, orgName: string) {
  if (!(error instanceof ApiError) || error.status !== 429)
    return errorText(error);
  return error.message.includes(`(${INVITATIONS_PER_HOUR} requests`)
    ? hourlyLimitReached(orgName)
    : "Sent 3 times in the last hour. Try again later.";
}
