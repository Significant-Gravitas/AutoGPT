import { type FormEvent, useState } from "react";

import {
  usePostV2CreateInvitation,
  usePostV2ResendInvitation,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import {
  type AddressAnswer,
  answerFor,
  isAddress,
  seatsFree,
} from "../helpers";
import type { OwnerCardData } from "../useOwnerCard";

const BLOCKING = new Set<AddressAnswer["kind"] | undefined>([
  "member",
  "invited",
  "invalid",
  "no-seat",
]);

export function useInviteField({
  org,
  plan,
  members,
  invitations,
  refresh,
}: OwnerCardData) {
  const [email, setEmail] = useState("");
  const [isFinished, setIsFinished] = useState(false);
  const [sent, setSent] = useState<InvitationCreateResponse | null>(null);
  const request = getTenantRequestInit(org.id, null);
  const create = usePostV2CreateInvitation({ request });
  const resend = usePostV2ResendInvitation({ request });
  const [isSending, setIsSending] = useState(false);

  const answer = answerFor({
    email,
    isFinished,
    members,
    invitations,
    free: seatsFree(plan),
  });

  function handleChange(value: string) {
    setEmail(value);
    setIsFinished(false);
  }

  // One that ran out is sent again as it was. One that gave a role is replaced
  // by a plain member's, which is all this card sends.
  async function send() {
    const before = answer?.kind === "invited-before" ? answer.invitation : null;
    if (before && !before.is_admin && !before.is_billing_manager) {
      return resend.mutateAsync({ orgId: org.id, invitationId: before.id });
    }
    return create.mutateAsync({
      orgId: org.id,
      data: {
        email: email.trim(),
        is_admin: false,
        is_billing_manager: false,
        team_ids: [],
      },
    });
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setIsFinished(true);
    if (isSending || BLOCKING.has(answer?.kind) || !isAddress(email)) return;
    setIsSending(true);
    try {
      showSent(await send());
      await refresh();
    } catch (error) {
      await explainRefusal(error);
    }
    setIsSending(false);
  }

  function showSent(response: Awaited<ReturnType<typeof send>>) {
    setSent(okData(response) ?? null);
    setEmail("");
    setIsFinished(false);
  }

  // Somebody else may have invited them, or taken the last seat: then the
  // answer beside the address says so.
  async function explainRefusal(error: unknown) {
    const fresh = await refresh();
    const now = answerFor({
      email,
      isFinished: true,
      members: fresh.members,
      invitations: fresh.invitations,
      free: fresh.plan ? seatsFree(fresh.plan) : null,
    });
    if (BLOCKING.has(now?.kind)) return;
    toast({
      title: "Couldn't create the invitation",
      description: error instanceof Error ? error.message : "Please try again.",
      variant: "destructive",
    });
  }

  return {
    email,
    answer,
    isBlocked: BLOCKING.has(answer?.kind),
    isSending,
    sent,
    handleChange,
    handleBlur: () => setIsFinished(true),
    handleSubmit,
  };
}
