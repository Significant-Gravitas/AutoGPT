import { useRouter } from "next/navigation";

import { Text } from "@/components/atoms/Text/Text";
import { InvitationList } from "@/components/contextual/InvitationSheet/components/InvitationList";
import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

interface Props {
  hasTeamPlan: boolean;
  isDisabled?: boolean;
}

/** Joining a company may be all they came for. Answered over Home, where the
 *  paywall gives way to it. */
export function PaywallInvitations({ hasTeamPlan, isDisabled }: Props) {
  const router = useRouter();
  const { invitations } = useWaitingInvitations();
  if (invitations.length === 0) return null;
  const payer =
    invitations.length === 1 ? invitations[0].org_name : "Each organization";
  return (
    <div className="flex w-full flex-col gap-3 text-left">
      <InvitationList
        invitations={invitations}
        onPick={(invitation) => router.push(getInvitationHref(invitation.id))}
        isAside
        isDisabled={isDisabled}
      />
      <Text variant="small" tone="muted" className="break-words">
        {hasTeamPlan
          ? "Or start your own"
          : `${payer} pays for the work you do there.`}
      </Text>
    </div>
  );
}
