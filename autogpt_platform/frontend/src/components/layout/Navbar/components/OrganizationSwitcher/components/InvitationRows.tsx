import { Icon } from "@/components/atoms/Icon/Icon";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { invitationRowDetail } from "@/services/org-team/invitation-words";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";
import { WaitingDot } from "@/components/atoms/WaitingDot/WaitingDot";

interface Props {
  /** One was picked: what holds the rows closes, and its sheet opens. */
  onPick: () => void;
}

/** The invitations that wait, the one that ends soonest first. */
export function InvitationRows({ onPick }: Props) {
  const { invitations } = useWaitingInvitations();

  return invitations.map((invitation) => (
    <NextLink
      key={invitation.id}
      href={getInvitationHref(invitation.id)}
      onClick={onPick}
      data-testid="invitation-row"
      className="mb-1 flex w-full items-center gap-3 rounded-lg border border-border-base bg-surface px-2 py-2 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset max-md:min-h-14"
    >
      <span className="relative inline-flex shrink-0">
        <OrgTile name={invitation.org_name} size="medium" />
        <WaitingDot on="surface" className="-top-1 -right-1" />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <Text
          as="span"
          variant="body"
          weight="medium"
          tone="primary"
          className="line-clamp-2 break-words"
        >
          {invitation.org_name} invited you
        </Text>
        <Text as="span" variant="small" tone="secondary">
          {invitationRowDetail(invitation)}
        </Text>
      </span>
      <Icon
        icon={ArrowRight01Icon}
        size={16}
        tone="body"
        className="shrink-0"
        aria-hidden
      />
    </NextLink>
  ));
}
