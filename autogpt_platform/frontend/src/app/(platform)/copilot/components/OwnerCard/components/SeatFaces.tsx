import { Mail01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

const SHOWN = 4;

interface Props {
  /** The owner first. */
  members: OrgMemberResponse[];
  invitations: InvitationResponse[];
  hasFreeSeat: boolean;
}

/** Who has a seat: faces, an envelope for each invitation, and a free one. */
export function SeatFaces({ members, invitations, hasFreeSeat }: Props) {
  const faces = members.slice(0, SHOWN);
  const envelopes = invitations.slice(0, SHOWN - faces.length);
  const more =
    members.length + invitations.length - faces.length - envelopes.length;
  return (
    <div aria-hidden className="flex items-center gap-1.5">
      {faces.map((member) => (
        <Avatar key={member.id} className="size-8">
          <AvatarFallback size={32}>
            {member.name || member.email}
          </AvatarFallback>
        </Avatar>
      ))}
      {envelopes.map((invitation) => (
        <span
          key={invitation.id}
          className="flex size-8 shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong bg-surface text-foreground-secondary"
        >
          <Icon icon={Mail01Icon} size={14} />
        </span>
      ))}
      {more > 0 ? (
        <span className="flex h-8 shrink-0 items-center justify-center rounded-pill bg-surface-hover px-2.5">
          <Text as="span" variant="small" weight="medium" tone="secondary">
            +{more}
          </Text>
        </span>
      ) : null}
      {hasFreeSeat ? (
        <span className="flex size-8 shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong text-foreground-tertiary">
          <Icon icon={PlusSignIcon} size={14} />
        </span>
      ) : null}
    </div>
  );
}
