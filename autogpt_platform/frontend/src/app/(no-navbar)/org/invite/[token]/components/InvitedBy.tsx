import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  details: InvitationDetailsResponse;
  /** After the sender's name, or the organization's once their account is gone. */
  line: string;
  /** Another line for the organization alone. */
  lineWithoutSender?: string;
}

/** Who sent the invitation, with their organization's mark on their picture. */
export function InvitedBy({ details, line, lineWithoutSender = line }: Props) {
  const { invited_by, org_name } = details;
  return (
    <div className="flex items-center gap-3">
      {invited_by ? (
        <span className="relative shrink-0">
          <Avatar className="size-10">
            <AvatarFallback size={40}>{invited_by}</AvatarFallback>
          </Avatar>
          <span className="absolute -right-1.5 -bottom-1 flex rounded-md ring-2 ring-surface">
            <OrgTile name={org_name} />
          </span>
        </span>
      ) : (
        <OrgTile name={org_name} size="large" />
      )}
      <div className="flex min-w-0 flex-col">
        <Text
          variant="body"
          weight="medium"
          tone="primary"
          className="break-words"
        >
          {invited_by ?? org_name}
        </Text>
        <Text variant="small" tone="secondary">
          {invited_by ? line : lineWithoutSender}
        </Text>
      </div>
    </div>
  );
}
