import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  orgName: string;
  /** Null once the sender's account is gone. */
  sender: string | null;
  /** After the sender's name, or the organization's once their account is gone. */
  line: string;
  /** Another line for the organization alone. */
  lineWithoutSender?: string;
}

/** Who sent the invitation, with their organization's mark on their picture. */
export function InvitedBy({
  orgName,
  sender,
  line,
  lineWithoutSender = line,
}: Props) {
  return (
    <div className="flex items-center gap-3">
      {sender ? (
        <span className="relative shrink-0">
          <Avatar className="size-10">
            <AvatarFallback size={40}>{sender}</AvatarFallback>
          </Avatar>
          <span className="absolute -right-1.5 -bottom-1 flex rounded-md ring-2 ring-surface">
            <OrgTile name={orgName} />
          </span>
        </span>
      ) : (
        <OrgTile name={orgName} size="large" />
      )}
      <div className="flex min-w-0 flex-col">
        <Text
          variant="body"
          weight="medium"
          tone="primary"
          className="break-words"
        >
          {sender ?? orgName}
        </Text>
        <Text variant="small" tone="secondary">
          {sender ? line : lineWithoutSender}
        </Text>
      </div>
    </div>
  );
}
