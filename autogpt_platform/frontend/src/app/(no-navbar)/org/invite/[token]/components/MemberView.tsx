import { Button } from "@/components/atoms/Button/Button";
import { buttonWithName } from "@/services/org-team/invitation-words";

import { InviteCard, InviteHeading } from "./InviteCard";

interface Props {
  orgName: string;
  isEntering: boolean;
  onEnter: () => void;
}

export function MemberView({ orgName, isEntering, onEnter }: Props) {
  return (
    <InviteCard>
      <InviteHeading title={`You're already in ${orgName}`}>
        You&apos;re a member of {orgName}, so there&apos;s nothing to accept.
      </InviteHeading>
      <div>
        <Button loading={isEntering} onClick={onEnter}>
          {buttonWithName("Open", orgName)}
        </Button>
      </div>
    </InviteCard>
  );
}
