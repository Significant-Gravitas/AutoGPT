import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { EnvelopeCircle } from "./EnvelopeCircle";
import { GroupHeading } from "./GroupHeading";
import { InvitationGroup } from "./InvitationGroup";

interface Props {
  waiting: InvitationResponse[];
  expired: InvitationResponse[];
  teams: TeamResponse[];
  isLoading: boolean;
  hasFailed: boolean;
  isRetrying: boolean;
  onRetry: () => void;
  // A search looks through every invitation, so none is held back.
  showAll: boolean;
  onOpen: (invitation: InvitationResponse) => void;
}

export function InvitationGroups({
  waiting,
  expired,
  teams,
  isLoading,
  hasFailed,
  isRetrying,
  onRetry,
  showAll,
  onOpen,
}: Props) {
  if (isLoading)
    return (
      <div role="status" aria-label="Loading invitations">
        <GroupHeading title="Invited" />
        <div className="flex items-center gap-3 py-3">
          <Skeleton className="size-8 rounded-full" />
          <Skeleton className="h-4 w-44" />
        </div>
      </div>
    );

  if (hasFailed)
    return (
      <div className="flex flex-col gap-1">
        <GroupHeading title="Invited" />
        <div className="flex items-center gap-3 py-2">
          <EnvelopeCircle />
          <Text variant="body" tone="secondary" className="flex-1">
            Couldn&apos;t load invitations.
          </Text>
          <Button
            variant="link"
            size="inline"
            loading={isRetrying}
            onClick={onRetry}
          >
            Try again
          </Button>
        </div>
      </div>
    );

  return (
    <>
      <InvitationGroup
        title="Invited"
        invitations={waiting}
        teams={teams}
        showAll={showAll}
        onOpen={onOpen}
      />
      <InvitationGroup
        title="Expired"
        invitations={expired}
        teams={teams}
        showAll={showAll}
        onOpen={onOpen}
      />
    </>
  );
}
