"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { LeaveTeamDialog } from "./components/LeaveTeamDialog";
import { memberLabel } from "./helpers";
import { useTeamMembersTab } from "./useTeamMembersTab";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
}

export function TeamMembersTab({ orgID, orgName, team }: Props) {
  const {
    members,
    isLoading,
    isError,
    refetch,
    canLeave,
    isLeaveOpen,
    setIsLeaveOpen,
    isLeaving,
    handleLeaveConfirmed,
  } = useTeamMembersTab({ orgID, team });

  if (isError) {
    return (
      <ErrorCard
        context="team members"
        responseError={{ message: `We couldn't load ${team.name}'s members.` }}
        onRetry={() => refetch()}
      />
    );
  }
  if (isLoading) return <Skeleton className="h-40 w-full" />;

  return (
    <div className="flex flex-col gap-4">
      {team.is_default ? (
        <Text variant="body" tone="secondary">
          Everyone in {orgName} is in this team.
        </Text>
      ) : null}
      <ul className="flex flex-col divide-y divide-separator rounded-lg border border-separator bg-surface">
        {members.map((member) => (
          <li
            key={member.id}
            data-testid="team-member-row"
            className="flex items-center gap-3 px-4 py-3"
          >
            <div className="flex min-w-0 flex-1 flex-col">
              <Text variant="body" weight="medium" className="truncate">
                {memberLabel(member)}
              </Text>
              {member.name?.trim() ? (
                <Text variant="small" tone="muted" className="truncate">
                  {member.email}
                </Text>
              ) : null}
            </div>
            {member.is_admin ? (
              <Badge variant="info" size="small">
                Team admin
              </Badge>
            ) : null}
          </li>
        ))}
      </ul>
      {canLeave ? (
        <div>
          <Button
            variant="secondary"
            size="small"
            onClick={() => setIsLeaveOpen(true)}
          >
            Leave team
          </Button>
        </div>
      ) : null}
      <LeaveTeamDialog
        teamName={team.name}
        isOpen={isLeaveOpen}
        isLeaving={isLeaving}
        onOpenChange={setIsLeaveOpen}
        onConfirm={handleLeaveConfirmed}
      />
    </div>
  );
}
