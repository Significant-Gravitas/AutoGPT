"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Link } from "@/components/atoms/Link/Link";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { KnownPicturesOnly } from "@/providers/known-pictures/known-pictures";
import { useTeamExperts } from "@/services/experts/useTeamExperts";

import { LoadFailed } from "../TeamChatsTab/components/RowList";
import { ColumnHeading } from "./components/ColumnHeading";
import { ConnectionsColumn } from "./components/ConnectionsColumn";
import { NoExperts } from "./components/NoExperts";
import { TeamExpertRow } from "./components/TeamExpertRow";
import { WhoUsesThem } from "./components/WhoUsesThem";
import { expertsHeading, whoManages } from "./helpers";

// More than these push the connections off a phone's screen.
const FIT_ON_A_PHONE = 3;

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
}

// A computer shows both at once; a phone, the experts first.
export function TeamExpertsTab({ orgID, orgName, team }: Props) {
  const { experts, permissions, managers, isLoading, isError, refetch } =
    useTeamExperts({ orgID, teamID: team.id });
  const managed = permissions?.can_manage
    ? null
    : whoManages(team.name, managers);

  return (
    <KnownPicturesOnly>
      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)] lg:gap-6">
        <section
          aria-label={expertsHeading(team.name)}
          className="flex flex-col gap-3"
        >
          {team.is_default || experts.length > 0 || !permissions ? (
            <ColumnHeading
              title={expertsHeading(team.name)}
              count={experts.length || undefined}
              sentence={
                experts.length > 0 ? (
                  <WhoUsesThem
                    teamName={team.name}
                    canChat={permissions?.can_chat ?? false}
                    isListLong={experts.length > FIT_ON_A_PHONE}
                  />
                ) : undefined
              }
            />
          ) : null}
          {isLoading ? (
            <div role="status" aria-label="Loading experts">
              <Skeleton className="h-36 w-full rounded-2xl" />
            </div>
          ) : isError && !permissions ? (
            <LoadFailed
              message={`We couldn't load ${team.name}'s experts.`}
              onRetry={() => refetch()}
            />
          ) : experts.length > 0 ? (
            <>
              <ul className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
                {experts.map((expert) => (
                  <TeamExpertRow
                    key={expert.id}
                    expert={expert}
                    canChat={permissions?.can_chat ?? false}
                  />
                ))}
              </ul>
              {managed ? (
                <Text variant="small" tone="muted">
                  {managed}
                </Text>
              ) : null}
            </>
          ) : (
            <NoExperts team={team} orgName={orgName} managed={managed} />
          )}
          <Link href="/experts" variant="secondary" className="w-fit">
            All the experts you can use
          </Link>
        </section>
        <ConnectionsColumn
          orgID={orgID}
          orgName={orgName}
          team={team}
          experts={experts}
          areExpertsKnown={permissions !== undefined}
        />
      </div>
    </KnownPicturesOnly>
  );
}
