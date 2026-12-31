"use client";

import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { KnownPicturesOnly } from "@/providers/known-pictures/known-pictures";
import { whoManages } from "@/services/experts/team-managers";
import { useTeamExperts } from "@/services/experts/useTeamExperts";

import { teamInSentence } from "../../../helpers";
import { LoadFailed } from "../TeamChatsTab/components/RowList";
import { ColumnHeading } from "./components/ColumnHeading";
import { ConnectionsColumn } from "./components/ConnectionsColumn";
import { NoExperts } from "./components/NoExperts";
import { RowsSkeleton } from "./components/RowsSkeleton";
import { TeamExpertRow } from "./components/TeamExpertRow";
import { WhoUsesThem } from "./components/WhoUsesThem";
import { expertsHeading } from "./helpers";

// More than these push the connections off a phone's screen.
const FIT_ON_A_PHONE = 3;

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
}

// A computer shows both at once; a phone, the experts first.
export function TeamExpertsTab({ orgID, orgName, team }: Props) {
  const section = useTeamExperts(orgID, team.id);
  const { permissions, isLoading, isError, retry } = section;
  const experts = section.experts ?? [];
  const isReader = permissions?.can_manage === false;
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData, enabled: isReader },
  });
  const managed = isReader && members ? whoManages(team, members) : null;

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
            <RowsSkeleton label="Loading experts" rows={1} />
          ) : isError && !permissions ? (
            <LoadFailed
              message={`Couldn't load ${teamInSentence(team.name, "the team")}'s experts.`}
              onRetry={retry}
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
            <NoExperts
              team={team}
              orgID={orgID}
              orgName={orgName}
              canHire={permissions?.can_manage ?? false}
              managed={managed}
            />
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
          areExpertsKnown={permissions !== null}
        />
      </div>
    </KnownPicturesOnly>
  );
}
