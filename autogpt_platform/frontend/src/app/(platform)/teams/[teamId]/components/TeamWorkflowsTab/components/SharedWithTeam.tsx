"use client";

import { ReceivedWorkflows } from "@/app/(platform)/library/components/SharedWithTeamsSection/components/ReceivedWorkflows";
import { TeamPageLine } from "@/app/(platform)/library/components/SharedWithTeamsSection/components/ShareLines";
import { sharerNameIn } from "@/app/(platform)/library/components/SharedWithTeamsSection/helpers";
import { useReceivedGrants } from "@/app/(platform)/library/hooks/useReceivedGrants";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { useOrgTeamStore } from "@/services/org-team/store";

import { teamInSentence } from "../../../../helpers";
import { CountedHeading } from "./CountedHeading";

interface Props {
  orgID: string;
  teamID: string;
  teamName: string;
}

/** Other teams' workflows this team may use. Nothing while there are none. */
export function SharedWithTeam({ orgID, teamID, teamName }: Props) {
  const teams = useOrgTeamStore((s) => s.teams);
  const { received, couldNotLoad, isRetrying, retry } = useReceivedGrants({
    orgId: orgID,
    isShown: true,
  });
  const grants = received.filter((grant) => grant.principal_id === teamID);

  if (!couldNotLoad && grants.length === 0) return null;

  const now = new Date();
  const name = teamInSentence(teamName);

  return (
    <section
      className="flex flex-col gap-3"
      aria-labelledby="shared-with-team-heading"
    >
      <CountedHeading
        id="shared-with-team-heading"
        title={`Shared with ${name}`}
        count={grants.length}
      />
      <ReceivedWorkflows
        organizationId={orgID}
        grants={grants}
        describe={(grant) => ({
          mark:
            grant.from_team_id && grant.from_team_name ? (
              <TeamTile
                teamId={grant.from_team_id}
                name={grant.from_team_name}
                isDefault={teams.some(
                  (team) => team.id === grant.from_team_id && team.isDefault,
                )}
                size="row"
              />
            ) : null,
          line: (
            <TeamPageLine
              grant={grant}
              sharer={sharerNameIn(grants, grant)}
              now={now}
            />
          ),
        })}
        failure={
          couldNotLoad ? `We couldn't load what was shared with ${name}.` : null
        }
        isRetrying={isRetrying}
        onRetry={retry}
      />
    </section>
  );
}
