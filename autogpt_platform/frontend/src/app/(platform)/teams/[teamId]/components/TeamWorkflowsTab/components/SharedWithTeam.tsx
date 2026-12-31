"use client";

import { useId } from "react";

import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { ReceivedWorkflows } from "@/components/contextual/ReceivedWorkflows/ReceivedWorkflows";
import { TeamPageLine } from "@/components/contextual/ReceivedWorkflows/ShareLines";
import { sharerNameIn } from "@/services/org-team/grants";
import { useOrgTeamStore } from "@/services/org-team/store";
import type { useReceivedGrants } from "@/services/org-team/useReceivedGrants";

import { teamInSentence } from "../../../../helpers";
import { CountedHeading } from "./CountedHeading";

interface Props {
  orgID: string;
  teamID: string;
  teamName: string;
  /** Asked for by the tab, which waits a moment for it. */
  receivedGrants: ReturnType<typeof useReceivedGrants>;
}

/** Other teams' workflows this team may use. Nothing while there are none. */
export function SharedWithTeam({
  orgID,
  teamID,
  teamName,
  receivedGrants,
}: Props) {
  const headingId = useId();
  const teams = useOrgTeamStore((s) => s.teams);
  const { received, couldNotLoad, isRetrying, retry } = receivedGrants;
  const grants = received.filter((grant) => grant.principal_id === teamID);

  if (!couldNotLoad && grants.length === 0) return null;

  const now = new Date();
  const name = teamInSentence(teamName);

  return (
    <section className="flex flex-col gap-3" aria-labelledby={headingId}>
      <CountedHeading
        id={headingId}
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
