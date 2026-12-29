import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { Text } from "@/components/atoms/Text/Text";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { getBuilderHref } from "@/services/org-team/builder";
import type { Team } from "@/services/org-team/store";

import {
  capabilityLabel,
  GrantCapability,
  type WorkflowOwner,
} from "../../../helpers";
import { describeKept } from "../../../keptVersion";
import { BoxLabel } from "./BoxLabel";
import { JustShared } from "./JustShared";
import { OwnerRow } from "./OwnerRow";
import { SharedTeamRow } from "./SharedTeamRow";

const COUNTED_ABOVE = 3;

interface Props {
  owner: WorkflowOwner;
  grants: GrantResponse[];
  teams: Team[];
  versions: GraphModel[];
  organizationName: string;
  justSharedIds: string[];
  failedStopId: string | null;
  isDisabled: boolean;
  onStop: (grantId: string) => void;
}

export function SharedWith({
  owner,
  grants,
  teams,
  versions,
  organizationName,
  justSharedIds,
  failedStopId,
  isDisabled,
  onStop,
}: Props) {
  const teamCount = grants.length + (owner.team ? 1 : 0);
  const now = new Date();

  return (
    <section className="flex flex-col gap-1" aria-label="Shared with">
      <div className="flex items-baseline gap-2">
        <BoxLabel>Shared with</BoxLabel>
        {teamCount > COUNTED_ABOVE ? (
          <Text variant="small" tone="muted" as="span">
            {teamCount} teams
          </Text>
        ) : null}
      </div>
      <ul className="flex flex-col divide-y divide-separator">
        <OwnerRow owner={owner} organizationName={organizationName} />
        {grants.map((grant) => {
          const team = teams.find(({ id }) => id === grant.principal_id);
          return (
            <SharedTeamRow
              key={grant.id}
              teamId={grant.principal_id}
              team={team ?? null}
              detail={[
                team && formatTeamSize(team, organizationName),
                describeKept(grant, versions, now),
              ]
                .filter(Boolean)
                .join(" · ")}
              level={capabilityLabel(grant.capability)}
              isDisabled={isDisabled}
              hasFailed={failedStopId === grant.id}
              onStop={() => onStop(grant.id)}
            >
              {justSharedIds.includes(grant.id) ? (
                <JustShared
                  teamName={team?.name ?? "A team"}
                  canRun={grant.capability === GrantCapability.Execute}
                  href={getBuilderHref({
                    graphId: grant.agent_graph_id,
                    graphVersion: grant.follow_latest
                      ? null
                      : grant.agent_graph_version,
                    organizationId: grant.org_id,
                    teamId: grant.principal_id,
                  })}
                  isDisabled={isDisabled}
                  onUndo={() => onStop(grant.id)}
                />
              ) : null}
            </SharedTeamRow>
          );
        })}
      </ul>
    </section>
  );
}
