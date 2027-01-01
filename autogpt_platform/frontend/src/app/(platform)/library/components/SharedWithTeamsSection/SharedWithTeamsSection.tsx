"use client";

import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { ReceivedWorkflows } from "@/components/contextual/ReceivedWorkflows/ReceivedWorkflows";
import { ReceiverLine } from "@/components/contextual/ReceivedWorkflows/ShareLines";
import { sharerNameIn } from "@/services/org-team/grants";

import { organizationPossessive } from "../ShareAgentDialog/helpers";
import { useSharedWithTeamsSection } from "./useSharedWithTeamsSection";

export function SharedWithTeamsSection() {
  const {
    orgId,
    organizationName,
    grants,
    teamOf,
    couldNotLoad,
    isRetrying,
    retry,
  } = useSharedWithTeamsSection();

  if (!couldNotLoad && grants.length === 0) return null;

  const now = new Date();

  return (
    <section
      className="space-y-3 pb-6"
      aria-labelledby="shared-with-teams-heading"
      data-testid="shared-with-teams-section"
    >
      <div>
        <div className="flex items-baseline gap-2">
          <Text variant="h4" as="h2" id="shared-with-teams-heading">
            Shared with your teams
          </Text>
          {couldNotLoad ? null : (
            <Text variant="small" as="span" tone="muted">
              {grants.length}
            </Text>
          )}
        </div>
        <Text variant="small" tone="muted">
          Other teams&apos; workflows your teams can use. They run with your own
          connections, your team&apos;s or{" "}
          {organizationPossessive(organizationName)}.
        </Text>
      </div>
      <ReceivedWorkflows
        organizationId={orgId}
        grants={grants}
        describe={(grant) => {
          const team = teamOf(grant);
          const teamName = team?.name ?? "A team";
          return {
            mark: (
              <TeamTile
                teamId={grant.principal_id}
                name={teamName}
                isDefault={team?.isDefault ?? false}
                size="row"
              />
            ),
            line: (
              <ReceiverLine
                grant={grant}
                teamName={teamName}
                sharer={sharerNameIn(grants, grant)}
                now={now}
              />
            ),
          };
        }}
        failure={
          couldNotLoad
            ? "We couldn't load what was shared with your teams."
            : null
        }
        isRetrying={isRetrying}
        onRetry={retry}
      />
    </section>
  );
}
