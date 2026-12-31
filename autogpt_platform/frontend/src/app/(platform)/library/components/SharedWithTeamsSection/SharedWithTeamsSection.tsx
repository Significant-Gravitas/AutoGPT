"use client";

import { Button } from "@/components/atoms/Button/Button";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import { organizationPossessive } from "../ShareAgentDialog/helpers";
import { describeForReceiver, sharerNameIn } from "./helpers";
import { SharedWorkflowRow } from "./components/SharedWorkflowRow";
import { useSharedWithTeamsSection } from "./useSharedWithTeamsSection";

export function SharedWithTeamsSection() {
  const {
    orgId,
    organizationName,
    grants,
    shownGrants,
    teamOf,
    hasMore,
    showAll,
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
      {couldNotLoad ? (
        <div className="flex flex-wrap items-center gap-3">
          <Text variant="body" tone="secondary" role="alert">
            We couldn&apos;t load what was shared with your teams.
          </Text>
          <Button
            variant="secondary"
            size="small"
            loading={isRetrying}
            onClick={retry}
          >
            Try again
          </Button>
        </div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-border-base bg-surface">
          <ul className="divide-y divide-separator">
            {shownGrants.map((grant) => {
              const team = teamOf(grant);
              const teamName = team?.name ?? "A team";
              return (
                <SharedWorkflowRow
                  key={grant.id}
                  grant={grant}
                  organizationId={orgId}
                  mark={
                    <TeamTile
                      teamId={grant.principal_id}
                      name={teamName}
                      isDefault={team?.isDefault ?? false}
                      size="row"
                    />
                  }
                  line={describeForReceiver({
                    grant,
                    teamName,
                    sharer: sharerNameIn(grants, grant),
                    now,
                  })}
                />
              );
            })}
          </ul>
          {hasMore ? (
            <div className="flex justify-center border-t border-separator p-2">
              <Button
                variant="ghost"
                size="small"
                tone="secondary"
                onClick={showAll}
              >
                Show all {grants.length}
              </Button>
            </div>
          ) : null}
        </div>
      )}
    </section>
  );
}
