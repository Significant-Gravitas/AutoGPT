"use client";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { capabilityLabel, teamName } from "../ShareAgentDialog/helpers";
import { useSharedWithTeamsSection } from "./useSharedWithTeamsSection";
import { getBuilderHref } from "@/services/org-team/builder";
import { useOrgTeamStore } from "@/services/org-team/store";

// Agents other members shared with the viewer's teams. Rides /grants/received.
// Renders nothing for solo users, while loading, or when nothing is shared, so
// it only appears as a distinct library section once there's content to show.
export function SharedWithTeamsSection() {
  const organizationId = useOrgTeamStore((state) => state.activeOrgID);
  const { isShown, teams, grants, isLoading, isError } =
    useSharedWithTeamsSection();

  if (!isShown || isLoading || isError || grants.length === 0) return null;

  return (
    <section className="space-y-3" data-testid="shared-with-teams-section">
      <Text variant="h4" as="h2">
        Shared with your teams
      </Text>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {grants.map((grant) => {
          const href = getBuilderHref({
            graphId: grant.agent_graph_id,
            // A share that follows the latest version opens whichever is
            // active now; the version it stores is the one first shared.
            graphVersion: grant.follow_latest
              ? null
              : grant.agent_graph_version,
            organizationId,
            teamId: grant.principal_id,
          });
          return (
            <div
              key={grant.id}
              className="rounded-large border border-border-base bg-surface p-4"
              data-testid="shared-with-teams-card"
            >
              <div className="flex items-center justify-between gap-2">
                <Text
                  variant="body"
                  weight="medium"
                  className="min-w-0 truncate"
                >
                  {grant.graph_name ?? "Shared workflow"}
                </Text>
                <Badge variant="info" size="small">
                  {teamName(teams, grant.principal_id)}
                </Badge>
              </div>
              {grant.graph_description ? (
                <Text
                  variant="small"
                  className="mt-1 line-clamp-2 text-foreground-tertiary"
                >
                  {grant.graph_description}
                </Text>
              ) : null}
              <Text
                variant="small"
                className="mt-2 block text-foreground-tertiary"
              >
                {capabilityLabel(grant.capability)} ·{" "}
                {grant.follow_latest
                  ? "latest version"
                  : `v${grant.agent_graph_version}`}
              </Text>
              <div className="mt-3 flex justify-end gap-2">
                <Button
                  as="NextLink"
                  href={href}
                  variant="secondary"
                  size="small"
                >
                  Open
                </Button>
                {grant.capability === "EXECUTE" ? (
                  <Button as="NextLink" href={href} size="small">
                    Run
                  </Button>
                ) : null}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
