import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { capabilityLabel, teamName } from "../../helpers";

interface Props {
  grants: GrantResponse[];
  teams: TeamResponse[];
  isLoading: boolean;
  isError: boolean;
  onRevoke: (grantId: string) => void;
}

export function SharedWithList({
  grants,
  teams,
  isLoading,
  isError,
  onRevoke,
}: Props) {
  return (
    <div className="flex flex-col gap-2 border-t border-separator pt-4">
      <Text variant="body" weight="medium">
        Shared with
      </Text>
      {isLoading ? (
        <Skeleton className="h-8 w-full" />
      ) : isError ? (
        <Text variant="small" tone="error-strong">
          Couldn’t load existing shares. Please try again.
        </Text>
      ) : grants.length === 0 ? (
        <Text variant="small" tone="muted">
          Not shared with any teams yet.
        </Text>
      ) : (
        <ul className="flex flex-col divide-y divide-separator">
          {grants.map((grant) => (
            <li
              key={grant.id}
              className="flex items-center justify-between gap-2 py-2"
              data-testid="share-grant-row"
            >
              <div className="flex min-w-0 items-center gap-2">
                <Text variant="small" weight="medium" className="truncate">
                  {teamName(teams, grant.principal_id)}
                </Text>
                <Text variant="small" tone="muted" className="truncate">
                  {capabilityLabel(grant.capability)} ·{" "}
                  {grant.follow_latest
                    ? "latest"
                    : `v${grant.agent_graph_version}`}
                </Text>
              </div>
              <Button
                variant="ghost"
                size="small"
                onClick={() => onRevoke(grant.id)}
              >
                Revoke
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
