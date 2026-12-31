import Link from "next/link";
import type { CSSProperties } from "react";

import { SetupStatus } from "@/app/(platform)/experts/components/ExpertTeamCard/components/SetupStatus";
import { TeamExpertDialogs } from "@/app/(platform)/experts/components/TeamSection/TeamExpertDialogs";
import { TeamExpertMenu } from "@/app/(platform)/experts/components/TeamSection/TeamExpertMenu";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Text } from "@/components/atoms/Text/Text";
import {
  expertPastel,
  getExpertTopicHex,
} from "@/components/molecules/ExpertAvatar/colors";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import { getTeamExpertHref } from "@/services/experts/team-expert-href";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";

import { UsesAndNeeds } from "./UsesAndNeeds";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  permissions: TeamExpertPermissions;
  // "Needs Google", or null.
  needs: string | null;
  isReadOnly: boolean;
  onOpenConnections: () => void;
}

export function TeamExpertRow({
  expert,
  team,
  permissions,
  needs,
  isReadOnly,
  onOpenConnections,
}: Props) {
  const actions = useTeamExpertActions(expert);
  const color = getExpertTopicHex({
    avatarUrl: expert.avatar_url,
    categories: expert.categories,
    role: expert.role,
  });
  const title = getExpertTitle(expert.job_title, expert.role);

  return (
    <li aria-label={expert.name} className="flex flex-col">
      <div className="relative flex items-start gap-3 p-3">
        <span
          className="flex size-12 shrink-0 items-center justify-center rounded-xl bg-(--wash)"
          style={{ "--wash": expertPastel(color) } as CSSProperties}
        >
          <ExpertAvatar
            name={expert.name}
            avatarUrl={expert.avatar_url}
            backgroundColor={color}
            size={40}
            frame="outline"
          />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          {/* Its link lies under the whole row, but for what else can be pressed. */}
          <Link
            href={getTeamExpertHref(expert)}
            aria-label={`View ${expert.name}`}
            className="flex min-w-0 after:absolute after:inset-0"
          >
            <Text
              as="span"
              variant="body"
              weight="medium"
              tone="primary"
              className="truncate"
            >
              {expert.name}
            </Text>
          </Link>
          <span className="flex min-w-0 gap-1">
            {title ? (
              <Text
                as="span"
                variant="small"
                tone="secondary"
                className="truncate"
              >
                {title}
              </Text>
            ) : null}
            {expert.paused_at ? (
              <Text
                as="span"
                variant="small"
                weight="medium"
                tone="warning-strong"
                className="shrink-0"
              >
                {title ? "· " : null}Paused
              </Text>
            ) : null}
          </span>
          <UsesAndNeeds
            title={
              permissions.can_manage
                ? `What can ${expert.name} use?`
                : `What ${expert.name} can use`
            }
            providers={expert.connected_providers}
            needs={needs}
            canChoose={permissions.can_manage}
            onOpen={onOpenConnections}
          />
        </span>
        {permissions.can_chat ? null : (
          <Text
            as="span"
            variant="small"
            tone="muted"
            className="mt-1 shrink-0 max-sm:hidden"
          >
            Chat not ready yet
          </Text>
        )}
        <div className="relative flex shrink-0">
          <TeamExpertMenu
            name={expert.name}
            isPaused={expert.paused_at !== null}
            permissions={permissions}
            actions={actions}
            isReadOnly={isReadOnly}
            isQuiet
            onConnections={onOpenConnections}
          />
        </div>
      </div>
      <SetupStatus
        expert={expert}
        isRetrying={actions.isRetryingSetup}
        isReadOnly={isReadOnly}
        onRetry={permissions.can_manage ? actions.retrySetup : undefined}
      />
      <TeamExpertDialogs
        expert={expert}
        team={{ name: team.name, memberCount: team.member_count }}
        permissions={permissions}
        actions={actions}
      />
    </li>
  );
}
