import {
  PauseIcon,
  PencilEdit02Icon,
  PlayIcon,
} from "@hugeicons/core-free-icons";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { FireTeamExpertDialog } from "@/app/(platform)/experts/components/TeamSection/FireTeamExpertDialog";
import { ResumeTeamExpertDialog } from "@/app/(platform)/experts/components/TeamSection/ResumeTeamExpertDialog";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";

import { useTeamNeeds } from "../useTeamNeeds";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  permissions: TeamExpertPermissions;
  onEditSoul: () => void;
  onFired: () => void;
}

/** What this person may do with the expert, by the server's word. */
export function HeaderActions({
  expert,
  team,
  permissions,
  onEditSoul,
  onFired,
}: Props) {
  const { can_manage: canManage, can_stop: canStop } = permissions;
  const actions = useTeamExpertActions(expert, { onFired });
  const { isReadOnly } = useOrgPlanStatus();
  const isPaused = expert.paused_at !== null;
  // Its card over the tabs has the button.
  const { lacksResume } = useTeamNeeds(expert, canManage);
  const isChatOff = permissions.access !== "view" && !permissions.can_chat;

  return (
    <div className="flex shrink-0 flex-col gap-2 sm:items-end">
      {canManage || canStop ? (
        <div className="flex flex-wrap items-center gap-2">
          {canManage ? (
            <Button
              variant="secondary"
              size="small"
              leadingIcon={PencilEdit02Icon}
              onClick={onEditSoul}
            >
              Edit Soul
            </Button>
          ) : null}
          {canStop && !isPaused ? (
            <Button
              variant="secondary"
              size="small"
              leadingIcon={PauseIcon}
              loading={actions.isChanging}
              onClick={actions.pause}
            >
              Pause
            </Button>
          ) : null}
          {lacksResume ? (
            <Button
              variant="secondary"
              size="small"
              leadingIcon={PlayIcon}
              loading={actions.isChanging}
              disabled={isReadOnly}
              onClick={actions.resume}
            >
              Resume
            </Button>
          ) : null}
          {canStop ? (
            <Button
              variant="secondary"
              size="small"
              tone="danger"
              onClick={actions.openFire}
            >
              Fire {expert.name}
            </Button>
          ) : null}
        </div>
      ) : null}
      {isChatOff ? (
        <Text variant="small" tone="muted">
          Chat with a team&apos;s expert is not ready yet.
        </Text>
      ) : null}
      <ResumeTeamExpertDialog
        expertName={expert.name}
        {...actions.resumeQuestion}
      />
      <FireTeamExpertDialog
        expert={expert}
        team={{ name: team.name, memberCount: team.member_count }}
        actions={actions}
      />
    </div>
  );
}
