import { PauseIcon, PlayIcon } from "@hugeicons/core-free-icons";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { EditSoulButton } from "@/app/(platform)/experts/components/SoulDrawer/EditSoulButton";
import { FireTeamExpertDialog } from "@/app/(platform)/experts/components/TeamSection/FireTeamExpertDialog";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";
import { useOrgWork } from "@/services/org-team/useOrgWork";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  permissions: TeamExpertPermissions;
  isSoulWaiting: boolean;
  onEditSoul: () => void;
  onFired: () => void;
}

/** What this person may do with the expert, by the server's word. */
export function HeaderActions({
  expert,
  team,
  permissions,
  isSoulWaiting,
  onEditSoul,
  onFired,
}: Props) {
  const { can_manage: canManage, can_stop: canStop } = permissions;
  const actions = useTeamExpertActions(expert, { onFired });
  const { offReason } = useOrgWork(expert.organization_id);
  const isPaused = expert.paused_at !== null;
  const isChatOff = permissions.access !== "view" && !permissions.can_chat;

  return (
    <div className="flex shrink-0 flex-col gap-2 sm:items-end">
      {canManage || canStop ? (
        <div className="flex flex-wrap items-center gap-2">
          {canManage ? (
            <EditSoulButton isWaiting={isSoulWaiting} onClick={onEditSoul} />
          ) : null}
          {canStop && !isPaused ? (
            <Button
              variant="secondary"
              size="small"
              leadingIcon={PauseIcon}
              loading={actions.isChanging}
              disabled={actions.isFiring}
              onClick={actions.pause}
            >
              Pause
            </Button>
          ) : null}
          {canManage && isPaused ? (
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                variant="secondary"
                size="small"
                leadingIcon={PlayIcon}
                loading={actions.isChanging}
                disabled={offReason !== null || actions.isFiring}
                onClick={actions.resume}
              >
                Resume
              </Button>
            </ReadOnlyReasonTooltip>
          ) : null}
          {canStop ? (
            <Button
              variant="secondary"
              size="small"
              tone="danger"
              disabled={actions.isChanging}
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
      <FireTeamExpertDialog
        expert={expert}
        team={{ name: team.name, memberCount: team.member_count }}
        actions={actions}
      />
    </div>
  );
}
