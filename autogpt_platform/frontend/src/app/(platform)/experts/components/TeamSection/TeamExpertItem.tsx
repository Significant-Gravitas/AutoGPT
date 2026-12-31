import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { InstallTeamWorkflowPicker } from "@/components/molecules/InstallWorkflowPicker/InstallTeamWorkflowPicker";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import type { Team } from "@/services/org-team/store";
import { getTeamExpertHref } from "@/services/experts/team-expert-href";
import {
  FlashIcon,
  PencilEdit02Icon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";
import { useState } from "react";
import { EditBudgetDialog } from "../../[expertId]/components/EditBudgetDialog/EditBudgetDialog";
import { getExpertCover } from "../../helpers";
import { CardStat } from "../CardStats";
import { ExpertRow } from "../ExpertRow/ExpertRow";
import { ExpertCardBody } from "../ExpertTeamCard/components/ExpertCardBody";
import { IntegrationIcons } from "../ExpertTeamCard/components/IntegrationIcons";
import { SetupStatus } from "../ExpertTeamCard/components/SetupStatus";
import { describeShare } from "./helpers";
import { FireTeamExpertDialog } from "./FireTeamExpertDialog";
import { TeamExpertMenu } from "./TeamExpertMenu";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";

interface Props {
  expert: TeamExpert;
  team: Team;
  permissions: TeamExpertPermissions;
  isReadOnly: boolean;
  onEditSoul: (expert: TeamExpert) => void;
  /** A row on a phone, a card on a computer. */
  isRow: boolean;
}

/** One expert of a team, which opens its page. */
export function TeamExpertItem({
  expert,
  team,
  permissions,
  isReadOnly,
  onEditSoul,
  isRow,
}: Props) {
  const actions = useTeamExpertActions(expert);
  const { offReason } = useOrgWork(expert.organization_id);
  const [isInstalling, setIsInstalling] = useState(false);
  const isPaused = expert.paused_at !== null;
  const href = getTeamExpertHref(expert);
  const { color } = getExpertCover(expert);

  const menu = (
    <TeamExpertMenu
      name={expert.name}
      isPaused={isPaused}
      permissions={permissions}
      actions={actions}
      isReadOnly={isReadOnly}
      isQuiet={isRow}
    />
  );
  const rest = (
    <>
      <SetupStatus
        expert={expert}
        isRetrying={actions.isRetryingSetup}
        isReadOnly={isReadOnly}
        onRetry={permissions.can_manage ? actions.retrySetup : undefined}
      />
      {permissions.can_manage && expert.budgets ? (
        <EditBudgetDialog
          expert={{
            id: expert.id,
            name: expert.name,
            // Null is no limit here, which the field says with 0.
            weekly_budget: expert.budgets.weekly ?? 0,
            daily_budget: expert.budgets.daily,
            five_hour_budget: expert.budgets.five_hour,
          }}
          team={{ orgID: expert.organization_id, teamID: expert.team_id }}
          note={describeShare(team)}
          open={actions.isBudgetOpen}
          onClose={actions.closeBudget}
        />
      ) : null}
      <FireTeamExpertDialog expert={expert} team={team} actions={actions} />
    </>
  );

  if (isRow) {
    return (
      <ExpertRow
        href={href}
        name={expert.name}
        detail={getExpertTitle(expert.job_title, expert.role)}
        color={color}
        face={
          <ExpertAvatar
            name={expert.name}
            avatarUrl={expert.avatar_url}
            backgroundColor={color}
            size={40}
            frame="outline"
          />
        }
        mark={isPaused ? { label: "Paused", tone: "warning" } : null}
        actions={menu}
      >
        {rest}
      </ExpertRow>
    );
  }

  return (
    <article
      aria-label={expert.name}
      className="relative flex flex-col overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm"
    >
      <div className="absolute top-4 right-4 z-raised flex gap-1.5">
        {permissions.can_manage ? (
          <Button
            variant="secondary"
            size="icon-sm"
            shape="soft"
            leadingIcon={PencilEdit02Icon}
            aria-label="Edit Soul"
            onClick={() => onEditSoul(expert)}
          />
        ) : null}
        {menu}
      </div>
      <Link
        href={href}
        aria-label={`View ${expert.name}`}
        className="flex flex-1 flex-col p-2 pb-4"
      >
        <ExpertCardBody
          expert={expert}
          status={isPaused ? "paused" : "idle"}
          badges={
            <IntegrationIcons
              expertName={expert.name}
              providers={expert.connected_providers}
              isTeams
            />
          }
          stats={
            <CardStat
              icon={FlashIcon}
              label="Workflows"
              singular="workflow"
              count={expert.workflows.length}
            />
          }
        />
      </Link>
      {rest}
      {permissions.can_manage ? (
        <div className="flex flex-col px-4 pb-3">
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              variant="secondary"
              size="small"
              className="flex-1"
              leadingIcon={PlusSignIcon}
              disabled={offReason !== null}
              onClick={() => setIsInstalling(true)}
            >
              Install workflow
            </Button>
          </ReadOnlyReasonTooltip>
          <InstallTeamWorkflowPicker
            expert={expert}
            teamName={team.name}
            isOpen={isInstalling}
            onClose={() => setIsInstalling(false)}
          />
        </div>
      ) : null}
      <Text variant="small" tone="muted" className="mx-7 mb-5">
        Chat with a team&apos;s expert is not ready yet.
      </Text>
    </article>
  );
}
