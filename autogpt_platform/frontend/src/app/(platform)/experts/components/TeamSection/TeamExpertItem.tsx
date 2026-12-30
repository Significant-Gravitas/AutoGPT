import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import type { Team } from "@/services/org-team/store";
import { FlashIcon } from "@hugeicons/core-free-icons";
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
import { useTeamExpertActions } from "./useTeamExpertActions";

interface Props {
  expert: TeamExpert;
  team: Team;
  permissions: TeamExpertPermissions;
  isReadOnly: boolean;
  /** A row on a phone, a card on a computer. */
  isRow: boolean;
}

/** One expert of a team. It leads nowhere yet: a team's expert has no page. */
export function TeamExpertItem({
  expert,
  team,
  permissions,
  isReadOnly,
  isRow,
}: Props) {
  const actions = useTeamExpertActions(expert);
  const isPaused = expert.paused_at !== null;
  const { color } = getExpertCover(expert);
  const isChatOff = !permissions.can_chat;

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
        onRetry={
          permissions.can_manage && !isReadOnly ? actions.retrySetup : undefined
        }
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
        actions={
          <>
            {isChatOff ? (
              <Text variant="small" tone="muted" className="shrink-0">
                Chat not ready yet
              </Text>
            ) : null}
            {menu}
          </>
        }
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
      <div className="absolute top-4 right-4 z-raised">{menu}</div>
      <div className="flex flex-1 flex-col p-2 pb-4">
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
      </div>
      {rest}
      {isChatOff ? (
        <Text variant="small" tone="muted" className="mx-7 mb-5">
          Chat with a team&apos;s expert is not ready yet.
        </Text>
      ) : null}
    </article>
  );
}
