import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { Team } from "@/services/org-team/store";

import { EditBudgetDialog } from "../../[expertId]/components/EditBudgetDialog/EditBudgetDialog";
import { describeApprovalField, describeShare } from "./helpers";

interface Props {
  expert: TeamExpert;
  team: Pick<Team, "name" | "memberCount">;
  isOpen: boolean;
  onClose: () => void;
}

/** What a team's expert may spend. */
export function TeamBudgetDialog({ expert, team, isOpen, onClose }: Props) {
  const { budgets } = expert;
  if (!budgets) return null;
  return (
    <EditBudgetDialog
      expert={{
        id: expert.id,
        name: expert.name,
        // Null is no limit and never asking here, which the fields say with 0.
        weekly_budget: budgets.weekly ?? 0,
        daily_budget: budgets.daily,
        five_hour_budget: budgets.five_hour,
        approval_threshold: budgets.approval_threshold ?? 0,
      }}
      team={{ orgID: expert.organization_id, teamID: expert.team_id }}
      note={describeShare(team)}
      approvalNote={describeApprovalField(
        expert.name,
        team.name,
        budgets.approval_window,
      )}
      open={isOpen}
      onClose={onClose}
    />
  );
}
