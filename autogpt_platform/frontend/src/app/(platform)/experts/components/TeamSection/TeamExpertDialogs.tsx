import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamExpertActions } from "@/services/experts/useTeamExpertActions";
import type { Team } from "@/services/org-team/store";
import { EditBudgetDialog } from "../../[expertId]/components/EditBudgetDialog/EditBudgetDialog";
import { FireTeamExpertDialog } from "./FireTeamExpertDialog";
import { describeShare } from "./helpers";
import { ResumeTeamExpertDialog } from "./ResumeTeamExpertDialog";

interface Props {
  expert: TeamExpert;
  team: Pick<Team, "name" | "memberCount">;
  permissions: TeamExpertPermissions;
  actions: TeamExpertActions;
}

/** What the dots of a team's expert open. */
export function TeamExpertDialogs({
  expert,
  team,
  permissions,
  actions,
}: Props) {
  return (
    <>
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
      <ResumeTeamExpertDialog
        expertName={expert.name}
        {...actions.resumeQuestion}
      />
      <FireTeamExpertDialog expert={expert} team={team} actions={actions} />
    </>
  );
}
