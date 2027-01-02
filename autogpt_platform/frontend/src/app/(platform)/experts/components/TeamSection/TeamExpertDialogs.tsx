import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamExpertActions } from "@/services/experts/useTeamExpertActions";
import type { Team } from "@/services/org-team/store";
import { FireTeamExpertDialog } from "./FireTeamExpertDialog";
import { ResumeTeamExpertDialog } from "./ResumeTeamExpertDialog";
import { TeamBudgetDialog } from "./TeamBudgetDialog";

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
      {permissions.can_manage ? (
        <TeamBudgetDialog
          expert={expert}
          team={team}
          isOpen={actions.isBudgetOpen}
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
