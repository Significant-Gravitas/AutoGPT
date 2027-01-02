import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import type { Team } from "@/services/org-team/store";
import type { TeamFilter } from "../../helpers";

/** Whose spending a limit counts. */
export function describeShare(team: Pick<Team, "name" | "memberCount">) {
  const name = nameInSentence(team.name);
  const count = team.memberCount ?? 0;
  return count > 1
    ? `All ${count} members of ${name} share this limit.`
    : `Everyone in ${name} shares this limit.`;
}

export function describeApprovalField(
  name: string,
  teamName: string,
  window: "week" | "day" = "week",
) {
  return `Past this much in a ${window}, ${name}'s paid work waits until someone who manages ${nameInSentence(teamName)}'s experts approves more. Leave empty for the default, or enter 0 to never ask.`;
}

interface FilterArgs {
  experts: TeamExpert[];
  query: string;
  filter: TeamFilter;
}

/** The filters that read schedules, which the list of a team's experts doesn't
 *  carry: they say nothing about those. */
export function isOwnOnlyFilter(filter: TeamFilter) {
  return filter === "scheduled" || filter === "needs-setup";
}

/** As `filterExperts` for your own. */
export function filterTeamExperts({ experts, query, filter }: FilterArgs) {
  if (isOwnOnlyFilter(filter)) return [];
  const needle = query.trim().toLowerCase();
  return experts.filter(
    (expert) =>
      (filter === "all" || expert.paused_at !== null) &&
      `${expert.name} ${expert.role}`.toLowerCase().includes(needle),
  );
}
