import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import type { Team } from "@/services/org-team/store";
import type { TeamFilter } from "../../helpers";

/** "Maria and Jules", "Maria, Jules and Zara", "Maria, Jules and 3 others". */
export function listNames(names: string[]) {
  const [first, second, ...rest] = names;
  if (!first) return "";
  if (!second) return first;
  if (rest.length === 0) return `${first} and ${second}`;
  const last = rest.length === 1 ? rest[0] : `${rest.length} others`;
  return `${first}, ${second} and ${last}`;
}

/** Who to ask about a team's experts, or null when it isn't known. */
export function whoManages(team: Team, members: TeamMemberResponse[]) {
  const admins = members
    .filter((member) => member.is_admin)
    .map((member) => member.name?.trim() || member.email);
  if (admins.length === 0) return null;
  const experts = `${nameInSentence(team.name)}'s experts.`;
  if (admins.length === 1) return `${admins[0]} manages ${experts}`;
  return `${listNames(admins.map((name) => name.split(" ")[0]))} manage ${experts}`;
}

/** Whose spending a limit counts. */
export function describeShare(team: Pick<Team, "name" | "memberCount">) {
  const name = nameInSentence(team.name);
  const count = team.memberCount ?? 0;
  return count > 1
    ? `All ${count} members of ${name} share this limit.`
    : `Everyone in ${name} shares this limit.`;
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
