import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import type { Team } from "@/services/org-team/store";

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
export function whoManages(
  team: Pick<Team, "name">,
  members: TeamMemberResponse[],
) {
  const admins = members
    .filter((member) => member.is_admin)
    .map((member) => member.name?.trim() || member.email);
  if (admins.length === 0) return null;
  const experts = `${nameInSentence(team.name)}'s experts.`;
  if (admins.length === 1) return `${admins[0]} manages ${experts}`;
  return `${listNames(admins.map((name) => name.split(" ")[0]))} manage ${experts}`;
}
