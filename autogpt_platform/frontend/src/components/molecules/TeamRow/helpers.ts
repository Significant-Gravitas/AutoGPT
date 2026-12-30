import type { Team } from "@/services/org-team/store";

export type RowTeam = Pick<
  Team,
  "id" | "name" | "isDefault" | "joinPolicy" | "memberCount"
>;

export function isPrivateTeam(team: Pick<Team, "isDefault" | "joinPolicy">) {
  return !team.isDefault && team.joinPolicy === "PRIVATE";
}

/** A team's size as every list says it, such as "Private · 3 members". The
 *  padlock before it is `TeamRow`'s own. */
export function formatTeamSize(team: RowTeam, organizationName: string) {
  const count = team.memberCount ?? null;
  return [
    team.isDefault && `Everyone at ${organizationName}`,
    isPrivateTeam(team) && "Private",
    count !== null && `${count} ${count === 1 ? "member" : "members"}`,
  ]
    .filter(Boolean)
    .join(" · ");
}
