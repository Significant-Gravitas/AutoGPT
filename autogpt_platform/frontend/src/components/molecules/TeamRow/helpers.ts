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

/** A longer name isn't repeated in sentences and buttons. */
const LONGEST_NAME_IN_SENTENCE = 24;

/** The team's name as a sentence says it: "the team" for a long one. */
export function nameInSentence(name: string) {
  return name.length > LONGEST_NAME_IN_SENTENCE ? "the team" : name;
}

/** The same at the start of one. A name keeps the letters its people gave it. */
export function nameFirstInSentence(name: string) {
  return nameInSentence(name) === name ? name : "The team";
}

export function startSentence(text: string) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
