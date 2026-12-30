import { FILES_TEAM_PARAM } from "@/app/(platform)/artifacts/useFilesScope";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

// Past this many letters a team's name leaves sentences and buttons.
const MAX_NAME_IN_SENTENCE = 24;

export function isLongTeamName(name: string) {
  return [...name].length > MAX_NAME_IN_SENTENCE;
}

/** The team's name where a sentence or a button says it, or `instead` when
 *  the name is too long to read there. */
export function teamInSentence(name: string, instead = "this team") {
  return isLongTeamName(name) ? instead : name;
}

export const MAX_TEAM_NAME_LENGTH = 100;
export const MAX_TEAM_PURPOSE_LENGTH = 500;
// An Input without a placeholder repeats its label in the empty field.
export const NO_PLACEHOLDER = " ";

/** Why a team can't be called this, or null: another team has the name, or it
 *  is General's. `teamID`: the team being renamed. */
export function teamNameProblem(
  name: string,
  teams: TeamResponse[],
  teamID?: string,
) {
  const typed = name.trim();
  if (typed.toLowerCase() === "general") {
    return "General is the team everyone is in. Pick another name.";
  }
  return teams.some((team) => team.id !== teamID && team.name === typed)
    ? `Another team is called ${typed}.`
    : null;
}

/** "Mar 3", with the year when it is not this year. */
export function formatDay(value: Date | string, now: number) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  const sameYear = date.getFullYear() === new Date(now).getFullYear();
  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    ...(sameYear ? {} : { year: "numeric" }),
  });
}

/** The same at the start of a sentence. */
export function teamAtStart(name: string) {
  return isLongTeamName(name) ? "This team" : name;
}

/** The same at the start of a sentence. */
export function teamAtStart(name: string) {
  return isLongTeamName(name) ? "This team" : name;
}

/** What General is for, until somebody says something else. */
export function generalPurpose(orgName: string) {
  return `The team everyone at ${orgName} is in`;
}

/** General first, then by name. */
export function sortTeams(teams: TeamResponse[]) {
  return [...teams].sort(
    (a, b) =>
      Number(b.is_default) - Number(a.is_default) ||
      a.name.localeCompare(b.name),
  );
}

/** The person's own teams, then every other team the list shows them. */
export function splitTeams(teams: TeamResponse[]) {
  const sorted = sortTeams(teams);
  return {
    own: sorted.filter((team) => team.is_member),
    others: sorted.filter((team) => !team.is_member),
  };
}

/** The server names each team's admins to owners and admins only. */
export function isAdminView(teams: TeamResponse[]) {
  return teams.some((team) => team.admins != null);
}

export function getTotals(teams: TeamResponse[]) {
  // Everyone in a company is in its default team.
  const general = teams.find((team) => team.is_default);
  return {
    teams: teams.length,
    members: general?.member_count ?? 0,
    workflows: teams.reduce((sum, team) => sum + (team.workflow_count ?? 0), 0),
    privateTeams: teams.filter((team) => team.join_policy !== "OPEN").length,
  };
}

export function formatAdmins(team: TeamResponse) {
  const names = (team.admins ?? []).map(
    (admin) => admin.name?.trim() || admin.email,
  );
  return names.length ? names.join(", ") : "No admins";
}

export function formatMembers(team: TeamResponse) {
  if (team.is_default) return "Everyone";
  return String(team.member_count);
}

function countLabel(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** One line for a narrow screen: access, members and workflows. */
export function describeTeam(team: TeamResponse) {
  return [
    team.join_policy === "OPEN" ? "Open" : "Private",
    team.is_default ? "Everyone" : countLabel(team.member_count, "member"),
    team.workflow_count == null
      ? null
      : countLabel(team.workflow_count, "workflow"),
  ]
    .filter(Boolean)
    .join(" · ");
}

export function canJoin(team: TeamResponse) {
  return !team.is_member && team.join_policy === "OPEN";
}

export function getTeamHref(teamId: string) {
  return `/teams/${encodeURIComponent(teamId)}`;
}

/** The Files page, open on the person's files in one team. */
export function getTeamFilesHref(teamId: string) {
  return `/artifacts?${FILES_TEAM_PARAM}=${encodeURIComponent(teamId)}`;
}
