import { FILES_TEAM_PARAM } from "@/app/(platform)/artifacts/useFilesScope";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { isPrivateTeam } from "@/components/molecules/TeamRow/helpers";

import { firstName, joinNames } from "./people";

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

export function isPrivate(team: TeamResponse) {
  return isPrivateTeam({
    isDefault: team.is_default,
    joinPolicy: team.join_policy,
  });
}

/** The list's three groups. `joined`: the teams joined on this visit, which
 *  stay where they are until the page opens again. */
export function groupTeams(teams: TeamResponse[], joined: string[]) {
  const sorted = sortTeams(teams);
  const isElsewhere = (team: TeamResponse) =>
    !team.is_member || joined.includes(team.id);
  return {
    own: sorted.filter((team) => !isElsewhere(team)),
    open: sorted.filter((team) => isElsewhere(team) && !isPrivate(team)),
    privateOnes: sorted.filter((team) => isElsewhere(team) && isPrivate(team)),
  };
}

/** The teams whose name, or what they are for, holds what was typed. */
export function matchTeams(
  teams: TeamResponse[],
  query: string,
  orgName: string,
) {
  const typed = query.trim().toLowerCase();
  if (!typed) return teams;
  return teams.filter((team) => {
    const purpose =
      team.description?.trim() || (team.is_default && generalPurpose(orgName));
    return `${team.name} ${purpose || ""}`.toLowerCase().includes(typed);
  });
}

export function countLabel(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

export function formatSize(team: TeamResponse) {
  return team.is_default ? "Everyone" : countLabel(team.member_count, "member");
}

export function formatWorkflows(team: TeamResponse) {
  return team.workflow_count == null
    ? ""
    : countLabel(team.workflow_count, "workflow");
}

/** What a team in the list is for, or why the reader can't be told. */
export function describeRow(team: TeamResponse, orgName: string) {
  if (!team.is_member && isPrivate(team)) {
    return "You're not in it. You can add people and change it.";
  }
  const purpose = team.description?.trim();
  return purpose || (team.is_default ? generalPurpose(orgName) : "");
}

/** Who can start a team, by first name: "Nicholas, Elena or Jonas", and no
 *  more than four of them. */
export function whoCanStart(members: OrgMemberResponse[]) {
  const names = members
    .filter((member) => member.is_owner || member.is_admin)
    .sort((a, b) => Number(b.is_owner) - Number(a.is_owner))
    .map(firstName);
  return joinNames(
    names.length > 4 ? [...names.slice(0, 3), "another admin"] : names,
    "or",
  );
}

export function getTeamHref(teamId: string) {
  return `/teams/${encodeURIComponent(teamId)}`;
}

/** The Files page, open on the person's files in one team. */
export function getTeamFilesHref(teamId: string) {
  return `/artifacts?${FILES_TEAM_PARAM}=${encodeURIComponent(teamId)}`;
}
