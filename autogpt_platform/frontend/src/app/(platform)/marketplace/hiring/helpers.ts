import {
  nameInSentence,
  startSentence,
} from "@/components/molecules/TeamRow/helpers";
import { paywallDetail } from "@/components/contextual/PaywallToast/paywall-detail";
import { OWN_LIMIT_SENTENCE } from "@/services/experts/expert-limit";
import { listNames } from "@/services/experts/team-managers";
import type { Team } from "@/services/org-team/store";
import type { HireTargets } from "./useHireFor";

/** The green mark: "Yours", "Platform's", "Yours and Platform's". */
export function describeOwners(teams: Team[], isYours: boolean) {
  const [team] = teams;
  const owners =
    teams.length > 1
      ? `${teams.length} teams'`
      : team
        ? `${team.name}'s`
        : null;
  return [isYours ? "Yours" : null, owners].filter(Boolean).join(" and ");
}

/** "Hire", "Hire for Platform", "Hire for you and 2 teams". */
export function hireLabel({ isYou, teams }: HireTargets) {
  if (teams.length === 0) return "Hire";
  const name = teams[0].team.name;
  const who =
    teams.length > 1
      ? `${teams.length} teams`
      : nameInSentence(name) === name
        ? name
        : "this team";
  return isYou ? `Hire for you and ${who}` : `Hire for ${who}`;
}

/** Who a sentence about several is about. A long name is said in full there:
 *  "the team" wouldn't say which one. */
export function nameHired({ isYou, teams }: HireTargets) {
  if (!isYou && teams.length === 1) return nameInSentence(teams[0].team.name);
  return listNames([
    ...(isYou ? ["you"] : []),
    ...teams.map(({ team }) => team.name),
  ]);
}

function countTeams(teams: HireTargets["teams"]) {
  return teams.length === 1 ? teams[0].team.name : `${teams.length} teams`;
}

/** Who will have the expert, and whose connections it uses. */
export function describeHire(expertName: string, targets: HireTargets) {
  const { isYou, teams } = targets;
  if (isYou && teams.length > 0) {
    const [{ team }] = teams;
    const theirs =
      teams.length === 1
        ? `${team.name}'s with the team's`
        : "each team's with its own";
    return `You and ${countTeams(teams)} each get your own ${expertName}: yours with your connections, ${theirs}. Each has its own weekly limit.`;
  }
  if (isYou) {
    return `Only you can use ${expertName}. ${expertName} uses your connections.`;
  }
  if (teams.length > 2) {
    return `Each team gets its own ${expertName}, with its own connections and weekly limit.`;
  }
  if (teams.length === 2) {
    return `${nameHired(targets)} each get their own ${expertName}, with their own connections and weekly limit.`;
  }
  return teams.length === 1 ? describeOneTeam(expertName, teams[0]) : null;
}

/** Why nothing is hired: teams it is for couldn't be asked. Then comes "Try
 *  again, or take it off." */
export function describeFailed(failed: HireTargets["teams"]) {
  const names = failed.map(({ team }) => team.name);
  const [name] = names;
  const who =
    names.length > 2
      ? `${names.length} of these teams`
      : names.length === 2
        ? listNames(names)
        : nameInSentence(name) === name
          ? name
          : "this team";
  return `We couldn't check whether you can hire for ${who}.`;
}

function describeOneTeam(
  expertName: string,
  { team, canChat }: HireTargets["teams"][number],
) {
  const name = nameInSentence(team.name);
  const count = team.memberCount ?? 0;
  const everyone =
    count > 1 ? `All ${count} members of ${name}` : `Everyone in ${name}`;
  const uses = `${expertName} uses ${name}'s connections.`;
  return canChat
    ? `${everyone} can use ${expertName}. ${uses}`
    : `${everyone} will see ${expertName}. Chat with a team's expert is not ready yet. ${uses}`;
}

export type HireStatus =
  | "joined"
  | "unfinished"
  | "failed"
  | "full"
  /** The plan refuses it, now and each time. */
  | "planless";

export interface HireOutcome {
  /** The part of the hire this is about: the person, or one team. */
  targets: HireTargets;
  status: HireStatus;
  /** Workflows that didn't install. */
  failures: string[];
  /** How many experts it can have, for one that is full. */
  limit?: number | null;
  /** What refused it, if it was. */
  error?: unknown;
}

function pickTargets(outcomes: HireOutcome[], statuses: HireStatus[]) {
  const some = outcomes.filter(({ status }) => statuses.includes(status));
  return {
    isYou: some.some(({ targets }) => targets.isYou),
    teams: some.flatMap(({ targets }) => targets.teams),
  };
}

function isAnyone({ isYou, teams }: HireTargets) {
  return isYou || teams.length > 0;
}

function describeJoined(expertName: string, joined: HireTargets) {
  if (!joined.isYou) return `${expertName} joined ${nameHired(joined)}`;
  if (joined.teams.length === 0) return `${expertName} joined as your expert`;
  return `You and ${countTeams(joined.teams)} each have your own ${expertName} now`;
}

function listFailures(outcomes: HireOutcome[]) {
  return [...new Set(outcomes.flatMap(({ failures }) => failures))].join(", ");
}

/** What to say after a hire that includes a team, and who to try again for. */
export function describeOutcome(expertName: string, outcomes: HireOutcome[]) {
  const joined = pickTargets(outcomes, ["joined", "unfinished"]);
  const failed = pickTargets(outcomes, ["failed", "planless"]);
  const full = pickTargets(outcomes, ["full"]);
  const unfinished = pickTargets(outcomes, ["unfinished"]);
  const names = isAnyone(joined) ? describeJoined(expertName, joined) : "";

  if (isAnyone(failed) || isAnyone(full)) {
    const [first] = full.teams;
    const isOnlyFull =
      full.teams.length === 1 && !full.isYou && !isAnyone(failed);
    const limit = outcomes.find(
      ({ targets }) => first && targets.teams.includes(first),
    )?.limit;
    const fullName = first ? nameInSentence(first.team.name) : "";
    const refused = {
      isYou: failed.isYou || full.isYou,
      teams: [...failed.teams, ...full.teams],
    };
    const again = pickTargets(outcomes, ["failed", "unfinished"]);
    const details = [
      paywallDetail(
        outcomes.find(({ status }) => status === "planless")?.error,
      ),
      full.isYou && OWN_LIMIT_SENTENCE,
      first && limit && `A team can have ${limit} experts at work.`,
      first && `Fire one of ${fullName}'s on the Experts page first.`,
      isAnyone(unfinished) &&
        `Some workflows didn't install: ${listFailures(outcomes)}.`,
    ].filter(Boolean);
    const problem = isOnlyFull
      ? `${startSentence(fullName)} can't add another expert yet`
      : `Hiring for ${nameHired(refused)} didn't work.`;
    return {
      title: names ? `${names}. ${problem}` : problem,
      detail: details.join(" ") || undefined,
      isGood: false,
      retry: isAnyone(again) ? again : null,
    };
  }
  if (isAnyone(unfinished)) {
    return {
      title: `${names}, but some workflows didn't install`,
      detail: listFailures(outcomes),
      isGood: false,
      retry: unfinished,
    };
  }
  return {
    title: joined.isYou ? `${names}.` : names,
    detail: joined.teams.some(({ canChat }) => !canChat)
      ? "Chat with a team's expert is not ready yet."
      : undefined,
    isGood: true,
    retry: null,
  };
}
