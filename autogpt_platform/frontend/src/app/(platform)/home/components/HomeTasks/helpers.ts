import type {
  HomeTaskCardView,
  HomeTaskExpertView,
  HomeTasksView,
  HomeTeamMemberView,
} from "./types";

export function plural(count: number, one: string, many: string) {
  return `${count} ${count === 1 ? one : many}`;
}

export function expertKey(expert: HomeTaskExpertView) {
  return expert.id ?? "otto";
}

/** Results are new work to look at; every other kind needs an answer. */
export function needsAnswer(card: HomeTaskCardView) {
  return card.kind !== "result";
}

function listNames(names: string[]) {
  if (names.length < 2) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

export interface HomeTasksHeading {
  title: string;
  line: string;
}

/** The heading over the cards, worded like the prototype for each moment. */
export function getHeading(
  view: HomeTasksView,
  open: HomeTaskCardView[],
): HomeTasksHeading {
  const needs = open.filter(needsAnswer);
  const results = open.filter((card) => !needsAnswer(card));
  if (view.starter && view.starter.starters.length > 0 && !open.length) {
    return { title: "Your team is ready", line: view.starter.intro };
  }
  if (needs.length > 0) {
    return {
      title: `${plural(needs.length, "thing needs", "things need")} you`,
      line: getNeedsLine(needs),
    };
  }
  if (results.length > 0) {
    const ready = plural(results.length, "new result is", "new results are");
    const them = results.length === 1 ? "it" : "them";
    return {
      title: "You're clear",
      line: `Nothing needs you. ${ready} ready when you want ${them}.`,
    };
  }
  if (view.idea) {
    return {
      title: "You're clear",
      line: "Nothing needs you and nothing is new. One idea while it's quiet.",
    };
  }
  const working = view.team.filter((member) => member.state === "working");
  if (working.length > 0) {
    const names = listNames(working.map((member) => member.expert.name));
    const verb = working.length === 1 ? "is" : "are";
    return {
      title: "You're clear",
      line: `${names} ${verb} working. You'll get a message when something needs you.`,
    };
  }
  return {
    title: "You're clear",
    line: "Nothing needs you. Give the team a task whenever you're ready.",
  };
}

function getNeedsLine(needs: HomeTaskCardView[]) {
  if (needs.length === 1) return "Then you're clear.";
  const approvals = needs.reduce(
    (sum, card) => sum + (card.approvals?.parts.length ?? 1),
    0,
  );
  const prefix =
    approvals > needs.length
      ? `${approvals} approvals in ${needs.length} cards. `
      : "";
  const order =
    (needs[0].holds ?? 0) > 0
      ? "First is the one holding up the most work."
      : "Nothing is blocked, so the oldest is first.";
  return `${prefix}${order}`;
}

export function getMemberLine(member: HomeTeamMemberView) {
  switch (member.state) {
    case "needs_you":
      return (member.count ?? 1) > 1
        ? `Needs you, ${member.count} things`
        : "Needs you";
    case "new_result":
      return "New result";
    case "working":
      return member.line ?? "Working";
    case "scheduled":
      return member.nextRun ? `Next ${member.nextRun}` : "Scheduled";
    default:
      return "Ready";
  }
}

const STATE_RANK: Record<HomeTeamMemberView["state"], number> = {
  needs_you: 0,
  new_result: 1,
  working: 2,
  scheduled: 3,
  ready: 3,
};

/** Who needs you first, then new results, then who is working. */
export function sortTeam(team: HomeTeamMemberView[]) {
  return team
    .map((member, index) => ({ member, index }))
    .sort(
      (a, b) =>
        STATE_RANK[a.member.state] - STATE_RANK[b.member.state] ||
        a.index - b.index,
    )
    .map(({ member }) => member);
}

export function getTeamSummary(team: HomeTeamMemberView[]) {
  const count = (state: HomeTeamMemberView["state"]) =>
    team.filter((member) => member.state === state).length;
  const needs = count("needs_you");
  const results = count("new_result");
  const working = count("working");
  const bits: string[] = [];
  if (needs) bits.push(`${needs} ${needs === 1 ? "needs" : "need"} you`);
  if (results) bits.push(`${results} with a new result`);
  if (working) bits.push(`${working} working`);
  if (!bits.length) bits.push(`${team.length} ready for work`);
  return bits.join(", ");
}

/** Cards still waiting, in feed order, with skipped ones at the back. */
export function getOpenCards(
  cards: HomeTaskCardView[],
  answered: Record<string, string>,
  skipped: string[],
) {
  const isSkipped = (card: HomeTaskCardView) =>
    card.skipped || skipped.includes(card.id);
  const waiting = cards.filter((card) => !card.answered && !answered[card.id]);
  return [
    ...waiting.filter((card) => !isSkipped(card)),
    ...waiting.filter(isSkipped),
  ];
}

export function getDoneCount(
  cards: HomeTaskCardView[],
  answered: Record<string, string>,
) {
  const ids = new Set(Object.keys(answered));
  cards.forEach((card) => card.answered && ids.add(card.id));
  return ids.size;
}

export const VISIBLE_STEPS = 3;

export function finishedLabel(count: number) {
  return `${plural(count, "task", "tasks")} finished this week`;
}
