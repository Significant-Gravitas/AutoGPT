import { expertKey, needsAnswer } from "./helpers";
import type { HomeTaskCardView, HomeTeamMemberView } from "./types";

export function getMemberLine(member: HomeTeamMemberView) {
  switch (member.state) {
    case "needs_you":
      return (member.count ?? 1) > 1
        ? `Needs you, ${member.count} things`
        : "Needs you";
    case "new_result":
      return (member.count ?? 1) > 1
        ? `${member.count} new results`
        : "New result";
    case "working":
      return member.line ?? "Working";
    case "scheduled":
      return member.nextRun ? `Next ${member.nextRun}` : "Scheduled";
    default:
      return "Ready";
  }
}

/** The row as the cards still open here say: an answer given on this page
 *  moves its Expert on at once, and a result kept on screen still counts.
 *  Members without counts (no feed behind them) are shown as given. */
export function liveTeam(
  team: HomeTeamMemberView[],
  open: HomeTaskCardView[],
): HomeTeamMemberView[] {
  return team.map((member) => {
    if (!member.counts) return member;
    const key = expertKey(member.expert);
    const mine = open.filter((card) => expertKey(card.expert) === key);
    const needs = mine.filter(needsAnswer).length;
    const results = mine.length - needs;
    const { working, scheduled } = member.counts;
    if (needs) return { ...member, state: "needs_you", count: needs };
    if (results) return { ...member, state: "new_result", count: results };
    if (working) return { ...member, state: "working", count: undefined };
    if (scheduled) return { ...member, state: "scheduled", count: undefined };
    return { ...member, state: "ready", count: undefined };
  });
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

/** Who is working on a task now, by name, as the row shows them. */
export function workingNames(team: HomeTeamMemberView[]) {
  return team
    .filter((member) => member.state === "working")
    .map((member) => member.expert.name);
}

/** Who the cards wait on, each once, in the cards' order. */
export function waitingNames(cards: HomeTaskCardView[]) {
  return [...new Set(cards.map((card) => card.expert.name))];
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
  if (bits.length) return bits.join(", ");
  // Nobody needs you, has a result or works: say who waits and who runs on
  // a schedule, as the cells below do.
  const ready = count("ready");
  const scheduled = count("scheduled");
  if (scheduled && ready) {
    return `${ready} ready for work, ${scheduled} on a schedule`;
  }
  if (scheduled) return `${scheduled} on a schedule`;
  return `${team.length} ready for work`;
}
