import type {
  HomeTaskCardView,
  HomeTaskExpertView,
  HomeTasksView,
} from "./types";
import type { HomeTaskCardPlace } from "./handlerTypes";

export function plural(count: number, one: string, many: string) {
  return `${count} ${count === 1 ? one : many}`;
}

/** "Maximiliana" for "Maximiliana Alexandrova-Featherstonehaugh". */
export function firstName(name: string) {
  return name.trim().split(/\s+/)[0] || name;
}

export function expertKey(expert: HomeTaskExpertView) {
  return expert.id ?? "otto";
}

/** Results are new work to look at; every other kind needs an answer. */
export function needsAnswer(card: HomeTaskCardView) {
  return card.kind !== "result";
}

export function listNames(names: string[]) {
  if (names.length < 2) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

export interface HomeTasksHeading {
  title: string;
  line: string;
}

/** The heading over the cards, worded like the prototype for each moment.
 *  *isSkipped* says which open cards were skipped, so the line never
 *  describes a card that waits at the back. */
export function getHeading(
  view: HomeTasksView,
  open: HomeTaskCardView[],
  isSkipped: (card: HomeTaskCardView) => boolean = () => false,
): HomeTasksHeading {
  const needs = open.filter(needsAnswer);
  const results = open.filter((card) => !needsAnswer(card));
  if (view.starter && view.starter.starters.length > 0 && !open.length) {
    return { title: "Your team is ready", line: view.starter.intro };
  }
  if (needs.length > 0) {
    return {
      title: `${plural(needs.length, "thing needs", "things need")} you`,
      line: getNeedsLine(needs, isSkipped),
    };
  }
  const rows = view.attentionCount ?? 0;
  if (rows > 0) {
    return {
      title: `${plural(rows, "thing needs", "things need")} you`,
      line:
        rows === 1
          ? "It's below, with what it's waiting on."
          : "They're below, each with what it's waiting on.",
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
  const working = view.team.filter((member) => member.state === "working");
  if (working.length > 0) {
    const names = listNames(working.map((member) => member.expert.name));
    const verb = working.length === 1 ? "is" : "are";
    return {
      title: "You're clear",
      line: `${names} ${verb} working. It'll show here when something needs you.`,
    };
  }
  if (view.idea) {
    return {
      title: "You're clear",
      line: "Nothing needs you and nothing is new. One idea while it's quiet.",
    };
  }
  if (view.scheduled.length > 0) {
    const count = view.scheduled.length;
    const runs = plural(count, "always-on task runs", "always-on tasks run");
    return {
      title: "You're clear",
      line: `Nothing needs you. ${runs} on ${count === 1 ? "its" : "their"} own.`,
    };
  }
  if (view.finishedThisWeek > 0) {
    return {
      title: "You're clear",
      line: `Nothing needs you. Your team finished ${plural(view.finishedThisWeek, "task", "tasks")} this week.`,
    };
  }
  return {
    title: "You're clear",
    line: "Nothing needs you. Give the team a task whenever you're ready.",
  };
}

function getNeedsLine(
  needs: HomeTaskCardView[],
  isSkipped: (card: HomeTaskCardView) => boolean,
) {
  const active = needs.filter((card) => !isSkipped(card));
  if (needs.length === 1) {
    return active.length
      ? "Then you're clear."
      : "You skipped it for now. It waits at the back.";
  }
  const approvals = needs.reduce(
    (sum, card) => sum + (card.approvals?.parts.length ?? 1),
    0,
  );
  const prefix =
    approvals > needs.length
      ? `${approvals} approvals in ${needs.length} cards. `
      : "";
  return `${prefix}${getOrderLine(needs, active)}`;
}

/** Why the first card that was not skipped is first. */
function getOrderLine(needs: HomeTaskCardView[], active: HomeTaskCardView[]) {
  const holds = (card: HomeTaskCardView) => (card.holds ?? 0) > 0;
  if (!active.length) return "You skipped them for now. They wait at the back.";
  if (holds(active[0])) return "First is the one holding up the most work.";
  if (needs.some(holds)) return "Skipped ones wait at the back.";
  return "Nothing is blocked, so the oldest is first.";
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

/** Where *card* stands among the *open* cards. */
export function placeOf(
  card: HomeTaskCardView,
  open: HomeTaskCardView[],
): HomeTaskCardPlace {
  const position = open.findIndex((item) => item.id === card.id);
  return { position: Math.max(0, position), total: open.length };
}

export const ANSWERED_ELSEWHERE = "Answered elsewhere";

/** The card that takes this one's place: the one after it, else the first. */
export function nextCardAfter(
  card: HomeTaskCardView,
  open: HomeTaskCardView[],
): HomeTaskCardView | null {
  const index = open.findIndex((item) => item.id === card.id);
  const rest = open.filter((item) => item.id !== card.id);
  return rest[index] ?? rest[0] ?? null;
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

/** "6 tasks finished this week", or over the trial while its receipt
 *  leads. */
export function finishedLabel(
  count: number,
  period: "week" | "trial" = "week",
) {
  const when = period === "trial" ? "during your trial" : "this week";
  return `${plural(count, "task", "tasks")} finished ${when}`;
}
