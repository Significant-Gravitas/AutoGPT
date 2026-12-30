import { plural } from "./helpers";
import type { HomeTaskCardView, HomeTasksView } from "./types";

// The heading over Home's sections: the page in one sentence.

export interface HomeTasksHeading {
  title: string;
  line: string;
}

/** What the heading sums up: the open asks, and how many results and tasks
 *  in motion the sections below show. */
export interface HeadingParts {
  decisions: HomeTaskCardView[];
  results: number;
  inMotion: number;
  isSkipped?: (card: HomeTaskCardView) => boolean;
}

/** The page in one sentence: the title names the most urgent part present
 *  (decisions, then results, then work in motion, then repeats), the line
 *  the rest. "You're clear" only when nothing needs the person, nothing is
 *  new and nothing is in motion. */
export function getHeading(
  view: HomeTasksView,
  { decisions, results, inMotion, isSkipped = () => false }: HeadingParts,
): HomeTasksHeading {
  const ready = results > 0 ? countOf(results, "result is", "results are") : "";
  const moving = inMotion > 0 ? countOf(inMotion, "task is", "tasks are") : "";
  if (view.starter?.starters.length && !decisions.length && !results) {
    return { title: "Your team is ready", line: view.starter.intro };
  }
  const rows = view.attentionCount ?? 0;
  if (decisions.length + rows > 0) {
    return {
      title: needsTitle(decisions.length, rows),
      line:
        skippedLine(decisions, rows, isSkipped) ??
        sentence([
          ready && `${ready} ready`,
          moving && `${moving} in motion`,
        ]) ??
        "Nothing else needs you.",
    };
  }
  if (results > 0) {
    return {
      title: capitalize(`${ready} ready`),
      line: moving
        ? `${capitalize(moving)} in motion and nothing needs you.`
        : "Nothing needs you.",
    };
  }
  if (inMotion > 0) {
    return {
      title: capitalize(`${moving} in motion`),
      line: "Nothing needs you yet. It'll show here when something does.",
    };
  }
  return getQuietHeading(view);
}

/** Nothing needs the person, nothing is new, nothing is in motion. */
function getQuietHeading(view: HomeTasksView): HomeTasksHeading {
  const repeats = view.scheduled.length;
  if (repeats > 0) {
    return {
      title: "Nothing needs you",
      line: `${capitalize(countOf(repeats, "task runs on its own", "tasks run on their own"))}.`,
    };
  }
  if (view.idea) {
    return {
      title: "You're clear",
      line: "Nothing needs you and nothing is new. One idea while it's quiet.",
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

/** "One decision is waiting"; with the old Home's rows, which are not all
 *  decisions, "Three things need you". */
function needsTitle(decisions: number, rows: number) {
  if (rows === 0) {
    return capitalize(
      `${countOf(decisions, "decision is", "decisions are")} waiting`,
    );
  }
  return (
    capitalize(countOf(decisions + rows, "thing needs", "things need")) + " you"
  );
}

/** When every waiting card was skipped, where they went. */
function skippedLine(
  decisions: HomeTaskCardView[],
  rows: number,
  isSkipped: (card: HomeTaskCardView) => boolean,
) {
  if (!decisions.length || rows > 0 || !decisions.every(isSkipped)) {
    return null;
  }
  return decisions.length === 1
    ? "You skipped it for now. It waits at the back."
    : "You skipped them for now. They wait at the back.";
}

/** The parts present, joined into one sentence; null with none. */
function sentence(parts: string[]) {
  const present = parts.filter(Boolean);
  if (!present.length) return null;
  return `${capitalize(present.join(" and "))}.`;
}

const COUNT_WORDS = [
  "no",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
];

/** "three tasks are": counts in words from one to ten, digits after. */
export function countOf(count: number, one: string, many: string) {
  const number = COUNT_WORDS[count] ?? String(count);
  return `${number} ${count === 1 ? one : many}`;
}

function capitalize(text: string) {
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}`;
}
