import type { HomeTasksHeading } from "../../heading";
import { firstName, listNames, plural } from "../../helpers";
import type { HomeTaskFact, HomeTrialReceiptView } from "../../types";

// The receipt's words, as the prototype's "Trial ends" moment has them.
// Every number comes from the receipt the server counted.

/** How many rows of each list the card shows; "See all" opens the rest. */
export const CARD_ROWS = 8;

export const EMPTY_WEEK_LINE =
  "One task shows you what the team is for. If it isn't for you, you can cancel and keep access until the trial ends.";

export const UNDER_WAY_LINE =
  "If the team isn't for you, you can cancel and keep access until the trial ends.";

/** What is going on behind the receipt. */
export interface ReceiptSurroundings {
  /** Cards behind it that wait on an answer. */
  waiting: number;
  /** Who those cards wait on, by name, each once. */
  waitingOn: string[];
  /** Who is working on a task now, by name. */
  working: string[];
}

/** Nothing finished and nothing repeats: the receipt offers a task instead.
 *  A trial whose only work runs on a schedule did run, so it gets the
 *  receipt (see docs/engineering/tasks-and-home.md). */
export function isEmptyWeek(receipt: HomeTrialReceiptView) {
  return receipt.finished === 0 && receipt.scheduled === 0;
}

/** "tomorrow", "today", or "on Mon, Mar 9" when a clock change puts the
 *  end two dates out. */
export function endsWhen(receipt: HomeTrialReceiptView) {
  return receipt.endsDay ?? `on ${receipt.endsDate}`;
}

export function getReceiptHeading(
  receipt: HomeTrialReceiptView,
  { waiting, waitingOn, working }: ReceiptSurroundings,
): HomeTasksHeading {
  const title = `Your trial ends ${endsWhen(receipt)}`;
  if (!isEmptyWeek(receipt)) {
    const after = waiting
      ? ` ${plural(waiting, "thing needs", "things need")} you after this.`
      : "";
    return {
      title,
      line: `Before the card is charged, here is what the ${receipt.period} added up to.${after}`,
    };
  }
  // A task waits on the person: that is the thing to do, not a new one.
  if (waiting > 0) {
    return { title, line: getWaitingLine(waiting, waitingOn) };
  }
  if (working.length === 1) {
    return {
      title,
      line: `${working[0]} is on a task now. You'll see it here when it's done.`,
    };
  }
  if (working.length > 1) {
    return {
      title,
      line: `${listNames(working)} are on tasks now. You'll see them here when they're done.`,
    };
  }
  return {
    title,
    line: "Nothing finished during your trial. One task now would show you what the team is for.",
  };
}

/** "Max needs you before a task can finish."; with more waiting, everyone
 *  it waits on and how many things. */
function getWaitingLine(waiting: number, names: string[]) {
  const who = names.length ? listNames(names) : "Your team";
  if (waiting === 1) return `${who} needs you before a task can finish.`;
  const verb = names.length > 1 ? "need" : "needs";
  return `${who} ${verb} you on ${waiting} things before the work can finish.`;
}

export function getReceiptTitle(receipt: HomeTrialReceiptView) {
  if (isEmptyWeek(receipt)) {
    return receipt.hasHadTask
      ? "The team hasn't finished a task during your trial"
      : "The team hasn't had a real task yet";
  }
  return receipt.period === "week"
    ? "Your first week with the team"
    : "Your trial with the team";
}

/** "Trial ends tomorrow. Pro at $19 a month starts then"; a trial that
 *  ends later today says when, and one two dates out names the date. */
export function getEndsLine(receipt: HomeTrialReceiptView) {
  const when =
    receipt.endsDay === "tomorrow"
      ? "tomorrow"
      : `${receipt.endsDay ?? receipt.endsDate} at ${receipt.endsTime}`;
  return `Trial ends ${when}. ${receipt.plan} starts then`;
}

/** Only what the task records count truthfully: what finished, what
 *  repeats. Decisions and connected apps are left out (see the server's
 *  receipt.py). */
export function getReceiptFacts(receipt: HomeTrialReceiptView): HomeTaskFact[] {
  return [
    { label: "Tasks finished", value: String(receipt.finished) },
    { label: "Now running on a schedule", value: String(receipt.scheduled) },
  ];
}

/** Said once the person keeps their team. With a card still waiting, there
 *  is something else to do. */
export function getKeptConfirmation(
  receipt: HomeTrialReceiptView,
  hasWaiting: boolean,
) {
  const starts = `Your plan starts ${endsWhen(receipt)}.`;
  return hasWaiting ? starts : `Nothing else to do. ${starts}`;
}

/** The newest finished, in the order they finished, as a ledger reads. */
export function getCardFinished(receipt: HomeTrialReceiptView) {
  return receipt.finishedTasks.slice(0, CARD_ROWS).reverse();
}

/** The first set up, each with how often it runs; the next run is the
 *  sheet's. */
export function getCardScheduled(receipt: HomeTrialReceiptView) {
  return receipt.scheduledTasks
    .slice(0, CARD_ROWS)
    .map((row) => ({ ...row, when: undefined }));
}

/** "See all 25 finished tasks"; past what the server sent, how many the
 *  sheet holds. Null while the card shows every row there is. */
export function getSeeAllLabel(
  counted: number,
  sent: number,
  noun: [one: string, many: string],
  part: "newest" | "first",
) {
  if (sent <= CARD_ROWS) return null;
  return sent >= counted
    ? `See all ${plural(counted, ...noun)}`
    : `See the ${part} ${plural(sent, ...noun)}`;
}

export const FINISHED_NOUN: [string, string] = [
  "finished task",
  "finished tasks",
];
export const ALWAYS_ON_NOUN: [string, string] = [
  "always-on task",
  "always-on tasks",
];

/** "Give Max this task" for the receipt's starter. */
export function giveTaskButton(name: string) {
  return namedButton(name, (who) => `Give ${who} this task`);
}

/** "Tell Otto what to work on" when there is no starter to offer. */
export function tellWhatToWorkOnButton(name: string) {
  return namedButton(name, (who) => `Tell ${who} what to work on`);
}

/** A button's words name the Expert by first name, so a long name still
 *  leaves room for what happens; its accessible name starts with those
 *  words and then says the name whole. */
function namedButton(name: string, words: (who: string) => string) {
  const whole = name.trim().replace(/\s+/g, " ");
  const label = words(firstName(whole));
  return {
    label,
    ariaLabel: whole === firstName(whole) ? undefined : `${label}, ${whole}`,
  };
}
