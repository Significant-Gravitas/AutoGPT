import type { HomeTasksHeading } from "../../helpers";
import type { HomeTaskFact, HomeTrialReceiptView } from "../../types";

// The receipt's words, as the prototype's "Trial ends" moment has them.
// Every number comes from the receipt the server counted.

export const EMPTY_WEEK_LINE =
  "One task shows you what the team is for. If it isn't for you, you can cancel and keep access until the trial ends.";

/** Nothing finished and nothing repeats: the receipt offers a task instead. */
export function isEmptyWeek(receipt: HomeTrialReceiptView) {
  return receipt.finished === 0 && receipt.scheduled === 0;
}

export function getReceiptHeading(
  receipt: HomeTrialReceiptView,
): HomeTasksHeading {
  const title = `Your trial ends ${receipt.endsDay}`;
  if (isEmptyWeek(receipt)) {
    const when = receipt.period === "week" ? "this week" : "during the trial";
    return {
      title,
      line: `Nothing finished ${when}. One task now would show you what the team is for.`,
    };
  }
  return {
    title,
    line: `Before the card is charged, here is what the ${receipt.period} added up to.`,
  };
}

export function getReceiptTitle(receipt: HomeTrialReceiptView) {
  if (isEmptyWeek(receipt)) {
    return receipt.started > 0
      ? "The team hasn't finished a task yet"
      : "The team hasn't had a real task yet";
  }
  return receipt.period === "week"
    ? "Your first week with the team"
    : "Your trial with the team";
}

/** "Trial ends tomorrow. Pro at $19 a month starts then"; a trial that
 *  ends later today says when. */
export function getEndsLine(receipt: HomeTrialReceiptView) {
  const when =
    receipt.endsDay === "today" ? `today at ${receipt.endsTime}` : "tomorrow";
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

export function getKeptConfirmation(receipt: HomeTrialReceiptView) {
  return `Nothing else to do. Your plan starts ${receipt.endsDay}.`;
}
