import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import type { ApprovalItem } from "./helpers";
import { approveAllLabel } from "./helpers";

// The actions a held call can name, read from the call itself, never
// guessed from free text: an action not here keeps "Approve".
const VERBS = new Set([
  "send",
  "post",
  "publish",
  "reply",
  "refund",
  "delete",
  "create",
  "edit",
  "update",
  "schedule",
  "move",
  "share",
  "invite",
  "upload",
  "book",
  "cancel",
  "run",
  "start",
  "pause",
  "resume",
]);

/** The action a card's call takes, as a verb: "send" for "Send email". A
 *  block names its action in its own name ("Gmail Send"). */
export function actionVerb(item: ApprovalItem): string | null {
  const sources =
    item.subject.kind === "block"
      ? [item.subject.name, item.headline.ask]
      : [item.headline.ask];
  for (const source of sources) {
    const word = source
      .split(/\s+/)
      .map((part) => part.toLowerCase())
      .find((part) => VERBS.has(part));
    if (word) return word;
  }
  return null;
}

/** The verb every card shares, or null when they differ. */
export function sharedVerb(items: ApprovalItem[]) {
  const verbs = new Set(items.map(actionVerb));
  return verbs.size === 1 ? [...verbs][0] : null;
}

function capital(verb: string) {
  return verb.charAt(0).toUpperCase() + verb.slice(1);
}

/** "Send it" for a card whose action is known, else "Approve". */
export function approveOneLabel(verb: string | null) {
  return verb ? `${capital(verb)} it` : "Approve";
}

export function rejectOneLabel(verb: string | null) {
  return verb ? `Don't ${verb} it` : "Reject";
}

/** "Send all 3", "Send both", else dev's "Approve all 3", which also says
 *  when the yes covers the whole chat. */
export function approveManyLabel(items: ApprovalItem[], verb: string | null) {
  if (!verb || items[0]?.approveCoversChat) return approveAllLabel(items);
  return items.length === 2
    ? `${capital(verb)} both`
    : `${capital(verb)} all ${items.length}`;
}

/** "Don't send any", else "Reject all 3" (and "Reject all" to confirm). */
export function rejectManyLabels(count: number, verb: string | null) {
  if (verb)
    return { label: `Don't ${verb} any`, confirmLabel: `Don't ${verb} any` };
  return { label: `Reject all ${count}`, confirmLabel: "Reject all" };
}

/** How a queue reads: the chat's own says "Waiting for you", Otto asks and
 *  its buttons say Approve; inside a task card it takes the card's name,
 *  its Expert asks, and its buttons name the action. */
export function queueWords(
  forTask: { label: string; asker: string } | null,
  pending: ApprovalItem[],
) {
  return {
    label: forTask?.label ?? "Waiting for you",
    asker: forTask?.asker ?? AUTOPILOT_NAME,
    verbOf: (item: ApprovalItem) => (forTask ? actionVerb(item) : null),
    allVerb: forTask ? sharedVerb(pending) : null,
  };
}
