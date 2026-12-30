import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";

export type ExpertTaskStatus =
  | "working"
  | "needs_you"
  | "scheduled"
  | "done"
  | "stuck"
  | "cancelled";

export type ExpertTaskStepState = "todo" | "doing" | "done" | "failed";

export interface ExpertTaskStep {
  name: string;
  state: ExpertTaskStepState;
}

/** The Expert who has the task. Where a person is optional, `null` is Otto. */
export interface ExpertTaskPerson {
  id: string;
  name: string;
  role: string;
  avatarUrl: string | null;
  color?: string | null;
}

export interface ExpertTaskFile {
  id: string;
  name: string;
}

/** The most points a result lists, as the server keeps them. */
export const MAX_RESULT_POINTS = 3;

export interface ExpertTaskResult {
  /** The sentence the result leads with, the same as Home's result card:
   *  what the Expert found, else its result line, else "I finished “…”."
   *  (the task view's `result_lead`); empty with none. */
  lead: string;
  /** Up to three short points on what was found. */
  points?: string[];
  files?: ExpertTaskFile[];
}

/** What came of the customer's answer: a ready line or the counts. */
export interface ExpertTaskDecision {
  summary?: string | null;
  /** The past form of what the answered actions did: "sent", "created". */
  verb?: string;
  sent?: number;
  notSent?: number;
  failed?: number;
  unconfirmed?: number;
}

export interface ExpertTaskNextStep {
  /** The Expert's own words, e.g. "Want me to write a first email to these 20?" */
  ask: string;
  /** Says what will happen, e.g. "Yes, write it". */
  button: string;
  state?: "offered" | "accepted" | "declined";
}

export type ExpertTaskCancelReason = "untracked" | "reassigned" | "cancelled";

/** Where a task went when it was given to someone else. */
export interface ExpertTaskMove {
  name: string;
  /** Their chat, where the task runs now. */
  chatHref: string;
}

const OTTO_ROLE = "Head of AI";
const LONG_STEP_LIST = 12;
const STEP_WINDOW = 8;

export function personName(person: ExpertTaskPerson | null) {
  return person?.name || AUTOPILOT_NAME;
}

export function ownerLine(person: ExpertTaskPerson | null) {
  const role = person ? person.role : OTTO_ROLE;
  return role ? `${personName(person)}, ${role}` : personName(person);
}

const STATUS_LABELS: Record<Exclude<ExpertTaskStatus, "cancelled">, string> = {
  working: "Working",
  needs_you: "Needs you",
  scheduled: "Scheduled",
  done: "Done",
  stuck: "Stuck",
};

export function statusLabel(
  status: ExpertTaskStatus,
  cancelReason: ExpertTaskCancelReason = "cancelled",
) {
  if (status !== "cancelled") return STATUS_LABELS[status];
  if (cancelReason === "untracked") return "Stopped tracking";
  if (cancelReason === "reassigned") return "Given to someone else";
  return "Cancelled";
}

/** The grey word beside a task's status dot: a closed task, whatever
 *  closed it, has stopped; its notice says why. */
export function statusWord(status: ExpertTaskStatus) {
  return status === "cancelled" ? "Stopped" : statusLabel(status);
}

/** "Given to Sam" once it is known who has it now. */
export function cancelledLabel(
  reason: ExpertTaskCancelReason,
  movedTo?: ExpertTaskMove | null,
) {
  if (reason === "reassigned" && movedTo) return `Given to ${movedTo.name}`;
  return statusLabel("cancelled", reason);
}

/** What a screen reader hears, and hears again when it changes. */
export function statusText(
  status: ExpertTaskStatus,
  cancelReason?: ExpertTaskCancelReason,
  movedTo?: ExpertTaskMove | null,
) {
  const label =
    status === "cancelled"
      ? cancelledLabel(cancelReason ?? "cancelled", movedTo)
      : statusLabel(status, cancelReason);
  return `Status: ${label}`;
}

export function isOpenStatus(status: ExpertTaskStatus) {
  return status !== "done" && status !== "cancelled";
}

export function countDone(steps: ExpertTaskStep[]) {
  return steps.filter((step) => step.state === "done").length;
}

/** "2 of 3 done": the count the card and the chip above the message box
 *  both show. */
export function stepsDone(steps: ExpertTaskStep[]) {
  return `${countDone(steps)} of ${steps.length} done`;
}

export function stepsSummary(
  person: ExpertTaskPerson | null,
  steps: ExpertTaskStep[],
) {
  const name = personName(person);
  // A long name would push the list's chevron onto a line of its own.
  const whose =
    name.length > LONG_NAME_CHARS ? "To-do list" : `${name}'s to-do list`;
  return `${whose}: ${stepsDone(steps)}`;
}

const LONG_NAME_CHARS = 20;

export function isLongStepList(stepCount: number) {
  return stepCount > LONG_STEP_LIST;
}

export function opensStepsByDefault(
  status: ExpertTaskStatus,
  stepCount: number,
) {
  return status === "working" && !isLongStepList(stepCount);
}

function focusIndex(steps: ExpertTaskStep[]) {
  const doing = steps.findIndex((step) => step.state === "doing");
  if (doing >= 0) return doing;
  const failed = steps.findIndex((step) => step.state === "failed");
  if (failed >= 0) return failed;
  const todo = steps.findIndex((step) => step.state === "todo");
  return todo >= 0 ? todo : steps.length - 1;
}

/** A long list shows a window around the step being worked on. */
export function stepWindow(steps: ExpertTaskStep[], showAll: boolean) {
  const all = steps.map((step, index) => ({ step, index }));
  if (showAll || !isLongStepList(steps.length)) {
    return { visible: all, hiddenBefore: 0, hiddenAfter: 0 };
  }
  const start = Math.max(
    0,
    Math.min(focusIndex(steps) - 2, steps.length - STEP_WINDOW),
  );
  const end = start + STEP_WINDOW;
  return {
    visible: all.slice(start, end),
    hiddenBefore: start,
    hiddenAfter: steps.length - end,
  };
}

function countLine(decision: ExpertTaskDecision) {
  const verb = decision.verb || "sent";
  const parts: string[] = [];
  if (decision.sent) parts.push(`${decision.sent} ${verb}`);
  if (decision.notSent) parts.push(`${decision.notSent} not ${verb}`);
  if (decision.failed) parts.push(`${decision.failed} failed`);
  return parts.length ? `${parts.join(", ")}.` : "";
}

/** "8 sent, 2 not sent." and "Can't confirm 1. Please check." */
export function decisionLines(decision: ExpertTaskDecision) {
  const main = decision.summary?.trim() || countLine(decision);
  const check = decision.unconfirmed
    ? `Can't confirm ${decision.unconfirmed}. Please check.`
    : "";
  return { main, check };
}

export function showsNextStep(
  status: ExpertTaskStatus,
  nextStep: ExpertTaskNextStep | null | undefined,
): nextStep is ExpertTaskNextStep {
  if (status !== "done" || !nextStep) return false;
  return (nextStep.state ?? "offered") === "offered";
}

export function hasTaskActions(
  teammates: ExpertTaskPerson[],
  onReassign?: (expertId: string) => void,
  onStopTracking?: () => void,
) {
  return Boolean((onReassign && teammates.length > 0) || onStopTracking);
}
