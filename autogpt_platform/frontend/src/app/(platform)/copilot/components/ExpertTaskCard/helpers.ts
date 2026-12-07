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

export interface ExpertTaskResult {
  /** The result line; empty when it would only say "Finished" and name the
   *  files the rows below already show. */
  summary: string;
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

export const TRACK_STAGES = ["Asked", "Working", "Your call", "Done"] as const;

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

export function trackIndex(status: ExpertTaskStatus): number | null {
  if (status === "working") return 1;
  if (status === "needs_you") return 2;
  if (status === "done") return 3;
  return null;
}

export function statusLabel(
  status: ExpertTaskStatus,
  cancelReason: ExpertTaskCancelReason = "cancelled",
) {
  const index = trackIndex(status);
  if (index !== null) return TRACK_STAGES[index];
  if (status === "stuck") return "Stuck";
  if (status === "scheduled") return "Scheduled";
  if (cancelReason === "untracked") return "Stopped tracking";
  if (cancelReason === "reassigned") return "Given to someone else";
  return "Cancelled";
}

/** "Given to Sam" once it is known who has it now. */
export function cancelledLabel(
  reason: ExpertTaskCancelReason,
  movedTo?: ExpertTaskMove | null,
) {
  if (reason === "reassigned" && movedTo) return `Given to ${movedTo.name}`;
  return statusLabel("cancelled", reason);
}

export function statusText(
  status: ExpertTaskStatus,
  cancelReason?: ExpertTaskCancelReason,
  movedTo?: ExpertTaskMove | null,
) {
  const index = trackIndex(status);
  const label =
    status === "cancelled"
      ? cancelledLabel(cancelReason ?? "cancelled", movedTo)
      : statusLabel(status, cancelReason);
  if (index === null) return `Status: ${label}`;
  return `Status: ${label}, stage ${index + 1} of ${TRACK_STAGES.length}`;
}

export function isOpenStatus(status: ExpertTaskStatus) {
  return status !== "done" && status !== "cancelled";
}

export function countDone(steps: ExpertTaskStep[]) {
  return steps.filter((step) => step.state === "done").length;
}

export function stepsSummary(
  person: ExpertTaskPerson | null,
  steps: ExpertTaskStep[],
) {
  const name = personName(person);
  // A long name would push the list's chevron onto a line of its own.
  const whose =
    name.length > LONG_NAME_CHARS ? "To-do list" : `${name}'s to-do list`;
  return `${whose}: ${countDone(steps)} of ${steps.length} done`;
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
