import { differenceInCalendarDays, format } from "date-fns";
import type { HomeIdea } from "@/app/api/__generated__/models/homeIdea";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TrialReceipt } from "@/app/api/__generated__/models/trialReceipt";
import type { TrialReceiptPlan } from "@/app/api/__generated__/models/trialReceiptPlan";
import {
  BILLING_PATH,
  formatPlanAmount,
  trialPlanLabels,
} from "@/components/organisms/TrialCard/helpers";
import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTaskStarterView,
  HomeTrialReceiptView,
} from "../HomeTasks/types";
import { resultLine } from "./cardHelpers";
import { toExpertView } from "./expertHelpers";
import { nextRunText, timeText, toDate } from "./timeHelpers";

const WEEK_DAYS = 7;

/** The receipt as Home's card draws it. Every count is the server's; the
 *  days and times are said on the person's own calendar, against when the
 *  feed was read. */
export function toReceiptView(
  receipt: TrialReceipt,
  now: Date,
): HomeTrialReceiptView | null {
  const endsAt = toDate(receipt.ends_at);
  if (!endsAt) return null;
  return {
    key: endsAt.toISOString(),
    from: toExpertView(null),
    endsDay: differenceInCalendarDays(endsAt, now) > 0 ? "tomorrow" : "today",
    endsTime: timeText(endsAt),
    period: receipt.duration_days === WEEK_DAYS ? "week" : "trial",
    plan: planText(receipt.plan),
    finished: receipt.finished,
    scheduled: receipt.scheduled,
    started: receipt.started,
    finishedTasks: (receipt.finished_tasks ?? []).map((task) =>
      toFinishedRow(task, now),
    ),
    scheduledTasks: (receipt.scheduled_tasks ?? []).map((task) =>
      toScheduledRow(task, now),
    ),
    starter: receipt.starter ? toStarter(receipt.starter) : null,
    billingHref: BILLING_PATH,
  };
}

/** "Pro at $19 a month": the plan and price billing will charge. */
function planText(plan: TrialReceiptPlan) {
  const cadence = plan.billing_cycle === "yearly" ? "year" : "month";
  return `${trialPlanLabels[plan.tier]} at ${formatPlanAmount(plan)} a ${cadence}`;
}

function toFinishedRow(task: TaskView, now: Date): HomeFinishedTaskView {
  return {
    id: task.id,
    expert: toExpertView(task.expert),
    title: task.title,
    line: task.result?.summary || resultLine(task.result) || "Finished",
    when: receiptDay(task.finished_at ?? task.updated_at, now),
  };
}

/** A receipt reads as a ledger of the week: "Mon", "Tue", and a date
 *  further back than that. */
function receiptDay(value: Date | string | null | undefined, now: Date) {
  const date = toDate(value);
  if (!date) return "";
  const days = differenceInCalendarDays(now, date);
  return days >= 0 && days < WEEK_DAYS
    ? format(date, "EEE")
    : format(date, "MMM d");
}

function toScheduledRow(task: TaskView, now: Date): HomeScheduledTaskView {
  const next = nextRunText(task.next_run_at, now);
  return {
    id: task.id,
    expert: toExpertView(task.expert),
    title: task.title,
    line: next ? `Next run ${next}` : task.standing || "Runs on its own",
  };
}

function toStarter(idea: HomeIdea): HomeTaskStarterView {
  return {
    id: idea.suggested_task_id,
    expert: toExpertView(idea.expert),
    title: idea.title,
    ask: idea.ask,
    why: idea.why ?? "",
    steps: [],
  };
}
