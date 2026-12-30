import { format } from "date-fns";
import type { ReceiptScheduledTask } from "@/app/api/__generated__/models/receiptScheduledTask";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TrialReceipt } from "@/app/api/__generated__/models/trialReceipt";
import type { TrialReceiptPlan } from "@/app/api/__generated__/models/trialReceiptPlan";
import {
  BILLING_PATH,
  formatPlanAmount,
  getNearDay,
  trialPlanLabels,
} from "@/components/organisms/TrialCard/helpers";
import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTrialReceiptView,
} from "../HomeTasks/types";
import { cadenceText } from "./cadenceHelpers";
import { toExpertView } from "./expertHelpers";
import { toFinishedView, toScheduledView, toStarterView } from "./rowHelpers";
import { runText, timeText, toDate, weekdayText } from "./timeHelpers";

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
    endsDay: getNearDay(endsAt, now),
    endsTime: timeText(endsAt),
    endsDate: format(endsAt, "EEE, MMM d"),
    period: receipt.duration_days === WEEK_DAYS ? "week" : "trial",
    plan: planText(receipt.plan),
    finished: receipt.finished,
    scheduled: receipt.scheduled,
    started: receipt.started,
    hasHadTask: receipt.has_had_task ?? receipt.started > 0,
    finishedTasks: (receipt.finished_tasks ?? []).map((task) =>
      toFinishedRow(task, now),
    ),
    scheduledTasks: (receipt.scheduled_tasks ?? []).map((task) =>
      toScheduledRow(task, now),
    ),
    starter: receipt.starter ? toStarterView(receipt.starter) : null,
    billingHref: BILLING_PATH,
  };
}

/** "Pro at $19 a month": the plan and price billing will charge. */
function planText(plan: TrialReceiptPlan) {
  const cadence = plan.billing_cycle === "yearly" ? "year" : "month";
  return `${trialPlanLabels[plan.tier]} at ${formatPlanAmount(plan)} a ${cadence}`;
}

/** A receipt reads as a ledger of the week: "Mon", "Tue", and a date
 *  further back than that. */
function toFinishedRow(task: TaskView, now: Date): HomeFinishedTaskView {
  const finishedAt = toDate(task.finished_at ?? task.updated_at);
  return {
    ...toFinishedView(task, now),
    when: finishedAt ? weekdayText(finishedAt, now) : "",
  };
}

/** How often it runs, as the prototype has it; failing that, its next run,
 *  then its standing line. */
function toScheduledRow(
  task: ReceiptScheduledTask,
  now: Date,
): HomeScheduledTaskView {
  const row = toScheduledView(task, now);
  const next = runText(task.next_run_at, now)?.replace(/^Today/, "today");
  const line =
    cadenceText(task.crons, task.timezone) ??
    (next ? `Next run ${next}` : row.line);
  return { ...row, line };
}
