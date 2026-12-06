import { differenceInCalendarDays } from "date-fns";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { ReceiptScheduledTask } from "@/app/api/__generated__/models/receiptScheduledTask";
import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TrialReceipt } from "@/app/api/__generated__/models/trialReceipt";
import { face } from "./feedMoments";
import {
  NOW,
  approvalsCard,
  emailPart,
  homeFeed,
  idea,
  member,
  taskView,
} from "./feeds";

// The trial-end receipt as the Home feed sends it in a trial's last day:
// the prototype's "Trial ends" moment, a week with work and a week without.
// Every name is made up; the price is a test price, read like billing's.

const max = face("max", "Max", "Sales");
const frankie = face("frankie", "Frankie", "Ops");
const remy = face("remy", "Remy", "Email & Lifecycle");

/** The receipt's team, with their faces. */
export const receiptFaces = { max, frankie, remy };

/** Friday's feed: the trial ends tomorrow, Saturday, at 9:00 AM (UTC). */
export const TRIAL_ENDS = new Date("2026-12-05T09:00:00Z");
const TRIAL_STARTED = new Date("2026-11-28T09:00:00Z");

function on(day: string, time = "14:00") {
  return new Date(`2026-${day}T${time}:00Z`);
}

export function done(
  id: string,
  expert: TaskExpert,
  title: string,
  summary: string,
  finishedAt: Date,
): TaskView {
  return taskView(id, {
    expert,
    title,
    status: "DONE",
    live_status: "DONE",
    result: { summary },
    seen: true,
    finished_at: finishedAt,
    updated_at: finishedAt,
  });
}

export function repeats(
  id: string,
  expert: TaskExpert,
  title: string,
  nextRun: Date | null,
  cron?: string,
): ReceiptScheduledTask {
  return {
    ...taskView(id, {
      expert,
      title,
      status: "SCHEDULED",
      live_status: "SCHEDULED",
      origin: "SCHEDULE",
      standing: "Runs on its own",
      next_run_at: nextRun,
    }),
    crons: cron ? [cron] : [],
    timezone: cron ? "UTC" : null,
  };
}

export const weekFinished = [
  done(
    "f1",
    max,
    "20 design studios nearby",
    "20 studios, each with a named contact",
    on("11-30", "16:20"),
  ),
  done(
    "f2",
    max,
    "First email to the 20 studios",
    "Sent to 20, 4 replied",
    on("12-01"),
  ),
  done(
    "f3",
    frankie,
    "Export of last year's invoices",
    "One spreadsheet in Files",
    on("12-02"),
  ),
  done(
    "f4",
    remy,
    "December newsletter",
    "Sent to everyone on the list",
    on("12-03", "10:00"),
  ),
  done(
    "f5",
    remy,
    "Thank-you note to new customers",
    "Sent to 3 people",
    on("12-04", "11:30"),
  ),
];

export const weekScheduled = [
  repeats(
    "a1",
    frankie,
    "Daily digest of new orders",
    TRIAL_ENDS,
    "0 9 * * 1-5",
  ),
  repeats(
    "a2",
    remy,
    "Friday newsletter results",
    new Date("2026-12-11T10:00:00Z"),
    "0 10 * * 5",
  ),
];

export function receipt(overrides: Partial<TrialReceipt> = {}): TrialReceipt {
  return {
    started_at: TRIAL_STARTED,
    ends_at: TRIAL_ENDS,
    duration_days: 7,
    plan: {
      tier: "PRO",
      billing_cycle: "monthly",
      unit_amount: 1900,
      currency: "usd",
    },
    finished: weekFinished.length,
    scheduled: weekScheduled.length,
    started: weekFinished.length + weekScheduled.length,
    has_had_task: true,
    // As the server sends them: the newest first.
    finished_tasks: [...weekFinished].reverse(),
    scheduled_tasks: weekScheduled,
    starter: null,
    ...overrides,
  };
}

const team = [
  member(null, "ready"),
  member(max, "ready"),
  member(remy, "scheduled", {
    scheduled: 1,
    next_run_at: on("12-11", "10:00"),
  }),
  member(frankie, "scheduled", { scheduled: 1, next_run_at: TRIAL_ENDS }),
];

/** The week had work: the receipt, with the week's work behind it. */
export const trialWeekFeed = homeFeed({
  team,
  finished_this_week: weekFinished.length,
  finished: [...weekFinished].reverse(),
  scheduled: weekScheduled,
  receipt: receipt(),
});

/** The same week, with an email of Max's still waiting under the receipt. */
export const trialWeekWithCardFeed = homeFeed({
  ...trialWeekFeed,
  cards: [
    approvalsCard(
      taskView("t-wait", { expert: max, title: "Studio replies" }),
      [emailPart("e1", "studio@example.com")],
    ),
  ],
  summary: { needs_you: 1, new_results: 0, working: 0 },
});

export const studiosIdea = idea("idea-studios", "Find 20 design studios", max);

/** Nothing finished and nothing repeats: one task to start now. */
export const trialEmptyWeekFeed = homeFeed({
  team: [member(null, "ready"), member(max, "ready"), member(remy, "ready")],
  idea: studiosIdea,
  receipt: receipt({
    finished: 0,
    scheduled: 0,
    started: 0,
    has_had_task: false,
    finished_tasks: [],
    scheduled_tasks: [],
    starter: studiosIdea,
  }),
});

/** The feed moved by whole days so `NOW`'s day is today: a story shows the
 *  trial ending tomorrow on whatever day it is opened. */
export function asIfNow(feed: HomeFeed, now = new Date()): HomeFeed {
  return shiftDates(feed, differenceInCalendarDays(now, NOW) * DAY_MS);
}

const DAY_MS = 24 * 60 * 60 * 1000;

function shiftDates<T>(value: T, by: number): T {
  if (value instanceof Date) return new Date(value.getTime() + by) as T;
  if (Array.isArray(value))
    return value.map((item) => shiftDates(item, by)) as T;
  if (value && typeof value === "object")
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, shiftDates(item, by)]),
    ) as T;
  return value;
}
