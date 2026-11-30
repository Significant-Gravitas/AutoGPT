import { expect, type Page } from "@playwright/test";
import { waitForAgentPageLoad } from "../pages/library.page";
import { type CredentialRef, listRunIDs, type Workflow } from "./credentials";
import { getCreditBalance } from "./credits";
import { withJourneyDatabase } from "./journey-database";

// The schedules journey's steps for a schedule whose runs are skipped
// (#17489): the notice the scheduler keeps on it, as the schedules API and
// the Library's schedule view show it, and its owner's alert, as the alert
// engine keeps it.

/** Once in four years, so nothing fires while a test sets a schedule up. */
export const FAR_OFF_CRON = "0 3 29 2 *";
/** The scheduler's shortest tick. */
export const EVERY_MINUTE = "* * * * *";

// A schedule fires at the next minute boundary, a loaded scheduler can start
// its job seconds late, and it caches the schedules it lists for 5 s.
const FIRE_TIMEOUT_MS = 100_000;
/**
 * The alert engine looks for matured alerts once a minute, and the email it
 * builds then waits in RabbitMQ for the notification service.
 */
export const ALERT_EMAIL_TIMEOUT_MS = 150_000;
// The alert engine holds a new alert for this long before it emails it
// (ALERT_DEBOUNCE in backend/notifications/alerts.py).
const ALERT_DEBOUNCE = "10 minutes";

export interface ListedSchedule {
  id: string;
  name: string;
  cron: string;
  next_run_time: string;
  input_credentials: Record<string, CredentialRef>;
  /** Set while the schedule's runs are being skipped. */
  skipped_runs?: { problem: string; since: string } | null;
}

/** The schedule as its workflow's schedules list it, if it is listed. */
export async function readSchedule(
  page: Page,
  workflow: Pick<Workflow, "graphID">,
  scheduleID: string,
) {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${workflow.graphID}/schedules`,
  );
  expect(response.ok(), `listing the schedules: ${response.status()}`).toBe(
    true,
  );
  const schedules = (await response.json()) as ListedSchedule[];
  return schedules.find((schedule) => schedule.id === scheduleID);
}

/** Changes when the schedule fires, and nothing else about it. */
export async function setCron(page: Page, scheduleID: string, cron: string) {
  const response = await page.request.patch(
    `/api/proxy/api/schedules/${scheduleID}`,
    { data: { cron } },
  );
  expect(response.ok(), `retiming the schedule: ${response.status()}`).toBe(
    true,
  );
}

/**
 * Waits for a fire of the schedule to skip its run because its key was
 * removed, and returns the schedule as the scheduler lists it then.
 */
export async function waitForSkippedRuns(
  page: Page,
  workflow: Workflow,
  scheduleID: string,
) {
  let schedule: ListedSchedule | undefined;
  await expect
    .poll(
      async () => {
        schedule = await readSchedule(page, workflow, scheduleID);
        if (!schedule) return "not listed";
        return schedule.skipped_runs?.problem ?? "no notice";
      },
      {
        message: "the schedule's next fire should skip its run, keeping it",
        timeout: FIRE_TIMEOUT_MS,
        intervals: [2_000],
      },
    )
    .toBe("key_removed");
  return schedule as ListedSchedule;
}

/**
 * Waits until the scheduler has started the schedule's fire due at `due`,
 * which it shows by listing the fire after it. A skipped fire leaves no other
 * sign: a notice it finds already told changes nothing.
 */
export async function waitForTheFireAt(
  page: Page,
  workflow: Workflow,
  scheduleID: string,
  due: string,
) {
  await expect
    .poll(
      async () => {
        const schedule = await readSchedule(page, workflow, scheduleID);
        if (!schedule) return "not listed";
        return Date.parse(schedule.next_run_time) > Date.parse(due)
          ? "fired"
          : `next fire at ${schedule.next_run_time}`;
      },
      {
        message: `the schedule should fire at ${due}`,
        timeout: FIRE_TIMEOUT_MS,
        intervals: [2_000],
      },
    )
    .toBe("fired");
}

/** Waits for a fire of the schedule to start a run, and returns the runs. */
export async function waitForAScheduledRun(page: Page, workflow: Workflow) {
  let runIDs: string[] = [];
  await expect
    .poll(async () => (runIDs = await listRunIDs(page, workflow)).length, {
      message: "the schedule's next fire should start a run",
      timeout: FIRE_TIMEOUT_MS,
      intervals: [2_000],
    })
    .toBeGreaterThan(0);
  return runIDs;
}

// ── The owner's alert, as the alert engine keeps it ─────────────────────

/**
 * The statuses of the skipped-runs alerts raised for the schedule, oldest
 * first: PENDING until the alert engine sends it (SENT) or finds it out of
 * date (RESOLVED). The engine keeps one per notice
 * (`schedule_skipped:<schedule id>:<generation>`). Nothing in the app lists
 * them, so they are read from the stack's database.
 */
export async function skipAlertStatuses(ownerID: string, scheduleID: string) {
  return withJourneyDatabase(
    "reading the schedule's alerts",
    async (client) => {
      const result = await client.query<{ status: string }>(
        `SELECT status FROM platform."AlertCondition"
        WHERE "userId" = $1 AND cause = 'SCHEDULE_SKIPPED'
          AND "causeKey" LIKE $2
        ORDER BY "createdAt"`,
        [ownerID, `schedule_skipped:${scheduleID}:%`],
      );
      return result.rows.map((row) => row.status);
    },
  );
}

/** Waits for the skipped fire's alert to be raised. */
export async function waitForASkipAlert(ownerID: string, scheduleID: string) {
  await expect
    .poll(() => skipAlertStatuses(ownerID, scheduleID), {
      message: "the skipped fire should raise an alert for its owner",
      timeout: 30_000,
      intervals: [1_000],
    })
    .toEqual(["PENDING"]);
}

/**
 * Moves the schedules' pending alerts back past the alert engine's
 * ten-minute debounce, as if ten minutes had passed, so its next pass, within
 * a minute, decides about them. The debounce is a fixed product timer, far
 * longer than a journey can wait. Moving an alert back also moves when it
 * counts as raised, which the engine compares with the schedule's runs, so do
 * it only for a schedule that has never run.
 */
export async function endTheAlertDebounce(
  ownerID: string,
  scheduleIDs: string[],
) {
  const moved = await withJourneyDatabase(
    "ending the alerts' debounce",
    async (client) => {
      const result = await client.query(
        `UPDATE platform."AlertCondition"
            SET "createdAt" = "createdAt" - $3::interval
          WHERE "userId" = $1 AND cause = 'SCHEDULE_SKIPPED'
            AND status = 'PENDING' AND "causeKey" LIKE ANY ($2::text[])`,
        [
          ownerID,
          scheduleIDs.map((id) => `schedule_skipped:${id}:%`),
          ALERT_DEBOUNCE,
        ],
      );
      return result.rowCount;
    },
  );
  expect(moved, "each schedule should have one pending alert to move").toBe(
    scheduleIDs.length,
  );
}

/**
 * Waits for the alert engine to decide about the schedule's alert, once its
 * debounce is over, and returns the statuses it left. The decision and the
 * email are one pass: an alert found out of date is resolved, and that pass
 * sends nothing for it.
 */
export async function waitForTheAlertEngine(
  ownerID: string,
  scheduleID: string,
) {
  let statuses: string[] = [];
  await expect
    .poll(
      async () => {
        statuses = await skipAlertStatuses(ownerID, scheduleID);
        return statuses.includes("PENDING") ? "pending" : "decided";
      },
      {
        message: "the alert engine should decide about the schedule's alert",
        timeout: ALERT_EMAIL_TIMEOUT_MS,
        intervals: [2_000],
      },
    )
    .toBe("decided");
  return statuses;
}

// ── The Library ────────────────────────────────────────────────────────

/** Opens the schedule's view from its workflow's Library page, as a person
 * does: the Scheduled tab, then the schedule. */
export async function openScheduleInLibrary(
  page: Page,
  workflow: Workflow,
  name: string,
) {
  await page.goto(`/library/agents/${workflow.libraryAgentID}`);
  await waitForAgentPageLoad(page);
  await page.getByRole("tab", { name: /^Scheduled\b/ }).click();
  await page.getByText(name, { exact: true }).first().click();
  await expect(page.getByText("Next run", { exact: true })).toBeVisible();
}

/** The schedule view's notice that its runs are being skipped. */
export function skippedRunsNotice(page: Page) {
  return page
    .getByRole("alert")
    .filter({ hasText: "This schedule is skipping its runs" });
}

/** The Library's tab of a workflow's tasks, which counts them. */
export function tasksTab(page: Page) {
  return page.getByRole("tab", { name: /^Tasks\b/ });
}

export function editScheduleDialog(page: Page) {
  return page.getByRole("dialog", { name: "Edit Schedule", exact: true });
}

/** Deletes the schedule whose view is open, from that view. */
export async function deleteOpenSchedule(page: Page) {
  await page
    .getByRole("button", { name: "Delete schedule", exact: true })
    .first()
    .click();
  await page
    .getByRole("dialog", { name: "Delete schedule", exact: true })
    .getByRole("button", { name: "Delete Schedule", exact: true })
    .click();
}

// ── Credits ────────────────────────────────────────────────────────────

/**
 * Takes the owner's balance to nothing, as an admin can
 * (`POST /api/credits/admin/add_credits` with a negative amount).
 */
export async function emptyTheBalance(
  admin: Page,
  owner: Page,
  ownerID: string,
) {
  const balance = await getCreditBalance(owner);
  if (balance > 0) {
    const response = await admin.request.post(
      "/api/proxy/api/credits/admin/add_credits",
      {
        data: {
          user_id: ownerID,
          amount: -balance,
          comments: "The schedules journey: an owner out of credits",
        },
      },
    );
    expect(
      response.ok(),
      `taking the owner's credits: ${response.status()}`,
    ).toBe(true);
  }
  expect(await getCreditBalance(owner), "the owner's balance").toBe(0);
}
