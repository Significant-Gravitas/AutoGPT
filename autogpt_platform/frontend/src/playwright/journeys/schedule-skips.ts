import { expect, type Page } from "@playwright/test";
import {
  type CredentialRef,
  type ListedRun,
  listRuns,
  type Workflow,
} from "./credentials";

// The schedules journey's steps for a schedule whose runs are skipped
// (#17489), through the schedules and runs APIs: the notice the scheduler
// keeps on the schedule, its fires, and the runs they add. The owner's alert
// is in skip-alerts.ts, the Library's schedule view in schedule-view.ts.

/**
 * Rare enough that nothing fires while a test sets a schedule up: 03:00 on
 * 29 February in the schedule's timezone, next on 2028-02-29. A test that sets
 * one up across that minute sees an extra fire and fails. No cron is sure not
 * to fire: the scheduler refuses one that never fires, such as 30 February.
 */
export const FAR_OFF_CRON = "0 3 29 2 *";
/** The scheduler's shortest tick. */
export const EVERY_MINUTE = "* * * * *";

// A schedule fires at the next minute boundary, a loaded scheduler can start
// its job seconds late, and it caches the schedules it lists for 5 s.
const FIRE_TIMEOUT_MS = 100_000;
// Runs start INCOMPLETE, then QUEUED, so wait for a status a run ends in.
const RUN_ENDED = /^(COMPLETED|FAILED|TERMINATED)$/;

type Graph = Pick<Workflow, "graphID">;

/** The notice a schedule carries while its runs are being skipped. */
interface SkippedRuns {
  problem: string;
  since: string;
}

export interface ListedSchedule {
  id: string;
  name: string;
  cron: string;
  next_run_time: string;
  input_credentials: Record<string, CredentialRef>;
  skipped_runs?: SkippedRuns | null;
}

/** The schedule as its workflow's schedules list it, if it is listed. */
export async function readSchedule(
  page: Page,
  workflow: Graph,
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
  workflow: Graph,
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
 * Waits until the scheduler has handed over the schedule's fire due at `due`,
 * which it shows by listing the fire after it. That is all it shows: the
 * fire's job runs afterwards, on a pool thread, and a skip that finds its
 * notice already told leaves no sign at all.
 */
export async function waitForTheFireAt(
  page: Page,
  workflow: Graph,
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
export async function waitForAScheduledRun(page: Page, workflow: Graph) {
  let runs: ListedRun[] = [];
  await expect
    .poll(async () => (runs = await listRuns(page, workflow)).length, {
      message: "the schedule's next fire should start a run",
      timeout: FIRE_TIMEOUT_MS,
      intervals: [2_000],
    })
    .toBeGreaterThan(0);
  return runs;
}

// The fire is at most a minute away, and its job can take a while longer to
// add the run.
const FIRE_OUTCOME_TIMEOUT_MS = FIRE_TIMEOUT_MS + 60_000;

/**
 * Waits for the schedule's next fire to show what it did, and returns that:
 * the runs it added, or the notice it left when it skipped its run. Nothing
 * else shows a fire. The schedule's next fire time moves on as the scheduler
 * hands a fire to its pool thread, before the run is added, so a later fire
 * time with no run yet is no sign that none is coming. Nor is a look that
 * doesn't find the schedule: the wait goes on, and fails if it never finds it
 * again.
 */
export async function waitForTheFireOutcome(
  page: Page,
  workflow: Graph,
  scheduleID: string,
  { timeout = FIRE_OUTCOME_TIMEOUT_MS, interval = 2_000 } = {},
) {
  let outcome: { runs: ListedRun[]; notice: SkippedRuns | null } = {
    runs: [],
    notice: null,
  };
  let seen = "waiting";

  async function look() {
    const runs = await listRuns(page, workflow);
    if (runs.length > 0) {
      outcome = { runs, notice: null };
      return "a run";
    }
    const schedule = await readSchedule(page, workflow, scheduleID);
    if (!schedule) return "not listed";
    if (!schedule.skipped_runs) return "waiting";
    // Read after the notice, so a run added before it showed is listed.
    outcome = {
      runs: await listRuns(page, workflow),
      notice: schedule.skipped_runs,
    };
    return "a skip";
  }

  try {
    await expect
      .poll(async () => (seen = await look()), {
        message:
          "the schedule's next fire should add a run, or skip it with a notice",
        timeout,
        intervals: [interval],
      })
      .toMatch(/^(a run|a skip)$/);
  } catch (error) {
    if (seen === "not listed") {
      throw new Error(
        `schedule ${scheduleID} not listed while waiting for its fire`,
      );
    }
    throw error;
  }
  return outcome;
}

/** Waits for each of the runs to end, and returns them as they ended. */
export async function waitForRunsToEnd(
  page: Page,
  workflow: Graph,
  runIDs: string[],
) {
  let runs: ListedRun[] = [];
  await expect
    .poll(
      async () => {
        const listed = await listRuns(page, workflow);
        runs = listed.filter((run) => runIDs.includes(run.id));
        return runs.map((run) => RUN_ENDED.test(run.status));
      },
      { message: "the runs should end", timeout: 60_000, intervals: [2_000] },
    )
    .toEqual(runIDs.map(() => true));
  return runs;
}
