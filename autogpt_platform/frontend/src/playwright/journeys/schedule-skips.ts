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

/** Once in four years, so nothing fires while a test sets a schedule up. */
export const FAR_OFF_CRON = "0 3 29 2 *";
/** The scheduler's shortest tick. */
export const EVERY_MINUTE = "* * * * *";

// A schedule fires at the next minute boundary, a loaded scheduler can start
// its job seconds late, and it caches the schedules it lists for 5 s.
const FIRE_TIMEOUT_MS = 100_000;
// Runs start INCOMPLETE, then QUEUED, so wait for a status a run ends in.
const RUN_ENDED = /^(COMPLETED|FAILED|TERMINATED)$/;

type Graph = Pick<Workflow, "graphID">;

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
 * Waits until the scheduler has started the schedule's fire due at `due`,
 * which it shows by listing the fire after it. A skipped fire leaves no other
 * sign: a notice it finds already told changes nothing.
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

/**
 * The workflow's runs once its schedule's fire at `due` has added one, or
 * else once the fire after it has started, by when the fire at `due` has had
 * a minute to add its run. A fire that skips its run leaves no other sign.
 * Each look reads the schedule before the runs, so a run added before the
 * fire after `due` shows is in the list returned.
 */
export async function runsByTheFireAfter(
  page: Page,
  workflow: Graph,
  scheduleID: string,
  due: string,
) {
  const fireAfter = Date.parse(due) + 60_000;
  let runs: ListedRun[] = [];
  await expect
    .poll(
      async () => {
        const schedule = await readSchedule(page, workflow, scheduleID);
        if (!schedule) return "not listed";
        const passed = Date.parse(schedule.next_run_time) > fireAfter;
        runs = await listRuns(page, workflow);
        if (runs.length > 0) return "a run";
        return passed ? "the fire after it" : "waiting";
      },
      {
        message: `the fire at ${due} should add a run, or be followed by another`,
        timeout: FIRE_TIMEOUT_MS + 70_000,
        intervals: [2_000],
      },
    )
    .not.toBe("waiting");
  return runs;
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
