import type { Locator } from "@playwright/test";
import { randomBytes } from "crypto";
import { expect, test as journeyTest } from "./fixtures";
import {
  createWorkflow,
  deleteEverySchedule,
  deleteSchedule,
  deleteScheduleInLibrary,
  FAILING_STEP,
  finishOttosGreeting,
  groupsListing,
  issue,
  markedFailedOnHome,
  openHome,
  runRow,
  scheduleInLibrary,
  statusInLibrary,
  UNNAMED_WORKFLOW,
  waitForHomeToDrop,
  waitForHomeToList,
  type Workflow,
  workflowGroup,
} from "./home-recent-work";
import { pinKnownFailure } from "./known-failure";
import {
  observe,
  openRunDialog,
  rerunTask,
  startTask,
  waitForRunToEnd,
} from "./typed-inputs";

// Home's Recent work card as a person reads it: a group for each workflow,
// called what the Library calls it, holding its runs with the status the
// Library shows them in, and each schedule set up for it for as long as the
// schedule exists. The card's unit tests compose it from fixtures; this runs
// the real stack: the Library, the executor, the scheduler and the activity
// log the scheduler writes.

const test = journeyTest.extend<{ scheduledWorkflows: Workflow[] }>({
  // A schedule left behind keeps firing on a long-lived stack. A test adds
  // its workflow before scheduling it, so every schedule it has is deleted
  // even when the test stops before it learns the schedule's id.
  scheduledWorkflows: async ({ page }, provide) => {
    const workflows: Workflow[] = [];
    await provide(workflows);
    expect(
      await deleteEverySchedule(page, workflows),
      "teardown should delete every schedule its workflows have",
    ).toEqual([]);
  },
});

test.describe("Home recent work journey", () => {
  // Someone who has chatted with Otto once: before that, Home shows Otto's
  // greeting instead of its cards.
  test.beforeEach(async ({ page, journeyUser: _user }) => {
    await finishOttosGreeting(page);
  });

  test(
    "two runs started in the Library are listed on Home in one group with the workflow's name, each with the status the Library shows",
    { annotation: issue(17357) },
    async ({ page, journeyUser: _user }, testInfo) => {
      const workflow = await createWorkflow(page, "Journey recent work");
      const first = await startTask(
        page,
        workflow,
        await openRunDialog(page, workflow),
      );
      const firstRun = await waitForRunToEnd(page, workflow, first.runID);
      expect(firstRun.status, "the first run should complete").toBe(
        "COMPLETED",
      );
      const second = await rerunTask(page, workflow);
      const secondRun = await waitForRunToEnd(page, workflow, second.runID);
      expect(secondRun.status, "the second run should complete").toBe(
        "COMPLETED",
      );
      const runIDs = [first.runID, second.runID];

      await page.reload();
      await expect(
        page.getByText(workflow.name).first(),
        "the Library should call the workflow by its name",
      ).toBeVisible();
      const inLibrary: Record<string, string> = {};
      for (const runID of runIDs) {
        inLibrary[runID] = await statusInLibrary(page, runID);
      }
      expect(inLibrary, "the Library should show both runs completed").toEqual({
        [first.runID]: "completed",
        [second.runID]: "completed",
      });

      const card = await openHome(page);
      const group = workflowGroup(card, workflow);
      await expect(
        group,
        "Home should list the workflow's runs in one group",
      ).toHaveCount(1);
      await expect(group.getByText("2 runs", { exact: true })).toBeVisible();
      const markedFailed: Record<string, boolean> = {};
      for (const runID of runIDs) {
        await expect(
          runRow(group, runID),
          "the group should list each run once",
        ).toHaveCount(1);
        markedFailed[runID] = await markedFailedOnHome(runRow(group, runID));
      }
      // A plain completion has no mark of its own, so the card's count is
      // what says both runs completed.
      expect(
        markedFailed,
        "Home should mark a run failed only where the Library shows it failed",
      ).toEqual(
        Object.fromEntries(
          runIDs.map((runID) => [runID, inLibrary[runID] === "failed"]),
        ),
      );
      await expect(
        card.getByText("2 completed", { exact: true }),
        "Home should count both runs completed, as the Library shows them",
      ).toBeVisible();

      const shown = await group.getAttribute("aria-label");
      observe(testInfo, `Home calls the group ${JSON.stringify(shown)}`);
      // Only "Workflow task" is the known bug: any other name, or none, fails
      // here rather than under the pin.
      expect(
        [workflow.name, UNNAMED_WORKFLOW],
        `Home should call the group "${workflow.name}" or, as #17357 does, "${UNNAMED_WORKFLOW}"`,
      ).toContain(shown);
      const pinned = pinKnownFailure(
        `#17357: Home calls a workflow saved in the builder "${UNNAMED_WORKFLOW}"`,
        "Home should call the group by the workflow's name",
      );
      expect(shown, pinned).toBe(workflow.name);
    },
  );

  test(
    "a run whose step failed is listed on Home as completed with errors, as the Library shows it, and not counted as a plain completion",
    { annotation: issue(17488) },
    async ({ page, journeyUser: _user }) => {
      const workflow = await createWorkflow(
        page,
        "Journey failed step",
        FAILING_STEP,
      );
      const { runID } = await startTask(
        page,
        workflow,
        await openRunDialog(page, workflow),
      );
      const run = await waitForRunToEnd(page, workflow, runID);
      expect(run.status, "a failed step should not fail its run").toBe(
        "COMPLETED",
      );

      await page.reload();
      expect(
        await statusInLibrary(page, runID),
        "the Library should show the run completed with errors",
      ).toBe("completed with errors");

      const card = await openHome(page);
      const row = runRow(workflowGroup(card, workflow), runID);
      await expect(row, "Home should list the run once").toHaveCount(1);
      await expect(
        row.getByRole("img", { name: "Completed with errors", exact: true }),
        "Home should mark the run completed with errors, as the Library does",
      ).toBeVisible();
      await expect(
        row.getByText("1 step failed", { exact: true }),
        "Home should say how many of the run's steps failed",
      ).toBeVisible();
      expect(
        await markedFailedOnHome(row),
        "Home should not mark the run failed: it completed",
      ).toBe(false);
      await expect(
        card.getByText("1 completed with errors", { exact: true }),
        "Home should count the run completed with errors",
      ).toBeVisible();
      await expect(
        card.getByText("0 completed", { exact: true }),
        "Home should not count the run a plain completion",
      ).toBeVisible();
    },
  );

  test(
    "a schedule made in a workflow's Library run dialog is listed on Home under that workflow, not under Otto",
    { annotation: issue(17360) },
    async ({ page, journeyUser: _user, scheduledWorkflows }, testInfo) => {
      const workflow = await createWorkflow(page, "Journey recent work");
      scheduledWorkflows.push(workflow);
      const schedule = await scheduleInLibrary(
        page,
        workflow,
        `Journey schedule ${uniqueStamp()}`,
      );
      await waitForHomeToList(page, schedule);

      const card = await openHome(page);
      await expect(
        itemRows(card, schedule.name),
        "Home should list the schedule once",
      ).toHaveCount(1);
      await expect(
        itemRows(card, schedule.name),
        "Home should show the schedule's row",
      ).toBeVisible();
      const listedBy = await groupsListing(card, workflow, schedule.name);
      observe(testInfo, `Home lists the schedule in ${listedBy.join(", ")}`);
      await deleteSchedule(page, schedule.id);
      expect(
        listedBy,
        "Home should list the schedule once, under its workflow",
      ).toEqual(["the workflow"]);
    },
  );

  test(
    "a schedule deleted in the Library is no longer listed on Home",
    { annotation: issue(17360) },
    async ({ page, journeyUser: _user, scheduledWorkflows }) => {
      const workflow = await createWorkflow(page, "Journey recent work");
      scheduledWorkflows.push(workflow);
      const schedule = await scheduleInLibrary(
        page,
        workflow,
        `Journey schedule ${uniqueStamp()}`,
      );
      // Listed first, so that it is gone afterwards means something.
      await waitForHomeToList(page, schedule);
      const before = await openHome(page);
      await expect(
        itemRows(before, schedule.name),
        "Home should list the schedule before it is deleted",
      ).toHaveCount(1);
      await expect(
        itemRows(before, schedule.name),
        "Home should show the schedule's row before it is deleted",
      ).toBeVisible();

      await deleteScheduleInLibrary(page, workflow, schedule);

      // The page reads its dashboard once a minute, so wait on the dashboard
      // itself, then load the card that shows it.
      await waitForHomeToDrop(
        page,
        schedule,
        "Home should no longer list the deleted schedule",
      );
      const after = await openHome(page);
      await expect(
        after.getByText(schedule.name, { exact: true }),
        "Home's card should no longer show the deleted schedule",
      ).toHaveCount(0, { timeout: 5_000 });
    },
  );
});

/** The card's item rows titled `title`. Until a builder workflow is named on
 * Home (#17357), the group that lists a schedule can take the schedule's name,
 * so its header link is left out. */
function itemRows(card: Locator, title: string) {
  return card.locator(
    `xpath=.//p[not(ancestor::a)][normalize-space(.)=${JSON.stringify(title)}]`,
  );
}

function uniqueStamp() {
  return `${Date.now()}-${randomBytes(3).toString("hex")}`;
}
