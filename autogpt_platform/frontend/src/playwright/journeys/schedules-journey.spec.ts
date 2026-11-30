import type { APIResponse, Page } from "@playwright/test";
import { createUniqueAgentName } from "../pages/build.page";
import { LibraryPage, waitForAgentPageLoad } from "../pages/library.page";
import {
  adminGrantUnavailable,
  grantAdminRole,
  revokeAdminRole,
} from "./admin-role";
import {
  createAPIKey,
  createSchedule,
  createWorkflow,
  credentialRef,
  keyCheckbox,
  listRunIDs,
  listRuns,
  openIntegrations,
  removeKeyInIntegrations,
  uniqueStamp,
  waitForRunToEnd,
} from "./credentials";
import { creditsAreOn, emptyTheBalance, getCreditBalance } from "./credits";
import {
  CAPTURED_EMAIL_DOMAIN,
  type CapturedEmail,
  capturedEmails,
  emailLink,
  requireCapturedEmail,
  verifyAddress,
  waitForEmails,
} from "./fake-postmark";
import {
  asAnotherPerson,
  expect,
  test as journeyTest,
  type Person,
} from "./fixtures";
import {
  finishOttosGreeting,
  issue,
  openHome,
  waitForHomeToList,
} from "./home-recent-work";
import { isLocalStack, provisionNewJourneyUser } from "./journey-user";
import { pinKnownFailure } from "./known-failure";
import {
  EVERY_MINUTE,
  FAR_OFF_CRON,
  readSchedule,
  setCron,
  waitForAScheduledRun,
  waitForRunsToEnd,
  waitForSkippedRuns,
  waitForTheFireAt,
  waitForTheFireOutcome,
} from "./schedule-skips";
import {
  deleteOpenSchedule,
  editScheduleDialog,
  openScheduleInLibrary,
  scheduledList,
  skippedRunsNotice,
  taskStatus,
  tasksTab,
} from "./schedule-view";
import {
  ALERT_EMAIL_TIMEOUT_MS,
  alertCauses,
  endTheAlertDebounce,
  isSkipAlert,
  ONE_MORE_ALERT_PASS_MS,
  skipAlertStatuses,
  waitForASkipAlert,
  waitForTheAlertEngine,
} from "./skip-alerts";

const test = journeyTest.extend<{ scheduleIDs: string[]; admin: Person }>({
  // A schedule left behind fires every minute on a long-lived stack, so each
  // one a test makes is deleted after it, whatever the test got to. One that
  // can't be is noted, not failed: a second error would make CI reject a
  // test pinned to a known bug.
  scheduleIDs: async ({ page }, provide) => {
    const scheduleIDs: string[] = [];
    await provide(scheduleIDs);
    for (const scheduleID of scheduleIDs) {
      const problem = await deleteLeftoverSchedule(page, scheduleID);
      if (problem) {
        journeyTest
          .info()
          .annotations.push({ type: "cleanup", description: problem });
      }
    }
  },
  // A platform admin, who can take a user's credits, in a browser of their own.
  admin: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, who: "the admin" },
      async (person) => {
        try {
          await grantAdminRole(person.page, person.user);
          await provide(person);
        } finally {
          await revokeAdminRole(person.user);
        }
      },
    );
  },
});

const TIMEZONE = "America/New_York";
const STORE_VALUE_BLOCK_ID = "1ff065e9-88e8-4358-9d82-8dc91f622ba9";
const SCHEDULES_UNAVAILABLE =
  "Schedules are temporarily unavailable — your schedules are safe and will run once it's back.";
// The schedule lists a restarting scheduler answers 503.
const SCHEDULE_READS =
  /\/api\/proxy\/api\/(schedules(\/followups)?|graphs\/[^/]+\/schedules)(\?.*)?$/;
// Marks the 503s this journey fakes, so a real one still fails it.
const INJECTED = { name: "x-journey-injected", value: "scheduler-outage" };

test.use({
  timezoneId: TIMEZONE,
  expectedResponses: [
    { status: 503, method: "GET", url: SCHEDULE_READS, header: INJECTED },
  ],
});

interface Schedule {
  id: string;
  name: string;
  cron: string;
  next_run_time: string;
}

test.describe("schedules journey", () => {
  test("a weekday schedule can be created, edited, and deleted from the Library, and every change survives a reload", async ({
    page,
    journeyUser: _user,
  }) => {
    await setTimezone(page);
    const agentName = createUniqueAgentName("Journey schedule");
    const graphId = await createAgent(page, agentName);

    await new LibraryPage(page).openSavedAgent(agentName);
    await page
      .getByRole("button", { name: /Setup your task|New workflow task/i })
      .first()
      .click();
    await page.getByRole("button", { name: "Schedule Task" }).click();
    const createDialog = page.getByRole("dialog", { name: "Schedule Run" });
    await createDialog.getByLabel("Schedule Name").fill("Weekday report");
    await selectOption(page, createDialog.locator("#repeat"), "Weekly");
    await createDialog.getByRole("button", { name: "Weekdays" }).click();
    await createDialog.getByRole("button", { name: "Schedule" }).click();
    // Saving waits on the scheduler service, which is slow on a cold stack.
    await expect(createDialog).toBeHidden({ timeout: 30_000 });

    const created = await onlySchedule(page, graphId);
    expect(created.cron).toBe("0 9 * * 1,2,3,4,5");
    expectWeekdayAt(created, 9, 0);
    await openSchedule(page, "Weekday report");
    await expect(nextRunText(page)).toContainText("09:00");

    await page.getByRole("button", { name: "Edit schedule" }).first().click();
    const editDialog = page.getByRole("dialog", { name: "Edit Schedule" });
    await editDialog.locator("#schedule-name").fill("Evening report");
    await editDialog.locator("#schedule-time").fill("18:30");
    await editDialog.getByRole("button", { name: "Save" }).click();
    await expect(editDialog).toBeHidden({ timeout: 30_000 });

    await page.reload();
    await openSchedule(page, "Evening report");
    await expect(nextRunText(page)).toContainText("18:30");
    const edited = await onlySchedule(page, graphId);
    expect(edited.id).toBe(created.id);
    expect(edited.cron).toBe("30 18 * * 1,2,3,4,5");
    expectWeekdayAt(edited, 18, 30);

    // The scheduler restarts on every deploy. Meanwhile the pages say its
    // schedules are unavailable instead of failing or listing none, and they
    // list them again once it answers, without a reload.
    const agentPage = page.url();
    await whileSchedulerIsOut(page, async () => {
      await page.goto("/library/followups");
      await expect(page.getByText(SCHEDULES_UNAVAILABLE)).toBeVisible();
      await expect(page.getByTestId("followups-empty")).toHaveCount(0);
      await page.goto(agentPage);
      await expect(page.getByText(SCHEDULES_UNAVAILABLE).first()).toBeVisible();
      await expect(page.getByText("Something went wrong")).toHaveCount(0);
    });
    // Try again, or the recheck after Retry-After if it lands first.
    const tryAgain = page.getByRole("button", {
      name: "Try again",
      exact: true,
    });
    await expect(async () => {
      if (await tryAgain.isVisible()) await tryAgain.click({ timeout: 1_000 });
      await expect(page.getByText(SCHEDULES_UNAVAILABLE)).toHaveCount(0, {
        timeout: 1_000,
      });
    }).toPass({ timeout: 20_000 });
    await openSchedule(page, "Evening report");

    await page.getByRole("button", { name: "Delete schedule" }).first().click();
    await page.getByRole("button", { name: "Delete Schedule" }).click();
    await expect.poll(() => listSchedules(page, graphId)).toEqual([]);
    await page.reload();
    await expect(page.getByText("Evening report")).toHaveCount(0);
    const runs = await page.request.get(
      `/api/proxy/api/graphs/${graphId}/executions`,
    );
    expect(await runs.json()).toMatchObject({ executions: [] });
  });

  test("a schedule runs its agent when it fires, and the run completes", async ({
    page,
    journeyUser: _user,
  }) => {
    // The schedule fires at the next minute boundary, so this test can wait
    // up to a minute before its run even starts.
    test.setTimeout(180_000);
    const graphId = await createAgent(
      page,
      createUniqueAgentName("Journey firing schedule"),
    );
    const response = await page.request.post(
      `/api/proxy/api/graphs/${graphId}/schedules`,
      {
        data: {
          name: "Every minute",
          cron: "* * * * *",
          inputs: {},
          timezone: TIMEZONE,
        },
      },
    );
    expect(
      response.ok(),
      `creating the schedule failed: ${response.status()}`,
    ).toBe(true);
    const schedule = (await response.json()) as Schedule;
    let scheduleDeleted = false;

    try {
      // Nothing else runs this agent, so its first run is the schedule's.
      let runId = "";
      await expect
        .poll(async () => (runId = await firstRunId(page, graphId)), {
          message: "the schedule should start a run",
          timeout: 90_000,
          intervals: [2_000],
        })
        .not.toBe("");
      // No later tick can add a run, or outlive the test.
      await deleteSchedule(page, schedule.id);
      scheduleDeleted = true;

      // The scheduler queued that run and an executor ran it to the end.
      let status = "";
      await expect
        .poll(async () => (status = await runStatus(page, graphId, runId)), {
          message: "the schedule's run should end",
          timeout: 60_000,
          intervals: [2_000],
        })
        .toMatch(RUN_SETTLED);
      expect(status).toBe("COMPLETED");
    } finally {
      // Best effort: a failure here mustn't hide why the test failed.
      if (!scheduleDeleted) {
        await deleteSchedule(page, schedule.id, { soft: true });
      }
    }
  });

  // A fire that fails the workflow's checks, as one on a removed key does,
  // keeps the schedule and skips the run (#17489). The schedule's view says
  // so, its owner is told once, and an edit, a run or a delete ends it.
  test("a schedule whose key is deleted is kept and skips its runs without adding a task; its owner is emailed once, linking to it; a key picked in Edit Schedule clears its notice and the next fire runs on it; a skipping schedule deleted in the Library leaves no alert", async ({
    page,
    scheduleIDs,
  }) => {
    await requireCapturedEmail();
    // Three fires a minute apart, and the alert engine's pass in between: a
    // passing run takes 2–4 minutes, up to about 6½ with every fire and page
    // slow. On top, the budget leaves room for the longest single wait (the
    // email's) to run out, so a step that fails reports its own message
    // rather than the test's timeout.
    test.setTimeout(600_000);
    const owner = await provisionNewJourneyUser(page, {
      emailDomain: CAPTURED_EMAIL_DOMAIN,
    });
    const ownerID = owner.id;
    if (!ownerID) throw new Error(`no user id for ${owner.email}`);
    await verifyAddress(page, owner.email);

    // Set up with no page of the app open: a first schedule completes an
    // onboarding step, and a page left while it reads its onboarding again
    // logs a console.error, which the guard counts.
    await page.goto("about:blank");
    await finishOttosGreeting(page);
    const stamp = uniqueStamp();
    const removedKey = await createAPIKey(page, `Journey removed key ${stamp}`);
    const workflow = await createWorkflow(
      page,
      createUniqueAgentName("Journey skipping schedule"),
      removedKey,
    );
    // Far off at first, so no fire runs on the key before it is removed.
    const kept = await createSchedule(page, workflow, {
      name: `Kept ${stamp}`,
      cron: FAR_OFF_CRON,
      credential: credentialRef(removedKey),
    });
    scheduleIDs.push(kept.id);
    const deleted = await createSchedule(page, workflow, {
      name: `Deleted ${stamp}`,
      cron: FAR_OFF_CRON,
      credential: credentialRef(removedKey),
    });
    scheduleIDs.push(deleted.id);

    await test.step("the key both schedules run on is removed in Settings → Integrations, and then they fire every minute", async () => {
      await openIntegrations(page);
      await removeKeyInIntegrations(page, removedKey.title);
      await expect(keyCheckbox(page, removedKey.title)).toHaveCount(0);
      await setCron(page, kept.id, EVERY_MINUTE);
      await setCron(page, deleted.id, EVERY_MINUTE);
    });

    const firstSkip =
      await test.step("the next fire skips both schedules' runs and keeps them, and raises an alert for each", async () => {
        const skipped = await waitForSkippedRuns(page, workflow, kept.id);
        await waitForSkippedRuns(page, workflow, deleted.id);
        await waitForASkipAlert(ownerID, kept.id);
        await waitForASkipAlert(ownerID, deleted.id);
        return skipped;
      });

    await test.step("the schedule's view says its runs are skipped, why and how to fix it, and names the removed key; no task was added", async () => {
      await openScheduleInLibrary(page, workflow, kept.name);
      const notice = skippedRunsNotice(page);
      await expect(notice).toBeVisible();
      await expect(
        notice.getByText(
          "The key it used was removed. Edit the schedule and choose another key.",
          { exact: true },
        ),
      ).toBeVisible();
      await expect(notice.getByText(/^Skipping since /)).toBeVisible();
      await expect(
        page.getByText(`${removedKey.title} (deleted)`, { exact: true }),
        "the schedule's input should name the removed key",
      ).toBeVisible();
      // The notice is what the fire did: a fire that adds a run leaves none.
      expect(
        await listRunIDs(page, workflow),
        "a skipped fire should add no task",
      ).toEqual([]);
    });

    await test.step("the other schedule, its runs skipped too, is deleted from its view", async () => {
      await scheduledList(page)
        .getByText(deleted.name, { exact: true })
        .first()
        .click();
      await expect(page).toHaveURL(new RegExp(`activeItem=${deleted.id}`));
      await expect(skippedRunsNotice(page)).toBeVisible();
      await deleteOpenSchedule(page);
      await expect
        .poll(() => readSchedule(page, workflow, deleted.id), {
          message: "deleting it in the Library should delete the schedule",
        })
        .toBeUndefined();
      scheduleIDs.splice(scheduleIDs.indexOf(deleted.id), 1);
      await openScheduleInLibrary(page, workflow, kept.name);
      await expect(
        page.getByText(deleted.name, { exact: true }),
        "the Library should no longer list the deleted schedule",
      ).toHaveCount(0);
    });

    await test.step("the fire after skips the kept schedule's run again, and it stays listed in the Library and on Home", async () => {
      // Both alerts are pending; the alert engine's next pass decides both.
      await endTheAlertDebounce(ownerID, [kept.id, deleted.id]);
      await waitForTheFireAt(page, workflow, kept.id, firstSkip.next_run_time);
      const listed = await readSchedule(page, workflow, kept.id);
      expect(
        listed?.skipped_runs,
        "the notice should be the first skip's, since and all",
      ).toEqual(firstSkip.skipped_runs);
      // Not a barrier: this skip finds its notice told and writes nothing
      // (#17489), so there is no outcome to wait for, and a poll would stop
      // at its first empty read just as this read does. The guard is the
      // last step's sweep, for any task on the removed key.
      expect(
        await listRunIDs(page, workflow),
        "a skipped fire should add no task",
      ).toEqual([]);
      await openScheduleInLibrary(page, workflow, kept.name);
      await expect(skippedRunsNotice(page)).toBeVisible();
      // Home lists a schedule from when it was made, deleted or not (#17360),
      // so the Library is what shows the schedule was kept.
      await waitForHomeToList(page, kept);
      const card = await openHome(page);
      await expect(
        card.getByText(kept.name, { exact: true }),
        "Home should list the schedule",
      ).toBeVisible();
    });

    const alert =
      await test.step("its owner gets one email, naming the removed key and the fix; the deleted schedule's alert is dropped unsent", async () => {
        const [email] = await waitForEmails(owner.email, 1, {
          matching: isSkipAlert,
          timeout: ALERT_EMAIL_TIMEOUT_MS,
        });
        expect(email, "the alert email").toMatchObject({
          subject: `${workflow.name} is skipping its scheduled runs: the key it used was removed`,
          to: [owner.email],
          tag: "alert",
        });
        const text = (email.text_body ?? "").replace(/\s+/g, " ");
        expect(text, "the alert should name the removed key").toContain(
          `The Firecrawl key “${removedKey.title}” that its schedule “${kept.name}” ran on was removed.`,
        );
        expect(text, "the alert should say how to fix it").toContain(
          "The schedule is kept and skips each run until it has another key: edit the schedule and choose one.",
        );
        expect(
          text,
          "the alert should leave the deleted schedule out",
        ).not.toContain(deleted.name);
        // The pass that sent the email decided this one first.
        expect(
          await waitForTheAlertEngine(
            ownerID,
            deleted.id,
            ONE_MORE_ALERT_PASS_MS,
          ),
          "the deleted schedule's alert should be dropped, not sent",
        ).toEqual(["RESOLVED"]);
        return email;
      });

    const newKey = await createAPIKey(page, `Journey new key ${stamp}`);
    await test.step("the email's link opens the schedule, whose Edit Schedule names the removed key; the key picked there clears the notice", async () => {
      const link = new URL(
        emailLink(
          alert,
          new RegExp(`/library/agents/${workflow.libraryAgentID}\\?`),
        ),
      );
      expect(
        Object.fromEntries(link.searchParams),
        "the email's link should open the schedule",
      ).toMatchObject({ activeTab: "scheduled", activeItem: kept.id });
      await page.goto(link.toString());
      await waitForAgentPageLoad(page);
      await expect(skippedRunsNotice(page)).toBeVisible();

      await page
        .getByRole("button", { name: "Edit schedule", exact: true })
        .first()
        .click();
      const dialog = editScheduleDialog(page);
      await expect(dialog.getByLabel("Name", { exact: true })).toHaveValue(
        kept.name,
      );
      await expect(
        dialog.getByText(
          `A key this schedule uses was deleted: ${removedKey.title}. Choose another key for Firecrawl credentials below.`,
          { exact: true },
        ),
      ).toBeVisible();
      await dialog
        .getByRole("combobox", {
          name: "Select Firecrawl credential",
          exact: true,
        })
        .selectOption(newKey.id);
      await dialog.getByRole("button", { name: "Save", exact: true }).click();
      // Saving waits on the scheduler service, which is slow on a cold stack.
      await expect(dialog).toBeHidden({ timeout: 30_000 });

      await page.reload();
      await waitForAgentPageLoad(page);
      await expect(
        page.getByText(newKey.title, { exact: true }),
        "the schedule's input should show the new key",
      ).toBeVisible();
      await expect(
        skippedRunsNotice(page),
        "the new key should clear the notice",
      ).toHaveCount(0);
      const fixed = await readSchedule(page, workflow, kept.id);
      expect(fixed?.skipped_runs ?? null).toBeNull();
      expect(fixed?.input_credentials[workflow.credentialsInput]).toMatchObject(
        { id: newKey.id },
      );
    });

    await test.step("the next fire runs the workflow on the new key; no fire while the key was gone left a task, a notice or another alert", async () => {
      // A run tells each open page to read the onboarding again.
      await page.goto("about:blank");
      const [{ id: runID }] = await waitForAScheduledRun(page, workflow);
      // So that no later fire adds a run while the checks below look.
      await setCron(page, kept.id, FAR_OFF_CRON);
      const run = await waitForRunToEnd(page, workflow, runID);
      expect(run.status, "the run on the new key should complete").toBe(
        "COMPLETED",
      );
      expect(run.credential_inputs?.[workflow.credentialsInput]).toMatchObject({
        id: newKey.id,
      });
      // A fire while the key was gone would have added its task on the
      // removed key. Any other task is a fire on the new key, and one more
      // can land before the schedule is moved off.
      expect(
        (await listRuns(page, workflow))
          .filter(
            (listed) =>
              listed.credential_inputs?.[workflow.credentialsInput]?.id !==
              newKey.id,
          )
          .map((listed) => listed.id),
        "no fire while the key was gone should have added a task",
      ).toEqual([]);
      expect(
        (await readSchedule(page, workflow, kept.id))?.skipped_runs ?? null,
        "the run should leave no notice",
      ).toBeNull();
      expect(
        await skipAlertStatuses(ownerID, kept.id),
        "the fires together should raise one alert",
      ).toEqual(["SENT"]);
      expect(
        (await capturedEmails(owner.email)).filter(isSkipAlert).map(subjectOf),
        "the owner should be emailed once",
      ).toEqual([alert.subject]);
      await openScheduleInLibrary(page, workflow, kept.name);
      await expect(skippedRunsNotice(page)).toHaveCount(0);
      await tasksTab(page).click();
      await expect(
        taskStatus(page.getByTestId(`library-run-item-${runID}`), "completed"),
      ).toBeVisible();
      await expect(
        taskStatus(page, "failed"),
        "the Library should list no failed task",
      ).toHaveCount(0);
    });
  });

  test.describe("a schedule whose owner is out of credits", () => {
    const noAdmin = adminGrantUnavailable();
    test.skip(Boolean(noAdmin), noAdmin);
    // Pinned to #17497, it fails on every run, and on a deployed stack each
    // failure's trace keeps the temporary admin's password and session.
    test.skip(
      !isLocalStack(),
      "pinned to #17497, so it runs against a local stack only until that is fixed",
    );
    test.skip(
      !creditsAreOn(),
      "credits are off on this stack (ENABLE_CREDIT), so no owner runs out of them",
    );

    test(
      "is kept, and a fire skips its run without adding a failed task",
      { annotation: issue(17497) },
      async ({ page, admin, scheduleIDs }) => {
        // One fire while pinned; once #17497 is fixed, the fire after it too.
        // On top, room for the longest wait, the first fire's, to run out.
        test.setTimeout(360_000);
        // A user the test makes: the debit below stays, so it must never
        // land on an account the journeys reuse (PLAYWRIGHT_JOURNEY_EMAIL).
        const owner = await provisionNewJourneyUser(page);
        const ownerID = owner.id;
        if (!ownerID) throw new Error(`no user id for ${owner.email}`);
        await page.goto("about:blank");
        const graphID = await createAgent(
          page,
          createUniqueAgentName("Journey unpaid schedule"),
        );
        const response = await page.request.post(
          `/api/proxy/api/graphs/${graphID}/schedules`,
          {
            data: {
              name: "Unpaid schedule",
              cron: FAR_OFF_CRON,
              inputs: {},
              timezone: TIMEZONE,
            },
          },
        );
        expect(
          response.ok(),
          `creating the schedule failed: ${response.status()}`,
        ).toBe(true);
        const schedule = (await response.json()) as Schedule;
        scheduleIDs.push(schedule.id);
        // Only now: making a first schedule earns onboarding credits.
        await emptyTheBalance(admin.page, page, ownerID);
        await setCron(page, schedule.id, EVERY_MINUTE);
        // Read again right before the fire: nothing may have refilled it.
        expect(
          await getCreditBalance(page),
          "the owner's balance as the schedule's fire is awaited",
        ).toBe(0);

        // A task, on dev; a skip with a notice, once #17497 is fixed.
        const { runs } = await waitForTheFireOutcome(
          page,
          { graphID },
          schedule.id,
        );
        expect(
          await readSchedule(page, { graphID }, schedule.id),
          "the schedule should be kept",
        ).toBeDefined();
        // Only #17497 may pass for the pinned bug: a task the fire added is
        // one the executor refused for want of credits. A task that ran is
        // another bug, and fails here.
        const ended = await waitForRunsToEnd(
          page,
          { graphID },
          runs.map((listed) => listed.id),
        );
        for (const task of ended) {
          expect(task.status, `task ${task.id} should have failed`).toBe(
            "FAILED",
          );
          expect(task.stats?.error, `why task ${task.id} failed`).toContain(
            "At least 1 credit must be available to run this workflow",
          );
        }
        const pinned = pinKnownFailure(
          "#17497: a schedule whose owner is out of credits adds a failed task at every tick",
          "a fire should skip its run, adding no task, while its owner has no credits",
        );
        expect(
          runs.map((listed) => listed.id),
          pinned,
        ).toEqual([]);

        // Once #17497 is fixed: the schedule says why its runs are skipped,
        // as a removed key's does, and its owner is told once, and still
        // once after the fire after it.
        const skipping = await readSchedule(page, { graphID }, schedule.id);
        expect(skipping, "the schedule should still be kept").toBeDefined();
        expect(
          skipping!.skipped_runs,
          "the schedule should say its runs are skipped",
        ).toBeTruthy();
        await expect
          .poll(() => tellings(ownerID), {
            message:
              "the owner should be told, by a zero-balance or skipped-runs alert",
            timeout: 30_000,
          })
          .toHaveLength(1);
        await waitForTheFireAt(
          page,
          { graphID },
          schedule.id,
          skipping!.next_run_time,
        );
        expect(
          await tellings(ownerID),
          "the owner should be told once, a fire later too",
        ).toHaveLength(1);
      },
    );
  });
});

function subjectOf(email: CapturedEmail) {
  return email.subject;
}

/** The alerts that tell the owner a schedule's runs are skipped. */
async function tellings(ownerID: string) {
  return (await alertCauses(ownerID)).filter(
    (cause) => cause === "ZERO_BALANCE" || cause === "SCHEDULE_SKIPPED",
  );
}

/**
 * Deletes a schedule a test left, or says why it couldn't. One already gone
 * counts as deleted. One it can't delete is moved to fire once in four years,
 * so a long-lived stack stops firing it.
 */
async function deleteLeftoverSchedule(page: Page, scheduleID: string) {
  const url = `/api/proxy/api/schedules/${scheduleID}`;
  const deleted = await answer(() => page.request.delete(url));
  if (deleted === "ok" || deleted === "gone") return undefined;
  const movedOff = await answer(() =>
    page.request.patch(url, { data: { cron: FAR_OFF_CRON } }),
  );
  const then =
    movedOff === "ok"
      ? "moved it to fire once in four years"
      : movedOff === "gone"
        ? "it is gone after all"
        : `moving it off: ${movedOff}`;
  return `deleting schedule ${scheduleID}: ${deleted}; ${then}`;
}

/** How a request went: "ok", "gone" (a 404), or what went wrong. Never
 * throws, as it runs at teardown. */
async function answer(send: () => Promise<APIResponse>) {
  try {
    const response = await send();
    if (response.ok()) return "ok";
    if (response.status() === 404) return "gone";
    return `${response.status()}`;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return message.split("\n")[0];
  }
}

async function whileSchedulerIsOut(page: Page, check: () => Promise<void>) {
  await page.route(SCHEDULE_READS, (route) =>
    route.request().method() === "GET"
      ? route.fulfill({
          status: 503,
          headers: { "Retry-After": "15", [INJECTED.name]: INJECTED.value },
          contentType: "application/json",
          body: JSON.stringify({
            message: "Failed to process GET /api/schedules",
            detail:
              "Schedules are temporarily unavailable. Try again in a moment.",
            hint: "Retry in 15 seconds.",
          }),
        })
      : route.fallback(),
  );
  try {
    await check();
  } finally {
    await page.unroute(SCHEDULE_READS);
  }
}

function nextRunText(page: Page) {
  return page.getByText("Next run", { exact: true }).locator("xpath=..");
}

async function openSchedule(page: Page, name: string) {
  await page.getByRole("tab", { name: /^Scheduled/ }).click();
  await page.getByText(name, { exact: true }).first().click();
  await expect(page.getByText("Next run", { exact: true })).toBeVisible();
}

async function selectOption(
  page: Page,
  trigger: ReturnType<Page["locator"]>,
  option: string,
) {
  await trigger.click();
  await page.getByRole("option", { name: option, exact: true }).click();
}

async function listSchedules(page: Page, graphId: string) {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${graphId}/schedules`,
  );
  expect(response.ok(), `listing schedules: ${response.status()}`).toBe(true);
  return (await response.json()) as Schedule[];
}

// A run that will change no more, or that waits on a reviewer: the poll
// stops on either, so the test fails fast with the status the run is in. Not
// INCOMPLETE, which every run starts as before it's queued.
const RUN_SETTLED = /^(COMPLETED|FAILED|TERMINATED|REVIEW)$/;

// The id of the agent's first run, or "" while it has none. The list is
// newest first, so that is its last entry.
async function firstRunId(page: Page, graphId: string): Promise<string> {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${graphId}/executions`,
  );
  expect(response.ok(), `listing runs: ${response.status()}`).toBe(true);
  const { executions } = (await response.json()) as {
    executions: { id: string }[];
  };
  return executions.at(-1)?.id ?? "";
}

async function runStatus(
  page: Page,
  graphId: string,
  runId: string,
): Promise<string> {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${graphId}/executions/${runId}`,
  );
  expect(response.ok(), `reading the run: ${response.status()}`).toBe(true);
  return ((await response.json()) as { status: string }).status;
}

async function deleteSchedule(
  page: Page,
  scheduleId: string,
  { soft = false } = {},
) {
  const url = `/api/proxy/api/schedules/${scheduleId}`;
  if (!soft) {
    const response = await page.request.delete(url);
    expect(
      response.ok(),
      `deleting the schedule failed: ${response.status()}`,
    ).toBe(true);
    return;
  }
  // Cleanup after a failure: record its own failure, never throw over the
  // one that brought the test here.
  try {
    const response = await page.request.delete(url);
    expect
      .soft(response.ok(), `deleting the schedule failed: ${response.status()}`)
      .toBe(true);
  } catch (error) {
    expect.soft(error, "deleting the schedule threw").toBeUndefined();
  }
}

async function onlySchedule(page: Page, graphId: string) {
  const schedules = await listSchedules(page, graphId);
  expect(schedules).toHaveLength(1);
  return schedules[0];
}

// The scheduler must evaluate the cron in the user's timezone: the next run
// is a Monday-to-Friday date at exactly the wall-clock time they picked.
function expectWeekdayAt(schedule: Schedule, hour: number, minute: number) {
  const parts = Object.fromEntries(
    new Intl.DateTimeFormat("en-US", {
      timeZone: TIMEZONE,
      weekday: "short",
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    })
      .formatToParts(new Date(schedule.next_run_time))
      .map((p) => [p.type, p.value]),
  );
  expect(["Mon", "Tue", "Wed", "Thu", "Fri"]).toContain(parts.weekday);
  expect([Number(parts.hour), Number(parts.minute)]).toEqual([hour, minute]);
}

async function setTimezone(page: Page) {
  const response = await page.request.post(
    "/api/proxy/api/auth/user/timezone",
    { data: { timezone: TIMEZONE } },
  );
  expect(response.ok(), "setting the user's timezone failed").toBe(true);
}

async function createAgent(page: Page, name: string): Promise<string> {
  const response = await page.request.post("/api/proxy/api/graphs", {
    data: {
      source: "upload",
      graph: {
        name,
        description: "Stores a value, for the schedules journey",
        is_active: true,
        nodes: [
          {
            id: "store",
            block_id: STORE_VALUE_BLOCK_ID,
            input_default: { input: "scheduled" },
            metadata: { position: { x: 0, y: 0 } },
            input_links: [],
            output_links: [],
          },
        ],
        links: [],
      },
    },
  });
  expect(response.ok(), `creating the agent failed: ${response.status()}`).toBe(
    true,
  );
  return (await response.json()).id;
}
