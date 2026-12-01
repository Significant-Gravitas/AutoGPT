import { fakeAPIKey, uniqueStamp } from "./credentials";
import { type Expert, isPath, MODEL_TURN_TIMEOUT } from "./experts";
import { capturedEmails, emailLink, waitForEmails } from "./fake-postmark";
import { expect, test as base } from "./fixtures";
import { pinKnownFailure } from "./known-failure";
import editScript from "./model-scripts/routine-edit.json";
import forecastScript from "./model-scripts/routine-forecast.json";
import reportScript from "./model-scripts/routine-report.json";
import statusScript from "./model-scripts/routine-status-check.json";
import offScript from "./model-scripts/routine-switch-off.json";
import onScript from "./model-scripts/routine-switch-on.json";
import {
  askInChat,
  awaitingAfter,
  countRuns,
  expectNoRunSince,
  expectNoRunStarts,
  hireExpert,
  homeRecentWork,
  maturePausedAlert,
  nextAlertPass,
  readAlert,
  readRoutine,
  readStreak,
  REQUEST_TIMEOUT,
  type Routine,
  routineJobs,
  setUpRoutine,
  stopRoutines,
  verifyAddress,
  waitForAlertPass,
  waitForPause,
  waitForQuietThread,
  waitForRunStart,
  waitForRuns,
  waitForThread,
} from "./routines";
import {
  expectEachTurnOnce,
  type ModelScript,
  readJournal,
  readJournalForKey,
  requireScriptedModel,
  scriptedRun,
} from "./scripted-model";

// An expert's routines: the scheduled turns it runs for its owner. The owner
// sets one up in the expert's chat, and every run lands in a thread of its
// own. Each routine here runs every minute, so a step that waits for a run
// waits up to a minute for it to start.

const REPORT: ModelScript = reportScript;
const OFF: ModelScript = offScript;
const ON: ModelScript = onScript;
const EDIT: ModelScript = editScript;
const REPORT_TEXT = REPORT.turns[0].text ?? "";
// What a run of each routine says last, whether its step worked or not.
const STATUS_TEXT = (statusScript as ModelScript).turns[1].text ?? "";
const FORECAST_TEXT = (forecastScript as ModelScript).turns[1].text ?? "";

// A private address, which the platform refuses to fetch, and one it trusts:
// the stack's fake services (TRUST_ENDPOINTS_FOR_REQUESTS).
const UNREACHABLE_PAGE = "http://10.255.255.1/status";
const REACHABLE_PAGE = "http://scripted-model:4010/healthz";
const RESUME = /\/api\/proxy\/api\/schedules\/followups\/[^/?]+\/resume$/;
// A routine runs every minute, so a step can open its thread as a run ends.
// The page's resume of that run then finds its stream trimmed, and the chat
// seeds from the checkpoint this 409 carries, as the reconnect journey does.
const TRIMMED_RESUME = {
  status: 409,
  method: "GET",
  url: /\/api\/chat\/sessions\/[^/]+\/stream\?turn=/,
};

// A hire, three chats and two runs, with a minute in between while paused.
const LIFECYCLE_TIMEOUT = 480_000;
// A hire, three failed runs, the alert pass after the email while paused, and
// the run after the fix.
const FAILING_TIMEOUT = 720_000;
// The alert engine's pass runs once a minute; its email then waits in the
// notification queue.
const ALERT_EMAIL_TIMEOUT = 150_000;

// The expert a test hires. Its routines run every minute, so whatever state
// the test leaves them in, its teardown stops them.
const test = base.extend<{ expert: Expert }>({
  expert: async ({ page, journeyUser: _user }, provide) => {
    const expert = await hireExpert(page);
    try {
      await provide(expert);
    } finally {
      await stopRoutines(page, expert.id);
    }
  },
});

test.describe("routines journey", () => {
  // Set here rather than in each test: the hire, in the fixture, counts too.
  test.describe.configure({ timeout: LIFECYCLE_TIMEOUT });
  test.use({ expectedResponses: [TRIMMED_RESUME] });
  test.beforeAll(requireScriptedModel);

  test("a routine set up in its expert's chat runs in a thread of its own, and pausing, resuming and deleting it do what they say", async ({
    page,
    expert,
  }) => {
    const report = scriptedRun("routine-report");
    const title = `Morning check ${uniqueStamp()}`;
    const setUp = await setUpRoutine(page, expert, {
      title,
      instructions: `Report on how the list is going. ${report.marker}`,
    });
    let routine: Routine = setUp.routine;
    const jobs = await routineJobs(page, routine.id);

    await test.step("the Scheduled page lists it, every minute, and Home lists it under the expert", async () => {
      expect(jobs, "the routine should have one job").toHaveLength(1);
      const [job] = jobs;
      expect(job.cron).toBe("* * * * *");
      await page.goto("/library/followups");
      const row = page.locator(`[data-followup-id="${job.id}"]`);
      await expect(row).toBeVisible();
      await expect(row.getByText("Every minute")).toBeVisible();
      // Recorded a moment after the expert's tool call answers.
      await expect
        .poll(() => homeRecentWork(page, expert), {
          message: "Home's Recent work should list the routine",
        })
        .toContain(`schedule: Switched on '${title}'`);
    });

    let threadID = "";
    let runs = 0;
    let pausedTurn = "";
    await test.step("its first run lands in a thread of its own, which the owner opens", async () => {
      threadID = await waitForThread(routine.id);
      await waitForRuns(page, threadID, REPORT_TEXT, 1);
      await page.goto(`/copilot?sessionId=${threadID}`);
      await expect(page.getByRole("log").getByText(REPORT_TEXT)).toBeVisible({
        timeout: MODEL_TURN_TIMEOUT,
      });
    });

    await test.step("paused in chat, it has no job and doesn't run", async () => {
      const off = scriptedRun("routine-switch-off");
      await askInChat(
        page,
        setUp.chatID,
        `Please pause the routine "${title}". ${off.marker}`,
        OFF,
      );
      // Watched from the moment the pause is in: a run at the first minute
      // after it fails this.
      pausedTurn = await expectNoRunStarts(page, threadID, Date.now());
      expectEachTurnOnce(await readJournal(off.nonce), OFF);
      routine = await readRoutine(routine.id);
      expect(routine.enabled, "the routine should be off").toBe(false);
      expect(await routineJobs(page, routine.id)).toEqual([]);
      // Quiet since: every run from before the pause has saved its reply.
      runs = await countRuns(page, threadID, REPORT_TEXT);
    });

    await test.step("resumed in chat, it runs again in the same thread", async () => {
      const on = scriptedRun("routine-switch-on");
      await askInChat(
        page,
        setUp.chatID,
        `Please resume the routine "${title}". ${on.marker}`,
        ON,
      );
      expectEachTurnOnce(await readJournal(on.nonce), ON);
      routine = await readRoutine(routine.id);
      expect(routine.enabled, "the routine should be on again").toBe(true);
      expect(routine.sessionID, "it keeps its thread").toBe(threadID);
      await waitForRunStart(threadID, pausedTurn);
      await waitForRuns(page, threadID, REPORT_TEXT, runs + 1);
    });

    await test.step("deleted from the Scheduled page, it leaves no job behind and reads as off", async () => {
      const [resumed] = await routineJobs(page, routine.id);
      expect(resumed, "the resumed routine should have a job").toBeTruthy();
      await page.goto("/library/followups");
      const row = page.locator(`[data-followup-id="${resumed.id}"]`);
      await expect(row).toBeVisible();
      await row.getByRole("button", { name: "Delete follow-up" }).click();
      await page.getByTestId("followup-confirm-delete").click();
      await expect(row).toHaveCount(0);
      expect(await routineJobs(page, routine.id)).toEqual([]);
      expect(
        (await readRoutine(routine.id)).enabled,
        "a routine whose job was deleted should no longer read as on",
      ).toBe(false);
    });
  });

  test("a routine that fails the same way three runs in a row pauses itself and tells its owner once, and fixing it in chat starts it again", async ({
    page,
    expert,
    journeyUser,
  }) => {
    test.setTimeout(FAILING_TIMEOUT);
    await verifyAddress(page, journeyUser.email);
    const check = scriptedRun("routine-status-check");
    const title = `Status check ${uniqueStamp()}`;
    const { routine, chatID } = await setUpRoutine(page, expert, {
      title,
      instructions: `Fetch ${UNREACHABLE_PAGE} and tell me what it says. ${check.marker}`,
    });

    let threadID = "";
    let pausedTurn = "";
    await test.step("its third failed run pauses it", async () => {
      const streak = await waitForPause(routine.id);
      expect(streak).toMatchObject({
        failureKind: "error",
        failureKey: "tool:web_fetch:url_blocked",
        failures: 3,
        told: true,
      });
      threadID = (await readRoutine(routine.id)).sessionID ?? "";
      expect(
        await routineJobs(page, routine.id),
        "a paused routine has no job due",
      ).toEqual([]);
      // The run that paused it was the last: the pause comes as it ends, so
      // no other is in flight or due before the next minute.
      pausedTurn = await waitForQuietThread(page, threadID);
    });

    await test.step("its thread says so once, with the way back", async () => {
      await page.goto(`/copilot?sessionId=${threadID}`);
      const notices = page.getByTestId("scheduled-chat-notice");
      await expect(notices).toHaveCount(1);
      await expect(
        notices.getByText(`Paused: “${title}” keeps failing`),
      ).toBeVisible();
      await expect(
        notices.getByText(
          "Its last 3 runs failed the same way. Open the chat to see the error, then resume.",
        ),
      ).toBeVisible();
      await expect(
        notices.getByRole("button", { name: "Resume", exact: true }),
      ).toBeVisible();
      await expect
        .poll(() => countRuns(page, threadID, STATUS_TEXT), {
          message: "the thread should hold the three failed runs",
        })
        .toBe(3);
    });

    await test.step("the Scheduled page and Home list it as paused", async () => {
      await page.goto("/library/followups");
      const paused = page.locator(`[data-schedule-key="${routine.id}"]`);
      await expect(paused.getByText("Paused: keeps failing")).toBeVisible();
      await expect(
        paused.getByRole("button", { name: `Resume ${title}` }),
      ).toBeVisible();
      await page.goto("/home");
      await expect(
        page.getByText(`Scheduled chat “${title}”`, { exact: true }),
      ).toBeVisible();
    });

    const subject = `${title} paused itself`;
    let passAfterEmail = 0;
    await test.step("one email tells the owner and opens the thread", async () => {
      await maturePausedAlert(routine.id);
      // The alert engine's once-a-minute pass sends it.
      const [email] = await waitForEmails(journeyUser.email, 1, {
        matching: (sent) => sent.subject === subject,
        timeout: ALERT_EMAIL_TIMEOUT,
      });
      expect(email.text_body).toContain(
        "The step “Web fetch” failed on 3 consecutive runs.",
      );
      expect(emailLink(email, /\/copilot\?sessionId=/)).toContain(threadID);
      passAfterEmail = await nextAlertPass();
    });

    await test.step("it doesn't run while paused, and isn't emailed again", async () => {
      // Until a pass after the email has run, the routine still paused: had
      // it sent the alert again, that email would be here by now.
      await waitForAlertPass(passAfterEmail);
      // Minutes since the pause, every one a minute it would have run in.
      await expectNoRunSince(threadID, pausedTurn);
      expect(
        (await capturedEmails(journeyUser.email)).filter(
          (sent) => sent.subject === subject,
        ),
        "one email, however long it stays paused",
      ).toHaveLength(1);
    });

    await test.step("fixed in chat, it is no longer paused, and its next run works", async () => {
      const edit = scriptedRun("routine-edit");
      await askInChat(
        page,
        chatID,
        `The status page moved. Change the routine "${title}" to these ` +
          `instructions: <<<Fetch ${REACHABLE_PAGE} and tell me what it says. ${check.marker}>>> ${edit.marker}`,
        EDIT,
      );
      expectEachTurnOnce(await readJournal(edit.nonce), EDIT);
      // Switched on again, on jobs that fire: the pause is over before any
      // run, as Resume would end it.
      expect(await readStreak(routine.id), "no longer paused").toBeNull();
      expect(await readAlert(routine.id)).toMatchObject({
        status: "RESOLVED",
        sent: true,
      });
      expect(await routineJobs(page, routine.id)).toHaveLength(1);
      // Below the card that said it stopped, its thread says it runs again.
      await page.goto(`/copilot?sessionId=${threadID}`);
      const notices = page.getByTestId("scheduled-chat-notice");
      await expect(notices).toHaveCount(2);
      await expect(
        notices.last().getByText(`Resumed “${title}”`, { exact: true }),
      ).toBeVisible();
      await expect(
        notices.last().getByText("It runs again at its next scheduled time."),
      ).toBeVisible();
      await page.goto("/library/followups");
      await expect(
        page.locator(`[data-schedule-key="${routine.id}"]`),
        "the Scheduled page no longer lists it as paused",
      ).toHaveCount(0);
      await waitForRuns(page, threadID, STATUS_TEXT, 4);
      expect(
        (await fetchResults(check.nonce)).slice(0, 4),
        "the three runs before the fix failed to fetch, the one after it worked",
      ).toEqual([false, false, false, true]);
      expect(
        await readStreak(routine.id),
        "a run that works starts no streak",
      ).toBeNull();
    });
  });

  test.describe("with a missing key", () => {
    // Saving the key on the card resumes the routine, as the connect route
    // already does in the background: whichever comes second finds it
    // running and is answered 404, which the card takes quietly.
    // Two entries go in as [value, options]: Playwright reads any array whose
    // second item is an object as that pair, and would keep the first alone.
    test.use({
      expectedResponses: [
        [TRIMMED_RESUME, { status: 404, method: "POST", url: RESUME }],
        { scope: "test" },
      ],
    });

    test(
      "a routine whose key is gone pauses and says how to reconnect it, and reconnecting lets its next run work",
      {
        annotation: {
          type: "issue",
          description:
            "https://github.com/Significant-Gravitas/AutoGPT/issues/17591",
        },
      },
      async ({ page, expert }) => {
        test.setTimeout(FAILING_TIMEOUT);
        const forecast = scriptedRun("routine-forecast");
        const title = `Forecast ${uniqueStamp()}`;
        const { routine } = await setUpRoutine(page, expert, {
          title,
          instructions: `Write today's forecast with Claude. ${forecast.marker}`,
        });

        let threadID = "";
        await test.step("three runs without the key pause it, naming the connection", async () => {
          const streak = await waitForPause(routine.id);
          expect(streak).toMatchObject({
            failureKind: "connection",
            failureKey: "connection:anthropic",
            provider: "anthropic",
            failures: 3,
          });
          threadID = (await readRoutine(routine.id)).sessionID ?? "";
          await page.goto("/library/followups");
          await expect(
            page
              .locator(`[data-schedule-key="${routine.id}"]`)
              .getByText("Paused: can't use Anthropic"),
          ).toBeVisible();
        });

        const newKey = {
          key: fakeAPIKey(),
          keyName: `Routine key ${uniqueStamp()}`,
        };
        await test.step("the card in its thread reconnects Anthropic, which resumes it", async () => {
          await page.goto(`/copilot?sessionId=${threadID}`);
          const notice = page.getByTestId("scheduled-chat-notice");
          await expect(notice).toHaveCount(1);
          await expect(
            notice.getByText(`Paused: “${title}” can't use Anthropic`),
          ).toBeVisible();
          await expect(
            notice.getByText(
              "Its last 3 runs failed because the Anthropic connection is missing or was refused. Reconnect it and the chat starts again.",
            ),
          ).toBeVisible();
          await notice
            .getByRole("button", { name: "Reconnect Anthropic" })
            .click();
          const dialog = page.getByRole("dialog", {
            name: "Connect a service",
          });
          await expect(
            dialog.getByRole("heading", { name: "Anthropic", exact: true }),
          ).toBeVisible();
          await dialog
            .getByRole("textbox", { name: "Name", exact: true })
            .fill(newKey.keyName);
          await dialog
            .getByRole("textbox", { name: "API key", exact: true })
            .fill(newKey.key);
          const saved = await awaitingAfter(
            page.waitForResponse(
              isPath(
                "POST",
                "/api/proxy/api/integrations/anthropic/credentials",
              ),
              { timeout: REQUEST_TIMEOUT },
            ),
            () => dialog.getByRole("button", { name: "Save API key" }).click(),
          );
          expect(saved.ok(), "saving the key").toBe(true);
          await expect(dialog).toBeHidden();
          await expect.poll(() => readStreak(routine.id)).toBeNull();
          await expect(
            page.getByText(`Resumed “${title}”`, { exact: true }),
          ).toBeVisible();
        });

        await test.step("no email went out, and its next run uses the new key", async () => {
          expect(
            await readAlert(routine.id),
            "fixed within the alert's ten minutes, the pause emails no one",
          ).toMatchObject({ status: "RESOLVED", sent: false });
          // The run after the reconnect, which ends the same way whether its
          // step worked or not.
          await waitForRuns(page, threadID, FORECAST_TEXT, 4);
          const pinned = pinKnownFailure(
            "#17591: the key saved from the card isn't granted to the expert, so the run after the reconnect fails again",
            "the run after the reconnect should call Claude with the new key",
          );
          expect(await readJournalForKey(newKey.key), pinned).toHaveLength(1);
        });
      },
    );
  });
});

/** Whether each run's fetch worked, oldest first, from the journal. */
async function fetchResults(nonce: string) {
  const journal = await readJournal(nonce);
  return journal
    .filter((entry) => entry.kind === "turn" && entry.turn === 2)
    .map((entry) => (entry.checks ?? []).every((check) => check.ok));
}
