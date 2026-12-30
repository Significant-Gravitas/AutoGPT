import type { Page } from "@playwright/test";
import { currentSessionID, expectChatSettled, startChat } from "./copilot-chat";
import { MODEL_TURN_TIMEOUT } from "./experts";
import {
  servedFlags,
  spyOnTasksRequests,
  storedArms,
  taskRows,
} from "./expert-tasks";
import { expect, test } from "./fixtures";
import { yourTasks } from "./home-tasks";
import { finishOttosGreeting, openHome } from "./home-recent-work";
import { type JourneyUser, signUpForOnboarding } from "./journey-user";
import flagOff from "./model-scripts/task-flag-off.json";
import flagOffAgain from "./model-scripts/task-flag-off-again.json";
import starter from "./model-scripts/task-starter.json";
import {
  seedSuggestedTask,
  skipHomeTour,
  startSuggestion,
  storedSuggestions,
  suggestedTasks,
  walkOnboardingWizard,
} from "./onboarding-suggestions";
import {
  expectChargedWhatWasBilled,
  expectEachTurnOnce,
  readJournal,
  requireScriptedModel,
  scriptedRun,
} from "./scripted-model";
import { sendMessage, taskCards } from "./task-card";

// Tasks and the new Home are behind the expert-tasks flag; with it off the
// product must be today's. Every other journey runs with it off and proves
// that by passing unchanged; these two check it directly, for a new user
// through onboarding (J12) and for Home and a chat once every part of the
// tasks build is in (J14): no tasks request from the page, no tasks prompt,
// task block or tools for the model, no task on the record. The flag-on
// journeys are in expert-tasks-journey.spec.ts.

const JOURNEY_TIMEOUT = 180_000;

test.describe("tasks, flag off", () => {
  test.beforeAll(requireScriptedModel);

  test("J12. a new user's onboarding to their first chat from Home is unchanged with tasks off", async ({
    page,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const tasksRequests = spyOnTasksRequests(page);
    const run = scriptedRun("task-starter");
    const title = "Plan my week";
    let user = {} as JourneyUser;
    let sessionID = "";

    await test.step("J12.1 a new user walks the onboarding wizard to Home", async () => {
      user = await signUpForOnboarding(page);
      await walkOnboardingWizard(page);
    });

    await test.step("J12.2 Home greets them with their suggested first task", async () => {
      await seedSuggestedTask(user.id!, {
        title,
        prompt: `Plan my week. ${run.marker}`,
      });
      await page.reload();
      await skipHomeTour(page);
      await expect(
        suggestedTasks(page),
        "Home should greet them with their suggested first tasks",
      ).toBeVisible({ timeout: 30_000 });
      await expect(
        startSuggestion(page, title),
        "Home should offer the suggested task",
      ).toBeVisible({ timeout: 30_000 });
    });

    await test.step("J12.3 picking it starts a chat that Otto answers", async () => {
      await startSuggestion(page, title).click();
      await expect(
        page.getByText(starter.turns[0].text, { exact: true }),
        "Otto should answer the suggested task",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      sessionID = await currentSessionID(page);
      await expectChatSettled(page, sessionID);
      await expect(taskCards(page), "the chat shows no task card").toHaveCount(
        0,
      );
      expect(
        await storedSuggestions(user.id!),
        "the suggestion reads as sent with its chat, as today",
      ).toEqual([{ title, state: "sent", session_id: sessionID }]);
    });

    await test.step("J12.4 back on Home, past Otto's greeting, Recent work shows and no tasks", async () => {
      // While Otto's greeting shows, Home draws neither Recent work nor Your
      // tasks, whatever the flag says; the first chat retires the greeting.
      await openHome(page);
      await expect(yourTasks(page), "no tasks on Home").toHaveCount(0);
    });

    await test.step("J12.5 nothing of tasks: no request, no flag, no task, no arm", async () => {
      await expectTasksOff(page, user.id!, tasksRequests);
    });

    await test.step("J12.6 the model got no tasks prompt or tools, and the turn was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), starter);
      await expectChargedWhatWasBilled(user.id!, [run.nonce]);
    });
  });

  test("J14. Home and a chat are unchanged with tasks off, now every part of tasks is in", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const tasksRequests = spyOnTasksRequests(page);
    const run = scriptedRun("task-flag-off");
    const again = scriptedRun("task-flag-off-again");
    let sessionID = "";

    await test.step("J14.1 Home shows Recent work and no tasks", async () => {
      await finishOttosGreeting(page);
      await openHome(page);
      await expect(yourTasks(page), "no tasks on Home").toHaveCount(0);
    });

    await test.step("J14.2 Otto writes a to-do list and answers, as today", async () => {
      await startChat(page, `Write the weekly report. ${run.marker}`);
      await expect(
        page.getByText(flagOff.turns[1].text!, { exact: true }),
        "Otto should answer",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      sessionID = await currentSessionID(page);
      await expectChatSettled(page, sessionID);
      await expect(taskCards(page), "the chat shows no task card").toHaveCount(
        0,
      );
    });

    await test.step("J14.3 the next message in the chat is answered, and still no task", async () => {
      // With tasks on, the to-do list would have started a task, and this
      // message would carry its <expert_task> block; the script checks it
      // carries none.
      await sendMessage(page, `How is it going? ${again.marker}`);
      await expect(
        page.getByText(flagOffAgain.turns[0].text, { exact: true }),
        "Otto should answer the next message",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      await expect(taskCards(page), "the chat shows no task card").toHaveCount(
        0,
      );
    });

    await test.step("J14.4 back on Home, still no tasks", async () => {
      await openHome(page);
      await expect(yourTasks(page), "no tasks on Home").toHaveCount(0);
    });

    await test.step("J14.5 nothing of tasks: no request, no flag, no task, no arm", async () => {
      await expectTasksOff(page, journeyUser.id!, tasksRequests);
    });

    await test.step("J14.6 the model got no tasks prompt, block or tools, and each turn was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), flagOff);
      expectEachTurnOnce(await readJournal(again.nonce), flagOffAgain);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [run.nonce, again.nonce],
        { followUps: [again.nonce] },
      );
    });
  });
});

/** Tasks off leaves nothing behind: the page asked the tasks API nothing, the
 *  backend serves the flag off and its tasks API answers 404, and the
 *  database holds no task and no stored arm for the user. */
async function expectTasksOff(
  page: Page,
  userID: string,
  tasksRequests: string[],
) {
  expect(tasksRequests, "the page should ask the tasks API nothing").toEqual(
    [],
  );
  const flags = await servedFlags(page);
  // Off reads as absent or false; only an account it is on for gets true.
  expect(flags["expert-tasks"], "the backend serves tasks off").not.toBe(true);
  const home = await page.request.get("/api/proxy/api/tasks/home");
  expect(home.status(), "the tasks API answers as if absent").toBe(404);
  expect(await taskRows(userID), "no task on the record").toEqual([]);
  expect(await storedArms(userID), "no stored arm").toEqual([]);
}
