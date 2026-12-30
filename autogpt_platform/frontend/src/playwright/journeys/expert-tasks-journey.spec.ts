import type { Locator, Page } from "@playwright/test";
import {
  chatTitle,
  currentSessionID,
  expectChatSettled,
  startChat,
} from "./copilot-chat";
import {
  type Expert,
  expectQuestion,
  hireThroughAPI,
  listTemplates,
  MODEL_TURN_TIMEOUT,
  onboardingCard,
  pickOption,
  waitForSetup,
} from "./experts";
import {
  approvalLinks,
  chatReviews,
  chatTasks,
  createChat,
  heldResults,
  type HomeCard,
  type HomeFeed,
  homeFeed,
  routineRow,
  servedFlags,
  type Task,
  taskDetail,
  taskRows,
  taskVersion,
  waitForKeeper,
  waitForTask,
} from "./expert-tasks";
import {
  CAPTURED_EMAIL_DOMAIN,
  type CapturedEmail,
  capturedEmails,
  emailLink,
  QUEUED_EMAIL_TIMEOUT_MS,
  requireCapturedEmail,
  waitForEmails,
} from "./fake-postmark";
import { connectCards } from "./connect-card";
import { expect, serveHostedFlags, test as journeyTest } from "./fixtures";
import type { ExpectedResponse } from "./guard";
import {
  type JourneyUser,
  provisionNewJourneyUser,
  signUpForOnboarding,
} from "./journey-user";
import smallAnswer from "./model-scripts/small-answer.json";
import smallAnswerAgain from "./model-scripts/small-answer-again.json";
import compactionMid from "./model-scripts/task-compaction-mid.json";
import compactionNext from "./model-scripts/task-compaction-next.json";
import compactionStart from "./model-scripts/task-compaction-start.json";
import delegateExpert from "./model-scripts/task-delegate-expert.json";
import delegateOtto from "./model-scripts/task-delegate-otto-note.json";
import handoffExpert from "./model-scripts/task-handoff-expert.json";
import handoffOtto from "./model-scripts/task-handoff-otto.json";
import kickoffQuestion from "./model-scripts/task-kickoff-question.json";
import kickoffSkip from "./model-scripts/task-kickoff-skip.json";
import signInExpert from "./model-scripts/task-signin-expert.json";
import signInOtto from "./model-scripts/task-signin-otto.json";
import fileReply from "./model-scripts/task-file-reply.json";
import pickFinish from "./model-scripts/task-pick-finish.json";
import pickStart from "./model-scripts/task-pick-start.json";
import quickAnswer from "./model-scripts/task-quick-answer.json";
import starterOn from "./model-scripts/task-starter-on.json";
import laterTodo from "./model-scripts/task-later-todo.json";
import todoStart from "./model-scripts/task-todo-start.json";
import todoFinish from "./model-scripts/task-todo-finish.json";
import todoFinishHeld from "./model-scripts/task-todo-finish-held.json";
import todoHeld from "./model-scripts/task-todo-held.json";
import todoOneReply from "./model-scripts/task-todo-one-reply.json";
import todoFirstReply from "./model-scripts/task-todo-first-reply.json";
import unrelatedQuestion from "./model-scripts/task-unrelated-question.json";
import approvalAside from "./model-scripts/task-approval-aside.json";
import approvalFails from "./model-scripts/task-approval-fails.json";
import approvalOne from "./model-scripts/task-approval-one.json";
import approvalsTen from "./model-scripts/task-approvals-ten.json";
import approvalsDeclined from "./model-scripts/task-approvals-declined.json";
import repeatExpert from "./model-scripts/task-repeat-expert.json";
import repeatOtto from "./model-scripts/task-repeat-otto.json";
import repeatOttoRoutine from "./model-scripts/task-repeat-otto-routine.json";
import repeatOttoText from "./model-scripts/task-repeat-otto-text.json";
import wordsFinish from "./model-scripts/task-words-finish.json";
import wordsStart from "./model-scripts/task-words-start.json";
import {
  approveButton,
  expectHalfHome,
  expectHomeWide,
  expectOneTaskInMotion,
  holdHomeFeed,
  holdSeen,
  homeHeading,
  homeSection,
  includeToggle,
  includeToggles,
  partRow,
  showEveryPart,
  isReviewAction,
  openTasksHome,
  readyResult,
  recordHomeReads,
  reviewActionBody,
  starterCard,
  teamMember,
  teamMemberLine,
  yourTasks,
} from "./home-tasks";
import {
  seedSuggestedTasks,
  skipHomeTour,
  startSuggestion,
  walkOnboardingWizard,
} from "./onboarding-suggestions";
import { finishOttosGreeting } from "./home-recent-work";
import {
  expectChargedWhatWasBilled,
  type ModelScript,
  expectEachTurnOnce,
  readJournal,
  releaseHeldReply,
  requireScriptedModel,
  scriptedRun,
} from "./scripted-model";
import {
  chipSteps,
  doneSteps,
  expectDrawnAbove,
  jumpMarkColour,
  nextStepOffer,
  openChat,
  pointerCards,
  recordDoneSteps,
  recordedDoneSteps,
  recordedLeaveAfterReply,
  recordLeaveAfterReply,
  resultLead,
  scheduledNotice,
  sendMessage,
  stuckNotice,
  taskCard,
  taskCards,
  taskChip,
  taskQuotes,
  taskResult,
} from "./task-card";
import { verifyAddress } from "./verified-address";

// Tasks and the new Home (docs/engineering/tasks-and-home.md), end to end
// against the scripted model, with tasks on for each journey's own account
// (set in the journeys stack's fake PostHog, README "Tasks"). Each journey is
// a chain of numbered steps, so a failure names the journey and the step.
// The flag-off journeys are in expert-tasks-flag-off-journey.spec.ts.

// Several model turns, the keeper after each and Home's reads: longer than a
// plain journey, as the other chat journeys are.
const JOURNEY_TIMEOUT = 180_000;
// The keeper writes after the turn has left the executor.
const KEEPER_TIMEOUT = 30_000;

// A chat opened just after its turn finished (a pointer's link, Home, an
// email) resumes the stream, finds its cursor trimmed, and seeds from the
// checkpoint this 409 carries, as the reconnect journey declares.
const RESUMED_AFTER_FINISH: ExpectedResponse = {
  status: 409,
  method: "GET",
  url: /\/api\/chat\/sessions\/[^/]+\/stream\?turn=/,
};
// While a task carries an answer the expert has not replied to, Home reads
// its feed every 5 seconds (and 400 ms after the answer): each read lands
// within 10 seconds of the one before, against 15 while someone only works,
// and the result within a read of the task finishing.
const ANSWERED_READS_WITHIN = 10_000;
const RESULT_AFTER_DONE = 7_000;
// With nothing working, Home reads its feed every minute.
const FEED_MINUTE_READ = 65_000;
// What Otto passes on in journey 18 (task-delegate-otto-note.json): longer
// than a title, so a title cut from it ends mid-sentence.
const DELEGATED_WORK =
  "Please gather the week's sales numbers and write them up as a one-page weekly report";
const TASKS_ON = {
  accountFlags: ["expert-tasks"],
  flagOverrides: { "expert-tasks": true },
  expectedResponses: [RESUMED_AFTER_FINISH],
};
// A repeat every Friday at 8:00, and the button the server words for it
// (`cadence.repeat_button`), whatever the model wrote.
const FRIDAY_AT_EIGHT = {
  cron: "0 8 * * 5",
  button: "Yes, every Friday at 8:00 AM",
};
// Approval cards park only with copilot-auto-mode on; its chats are made in
// Ask first, where platform tools always ask.
const APPROVALS_ON = {
  accountFlags: ["expert-tasks", "copilot-auto-mode"],
  flagOverrides: { "expert-tasks": true, "copilot-auto-mode": true },
  expectedResponses: [RESUMED_AFTER_FINISH],
};

/** A journey's held replies: `hold` before sending the message whose reply
 *  the scripted model holds, `release` once the journey has done what it held
 *  it for. */
interface HeldReplies {
  hold: (nonce: string) => void;
  release: (nonce: string) => Promise<void>;
}

// A yes to a repeat sets up a routine for the expert. A journey that makes
// one lists its expert in `lettingGo`; letting the expert go in the teardown
// pauses the routine, so nothing a journey scheduled outlives it, even when
// the journey times out.
//
// A held reply keeps its chat's turn running until it is released (or the
// scripted model gives up on it after two minutes). The teardown of
// `heldReplies` releases any the journey held and did not release, so a
// journey that fails before its release leaves no turn running.
const test = journeyTest.extend<{
  lettingGo: string[];
  heldReplies: HeldReplies;
}>({
  heldReplies: async ({}, provide) => {
    const unreleased = new Set<string>();
    try {
      await provide({
        hold: (nonce) => {
          unreleased.add(nonce);
        },
        release: async (nonce) => {
          await releaseHeldReply(nonce);
          unreleased.delete(nonce);
        },
      });
    } finally {
      for (const nonce of unreleased) {
        await releaseHeldReply(nonce).catch(() => undefined);
      }
    }
  },
  lettingGo: async ({ page }, provide) => {
    const expertIDs: string[] = [];
    try {
      await provide(expertIDs);
    } finally {
      for (const id of expertIDs) {
        const response = await page.request.delete(
          `/api/proxy/api/experts/${id}`,
        );
        expect
          .soft(
            [204, 404].includes(response.status()),
            `letting expert ${id} go: ${response.status()}`,
          )
          .toBe(true);
      }
    }
  },
});

test.describe("tasks, flag on", () => {
  test.beforeAll(requireScriptedModel);
  test.use(TASKS_ON);

  test("J1. a question that finishes in the reply stays a chat", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const answer = scriptedRun("task-quick-answer");
    const work = scriptedRun("task-later-todo");
    let sessionID = "";
    let taskID = "";

    await test.step("J1.1 tasks are on for the account", async () => {
      await expectTasksOn(page);
    });

    await test.step("J1.2 Otto answers the question in the reply", async () => {
      await startChat(page, `What are two and two? ${answer.marker}`);
      await expect(
        page.getByText(quickAnswer.turns[0].text, { exact: true }),
        "Otto's answer should show",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      sessionID = await currentSessionID(page);
      await expectChatSettled(page, sessionID);
    });

    await test.step("J1.3 the chat has no task, on the page or the record", async () => {
      await expect(
        taskCards(page),
        "the chat should show no task card",
      ).toHaveCount(0);
      const { tasks, pointers } = await chatTasks(page, sessionID);
      expect({ tasks, pointers }).toEqual({ tasks: [], pointers: [] });
      expect(await taskRows(journeyUser.id!), "no task row").toEqual([]);
      const feed = await homeFeed(page);
      expect(
        [...feed.cards.map((card) => card.task), ...feed.finished].filter(
          (task) => task.session_id === sessionID,
        ),
        "Home should hold nothing from the chat",
      ).toEqual([]);
    });

    await test.step("J1.4 real work later in the chat starts its first task from that message, and its card sits under that message's reply from the start", async () => {
      // The sign that the keeper ran past the answer: a task it starts now
      // must start from this message, not from the question.
      const ask = `Now put this week's numbers together. ${work.marker}`;
      heldReplies.hold(work.nonce);
      await sendMessage(page, ask);
      await expect(
        page.getByText(/^I have/),
        "the held reply should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      const task = await waitForTask(
        page,
        sessionID,
        () => true,
        "the to-do list should start a task during the reply",
        KEEPER_TIMEOUT,
      );
      taskID = task.id;
      const card = taskCard(page, task.id);
      const askBubble = page
        .getByText(/^Now put this week's numbers together\./)
        .first();
      const replyStart = page.getByText(laterTodo.turns[0].text!, {
        exact: true,
      });
      await expect(
        card,
        "the chat should show the task's card during the reply",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      // While the reply runs, the message that started the task is still
      // live on the page; the card sits under its reply, never above it
      // (after the earlier answer).
      await expectDrawnAbove(
        askBubble,
        card,
        "while the first reply runs, the card should sit under the message that started the task",
      );
      await expectDrawnAbove(
        replyStart,
        card,
        "while the first reply runs, the card should sit under that message's reply",
      );
      await heldReplies.release(work.nonce);
      await expectChatSettled(page, sessionID);
      await expectDrawnAbove(
        replyStart,
        card,
        "once the reply ends, the card still sits under it",
      );
      const { tasks } = await chatTasks(page, sessionID);
      expect(tasks, "one task in the chat").toHaveLength(1);
      expect(task.origin).toBe("TODO_LIST");
      expect(
        task.start_text,
        "the task starts from the work, not the question",
      ).toBe(ask);
      await expect(taskCards(page), "one task card").toHaveCount(1);
    });

    await test.step("J1.4b the task is named by its own request, not by the chat's first question", async () => {
      // The chat's title is made from its first message, the question. A
      // task that starts at a later message gets a short title of its own.
      await expect
        .poll(
          async () => [
            (await taskDetail(page, taskID)).title,
            await chatTitle(page, sessionID),
          ],
          {
            message:
              "the task should name its own request while the chat keeps the question's title",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual([laterTodo.title, quickAnswer.title]);
      await expect(
        taskCard(page, taskID).getByText(laterTodo.title, { exact: true }),
        "the chat's card names the task's own request",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expect(
        taskCard(page, taskID).getByText(quickAnswer.title, { exact: true }),
        "the card never takes the question's title",
      ).toHaveCount(0);
      const feed = await homeFeed(page);
      const onHome = [
        ...feed.cards.map((card) => card.task),
        ...(feed.in_motion ?? []),
        ...feed.finished,
      ].filter((listed) => listed.id === taskID);
      expect(onHome.length, "Home lists the task").toBeGreaterThan(0);
      expect(
        [...new Set(onHome.map((listed) => listed.title))],
        "Home names the task by its own request",
      ).toEqual([laterTodo.title]);
    });

    await test.step("J1.5 each model turn ran once and was charged as billed", async () => {
      await expectChatSettled(page, sessionID);
      expectEachTurnOnce(await readJournal(answer.nonce), quickAnswer);
      expectEachTurnOnce(await readJournal(work.nonce), laterTodo);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [answer.nonce, work.nonce],
        { followUps: [work.nonce] },
      );
    });
  });

  test("J2. a to-do list becomes a task card whose steps tick and which finishes with a result and a next step", async ({
    page,
    context,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    // dev's to-do bar on too, so its absence with tasks on means something.
    await serveHostedFlags(context, {
      ...TASKS_ON.flagOverrides,
      "task-progress-bar": true,
    });
    const chat = await startReportTask(page, "J2");
    const finish = scriptedRun("task-todo-finish-held");
    let taskID = "";
    // The chat marks the result seen as its card shows Done; that post waits
    // until J2.5b has read Home, so Home still has the result to show.
    const chatSeen = await holdSeen(page, chat.taskID);

    await test.step("J2.3 told to go on, the expert works, its reply held open", async () => {
      taskID = chat.taskID;
      // Ticks wait for the last turn's keeper, so Home's count below needs it
      // done before the next turn starts.
      await waitForKeeper(
        taskID,
        "the keeper should keep the first turn before the next",
      );
      await recordDoneSteps(page);
      heldReplies.hold(finish.nonce);
      await sendMessage(page, `Go on and finish it. ${finish.marker}`);
      // The held turn's words fold into the reply's tool group, so the tick
      // its first call made is what shows the reply under way.
      await expect
        .poll(() => doneSteps(taskCard(page, taskID)), {
          message:
            "the card should tick the first step while the reply is held",
          timeout: MODEL_TURN_TIMEOUT,
        })
        .toEqual([1, 3]);
    });

    await test.step("J2.3a the composer shows a chip naming the task with its card's count, no to-do bar, and the chip goes to the card", async () => {
      const card = taskCard(page, taskID);
      const chip = taskChip(page);
      const title = (await taskDetail(page, taskID)).title
        .trimEnd()
        .replace(/\.+$/, "");
      await expect(chip, "the chip should name the task").toContainText(title);
      await expect
        .poll(async () => [await chipSteps(chip), await doneSteps(card)], {
          message: "the chip's count should be the card's",
        })
        .toEqual([
          [1, 3],
          [1, 3],
        ]);
      expect(
        ((await chip.textContent()) ?? "").replace(title, ""),
        "the chip calls steps steps",
      ).not.toMatch(/tasks?\b/i);
      // dev's bar shows its count as "2/3" and, opened, "Task Progress".
      await expect(
        page.getByText(/^\d+\/3$/),
        "no to-do bar above the message box",
      ).toHaveCount(0);
      await expect(page.getByText("Task Progress")).toHaveCount(0);
      await expect(page.getByText("All tasks complete")).toHaveCount(0);
      await chip.click();
      expect(
        await jumpMarkColour(card),
        "the chip should land on the card and mark it",
      ).not.toMatch(/^(transparent|rgba\(0, 0, 0, 0\))$/);
      await expect(card).toBeInViewport();
    });

    await test.step("J2.3b while the expert works, Home lists the task in motion with the card's step count, and never says You're clear", async () => {
      const counted = await doneSteps(taskCard(page, taskID));
      expect(counted, "the card counts the tick the held reply made").toEqual([
        1, 3,
      ]);
      const [done, total] = counted!;
      // The tick is saved as the reply streams it, not once the reply ends.
      await expect
        .poll(
          async () =>
            ((await homeFeed(page)).in_motion ?? []).map((task) => [
              task.id,
              task.steps_done,
              task.steps_total,
            ]),
          {
            message: "the feed's In motion count should be the card's",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual([[taskID, done, total]]);
      const feed = await homeFeed(page);
      expect(
        feed.team.find((member) => member.expert?.id === chat.expert.id)?.line,
        "the team row says the step the card is on",
      ).toBe("Write the report");
      const home = await context.newPage();
      try {
        await openTasksHome(home);
        await expectOneTaskInMotion(home, total, done);
      } finally {
        await home.close();
      }
      // From here on, the card says the person can leave only while the
      // reply runs (the message box shows Stop).
      await recordLeaveAfterReply(page);
      await heldReplies.release(finish.nonce);
    });

    await test.step("J2.3c the card's steps only moved forward while the expert worked, and it said they can leave only while the reply ran", async () => {
      const card = taskCard(page, taskID);
      await expect(card, "the card should say Done").toHaveAttribute(
        "data-status",
        "done",
        { timeout: MODEL_TURN_TIMEOUT },
      );
      const seen = await recordedDoneSteps(page);
      expect(seen, "the done count should only go up").toEqual(
        [...seen].sort((a, b) => a - b),
      );
      expect(
        seen,
        "a step should tick before the last, not jump from none to all",
      ).toContain(1);
      expect(seen.at(-1), "every step should end done").toBe(3);
      expect(await doneSteps(card)).toEqual([3, 3]);
      await expect(taskCards(page), "still one card").toHaveCount(1);
      expect(
        await recordedLeaveAfterReply(page),
        "once the reply ended, the card should never say You can leave",
      ).toEqual([]);
    });

    await test.step("J2.4 the card leads the result with what the expert found, its points, report.md and the next step as a quiet row", async () => {
      const card = taskCard(page, taskID);
      const result = taskResult(card);
      const offered = (todoFinishHeld as ModelScript).turns[2].tool_calls![0]
        .input;
      await expect(
        resultLead(card),
        "the card leads with what the expert found, as Home does",
      ).toHaveText(offered.found as string, { timeout: KEEPER_TIMEOUT });
      await expect(
        result.getByText(/^Result$/),
        "no Result label above it",
      ).toHaveCount(0);
      await expect(
        result
          .getByRole("list", { name: "What I found" })
          .getByRole("listitem"),
        "its points, in the order given",
      ).toHaveText(offered.points as string[]);
      await expect(
        result.getByRole("button", { name: "Open report.md" }),
        "the result should list report.md",
      ).toBeVisible();
      const offer = nextStepOffer(card).getByRole("group", {
        name: offered.ask as string,
        exact: true,
      });
      await expect(
        offer,
        "the card asks about the next step in a row named by its question",
      ).toBeVisible();
      // The server's words for the repeat, as J2.5 reads them again.
      const { next_step } = await taskDetail(page, taskID);
      const yes = offer.getByRole("button", {
        name: next_step!.button,
        exact: true,
      });
      await expect(
        yes,
        "the next step is a secondary button, never the primary",
      ).toHaveClass(/(^|\s)bg-surface(\s|$)/);
      await expect(yes).not.toHaveClass(/(^|\s)bg-action(\s|$)/);
      const notNow = offer.getByRole("button", {
        name: "Not now",
        exact: true,
      });
      await expect(notNow, "and a ghost Not now").toBeVisible();
      await expect(notNow).not.toHaveClass(/(^|\s)bg-(surface|action)(\s|$)/);
    });

    await test.step("J2.5 the record agrees: done, three of three, the file, what was found, the step offered", async () => {
      await expectChatSettled(page, chat.sessionID);
      const task = await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE",
        "the task should be done",
        KEEPER_TIMEOUT,
      );
      expect(task.origin).toBe("TODO_LIST");
      expect([task.steps_done, task.steps_total]).toEqual([3, 3]);
      expect(task.next_step?.state).toBe("offered");
      expect(task.result?.files.map((file) => file.name)).toEqual([
        "report.md",
      ]);
      const offered = (todoFinishHeld as ModelScript).turns[2].tool_calls![0]
        .input;
      expect(
        [task.result?.found, task.result?.points],
        "the result keeps what the expert found and its points",
      ).toEqual([offered.found, offered.points]);
      expect(
        task.result_lead,
        "the result leads with what the expert found",
      ).toBe(offered.found);
      await expect(
        nextStepOffer(taskCard(page, taskID)).getByRole("button", {
          name: task.next_step!.button,
          exact: true,
        }),
        "the card's button should be the server's words for the repeat",
      ).toBeVisible();
      const detail = await taskDetail(page, taskID);
      expect(
        detail.events.filter((event) => event.kind === "finished"),
        "it finished once",
      ).toHaveLength(1);
    });

    await test.step("J2.5b Home's Ready for you leads the result with what the expert found, then its points, report.md, and the next step as a secondary button", async () => {
      const offered = (todoFinishHeld as ModelScript).turns[2].tool_calls![0]
        .input;
      await expect
        .poll(
          async () =>
            (await homeFeed(page)).cards.find((card) => card.task.id === taskID)
              ?.kind ?? null,
          {
            message: "Home's feed should hold the result",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toBe("result");
      const home = await context.newPage();
      try {
        await openTasksHome(home);
        const result = readyResult(home, offered.found as string);
        await expect(
          result,
          "the result card leads with what the expert found",
        ).toBeVisible({ timeout: KEEPER_TIMEOUT });
        await expect(result.getByRole("heading", { level: 4 })).toHaveText(
          offered.found as string,
        );
        expect(
          await result.getByRole("heading", { level: 4 }).textContent(),
          "Home's result card and the chat's card lead with the same words",
        ).toBe(await resultLead(taskCard(page, taskID)).textContent());
        await expect(
          result
            .getByRole("list", { name: "What I found" })
            .getByRole("listitem"),
          "its points, in the order given",
        ).toHaveText(offered.points as string[]);
        await expect(
          result.getByRole("button", { name: "Open report.md" }),
          "the result lists report.md",
        ).toBeVisible();
        const offer = result.getByRole("group", {
          name: offered.ask as string,
          exact: true,
        });
        // The server's words for the repeat, as J2.5 reads them.
        const { next_step } = await taskDetail(page, taskID);
        const yes = offer.getByRole("button", {
          name: next_step!.button,
          exact: true,
        });
        await expect(yes, "the next step says what will happen").toBeVisible();
        await expect(
          yes,
          "a result's next step is a secondary button, never the primary",
        ).toHaveClass(/(^|\s)bg-surface(\s|$)/);
        await expect(yes).not.toHaveClass(/(^|\s)bg-action(\s|$)/);
        await expect(
          offer.getByRole("button", { name: "Not now", exact: true }),
        ).toBeVisible();
      } finally {
        await home.close();
        await chatSeen.release();
      }
    });

    await test.step("J2.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(finish.nonce), todoFinishHeld);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [chat.nonce, finish.nonce],
        { followUps: [finish.nonce] },
      );
    });
  });

  test("J3. yes to the next step sets up a routine and the task shows Scheduled", async ({
    page,
    journeyUser,
    lettingGo,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const chat = await startReportTask(page, "J3");
    lettingGo.push(chat.expert.id);
    const finish = scriptedRun("task-todo-finish");
    let scheduledID = "";

    await test.step("J3.3 the task finishes and offers a repeat", async () => {
      await sendMessage(page, `Go on and finish it. ${finish.marker}`);
      await expect(
        taskCard(page, chat.taskID),
        "the card should say Done once the turn ends",
      ).toHaveAttribute("data-status", "done", {
        timeout: MODEL_TURN_TIMEOUT,
      });
      await expectChatSettled(page, chat.sessionID);
      await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE" && t.next_step?.state === "offered",
        "the task should be done with its next step offered",
        KEEPER_TIMEOUT,
      );
    });

    await test.step("J3.4 clicking yes answers the step and sets up the routine", async () => {
      const task = (await chatTasks(page, chat.sessionID)).tasks[0];
      const offer = nextStepOffer(taskCard(page, chat.taskID));
      const [response] = await Promise.all([
        page.waitForResponse(
          (r) =>
            r.request().method() === "POST" &&
            new URL(r.url()).pathname ===
              `/api/proxy/api/tasks/${chat.taskID}/next-step`,
        ),
        offer
          .getByRole("button", { name: task.next_step!.button, exact: true })
          .click(),
      ]);
      expect(response.status(), "the answer should land").toBe(200);
      const body = (await response.json()) as {
        next_task: { id: string; status: string } | null;
        routine_id: string | null;
      };
      expect(body.routine_id, "a routine should be set up").toBeTruthy();
      expect(body.next_task?.status).toBe("SCHEDULED");
      scheduledID = body.next_task!.id;
      expect(
        await routineRow(body.routine_id!),
        "the expert's routine is on, repeats as offered and runs in this chat",
      ).toEqual({
        expertId: chat.expert.id,
        crons: [task.next_step!.cron],
        on: true,
        sessionMode: "PINNED",
        sessionId: chat.sessionID,
      });
    });

    await test.step("J3.5 the chat shows the scheduled task with its next run: the weekday, the date and the time", async () => {
      const notice = scheduledNotice(taskCard(page, scheduledID));
      await expect(
        notice,
        "the new task's card should say when it runs",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      // Checked softly, so J3.6 also says how the team row words it.
      await expect
        .soft(
          notice,
          "the card names the weekday, the date and the time, as Next run Fri, Dec 18, 8:00 AM",
        )
        .toHaveText(SCHEDULED_CARD_NEXT_RUN);
      const { tasks } = await chatTasks(page, chat.sessionID);
      expect(
        tasks.map((t) => [t.id === chat.taskID ? "first" : t.id, t.status]),
      ).toEqual([
        ["first", "DONE"],
        [scheduledID, "SCHEDULED"],
      ]);
      const first = tasks.find((t) => t.id === chat.taskID)!;
      expect(first.next_step?.state).toBe("accepted");
    });

    await test.step("J3.6 Home lists it as scheduled and the team row shows the expert scheduled", async () => {
      const feed = await homeFeed(page);
      expect(feed.scheduled.map((t) => t.id)).toContain(scheduledID);
      expect(
        feed.scheduled.find((t) => t.id === scheduledID)?.weeks_in_a_row,
        "a repeat that has not run yet has delivered no week",
      ).toBe(0);
      const member = feed.team.find((m) => m.expert?.id === chat.expert.id);
      expect(member?.state, "the expert should read as scheduled").toBe(
        "scheduled",
      );
      expect(member?.next_run_at).toBeTruthy();
      await openTasksHome(page);
      await expect
        .poll(() => teamMemberLine(page, chat.expert.name), {
          message:
            "Home's team row should say when the expert runs next as the day and time, with no Next",
        })
        .toMatch(NEXT_RUN_TEXT);
      const line = (await teamMemberLine(page, chat.expert.name))!;
      const sameRun = line
        .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
        .replace(/\s/g, "\\s");
      await expect(
        homeSection(page, "Every week").getByRole("listitem"),
        "Every week ends the repeat's row with the same day and time",
      ).toContainText(new RegExp(`${sameRun}$`));
    });

    await test.step("J3.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(finish.nonce), todoFinish);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [chat.nonce, finish.nonce],
        { followUps: [finish.nonce] },
      );
    });
  });

  test("J7. leaving mid-task and coming back: Home shows the result, and its chat opens on the same task", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const chat = await startReportTask(page, "J7");
    const held = scriptedRun("task-todo-held");

    await test.step("J7.3 the expert works on, and its card shows the step in progress", async () => {
      heldReplies.hold(held.nonce);
      await sendMessage(page, `Go on and finish it. ${held.marker}`);
      const card = taskCard(page, chat.taskID);
      await expect
        .poll(() => doneSteps(card), {
          message:
            "the card should tick the first step while the reply is held",
          timeout: MODEL_TURN_TIMEOUT,
        })
        .toEqual([1, 3]);
      await expect(
        page.getByText(/^Nearly there/),
        "the held reply should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
    });

    await test.step("J7.4 the person leaves for Home while the expert works: In motion lists the task with its step count; then the reply finishes", async () => {
      await openTasksHome(page);
      await expectOneTaskInMotion(page, 3);
      // Checked softly, so J7.6b also says what Home shows once it is seen.
      await expectMotionRowAtPhoneWidth(page);
      await heldReplies.release(held.nonce);
      await expectChatSettled(page, chat.sessionID);
    });

    await test.step("J7.5 Home shows the task's result under Ready for you, and marks it seen once shown", async () => {
      let resultCard: HomeCard | undefined;
      await expect
        .poll(
          async () => {
            resultCard = (await homeFeed(page)).cards.find(
              (card) => card.task.id === chat.taskID,
            );
            return resultCard
              ? [resultCard.kind, resultCard.task.status]
              : null;
          },
          {
            message: "Home's feed should hold the result",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual(["result", "DONE"]);
      const seen = page.waitForRequest(
        (request) =>
          request.method() === "POST" &&
          new URL(request.url()).pathname ===
            `/api/proxy/api/tasks/${chat.taskID}/seen`,
        { timeout: KEEPER_TIMEOUT },
      );
      // Handled now, so a reload or a card check that fails first is the
      // step's one error, not followed by this wait's own later.
      void seen.catch(() => undefined);
      await page.reload();
      await expect(
        homeSection(page, "Ready for you").getByRole("button", {
          name: "Open report.md",
        }),
        "Home's result card sits under Ready for you and lists the file",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await seen;
      await expect
        .poll(async () => (await taskDetail(page, chat.taskID)).seen, {
          message: "the result should read as seen",
        })
        .toBe(true);
    });

    await test.step("J7.6 from Home's card, the chat opens on the same task", async () => {
      await yourTasks(page)
        .getByRole("button", { name: "Open in chat", exact: true })
        .click();
      // The chat lives on Home (/copilot sends there).
      await page.waitForURL(
        (url) =>
          ["/copilot", "/home"].includes(url.pathname) &&
          url.searchParams.get("sessionId") === chat.sessionID,
      );
      expect(new URL(page.url()).hash, "the chat opens at the card").toBe(
        `#task-${chat.taskID}`,
      );
      const card = taskCard(page, chat.taskID);
      await expect(card).toHaveAttribute("data-status", "done", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(card).toBeInViewport();
      await expectLandedOnCard(page, chat.taskID, { wheel: false });
      await expect(taskCards(page), "the same one task").toHaveCount(1);
      const { tasks } = await chatTasks(page, chat.sessionID);
      expect(
        tasks.map((t) => t.id),
        "one task in the chat",
      ).toEqual([chat.taskID]);
    });

    await test.step("J7.6b back on Home from the chat, nothing from the last visit shows, and the result seen today stays under Ready for you, no longer new", async () => {
      const read = await holdHomeFeed(page);
      try {
        // Through the sidebar, as a person goes back: a reload would empty
        // the page's cache and hide a feed drawn from the last visit.
        await page
          .locator('[data-sidebar="sidebar"]')
          .getByRole("link", { name: "Home", exact: true })
          .click();
        await page.waitForURL((url) => url.pathname === "/home");
        await read.started;
        const region = yourTasks(page);
        await expect(
          region.getByRole("status", { name: "Loading your tasks" }),
          "Home waits for this visit's own read",
        ).toBeVisible();
        await expect(
          region.getByRole("button", { name: "Open report.md" }),
          "the last visit's result card is not drawn",
        ).toHaveCount(0);
        await expect(
          region.getByText("New", { exact: true }),
          "nothing reads as new",
        ).toHaveCount(0);
      } finally {
        await read.release();
      }
      await expect(
        yourTasks(page).getByRole("status", { name: "Loading your tasks" }),
        "Home's tasks should finish loading",
      ).toHaveCount(0, { timeout: KEEPER_TIMEOUT });
      expect((await taskDetail(page, chat.taskID)).seen).toBe(true);
      const feed = await homeFeed(page);
      const card = feed.cards.find((c) => c.task.id === chat.taskID);
      expect(
        card ? [card.kind, card.task.seen] : null,
        "a result seen today stays in Home's feed, marked seen",
      ).toEqual(["result", true]);
      await expectSeenResultStays(page, "Open report.md");
      await expect
        .poll(() => teamMemberLine(page, chat.expert.name), {
          message: "the expert no longer has a new result",
        })
        .not.toBe("New result");
    });

    await test.step("J7.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(held.nonce), todoHeld);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [chat.nonce, held.nonce],
        { followUps: [held.nonce] },
      );
    });
  });

  test("J8. a compaction in the middle of a task carries on from the right step", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const start = scriptedRun("task-compaction-start");
    const asides = [
      scriptedRun("small-answer"),
      scriptedRun("small-answer-again"),
    ];
    const asideScripts = [smallAnswer, smallAnswerAgain];
    const mid = scriptedRun("task-compaction-mid");
    const next = scriptedRun("task-compaction-next");
    let expert = {} as Expert;
    let sessionID = "";
    let taskID = "";

    await test.step("J8.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J8.2 the expert plans the update and drafts it: a task one step in", async () => {
      sessionID = await createChat(page, { expertID: expert.id });
      await openChat(page, sessionID);
      await sendMessage(page, `Write the client update. ${start.marker}`);
      await expect(
        page.getByText(compactionStart.turns[1].text!, { exact: true }),
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      const task = await waitForTask(
        page,
        sessionID,
        (t) => t.steps_done === 1 && t.steps_total === 3,
        "the to-do list should start a task with the draft done",
        KEEPER_TIMEOUT,
      );
      taskID = task.id;
    });

    await test.step("J8.3 two short exchanges give the chat enough history to compact", async () => {
      for (const [index, aside] of asides.entries()) {
        await sendMessage(
          page,
          `${["Thanks.", "Good."][index]} ${aside.marker}`,
        );
        await expect(
          page.getByText(asideScripts[index].turns[0].text, { exact: true }),
          "the expert should answer",
        ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
        await expectChatSettled(page, sessionID);
      }
    });

    await test.step("J8.4 a reply over the context limit makes the agent compact mid-task, and the turn still finishes", async () => {
      await sendMessage(page, `Check it now. ${mid.marker}`);
      await expect(
        page.getByText(compactionMid.turns[1].text!, { exact: true }),
        "the expert's reply after the compaction should show",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      const journal = await readJournal(mid.nonce);
      expect(
        journal
          .filter((entry) => ["turn", "compaction"].includes(entry.kind))
          .map((entry) => entry.kind),
        "one turn, the compaction, then the next turn, in that order",
      ).toEqual(["turn", "compaction", "turn"]);
      await expect(
        page.getByText("Summarized our earlier messages so I can keep going"),
        "the chat shows the compaction",
      ).toBeVisible();
      const task = await waitForTask(
        page,
        sessionID,
        (t) => t.steps_done === 2,
        "the check's tick should be kept across the compaction",
        KEEPER_TIMEOUT,
      );
      expect(task.id, "still the same task").toBe(taskID);
      expect(task.steps.map((step) => step.state)).toEqual([
        "done",
        "done",
        "doing",
      ]);
      await expect
        .poll(() => doneSteps(taskCard(page, taskID)), {
          message:
            "the card should show two of three done after the compaction",
          timeout: KEEPER_TIMEOUT,
        })
        .toEqual([2, 3]);
    });

    await test.step("J8.5 told to carry on, the expert picks up at the step in progress and finishes", async () => {
      await sendMessage(page, `Carry on. ${next.marker}`);
      await expect(
        page.getByText(compactionNext.turns[1].text!, { exact: true }),
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      const task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "DONE",
        "the task should finish",
        KEEPER_TIMEOUT,
      );
      expect(task.id).toBe(taskID);
      const { tasks } = await chatTasks(page, sessionID);
      expect(tasks, "one task all along").toHaveLength(1);
      const detail = await taskDetail(page, taskID);
      // Oldest first.
      const doneCounts = detail.events
        .filter((event) => event.kind === "step_changed")
        .map((event) => Number(event.data.done));
      expect(doneCounts, "the steps only moved forward").toEqual([2, 3]);
      const card = taskCard(page, taskID);
      await expect(card, "the card should say Done").toHaveAttribute(
        "data-status",
        "done",
        { timeout: KEEPER_TIMEOUT },
      );
      expect(await doneSteps(card), "the card shows every step done").toEqual([
        3, 3,
      ]);
    });

    await test.step("J8.6 each model turn ran once, the compaction once, and all were charged as billed", async () => {
      expectEachTurnOnce(await readJournal(start.nonce), compactionStart);
      for (const [index, aside] of asides.entries()) {
        expectEachTurnOnce(await readJournal(aside.nonce), asideScripts[index]);
      }
      expectEachTurnOnce(await readJournal(mid.nonce), compactionMid);
      expectEachTurnOnce(await readJournal(next.nonce), compactionNext);
      const later = [
        ...asides.map((aside) => aside.nonce),
        mid.nonce,
        next.nonce,
      ];
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [start.nonce, ...later],
        { followUps: later },
      );
    });
  });

  test("J9. Otto hands a task to an expert: a pointer in Otto's chat, the task in the expert's chat", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const otto = scriptedRun("task-handoff-otto");
    const child = scriptedRun("task-handoff-expert");
    let expert = {} as Expert;
    let ottoChat = "";
    let task = {} as Task;

    await test.step("J9.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J9.2 Otto hands the work to the expert", async () => {
      await startChat(
        page,
        `Give this to ${expert.id}: Draft the weekly update ${child.marker} ${otto.marker}`,
      );
      await expect(
        page.getByText(handoffOtto.turns[1].text!, { exact: true }),
        "Otto should say the expert has it",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      ottoChat = await currentSessionID(page);
      await expectChatSettled(page, ottoChat);
    });

    await test.step("J9.3 the task lives in the expert's chat, handed over from Otto's", async () => {
      await expect
        .poll(
          async () => {
            const { tasks, pointers } = await chatTasks(page, ottoChat);
            task = pointers[0];
            return [tasks.length, pointers.length, task?.status ?? null];
          },
          {
            message: "Otto's chat should point at the expert's finished task",
            timeout: MODEL_TURN_TIMEOUT,
          },
        )
        .toEqual([0, 1, "DONE"]);
      expect(task.origin).toBe("HANDOFF");
      expect(task.from_session_id, "handed over from Otto's chat").toBe(
        ottoChat,
      );
      expect(task.expert?.id, "the expert owns it").toBe(expert.id);
      expect(task.session_id, "in a chat of its own").not.toBe(ottoChat);
      const { tasks } = await chatTasks(page, task.session_id);
      expect(
        tasks.map((t) => t.id),
        "the expert's chat holds the task",
      ).toEqual([task.id]);
    });

    await test.step("J9.4 Otto's chat shows a pointer card naming the expert, and showing the finished task marks it seen", async () => {
      const pointer = pointerCards(page);
      await expect(pointer, "one pointer card").toHaveCount(1, {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(pointer).toContainText(expert.name);
      await expect(taskCards(page), "no task card in Otto's chat").toHaveCount(
        0,
      );
      await expect
        .poll(async () => (await taskDetail(page, task.id)).seen, {
          message: "the pointer showing the finished task marks it seen",
          timeout: KEEPER_TIMEOUT,
        })
        .toBe(true);
    });

    await test.step("J9.4b asked what comes next, Otto offers a step: it goes on the task it handed out, and the pointer card offers it", async () => {
      const offered = handoffOtto.turns[2].tool_calls![0].input as Record<
        string,
        string
      >;
      await sendMessage(page, "What comes next for the weekly update?");
      await expect(
        page.getByText(handoffOtto.turns[3].text!, { exact: true }),
        "Otto says where the step is",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, ottoChat);
      const pointer = pointerCards(page);
      const offer = nextStepOffer(pointer).getByRole("group", {
        name: offered.ask,
        exact: true,
      });
      await expect(
        offer,
        "the pointer card offers the step in a quiet row named by its question",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      const yes = offer.getByRole("button", {
        name: offered.button,
        exact: true,
      });
      await expect(yes, "a secondary button, never the primary").toHaveClass(
        /(^|\s)bg-surface(\s|$)/,
      );
      await expect(yes).not.toHaveClass(/(^|\s)bg-action(\s|$)/);
      const { tasks, pointers } = await chatTasks(page, ottoChat);
      expect(tasks, "Otto's chat still has no task of its own").toEqual([]);
      expect(
        pointers.map((t) => [t.id, t.next_step?.state, t.next_step?.button]),
        "the step is stored on the task Otto handed out, as offered",
      ).toEqual([[task.id, "offered", offered.button]]);
      await expect(
        page.getByText(offered.ask, { exact: true }),
        "the offer is on the card, never in Otto's text",
      ).toHaveCount(1);
      await Promise.all([
        page.waitForResponse(
          (r) =>
            r.request().method() === "POST" &&
            new URL(r.url()).pathname ===
              `/api/proxy/api/tasks/${task.id}/next-step`,
        ),
        offer.getByRole("button", { name: "Not now", exact: true }).click(),
      ]);
      await expect(offer, "Not now answers it from here").toHaveCount(0);
      expect((await taskDetail(page, task.id)).next_step?.state).toBe(
        "declined",
      );
    });

    await test.step("J9.5 the pointer card's link opens the expert's chat at the task's card", async () => {
      await pointerCards(page)
        .getByRole("link", { name: `Open ${expert.name}'s chat`, exact: true })
        .click();
      // The chat lives on Home, and the link goes straight there, so the
      // move keeps the card's #task- mark.
      await page.waitForURL(
        (url) =>
          url.pathname === "/home" &&
          url.searchParams.get("sessionId") === task.session_id,
      );
      expect(new URL(page.url()).hash, "the link points at the card").toBe(
        `#task-${task.id}`,
      );
      const card = taskCard(page, task.id);
      await expect(card).toHaveAttribute("data-status", "done", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(card, "the chat opens at the card").toBeInViewport();
      await expect(
        pointerCards(page),
        "the expert's chat shows the task, not a pointer",
      ).toHaveCount(0);
    });

    await test.step("J9.5b in the expert's chat, Otto's hand-over is his note, not the person's bubble", async () => {
      const note = page.getByTestId("sender-note");
      await expect(note, "one note from Otto").toHaveCount(1);
      await expect(note).toContainText("Note from Otto");
      await expect(note).toContainText("Draft the weekly update");
      await expect(
        note.getByRole("link", { name: "Open Otto's chat", exact: true }),
        "the note links back to Otto's chat",
      ).toHaveAttribute("href", `/copilot?sessionId=${ottoChat}`);
      await expect(
        page.locator(".is-user").filter({ hasText: "Draft the weekly update" }),
        "no bubble of the person's holds the hand-over",
      ).toHaveCount(0);
      await expect(
        page.getByTestId("sent-from-badge"),
        "no brand pill",
      ).toHaveCount(0);
    });

    await test.step("J9.6 Home lists the expert's finished task and shows the expert", async () => {
      const feed = await homeFeed(page);
      expect(
        feed.finished
          .filter((finished) => finished.id === task.id)
          .map((finished) => finished.expert?.id),
        "Home lists the finished task as the expert's",
      ).toEqual([expert.id]);
      await openTasksHome(page);
      await expect(
        teamMember(page, expert.name),
        "Home's team row shows the expert",
      ).toBeVisible();
    });

    await test.step("J9.7 each model turn ran once and was charged as billed", async () => {
      await expectChatSettled(page, task.session_id);
      expectEachTurnOnce(await readJournal(otto.nonce), handoffOtto);
      expectEachTurnOnce(await readJournal(child.nonce), handoffExpert);
      // Otto's title request quotes its message, whose first marker is the
      // expert's, so both chats' titles are journaled under the expert's run.
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [otto.nonce, child.nonce],
        { followUps: [otto.nonce] },
      );
    });
  });

  test("J11. Otto emails about a finished task once, and the email's link opens its card", async ({
    page,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    await requireCapturedEmail();
    let user = {} as JourneyUser;

    await test.step("J11.0 a person with a verified address and tasks on", async () => {
      user = await provisionNewJourneyUser(page, {
        emailDomain: CAPTURED_EMAIL_DOMAIN,
        accountFlags: TASKS_ON.accountFlags,
      });
      await verifyAddress(page, user.email);
    });
    const chat = await startReportTask(page, "J11");
    const held = scriptedRun("task-todo-held");

    await test.step("J11.3 the expert finishes while the person is elsewhere in the app", async () => {
      heldReplies.hold(held.nonce);
      await sendMessage(page, `Go on and finish it. ${held.marker}`);
      await expect(page.getByText(/^Nearly there/)).toBeVisible({
        timeout: MODEL_TURN_TIMEOUT,
      });
      // Away from the chat and Home, so nothing marks the result seen.
      await page.goto("/library");
      await heldReplies.release(held.nonce);
      await expectChatSettled(page, chat.sessionID);
      await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE" && !t.seen,
        "the task should finish, its result unseen",
        KEEPER_TIMEOUT,
      );
    });

    let email = {} as CapturedEmail;
    await test.step("J11.4 Otto's email for the finished task arrives", async () => {
      [email] = await waitForEmails(user.email, 1, {
        matching: (sent) => sent.tag === "task_update",
        timeout: QUEUED_EMAIL_TIMEOUT_MS,
      });
      const { title } = await taskDetail(page, chat.taskID);
      expect(email.subject).toBe(`Your result is ready: ${title}`);
      expect(email.to).toEqual([user.email]);
    });

    await test.step("J11.5 the email's link opens the chat at the task's card", async () => {
      // The link names the chat's organization and team as well.
      const link = emailLink(email, /\/copilot\?\S*sessionId=/);
      const url = new URL(link);
      expect(url.searchParams.get("sessionId")).toBe(chat.sessionID);
      expect(
        url.searchParams.get("organizationId"),
        "the link opens the chat in its own organization",
      ).toBeTruthy();
      expect(url.hash, "the link points at the card").toBe(
        `#task-${chat.taskID}`,
      );
      await page.goto(link);
      const card = taskCard(page, chat.taskID);
      expect(
        await jumpMarkColour(card),
        "the card's mark shows while it has focus",
      ).not.toMatch(/^(transparent|rgba\(0, 0, 0, 0\))$/);
      await expect(card).toHaveAttribute("data-status", "done", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(card).toBeInViewport();
    });

    await test.step("J11.6 one email for the finished task, never two", async () => {
      await expect
        .poll(async () => (await taskDetail(page, chat.taskID)).seen, {
          message: "the chat should mark the result seen",
        })
        .toBe(true);
      const detail = await taskDetail(page, chat.taskID);
      expect(
        detail.events.filter((event) => event.kind === "email_sent"),
        "the task's state was told once",
      ).toHaveLength(1);
      expect(
        (await capturedEmails(user.email)).filter(
          (sent) => sent.tag === "task_update",
        ),
        "one task email",
      ).toHaveLength(1);
    });

    await test.step("J11.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(held.nonce), todoHeld);
      await expectChargedWhatWasBilled(user.id!, [chat.nonce, held.nonce], {
        followUps: [held.nonce],
      });
    });
  });

  test("J10. an unrelated question in the chat while a task is open does not change the task", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const chat = await startReportTask(page, "J10");
    const question = scriptedRun("task-unrelated-question");

    await test.step("J10.3 the person asks something else and gets an answer", async () => {
      const versionBefore = await waitForKeeper(
        chat.taskID,
        "the keeper should have kept the task after its first turn",
      );
      const before = await taskDetail(page, chat.taskID);
      await sendMessage(
        page,
        `By the way, what is the capital of France? ${question.marker}`,
      );
      await expect(
        page.getByText(unrelatedQuestion.turns[0].text, { exact: true }),
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, chat.sessionID);
      await waitForKeeper(
        chat.taskID,
        "the keeper should read the chat past the answer",
      );
      const after = await taskDetail(page, chat.taskID);
      expect(
        await taskVersion(chat.taskID),
        "the keeper should make one write, of how far it read",
      ).toBe(versionBefore + 1);
      expect(
        pick(after),
        "the task should read the same: title, status, steps, standing",
      ).toEqual(pick(before));
      expect(
        after.events.filter(
          (event) =>
            !before.events.some((old) => old.id === event.id) &&
            ["status_changed", "step_changed"].includes(event.kind),
        ),
        "no status or step change after the question",
      ).toEqual([]);
      const { tasks } = await chatTasks(page, chat.sessionID);
      expect(
        tasks.map((t) => t.id),
        "no new task",
      ).toEqual([chat.taskID]);
      await expect(taskCards(page)).toHaveCount(1);
    });

    await test.step("J10.4 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(question.nonce), unrelatedQuestion);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [chat.nonce, question.nonce],
        { followUps: [question.nonce] },
      );
    });
  });

  test("J17. work shows on Home during the first reply", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-todo-first-reply");
    const ask = `Plan the team offsite. ${run.marker}`;
    let expert = {} as Expert;
    let sessionID = "";
    let taskID = "";

    await test.step("J17.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J17.2 while the first reply is still held, the chat shows the task its to-do list started", async () => {
      sessionID = await createChat(page, { expertID: expert.id });
      await openChat(page, sessionID);
      heldReplies.hold(run.nonce);
      await sendMessage(page, ask);
      await expect(
        page.getByText(/^Working through/),
        "the held reply should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      const task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "WORKING" && t.steps_total === 3,
        "the to-do list should start a working task during the reply",
        KEEPER_TIMEOUT,
      );
      taskID = task.id;
      expect(task.origin).toBe("TODO_LIST");
      expect(task.expert?.id, "the task is the expert's").toBe(expert.id);
      expect(task.start_text).toBe(ask);
      await expect(
        taskCard(page, taskID),
        "the chat should show the task's card during the reply",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expect(taskCards(page), "one task card").toHaveCount(1);
      await expect(
        page.getByText(todoFirstReply.turns[1].text!, { exact: true }),
        "the reply is still held",
      ).toHaveCount(0);
    });

    await test.step("J17.2b while the reply is still held, the sidebar names the chat by its title, not Untitled chat", async () => {
      await expect
        .poll(() => chatTitle(page, sessionID), {
          message: "the chat's title should land during the reply",
          timeout: KEEPER_TIMEOUT,
        })
        .toBe(todoFirstReply.title);
      await expect(
        page
          .locator('[data-sidebar="sidebar"]')
          // dev's sidebar links name the chat's organization and team too.
          .locator(`a[href^="/home?"][href*="sessionId=${sessionID}"]`),
        "the sidebar should name the chat during the reply",
      ).toHaveText(todoFirstReply.title!, { timeout: KEEPER_TIMEOUT });
      await expect(
        page.getByText(todoFirstReply.turns[1].text!, { exact: true }),
        "the reply is still held",
      ).toHaveCount(0);
    });

    await test.step("J17.3 Home lists the task in motion and shows the expert working while the reply is held, never Ready or clear", async () => {
      const feed = await homeFeed(page);
      const row = feed.team.find((member) => member.expert?.id === expert.id);
      expect(row?.state, "the team row has the expert working").toBe("working");
      expect(feed.summary.working, "one task in motion").toBe(1);
      expect(
        feed.in_motion?.map((task) => task.id),
        "the feed lists the task in motion",
      ).toEqual([taskID]);
      await openTasksHome(page);
      const line = await teamMemberLine(page, expert.name);
      expect(line, "Home's team row never says Ready").not.toBe("Ready");
      expect(line, "Home's team row says what the expert works on").toBe(
        row?.line ?? "Working",
      );
      await expectOneTaskInMotion(page, 3);
    });

    await test.step("J17.4 once the reply ends, the chat still has the one task", async () => {
      await heldReplies.release(run.nonce);
      await expectChatSettled(page, sessionID);
      await waitForKeeper(taskID, "the keeper should keep the same task");
      const { tasks } = await chatTasks(page, sessionID);
      expect(
        tasks.map((t) => t.id),
        "one task in the chat",
      ).toEqual([taskID]);
      expect(await taskRows(journeyUser.id!), "one task row").toHaveLength(1);
    });

    await test.step("J17.5 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), todoFirstReply);
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce]);
    });

    await test.step("J17.6 the task's title is the chat's own, the one the sidebar shows", async () => {
      // The task started during the reply with the ask cut off; the chat's
      // title lands in the background and the chat's first task takes it.
      await expect
        .poll(
          async () => [
            await chatTitle(page, sessionID),
            (await taskDetail(page, taskID)).title,
          ],
          {
            message: "the task should take the chat's title once it lands",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual([todoFirstReply.title, todoFirstReply.title]);
      // Home has been open since J17.3; the card is in the chat.
      await openChat(page, sessionID);
      await expect(
        taskCard(page, taskID).getByText(todoFirstReply.title!, {
          exact: true,
        }),
        "the chat's card says the same",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
    });
  });

  test("J18. Otto delegates: the task is in the expert's thread, Otto's chat points to it, the file comes back", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const otto = scriptedRun("task-delegate-otto-note");
    const child = scriptedRun("task-delegate-expert");
    let expert = {} as Expert;
    let ottoChat = "";
    let task = {} as Task;

    await test.step("J18.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J18.2 Otto delegates the work to the expert and does not wait for it", async () => {
      heldReplies.hold(child.nonce);
      await startChat(
        page,
        `Ask ${expert.id} for this: ${DELEGATED_WORK} ${child.marker} ${otto.marker}`,
      );
      await expect(
        page.getByText(delegateOtto.turns[1].text!, { exact: true }),
        "Otto should say the expert is on it",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      ottoChat = await currentSessionID(page);
      await expectChatSettled(page, ottoChat);
    });

    await test.step("J18.3 while the expert works, the task is theirs, in their thread, given from Otto's chat", async () => {
      await expect
        .poll(
          async () =>
            (await readJournal(child.nonce)).filter(
              (entry) => entry.kind === "turn",
            ).length,
          {
            message: "the expert's closing reply should be held",
            timeout: MODEL_TURN_TIMEOUT,
          },
        )
        .toBe(2);
      const { tasks, pointers } = await chatTasks(page, ottoChat);
      expect(tasks, "Otto's chat has no task of its own").toEqual([]);
      expect(pointers, "Otto's chat points to one task").toHaveLength(1);
      task = pointers[0];
      expect(task.status, "the task works while the expert does").toBe(
        "WORKING",
      );
      expect(task.origin).toBe("HANDOFF");
      expect(task.from_session_id, "given from Otto's chat").toBe(ottoChat);
      expect(task.expert?.id, "the expert owns it").toBe(expert.id);
      expect(task.session_id, "in the expert's thread").not.toBe(ottoChat);
      const thread = await chatTasks(page, task.session_id);
      expect(
        thread.tasks.map((t) => t.id),
        "the expert's thread holds the task",
      ).toEqual([task.id]);
    });

    await test.step("J18.3b the task and the expert's chat share one short title, never Otto's instruction cut off", async () => {
      // Otto's instruction is longer than a title and his note runs to two
      // paragraphs: the task's plain title is the instruction cut off.
      await expect
        .poll(
          async () => [
            (await taskDetail(page, task.id)).title,
            await chatTitle(page, task.session_id),
          ],
          {
            message:
              "the task and the expert's chat should have the same short title",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual([delegateExpert.title, delegateExpert.title]);
      const feed = await homeFeed(page);
      expect(
        (feed.in_motion ?? [])
          .filter((listed) => listed.id === task.id)
          .map((listed) => listed.title),
        "Home's In motion names the task by its short title",
      ).toEqual([delegateExpert.title]);
      const pointer = pointerCards(page);
      await expect(
        pointer,
        "Otto's pointer card names the task by its short title",
      ).toContainText(delegateExpert.title, { timeout: KEEPER_TIMEOUT });
      await expect(
        pointer,
        "the pointer card never shows the instruction cut off",
      ).not.toContainText(DELEGATED_WORK.slice(0, 30));
    });

    await test.step("J18.4 Otto's chat shows a pointer card naming the expert, not a task card", async () => {
      const pointer = pointerCards(page);
      await expect(pointer, "one pointer card").toHaveCount(1, {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(pointer).toContainText(expert.name);
      await expect(taskCards(page), "no task card in Otto's chat").toHaveCount(
        0,
      );
    });

    await test.step("J18.5 Home shows the expert working while the work runs, never Ready", async () => {
      const feed = await homeFeed(page);
      const row = feed.team.find((member) => member.expert?.id === expert.id);
      expect(row?.state, "the team row has the expert working").toBe("working");
      expect(feed.summary.working, "one task in motion").toBe(1);
      await openTasksHome(page);
      const line = await teamMemberLine(page, expert.name);
      expect(line, "Home's team row never says Ready").not.toBe("Ready");
      expect(line, "Home's team row says the expert works").toBe(
        row?.line ?? "Working",
      );
    });

    await test.step("J18.6 once the expert's reply ends, the task is Done with report.md, on the pointer and on Home", async () => {
      await heldReplies.release(child.nonce);
      await expectChatSettled(page, task.session_id);
      await expect
        .poll(
          async () => {
            const { pointers } = await chatTasks(page, ottoChat);
            const done = pointers.find((pointer) => pointer.id === task.id);
            return [
              done?.status ?? null,
              (done?.result?.files ?? []).map((file) => file.name),
            ];
          },
          {
            message: "Otto's pointer should read Done with the expert's file",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual(["DONE", ["report.md"]]);
      const resultCard = (await homeFeed(page)).cards.find(
        (card) => card.task.id === task.id,
      );
      expect(
        resultCard ? [resultCard.kind, resultCard.task.status] : null,
        "Home's feed holds the result",
      ).toEqual(["result", "DONE"]);
      await page.reload();
      await expect(
        homeSection(page, "Ready for you").getByRole("button", {
          name: "Open report.md",
        }),
        "Home's result card sits under Ready for you and lists the file",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await openChat(page, ottoChat);
      const pointer = pointerCards(page);
      await expect(pointer).toHaveAttribute("data-status", "done", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(pointer).toContainText(
        `The result is in ${expert.name}'s chat.`,
      );
    });

    await test.step("J18.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(otto.nonce), delegateOtto);
      expectEachTurnOnce(await readJournal(child.nonce), delegateExpert);
      // Otto's title request quotes its message, whose first marker is the
      // expert's, so both chats' titles are journaled under the expert's run.
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [otto.nonce, child.nonce],
        { followUps: [otto.nonce] },
      );
    });
  });

  test("J19. an expert's opening question needs you", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-kickoff-question");
    const script = kickoffQuestion as ModelScript;
    const [outcome, calendar] = script.turns[0].tool_calls![0].input.steps as {
      question: string;
      options: string[];
    }[];
    let expert = {} as Expert;
    let sessionID = "";
    let task = {} as Task;

    await test.step("J19.1 tasks are on and an expert is hired that nobody has talked to yet", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
      // The platform writes the kickoff message itself, so the script's
      // marker rides in the expert's voice, which the system prompt carries.
      await addToVoice(page, expert.id, run.marker);
    });

    await test.step("J19.2 opening their first chat sends the kickoff, whose card asks which outcome to start with", async () => {
      await page.goto(`/copilot?expertId=${expert.id}&kickoff=1`);
      const card = onboardingCard(page.getByRole("log"));
      await expect(
        card.getByRole("progressbar", { name: "Setup progress" }),
        "the kickoff should open the onboarding card",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectQuestion(card, "Question 1 of 2", outcome.question);
      sessionID = await currentSessionID(page);
      await expectChatSettled(page, sessionID);
    });

    await test.step("J19.3 the card is the expert's task, waiting on your answer, titled Getting started", async () => {
      task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "NEEDS_YOU",
        "the opening question should start a task that needs you",
        KEEPER_TIMEOUT,
      );
      expect(task.origin).toBe("WAITING");
      expect(task.title).toBe("Getting started");
      expect(task.waiting_on).toBe("Your answer");
      expect(task.expert?.id, "the task is the expert's").toBe(expert.id);
      expect((await chatTasks(page, sessionID)).tasks, "one task").toHaveLength(
        1,
      );
    });

    await test.step("J19.4 Home's team row says the expert needs you, never Ready, and a card names them", async () => {
      const feed = await homeFeed(page);
      const row = feed.team.find((member) => member.expert?.id === expert.id);
      expect(row?.state, "the team row has the expert needing you").toBe(
        "needs_you",
      );
      const card = feed.cards.find((c) => c.task.id === task.id);
      expect(card?.kind, "a card asks for the answer").toBe("question");
      expect(card?.task.expert?.id, "the card is the expert's").toBe(expert.id);
      const region = await openTasksHome(page);
      await expect
        .poll(() => teamMemberLine(page, expert.name), {
          message: "Home's team row should say the expert needs you",
          timeout: KEEPER_TIMEOUT,
        })
        .toBe("Needs you");
      const article = region.getByRole("article", { name: card!.ask });
      await expect(article, "Home's card names the expert").toContainText(
        expert.name,
      );
      // Checked softly, so the card's width is checked too.
      expect
        .soft(card?.ask, "the card's headline is the expert's first question")
        .toBe(outcome.question);
      expect
        .soft(card?.options ?? [], "its choices stay in the chat")
        .toEqual([]);
      await expect
        .soft(
          article.getByRole("button", {
            name: "Answer in the chat",
            exact: true,
          }),
          "the card is answered in the chat",
        )
        .toBeVisible();
      await expect
        .soft(
          article.getByRole("button", { name: outcome.options[0] }),
          "no choice is offered on Home",
        )
        .toHaveCount(0);
      // With no steps it has nothing on its right: half of Home, as a lone
      // result is.
      await expectHalfHome(article, page);
    });

    await test.step("J19.4b from Home's card, the chat opens with the question in view, not the task card under it", async () => {
      const card = (await homeFeed(page)).cards.find(
        (c) => c.task.id === task.id,
      );
      await yourTasks(page)
        .getByRole("article", { name: card!.ask })
        .getByRole("button", { name: /^(Answer in the chat|Open in chat)$/ })
        .first()
        .click();
      await page.waitForURL(
        (url) => url.searchParams.get("sessionId") === sessionID,
      );
      await expect(
        taskCard(page, task.id),
        "the chat should open with the task's card",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      const log = page.getByRole("log");
      await expectScrollSettled(log);
      await expect
        .poll(() => log.evaluate((el) => el.scrollTop), {
          message:
            "the wrapper around the chat's scroll area should not be scrolled",
          timeout: 5_000,
        })
        .toBe(0);
      const question = onboardingCard(log).getByRole("radiogroup", {
        name: outcome.question,
      });
      await expect(
        question,
        "the open question should be wholly in view",
      ).toBeInViewport({ ratio: 1, timeout: 5_000 });
      // The chip floats over the chat's first row, so it may cover the top
      // edge of the opening card, as on dev; the question itself is clear.
      const [questionBox, pillBox] = await Promise.all([
        question.boundingBox(),
        page
          .getByTestId("expert-thread-header")
          .locator(":scope > div > div")
          .first()
          .boundingBox(),
      ]);
      expect(
        questionBox!.y,
        "the open question should start under the Expert's header pill",
      ).toBeGreaterThanOrEqual(pillBox!.y + pillBox!.height);
    });

    await test.step("J19.5 answering the card with a reply that starts nothing closes the task quietly: no card, nothing finished, and Home asks nothing", async () => {
      await openChat(page, sessionID);
      const card = onboardingCard(page.getByRole("log"));
      await expectQuestion(card, "Question 1 of 2", outcome.question);
      await pickOption(card, outcome.options[0]);
      await expectQuestion(card, "Question 2 of 2", calendar.question);
      await pickOption(card, calendar.options[0]);
      await card.getByRole("button", { name: "Send answers" }).click();
      await expect(
        page.getByText(script.turns[2].text!, { exact: true }),
        "the expert should reply to the answers",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      await expectClosedQuietly(page, sessionID, task.id, expert.id);
    });

    await test.step("J19.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), script);
      // The kickoff message is the platform's, hidden, with no marker of its
      // own (the marker rides in the voice), so no title request names the
      // run: the chat's stored title shows it asked for one.
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce], {
        kickoffs: { [run.nonce]: sessionID },
      });
    });
  });

  test("J20. a reply that saves a file becomes a finished task", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-file-reply");
    const ask = `Write up this week's numbers as a report. ${run.marker}`;
    let expert = {} as Expert;
    let sessionID = "";
    let task = {} as Task;

    await test.step("J20.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J20.2 asked for a report, the expert saves report.md in one reply, with no to-do list, while the person is elsewhere", async () => {
      sessionID = await createChat(page, { expertID: expert.id });
      await openChat(page, sessionID);
      heldReplies.hold(run.nonce);
      await sendMessage(page, ask);
      await expect(
        page.getByText(/^This week's/),
        "the closing words should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      expect(
        (await chatTasks(page, sessionID)).tasks,
        "a saved file starts nothing during the reply",
      ).toEqual([]);
      // Away from the chat and Home, so nothing marks the result seen.
      await page.goto("/library");
      await heldReplies.release(run.nonce);
      await expectChatSettled(page, sessionID);
    });

    await test.step("J20.3 the reply is a finished task with report.md, named by the ask", async () => {
      task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "DONE" && !t.seen,
        "the reply that saved a file should be a finished task, unseen",
        KEEPER_TIMEOUT,
      );
      expect(task.origin).toBe("FILE");
      expect(task.expert?.id, "the task is the expert's").toBe(expert.id);
      expect(task.start_text).toBe(ask);
      expect(task.result?.files.map((file) => file.name)).toEqual([
        "report.md",
      ]);
      expect((await chatTasks(page, sessionID)).tasks, "one task").toHaveLength(
        1,
      );
      expect(await taskRows(journeyUser.id!), "one task row").toHaveLength(1);
    });

    await test.step("J20.4 Home shows the result with report.md", async () => {
      const card = (await homeFeed(page)).cards.find(
        (c) => c.task.id === task.id,
      );
      expect(
        card ? [card.kind, card.task.status] : null,
        "Home's feed holds the result",
      ).toEqual(["result", "DONE"]);
      const region = await openTasksHome(page);
      await expect(
        region.getByRole("button", { name: "Open report.md" }),
        "Home's result card lists the file",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expectHalfHome(
        homeSection(page, "Ready for you").getByRole("article").first(),
        page,
      );
    });

    await test.step("J20.5 the chat's card is done and has the file", async () => {
      await openChat(page, sessionID);
      const card = taskCard(page, task.id);
      await expect(card, "the card should say Done").toHaveAttribute(
        "data-status",
        "done",
        { timeout: KEEPER_TIMEOUT },
      );
      await expect(
        taskResult(card).getByRole("button", { name: "Open report.md" }),
        "the card's result lists report.md",
      ).toBeVisible();
    });

    await test.step("J20.5b back on Home, the result seen today stays under Ready for you without New, and the quiet day's idea has compact buttons", async () => {
      await expect
        .poll(async () => (await taskDetail(page, task.id)).seen, {
          message: "the result should read as seen",
          timeout: KEEPER_TIMEOUT,
        })
        .toBe(true);
      await openTasksHome(page);
      const feed = await homeFeed(page);
      const card = feed.cards.find((c) => c.task.id === task.id);
      expect
        .soft(
          card ? [card.kind, card.task.seen] : null,
          "a result seen today stays in Home's feed, marked seen",
        )
        .toEqual(["result", true]);
      await expectSeenResultStays(page, "Open report.md", { soft: true });
      expect(
        feed.idea?.ask,
        "nothing needs the person and nothing is new: the day offers an idea",
      ).toBeTruthy();
      await expectCompactIdeaButtons(page, feed.idea!.ask);
    });

    await test.step("J20.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), fileReply);
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce]);
    });
  });
  test("J25. an expert asks for an app sign-in on work Otto gave it: Needs you at once, naming the app; finishing another way ends Done", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const otto = scriptedRun("task-signin-otto");
    const child = scriptedRun("task-signin-expert");
    // The stack has no platform model keys: the expert's AI Text Generator
    // run on Claude asks the person to connect Anthropic, while "Draft the
    // summary" is the step in progress.
    const ask = "Connect Anthropic so I can draft the summary?";
    let expert = {} as Expert;
    let ottoChat = "";
    let task = {} as Task;

    await test.step("J25.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J25.2 Otto delegates the summary to the expert and does not wait for it", async () => {
      heldReplies.hold(child.nonce);
      await startChat(
        page,
        `Ask ${expert.id} for this: Summarize the new posts ${child.marker} ${otto.marker}`,
      );
      await expect(
        page.getByText(signInOtto.turns[1].text!, { exact: true }),
        "Otto should say the expert is on it",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      ottoChat = await currentSessionID(page);
      await expectChatSettled(page, ottoChat);
    });

    await test.step("J25.3 the expert's chat asks to connect Anthropic while its reply goes on", async () => {
      await expect
        .poll(
          async () =>
            (await readJournal(child.nonce)).filter(
              (entry) => entry.kind === "turn",
            ).length,
          {
            message: "the expert's reply after the sign-in card should be held",
            timeout: MODEL_TURN_TIMEOUT,
          },
        )
        .toBe(2);
      const { pointers } = await chatTasks(page, ottoChat);
      expect(pointers, "Otto's chat points to one task").toHaveLength(1);
      task = pointers[0];
      expect(task.expert?.id, "the expert owns it").toBe(expert.id);
      await openChat(page, task.session_id);
      const log = page.getByRole("log");
      await expect(
        connectCards(log),
        'the expert\'s chat shows "Connect your apps"',
      ).toHaveText("Connect your apps", { timeout: MODEL_TURN_TIMEOUT });
      await expect(
        log
          .getByText("Anthropic", { exact: true })
          .filter({ visible: true })
          .first(),
        "the card names Anthropic",
      ).toBeVisible();
    });

    await test.step("J25.4 Home: the task needs you the moment the sign-in shows, naming the app", async () => {
      await expect
        .poll(
          async () => {
            const feed = await homeFeed(page);
            const card = feed.cards.find((c) => c.task.id === task.id);
            return {
              card: card ? [card.kind, card.ask] : null,
              needsYou: feed.summary.needs_you ?? null,
              working: feed.summary.working,
            };
          },
          {
            message:
              "while the expert's reply runs, Home should ask for the sign-in by the app's name, and count it as needing you, not in motion",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual({ card: ["setup", ask], needsYou: 1, working: 0 });
      const feed = await homeFeed(page);
      const row = feed.team.find((member) => member.expert?.id === expert.id);
      expect(row?.state, "the team row has the expert needing you").toBe(
        "needs_you",
      );
      await openTasksHome(page);
      await expect(
        homeSection(page, "Needs you").getByRole("article", { name: ask }),
        "Home's card under Needs you names the app",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expect(
        homeHeading(page),
        "Home never says nothing needs you while the sign-in waits",
      ).not.toContainText("Nothing needs you");
    });

    await test.step("J25.5 the expert's chat and Otto's pointer read Needs you, naming the app", async () => {
      await openChat(page, task.session_id);
      const card = taskCard(page, task.id);
      await expect(card, "the expert's card needs you").toHaveAttribute(
        "data-status",
        "needs_you",
        { timeout: KEEPER_TIMEOUT },
      );
      await expect(card).toContainText("I need you to connect Anthropic.");
      await openChat(page, ottoChat);
      const pointer = pointerCards(page);
      await expect(pointer, "Otto's pointer needs you").toHaveAttribute(
        "data-status",
        "needs_you",
        { timeout: KEEPER_TIMEOUT },
      );
      await expect(pointer).toContainText(
        "Waiting on you to connect Anthropic",
      );
    });

    await test.step("J25.6 the expert finishes without the sign-in: the task is Done with summary.md, under Ready for you", async () => {
      await heldReplies.release(child.nonce);
      await expectChatSettled(page, task.session_id);
      await expect
        .poll(
          async () => {
            const { tasks } = await chatTasks(page, task.session_id);
            const done = tasks.find((t) => t.id === task.id);
            return [
              done?.status ?? null,
              done?.waiting_on ?? null,
              (done?.result?.files ?? []).map((file) => file.name),
            ];
          },
          {
            message:
              "work that finished without the sign-in should close it and end Done",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual(["DONE", null, ["summary.md"]]);
      // Before Otto's chat is opened: its pointer marks the result seen.
      const feed = await homeFeed(page);
      expect(
        feed.cards
          .filter((card) => card.task.id === task.id)
          .map((card) => card.kind),
        "Home's feed holds the result and no sign-in card",
      ).toEqual(["result"]);
      await openTasksHome(page);
      await expect(
        homeSection(page, "Ready for you").getByRole("button", {
          name: "Open summary.md",
        }),
        "Home's result card sits under Ready for you and lists the file",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await openChat(page, task.session_id);
      const card = taskCard(page, task.id);
      await expect(card, "the expert's card says Done").toHaveAttribute(
        "data-status",
        "done",
        { timeout: KEEPER_TIMEOUT },
      );
      expect(await doneSteps(card), "every step is ticked").toEqual([4, 4]);
      await expect(
        card,
        "no sign-in ask beside a full set of ticked steps",
      ).not.toContainText(/connect|waiting/i);
    });

    await test.step("J25.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(otto.nonce), signInOtto);
      expectEachTurnOnce(await readJournal(child.nonce), signInExpert);
      // Otto's title request quotes its message, whose first marker is the
      // expert's, so both chats' titles are journaled under the expert's run.
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [otto.nonce, child.nonce],
        { followUps: [otto.nonce] },
      );
    });
  });

  test("J24. Open in chat from a result lands on its card in a chat with two tasks, and the chat still scrolls", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const chat = await startReportTask(page, "J24");
    const finish = scriptedRun("task-todo-held");
    const oneReply = scriptedRun("task-todo-one-reply");
    let secondID = "";
    // The card's link, as Home and Otto's email give it.
    const link = () => `/copilot?sessionId=${chat.sessionID}#task-${secondID}`;

    await test.step("J24.3 told to go on, the expert finishes the first task in the chat, with no step after it", async () => {
      heldReplies.hold(finish.nonce);
      await sendMessage(page, `Go on and finish it. ${finish.marker}`);
      await expect(
        page.getByText(/^Nearly there/),
        "the expert should be nearly done",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await heldReplies.release(finish.nonce);
      await expect(
        page.getByText(todoHeld.turns[2].text!, { exact: true }),
        "the expert should sum up the first task",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, chat.sessionID);
      await waitForTask(
        page,
        chat.sessionID,
        (t) => t.id === chat.taskID && t.status === "DONE",
        "the first task should be done",
        KEEPER_TIMEOUT,
      );
    });

    await test.step("J24.4 asked for this week's summary, the expert plans it, saves it and ticks every step in one reply while the person is elsewhere: a second task, the last thing in the chat", async () => {
      heldReplies.hold(oneReply.nonce);
      await sendMessage(
        page,
        `Write this week's summary as a file. ${oneReply.marker}`,
      );
      await expect(
        page.getByText(/^All done/),
        "the closing words should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      // Away from the chat and Home, so nothing marks the result seen.
      await page.goto("/library");
      await heldReplies.release(oneReply.nonce);
      await expectChatSettled(page, chat.sessionID);
      const second = await waitForTask(
        page,
        chat.sessionID,
        (t) =>
          t.id !== chat.taskID &&
          t.status === "DONE" &&
          t.steps_total === 3 &&
          !t.seen,
        "the new to-do list should be a second task, finished in its reply and not yet seen",
        KEEPER_TIMEOUT,
      );
      secondID = second.id;
    });

    await test.step("J24.5 from Home's result card, Open in chat opens the chat on that card", async () => {
      let card: HomeCard | undefined;
      await expect
        .poll(
          async () => {
            card = (await homeFeed(page)).cards.find(
              (c) => c.task.id === secondID,
            );
            return card?.kind ?? null;
          },
          {
            message: "Home's feed should hold the second result",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toBe("result");
      await openTasksHome(page);
      const result = readyResult(page, card!.ask).first();
      await expect(
        result,
        "the result card sits under Ready for you",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await result
        .getByRole("button", { name: "Open in chat", exact: true })
        .click();
      await page.waitForURL(
        (url) => url.searchParams.get("sessionId") === chat.sessionID,
      );
      // Checked softly, so the link's own landing below is checked too.
      await expectLandedOnCard(page, secondID, { soft: true });
    });

    await test.step("J24.6 the card's link, opened at 1280 wide as Otto's email or a reload opens it, lands with the card's heading in view under the Expert's header, nothing pushed up, and the wheel scrolls the chat", async () => {
      await page.goto(link());
      await expectLandedOnCard(page, secondID);
    });

    await test.step("J24.7 at 390 wide, the link lands the same way", async () => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto(link());
      await expectLandedOnCard(page, secondID);
    });

    await test.step("J24.8 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(finish.nonce), todoHeld);
      expectEachTurnOnce(await readJournal(oneReply.nonce), todoOneReply);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [chat.nonce, finish.nonce, oneReply.nonce],
        { followUps: [finish.nonce, oneReply.nonce] },
      );
    });
  });

  test("J21. a finished comparison leads with the expert's pick, its finding first and one caveat last", async ({
    page,
    context,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const start = scriptedRun("task-pick-start");
    const finish = scriptedRun("task-pick-finish");
    // The test script's step 2 request.
    const ask = `Research three tools for scheduling social posts, then write a one-page comparison as a file. Plan it as a to-do list first. ${start.marker}`;
    // The expert's last words name the pick in bold; its next step gives
    // three points (a caveat, a finding, a caveat) and no sentence of its own
    // on what it found.
    const pick = "My pick is Buffer.";
    const given = (pickFinish as ModelScript).turns[2].tool_calls![0].input
      .points as string[];
    const points = [given[1], given[0]];
    let expert = {} as Expert;
    let sessionID = "";
    let taskID = "";

    await test.step("J21.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J21.2 asked for the comparison, the expert writes a to-do list and the chat shows its task", async () => {
      sessionID = await createChat(page, { expertID: expert.id });
      await openChat(page, sessionID);
      await sendMessage(page, ask);
      await expect(
        page.getByText(pickStart.turns[1].text!, { exact: true }),
        "the expert should say it started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      const task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "WORKING" && t.steps_total === 3,
        "the to-do list should start a working task with three steps",
        KEEPER_TIMEOUT,
      );
      expect(task.expert?.id, "the task is the expert's").toBe(expert.id);
      expect(task.start_text).toBe(ask);
      taskID = task.id;
      await waitForKeeper(
        taskID,
        "the keeper should keep the first turn before the next",
      );
    });

    // The chat marks the result seen as its card shows Done; that post waits
    // until Home has been read, so Home still has the result to show.
    const chatSeen = await holdSeen(page, taskID);
    try {
      await test.step("J21.3 told to go on, the expert ticks every step, saves the comparison and names its pick in its last words", async () => {
        await sendMessage(page, `Go on and finish it. ${finish.marker}`);
        await expect(
          page.getByText(/^I compared Buffer, Hootsuite and Later/),
          "the expert's last words should show",
        ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
        await expectChatSettled(page, sessionID);
        const task = await waitForTask(
          page,
          sessionID,
          (t) => t.status === "DONE",
          "the task should be done",
          KEEPER_TIMEOUT,
        );
        expect([task.steps_done, task.steps_total]).toEqual([3, 3]);
        expect(task.result?.files.map((file) => file.name)).toEqual([
          "scheduling-tools.md",
        ]);
        await expect
          .poll(
            async () =>
              (await homeFeed(page)).cards.find(
                (card) => card.task.id === taskID,
              )?.kind ?? null,
            {
              message: "Home's feed should hold the result",
              timeout: KEEPER_TIMEOUT,
            },
          )
          .toBe("result");
      });

      await test.step("J21.4 Home's Ready for you leads the result with the expert's pick, then its finding and one caveat, last", async () => {
        const home = await context.newPage();
        try {
          await openTasksHome(home);
          const result = homeSection(home, "Ready for you")
            .getByRole("article")
            .filter({
              has: home.getByRole("button", {
                name: "Open scheduling-tools.md",
                exact: true,
              }),
            });
          await expect(
            result,
            "the result card lists the comparison",
          ).toBeVisible({ timeout: KEEPER_TIMEOUT });
          await expect(
            result.getByRole("heading", { level: 4 }),
            "the card leads with the expert's pick, not that the task finished",
          ).toHaveText(pick);
          await expect(
            result
              .getByRole("list", { name: "What I found" })
              .getByRole("listitem"),
            "its finding first, then one caveat",
          ).toHaveText(points);
          await expect(result.getByText(/^I finished/)).toHaveCount(0);
          await expect(
            readyResult(home, pick),
            "the card is named by the pick",
          ).toBeVisible();
        } finally {
          await home.close();
        }
      });

      await test.step("J21.5 the chat's card leads with the same pick and points", async () => {
        const card = taskCard(page, taskID);
        await expect(card, "the card should say Done").toHaveAttribute(
          "data-status",
          "done",
        );
        await expect(
          resultLead(card),
          "the card leads with the expert's pick, as Home does",
        ).toHaveText(pick);
        await expect(
          taskResult(card)
            .getByRole("list", { name: "What I found" })
            .getByRole("listitem"),
          "its finding first, then one caveat",
        ).toHaveText(points);
      });
    } finally {
      await chatSeen.release();
    }

    await test.step("J21.6 the record agrees: what was found is the pick, and the points are in that order", async () => {
      const task = await taskDetail(page, taskID);
      expect({
        found: task.result?.found,
        lead: task.result_lead,
        points: task.result?.points,
      }).toEqual({ found: pick, lead: pick, points });
    });

    await test.step("J21.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(start.nonce), pickStart);
      expectEachTurnOnce(await readJournal(finish.nonce), pickFinish);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [start.nonce, finish.nonce],
        { followUps: [finish.nonce] },
      );
    });
  });

  test("J26. skipping an expert's opening questions closes its task quietly", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-kickoff-skip");
    const script = kickoffSkip as ModelScript;
    const [outcome] = script.turns[0].tool_calls![0].input.steps as {
      question: string;
      options: string[];
    }[];
    let expert = {} as Expert;
    let sessionID = "";
    let task = {} as Task;

    await test.step("J26.1 tasks are on and an expert is hired that nobody has talked to yet", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
      // The platform writes the kickoff message itself, so the script's
      // marker rides in the expert's voice, which the system prompt carries.
      await addToVoice(page, expert.id, run.marker);
    });

    await test.step("J26.2 the opening question is a task that needs you, and its card has no to-do line", async () => {
      await page.goto(`/copilot?expertId=${expert.id}&kickoff=1`);
      const onboarding = onboardingCard(page.getByRole("log"));
      await expect(
        onboarding.getByRole("progressbar", { name: "Setup progress" }),
        "the kickoff should open the onboarding card",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectQuestion(onboarding, "Question 1 of 2", outcome.question);
      sessionID = await currentSessionID(page);
      await expectChatSettled(page, sessionID);
      task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "NEEDS_YOU",
        "the opening question should start a task that needs you",
        KEEPER_TIMEOUT,
      );
      expect(task.title).toBe("Getting started");
      const card = taskCard(page, task.id);
      await expect(
        card,
        "the chat's card should say Needs you",
      ).toHaveAttribute("data-status", "needs_you", {
        timeout: KEEPER_TIMEOUT,
      });
      // Soft, so the steps below still show what the skip does.
      await expect
        .soft(card, "a card that needs you has no to-do line")
        .not.toContainText("No to-do list yet.");
    });

    await test.step("J26.3 back in the chat later, while the expert replies to Skip questions, the card reads Working and never says it waits on your answer", async () => {
      // Coming back to the chat, the page reads its task list once and,
      // with the task open, not again while the reply runs.
      await openChat(page, sessionID);
      const onboarding = onboardingCard(page.getByRole("log"));
      await expectQuestion(onboarding, "Question 1 of 2", outcome.question);
      await expect(
        taskCard(page, task.id),
        "the chat's card should say Needs you",
      ).toHaveAttribute("data-status", "needs_you", {
        timeout: KEEPER_TIMEOUT,
      });
      heldReplies.hold(run.nonce);
      await onboarding.getByRole("button", { name: "Skip questions" }).click();
      await expect(
        page.getByText(/^No problem\./),
        "the expert's reply to the skip should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      const card = taskCard(page, task.id);
      await expect(
        card,
        "while the reply runs the card reads Working",
      ).toHaveAttribute("data-status", "working");
      await expect
        .soft(card, "a Working card never says it waits on your answer")
        .not.toContainText("Waiting on");
      await expect
        .soft(card, "a Working card never asks for your answer")
        .not.toContainText("I need your answer");
    });

    await test.step("J26.4 once the reply ends, the task closes quietly: no card, nothing finished, and Home asks nothing", async () => {
      await heldReplies.release(run.nonce);
      await expect(
        page.getByText(script.turns[2].text!, { exact: true }),
        "the expert's reply to the skip should finish",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      await expectClosedQuietly(page, sessionID, task.id, expert.id);
    });

    await test.step("J26.5 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), script);
      // The kickoff message is the platform's, hidden, with no marker of its
      // own (the marker rides in the voice), so no title request names the
      // run: the chat's stored title shows it asked for one.
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce], {
        kickoffs: { [run.nonce]: sessionID },
      });
    });
  });

  test("J28. Otto offers to repeat a teammate's work while it is still open: a next-step row on their task everywhere, and a yes makes the routine theirs", async ({
    page,
    journeyUser,
    heldReplies,
    lettingGo,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const otto = scriptedRun("task-repeat-otto");
    const child = scriptedRun("task-repeat-expert");
    const offered = repeatOtto.turns[1].tool_calls![0].input as Record<
      string,
      string
    >;
    let expert = {} as Expert;
    let ottoChat = "";
    let task = {} as Task;
    let scheduledID = "";

    await test.step("J28.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
      lettingGo.push(expert.id);
    });

    await test.step("J28.2 Otto gives the expert the weekly summary and, while it is still open, offers to repeat it every Friday at 8:00", async () => {
      heldReplies.hold(child.nonce);
      await startChat(
        page,
        `Ask ${expert.id} for this: Put together a summary of this week's new posts ${child.marker} ${otto.marker}`,
      );
      await expect(
        page.getByText(repeatOtto.turns[2].text!, { exact: true }),
        "Otto should end its reply",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      ottoChat = await currentSessionID(page);
      await expectChatSettled(page, ottoChat);
      await expect
        .poll(
          async () =>
            (await readJournal(child.nonce)).filter(
              (entry) => entry.kind === "turn",
            ).length,
          {
            message: "the expert's closing reply should be held",
            timeout: MODEL_TURN_TIMEOUT,
          },
        )
        .toBe(2);
      const { tasks, pointers } = await chatTasks(page, ottoChat);
      expect(tasks, "Otto's chat has no task of its own").toEqual([]);
      expect(pointers, "Otto's chat points to one task").toHaveLength(1);
      task = pointers[0];
      expect(task.status, "the expert's task is still open").toBe("WORKING");
      expect(task.expert?.id, "the expert owns it").toBe(expert.id);
    });

    await test.step("J28.3 offer_next_step takes the step for the work Otto just handed out, so Otto never has to write the offer as text", async () => {
      const turns = (await readJournal(otto.nonce)).filter(
        (entry) => entry.kind === "turn",
      );
      expect
        .soft(
          (turns[2]?.checks ?? []).filter((check) => !check.ok),
          "the tool should answer Offered, not refuse the open task Otto handed out",
        )
        .toEqual([]);
    });

    await test.step("J28.4 once the expert's reply ends, the task is Done and its next step is the repeat Otto offered", async () => {
      // Away from Otto's chat and Home, so nothing marks the result seen
      // before Home shows it.
      await page.goto("/library");
      await heldReplies.release(child.nonce);
      await expectChatSettled(page, task.session_id);
      await expect
        .poll(
          async () => {
            const { pointers } = await chatTasks(page, ottoChat);
            const done = pointers.find((pointer) => pointer.id === task.id);
            return [done?.status ?? null, repeatOf(done)];
          },
          {
            message:
              "the repeat Otto offered should be the expert's task's next step, with the server's button",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual([
          "DONE",
          { ...FRIDAY_AT_EIGHT, ask: offered.ask, state: "offered" },
        ]);
    });

    await test.step("J28.5 the same row shows on Home's result card, Otto's pointer card and the expert's card", async () => {
      await openTasksHome(page);
      const result = homeSection(page, "Ready for you")
        .getByRole("article")
        .filter({
          has: page.getByRole("button", { name: "Open summary.md" }),
        });
      await expect(result, "Home shows the result").toBeVisible({
        timeout: KEEPER_TIMEOUT,
      });
      await expectRepeatRow(
        result,
        offered.ask,
        "Home's result card offers the repeat as its next-step row",
      );
      await openChat(page, ottoChat);
      await expectRepeatRow(
        pointerCards(page),
        offered.ask,
        "Otto's pointer card offers the repeat as its next-step row",
      );
      await expect(
        page.getByText(offered.ask, { exact: true }),
        "the offer is on the card, never in Otto's text",
      ).toHaveCount(1);
      await openChat(page, task.session_id);
      await expectRepeatRow(
        taskCard(page, task.id),
        offered.ask,
        "the expert's card offers the repeat as its next-step row",
      );
    });

    await test.step("J28.6 yes on the expert's card sets up the expert's routine, in the expert's chat", async () => {
      const row = taskCard(page, task.id).getByRole("group", {
        name: offered.ask,
        exact: true,
      });
      const [response] = await Promise.all([
        page.waitForResponse(
          (r) =>
            r.request().method() === "POST" &&
            new URL(r.url()).pathname ===
              `/api/proxy/api/tasks/${task.id}/next-step`,
        ),
        row
          .getByRole("button", { name: FRIDAY_AT_EIGHT.button, exact: true })
          .click(),
      ]);
      expect(response.status(), "the answer should land").toBe(200);
      const body = (await response.json()) as {
        next_task: { id: string; status: string } | null;
        routine_id: string | null;
      };
      expect(body.routine_id, "a routine should be set up").toBeTruthy();
      expect(body.next_task?.status).toBe("SCHEDULED");
      scheduledID = body.next_task!.id;
      expect(
        await routineRow(body.routine_id!),
        "the routine is the expert's, repeats as offered and runs in their chat",
      ).toEqual({
        expertId: expert.id,
        crons: [FRIDAY_AT_EIGHT.cron],
        on: true,
        sessionMode: "PINNED",
        sessionId: task.session_id,
      });
      const card = taskCard(page, scheduledID);
      await expect(
        scheduledNotice(card),
        "the expert's chat shows the scheduled task",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expect(card, "the scheduled card names the expert").toContainText(
        expert.name,
      );
    });

    await test.step("J28.7 Home's Every week and team row show the expert, never Otto", async () => {
      await expectRepeatIsTheExperts(page, scheduledID, expert);
    });

    await test.step("J28.8 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(otto.nonce), repeatOtto);
      expectEachTurnOnce(await readJournal(child.nonce), repeatExpert);
      // Otto's title request quotes its message, whose first marker is the
      // expert's, so both chats' titles are journaled under the expert's run.
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [otto.nonce, child.nonce],
        { followUps: [otto.nonce] },
      );
    });
  });

  test("J29. a repeat Otto writes as a question at the end of its reply is a next-step row on the teammate's task", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const otto = scriptedRun("task-repeat-otto-text");
    const child = scriptedRun("task-repeat-expert");
    const question = repeatOttoText.turns[2].text!.split("\n\n").at(-1)!;
    let expert = {} as Expert;
    let ottoChat = "";
    let task = {} as Task;

    await test.step("J29.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J29.2 Otto gives the expert the weekly summary, and the expert finishes it with summary.md", async () => {
      heldReplies.hold(child.nonce);
      await startChat(
        page,
        `Ask ${expert.id} for this: Put together a summary of this week's new posts ${child.marker} ${otto.marker}`,
      );
      await expect(
        page.getByText(repeatOttoText.turns[1].text!, { exact: true }),
        "Otto should say the expert is on it",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      ottoChat = await currentSessionID(page);
      await expectChatSettled(page, ottoChat);
      await heldReplies.release(child.nonce);
      const { tasks, pointers } = await chatTasks(page, ottoChat);
      expect(tasks, "Otto's chat has no task of its own").toEqual([]);
      expect(pointers, "Otto's chat points to one task").toHaveLength(1);
      task = pointers[0];
      expect(task.expert?.id, "the expert owns it").toBe(expert.id);
      await expectChatSettled(page, task.session_id);
      await expect
        .poll(
          async () => {
            const { pointers } = await chatTasks(page, ottoChat);
            const done = pointers.find((pointer) => pointer.id === task.id);
            return [
              done?.status ?? null,
              (done?.result?.files ?? []).map((file) => file.name),
            ];
          },
          {
            message: "the expert's task should be Done with summary.md",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual(["DONE", ["summary.md"]]);
    });

    await test.step("J29.3 asked if it is ready, Otto gives the result and ends by asking in text whether to run it every Friday at 8:00", async () => {
      await sendMessage(page, "Is the summary ready?");
      await expect(
        page.getByText(question, { exact: true }),
        "Otto should end its reply with the repeat as a question",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, ottoChat);
    });

    await test.step("J29.4 the question is the expert's task's next step: a repeat every Friday at 8:00, with the server's button", async () => {
      await expect
        .poll(
          async () => {
            const { pointers } = await chatTasks(page, ottoChat);
            const done = pointers.find((pointer) => pointer.id === task.id);
            const repeat = repeatOf(done);
            return [
              done?.status ?? null,
              repeat && {
                ...repeat,
                ask: /every Friday at 8:00/.test(repeat.ask),
              },
            ];
          },
          {
            message:
              "a repeat Otto offers in text should still be the task's next step, never only words",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toEqual(["DONE", { ...FRIDAY_AT_EIGHT, ask: true, state: "offered" }]);
      task = await taskDetail(page, task.id);
    });

    await test.step("J29.5 Otto's pointer card and the expert's card offer it as a next-step row", async () => {
      const ask = task.next_step!.ask;
      await openChat(page, ottoChat);
      await expectRepeatRow(
        pointerCards(page),
        ask,
        "Otto's pointer card offers the repeat as its next-step row",
      );
      await openChat(page, task.session_id);
      await expectRepeatRow(
        taskCard(page, task.id),
        ask,
        "the expert's card offers the repeat as its next-step row",
      );
    });

    await test.step("J29.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(otto.nonce), repeatOttoText);
      expectEachTurnOnce(await readJournal(child.nonce), repeatExpert);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [otto.nonce, child.nonce],
        { followUps: [otto.nonce] },
      );
    });
  });

  test("J30. a repeat Otto sets up for a teammate is the teammate's: their name and face on Every week and on the chat's card", async ({
    page,
    journeyUser,
    lettingGo,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-repeat-otto-routine");
    let expert = {} as Expert;
    let ottoChat = "";
    let task = {} as Task;

    await test.step("J30.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
      lettingGo.push(expert.id);
    });

    await test.step("J30.2 asked in Otto's chat, Otto sets up the expert's routine", async () => {
      await startChat(
        page,
        `Have ${expert.id} send me a summary of the new posts every Monday at 9:00 ${run.marker}`,
      );
      await expect(
        page.getByText(repeatOttoRoutine.turns[1].text!, { exact: true }),
        "Otto should say the routine is set up",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      ottoChat = await currentSessionID(page);
      await expectChatSettled(page, ottoChat);
    });

    await test.step("J30.3 the scheduled task it starts belongs to the expert who does the work, not Otto", async () => {
      task = await waitForTask(
        page,
        ottoChat,
        (t) => t.status === "SCHEDULED",
        "the routine should start a scheduled task",
        KEEPER_TIMEOUT,
      );
      expect(task.origin).toBe("SCHEDULE");
      expect(
        task.expert?.id ?? "Otto",
        "the repeat should be the expert's, whose routine runs it",
      ).toBe(expert.id);
    });

    await test.step("J30.4 Home's Every week and team row show the expert, never Otto", async () => {
      await expectRepeatIsTheExperts(page, task.id, expert);
    });

    await test.step("J30.5 Otto's chat's scheduled card names the expert", async () => {
      await openChat(page, ottoChat);
      const card = taskCard(page, task.id);
      await expect(scheduledNotice(card)).toBeVisible({
        timeout: KEEPER_TIMEOUT,
      });
      await expect(card, "the scheduled card names the expert").toContainText(
        expert.name,
      );
    });

    await test.step("J30.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), repeatOttoRoutine);
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce]);
    });
  });

  test("J31. a task card's steps and next step are in plain words", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const start = scriptedRun("task-words-start");
    const finish = scriptedRun("task-words-finish");
    const [plain, long] = [1, 2].map(
      (turn) =>
        wordsFinish.turns[turn].tool_calls![0].input as Record<string, string>,
    );
    let expert = {} as Expert;
    let sessionID = "";
    let taskID = "";

    await test.step("J31.1 tasks are on and an expert is hired", async () => {
      await expectTasksOn(page);
      expert = await hireExpert(page);
    });

    await test.step("J31.2 asked for a product brief, the expert writes a to-do list whose steps say PM", async () => {
      sessionID = await createChat(page, { expertID: expert.id });
      await openChat(page, sessionID);
      await sendMessage(
        page,
        `Write the product brief from the notes. ${start.marker}`,
      );
      await expect(
        page.getByText(wordsStart.turns[1].text!, { exact: true }),
        "the expert should say it started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, sessionID);
      const task = await waitForTask(
        page,
        sessionID,
        (t) => t.status === "WORKING" && t.steps_total === 2,
        "the to-do list should start a working task with two steps",
        KEEPER_TIMEOUT,
      );
      taskID = task.id;
      await expect(taskCard(page, taskID)).toBeVisible({
        timeout: KEEPER_TIMEOUT,
      });
      // The same-turn note rides on the to-do tool's answer on the baseline
      // engine only; on the agent SDK the CLI does not pass the hook's note
      // on, so the next turn's task block (J31.3) is what tells the expert.
    });

    await test.step("J31.3 told to go on, the expert is asked to write PM out, and finishes", async () => {
      await sendMessage(page, `Go on and finish it. ${finish.marker}`);
      await expect(
        taskCard(page, taskID),
        "the card should say Done once the turn ends",
      ).toHaveAttribute("data-status", "done", {
        timeout: MODEL_TURN_TIMEOUT,
      });
      await expectChatSettled(page, sessionID);
      await waitForTask(
        page,
        sessionID,
        (t) => t.status === "DONE" && t.next_step?.state === "offered",
        "the task should be done with its next step offered",
        KEEPER_TIMEOUT,
      );
      const [first] = (await readJournal(finish.nonce)).filter(
        (entry) => entry.kind === "turn",
      );
      expect
        .soft(
          (first?.checks ?? []).filter((check) => !check.ok),
          "the expert's task notes should say a step name uses PM, so it writes it out",
        )
        .toEqual([]);
    });

    await test.step("J31.4 the card's steps are written out and its next step asks a plain question under 15 words", async () => {
      const task = (await chatTasks(page, sessionID)).tasks.find(
        (t) => t.id === taskID,
      )!;
      expect(
        task.steps
          .map((step) => step.name)
          .filter((name) => /\bPM\b/.test(name)),
        "no step name uses a short form",
      ).toEqual([]);
      const ask = task.next_step?.ask ?? "";
      expect(
        { ask, words: ask.split(/\s+/).length },
        `a next step's question is under 15 words, so the ${long.ask.split(/\s+/).length}-word one is refused and the plain one stays`,
      ).toEqual({ ask: plain.ask, words: plain.ask.split(/\s+/).length });
      const card = taskCard(page, taskID);
      await expect(
        nextStepOffer(card).getByRole("group", {
          name: plain.ask,
          exact: true,
        }),
        "the card's row asks the plain question",
      ).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expect(
        card.getByText(long.ask, { exact: true }),
        "the long question is never on the card",
      ).toHaveCount(0);
    });

    await test.step("J31.5 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(start.nonce), wordsStart);
      expectEachTurnOnce(await readJournal(finish.nonce), wordsFinish);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [start.nonce, finish.nonce],
        { followUps: [finish.nonce] },
      );
    });
  });
});

test.describe("onboarding with tasks on", () => {
  test.beforeAll(requireScriptedModel);
  test.use({
    flagOverrides: TASKS_ON.flagOverrides,
    expectedResponses: TASKS_ON.expectedResponses,
  });

  test("J13. with tasks on, the suggested first task picked on Home becomes a real task", async ({
    page,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-starter-on");
    const title = "Plan my week";
    const ask = `Plan my week. ${run.marker}`;
    // Worded as the plan job stores an idea with tasks on: its own ask and
    // what the customer will get. Written by hand; no sample values.
    const storedAsk = "Want a plan for your week, with what matters first?";
    const gets = [
      { label: "Your week", detail: "what to do each day, in order" },
      { label: "What matters most", detail: "the few things to do first" },
      { label: "What can wait", detail: "what to move to next week" },
    ];
    // Stored before ideas were worded: the server's fallback ask, and
    // nothing on what the customer will get.
    const before = {
      title: "Summarize my inbox",
      prompt: "Summarize my inbox.",
      ask: "Want me to summarize my inbox?",
    };
    let user = {} as JourneyUser;
    let sessionID = "";
    let task = {} as Task;

    await test.step("J13.1 a new user with tasks on walks the onboarding wizard to Home", async () => {
      user = await signUpForOnboarding(page, {
        accountFlags: TASKS_ON.accountFlags,
      });
      await expectTasksOn(page);
      await walkOnboardingWizard(page);
    });

    await test.step("J13.2 Home greets them with their suggested first task", async () => {
      await seedSuggestedTasks(user.id!, [
        {
          title,
          prompt: ask,
          why: "Because your week fills up before Monday ends.",
          ask: storedAsk,
          gets,
        },
        { title: before.title, prompt: before.prompt },
      ]);
      await page.reload();
      await skipHomeTour(page);
      await expect(startSuggestion(page, title)).toBeVisible({
        timeout: 30_000,
      });
    });

    await test.step("J13.2b once the greeting is done, the first visit's starter card spans Home, asks as stored and shows what they'll get", async () => {
      await finishOttosGreeting(page);
      await openTasksHome(page);
      await expect(homeHeading(page)).toHaveText("Your team is ready");
      const card = starterCard(page, storedAsk);
      await expect(card, "the stored idea leads the first visit").toBeVisible();
      await expectHomeWide(card, page);
      const heading = card.getByRole("heading", { level: 3 });
      await expect(heading).toHaveText(storedAsk);
      await expect(heading).not.toHaveText(/^Want me to every/);
      await expect(heading).toHaveText(/\?$/);
      const pane = card.getByRole("heading", {
        name: "What you'll get after the first run.",
      });
      await expect(pane).toBeVisible();
      await expect(card.getByRole("term")).toHaveText(
        gets.map((get) => get.label),
      );
      await expect(card.getByRole("definition")).toHaveText(
        gets.map((get) => get.detail),
      );
      await expect(card.getByText(/sample/i)).toHaveCount(0);
      await expect(
        card.getByRole("button", { name: "Yes, start" }),
        "Yes, start is the screen's one primary button",
      ).toHaveClass(/bg-action/);
      await expect(yourTasks(page).locator("button.bg-action")).toHaveCount(1);

      await card.getByRole("button", { name: "Show me another" }).click();
      const other = starterCard(page, before.ask);
      await expect(
        other,
        "an idea stored before reads its fallback ask",
      ).toBeVisible();
      await expect(other.getByRole("heading", { level: 3 })).toBeFocused();
      await expectHomeWide(other, page);
      await expect(
        other.getByRole("heading", {
          name: "What you'll get after the first run.",
        }),
        "an idea stored before has nothing on what they'll get",
      ).toHaveCount(0);
      await other.getByRole("button", { name: "Show me another" }).click();
      await expect(card.getByRole("heading", { level: 3 })).toBeFocused();
    });

    await test.step("J13.3 picking it sends it, marks it sent with its chat, and Otto starts on it", async () => {
      const [update] = await Promise.all([
        page.waitForRequest(
          (request) =>
            request.method() === "POST" &&
            new URL(request.url()).pathname ===
              "/api/proxy/api/onboarding/brain-dump/suggested-tasks" &&
            (request.postDataJSON() as { state?: string }).state === "sent",
          { timeout: MODEL_TURN_TIMEOUT },
        ),
        starterCard(page, storedAsk)
          .getByRole("button", { name: "Yes, start" })
          .click(),
      ]);
      await expect(
        page.getByText(starterOn.turns[1].text!, { exact: true }),
        "Otto should start on the task",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      sessionID = await currentSessionID(page);
      expect(
        (update.postDataJSON() as { session_id?: string }).session_id,
        "the suggestion is marked sent with its chat",
      ).toBe(sessionID);
      await expectChatSettled(page, sessionID);
    });

    await test.step("J13.4 the chat has one starter task, titled as picked, which Otto's to-do list fills in", async () => {
      task = await waitForTask(
        page,
        sessionID,
        (t) => t.steps_total === 3,
        "the starter task should take Otto's to-do list",
        KEEPER_TIMEOUT,
      );
      expect(task.origin).toBe("STARTER");
      expect(task.title).toBe(title);
      expect(task.expert, "Otto's task").toBeNull();
      const { tasks } = await chatTasks(page, sessionID);
      expect(
        tasks.map((t) => t.id),
        "one task",
      ).toEqual([task.id]);
      const card = taskCard(page, task.id);
      await expect(card).toBeVisible({ timeout: KEEPER_TIMEOUT });
      await expectDrawnAbove(
        page.getByText(ask, { exact: true }).first(),
        card,
        "the card should follow the start message",
      );
    });

    await test.step("J13.5 Home now shows Your tasks, with Otto working on it", async () => {
      await openTasksHome(page);
      const feed = await homeFeed(page);
      const otto = feed.team.find((member) => member.expert === null);
      expect(otto?.state, "Otto reads as working").toBe("working");
      await expect(teamMember(page, "Otto")).toBeVisible();
    });

    await test.step("J13.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), starterOn);
      await expectChargedWhatWasBilled(user.id!, [run.nonce]);
    });
  });
});

test.describe("tasks with approvals, flag on", () => {
  test.beforeAll(requireScriptedModel);
  test.use(APPROVALS_ON);

  test("J4. an approval asked in the chat, answered on Home, gets a reply in the chat that quotes where the task started", async ({
    page,
    journeyUser,
    heldReplies,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const folder = `Journey ${Date.now()}`;
    const run = scriptedRun("task-approval-one");
    const ask = `Make a folder named "${folder}" for this. ${run.marker}`;
    const chat = await startApprovalTask(page, "J4", ask, approvalOne, 1);
    const aside = scriptedRun("task-approval-aside");

    await test.step("J4.3 the person writes in the chat meanwhile, and the task still waits", async () => {
      await sendMessage(page, `Where do I say yes? ${aside.marker}`);
      await expect(
        page.getByText(approvalAside.turns[0].text!, { exact: true }),
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, chat.sessionID);
      await waitForKeeper(chat.taskID, "the keeper should read past the aside");
      const { tasks } = await chatTasks(page, chat.sessionID);
      expect(tasks.map((t) => [t.id, t.status])).toEqual([
        [chat.taskID, "NEEDS_YOU"],
      ]);
    });

    // Every read Home makes of its feed from here on, with when it landed.
    const reads: { at: number; feed: HomeFeed }[] = [];
    let answeredAt = 0;

    await test.step("J4.4 Home shows the approval on the task's card, and the person approves it there", async () => {
      const region = await openTasksHome(page);
      await expect(
        region,
        "Home should ask about the folder the task makes",
      ).toContainText(`OK to create a library folder “${folder}”?`);
      const button = approveButton(region);
      await expect(button, "the card should offer to approve it").toBeVisible();
      recordHomeReads(page, reads);
      // The expert's reply to the answer holds after two words, so the time
      // between the answer and the reply is long enough to watch.
      heldReplies.hold(aside.nonce);
      answeredAt = Date.now();
      const [request] = await Promise.all([
        page.waitForRequest(isReviewAction),
        button.click(),
      ]);
      const body = reviewActionBody(request);
      expect(body.surface, "answered from Home").toBe("home");
      expect(body.reviews.map((review) => review.approved)).toEqual([true]);
    });

    await test.step("J4.4b until the reply lands, Home says the expert is on it and asks nothing", async () => {
      const region = yourTasks(page);
      const onIt = `1 approved. ${chat.expert.name} is on it.`;
      await expect
        .poll(() => teamMemberLine(page, chat.expert.name), {
          message: "the team row should say the expert has the answer",
          timeout: 10_000,
        })
        .toBe(onIt);
      // Timed from Home's first read after the answer, not from the click:
      // the answer's own request (which wakes the expert) takes its time.
      const sinceAnswer = () => reads.filter(({ at }) => at >= answeredAt);
      await expect
        .poll(() => sinceAnswer().length, {
          message: "Home should read its feed soon after the answer",
          timeout: ANSWERED_READS_WITHIN,
        })
        .toBeGreaterThanOrEqual(1);
      const [first] = sinceAnswer();
      expect(
        first.feed.summary.carrying_on,
        "Home's first read after the answer should count the task as carrying it",
      ).toBe(1);
      await expect
        .poll(() => sinceAnswer().length, {
          message: `Home should read its feed again within ${ANSWERED_READS_WITHIN / 1000} s while the task carries the answer`,
          timeout: ANSWERED_READS_WITHIN,
        })
        .toBeGreaterThanOrEqual(2);
      const [, second] = sinceAnswer();
      expect(
        second.at - first.at,
        "Home should read every few seconds while the answer is carried, not at the working pace",
      ).toBeLessThanOrEqual(ANSWERED_READS_WITHIN);
      await expect
        .poll(() => teamMemberLine(page, chat.expert.name), {
          message:
            "the team row should still say it once Home has read the feed",
        })
        .toBe(onIt);
      const asked = reads.flatMap(({ feed }) =>
        feed.cards
          .filter((card) => card.task.id === chat.taskID)
          .filter((card) => card.kind !== "result")
          .map((card) => card.ask),
      );
      expect(asked, "no feed should ask again for the answered OK").toEqual([]);
      expect(
        reads.at(-1)?.feed.summary.carrying_on,
        "the feed should count the task as carrying the answer",
      ).toBe(1);
      await expect(region).not.toContainText("I need your OK in the chat");
      await expect(page.getByText("Answered elsewhere")).toHaveCount(0);
      expect(
        (await chatTasks(page, chat.sessionID)).tasks[0]?.standing,
        "the chat card says the same",
      ).toBe(onIt);
      await heldReplies.release(aside.nonce);
    });

    let doneAt = 0;
    await test.step("J4.5 the expert is woken, the folder is made and the task is done", async () => {
      const task = await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE",
        "the task should finish once the approved folder is made",
        MODEL_TURN_TIMEOUT,
      );
      doneAt = Date.now();
      expect(task.result?.sent, "one action sent").toBe(1);
      expect(await folderNames(page), "the folder should exist").toContain(
        folder,
      );
    });

    await test.step("J4.5b Home, still open, shows the result soon after the task is done", async () => {
      const resultCard = () =>
        reads
          .filter(({ at }) => at >= doneAt)
          .flatMap(({ feed }) => feed.cards)
          .find((card) => card.task.id === chat.taskID);
      await expect
        .poll(() => resultCard()?.kind ?? null, {
          message: "Home's next read should carry the result",
          timeout: RESULT_AFTER_DONE,
        })
        .toBe("result");
      await expect(
        yourTasks(page).getByRole("article", { name: resultCard()!.ask }),
        "Home should show the result card",
      ).toBeVisible();
      await expect(page.getByText("Answered elsewhere")).toHaveCount(0);
    });

    await test.step("J4.6 in the chat, the update quotes the message the task started from", async () => {
      await openChat(page, chat.sessionID);
      const update = page.getByText(approvalAside.turns[1].text!, {
        exact: true,
      });
      await expect(update, "the expert's update should show").toBeVisible({
        timeout: MODEL_TURN_TIMEOUT,
      });
      const quote = taskQuotes(page);
      await expect(quote, "one quote, above the update").toHaveCount(1);
      await expect(quote).toHaveAccessibleName(
        `Jump to where this task started: ${ask}`,
      );
      await expectDrawnAbove(
        quote,
        update,
        "the quote should sit above the update",
      );
      await expect(taskCard(page, chat.taskID)).toHaveAttribute(
        "data-status",
        "done",
      );
    });

    await test.step("J4.7 each model turn ran once and was charged as billed", async () => {
      await expectChatSettled(page, chat.sessionID);
      expectEachTurnOnce(await readJournal(run.nonce), approvalOne);
      expectEachTurnOnce(await readJournal(aside.nonce), approvalAside);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [run.nonce, aside.nonce],
        { followUps: [aside.nonce] },
      );
    });
  });
  test("J5. ten approvals in one task make one card; two left out read as 8 created, 2 not created, and the expert names them", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-approvals-ten");
    const clients = Array.from({ length: 10 }, (_, i) => `Client ${i + 1}`);
    const leftOut = ["Client 3", "Client 7"];
    const chat = await startApprovalTask(
      page,
      "J5",
      `Make a folder for each of my ten clients. ${run.marker}`,
      approvalsTen,
      10,
    );

    await test.step("J5.3 Home shows the ten as one card, and the person sends eight", async () => {
      const region = await openTasksHome(page);
      const feed = await homeFeed(page);
      const cards = feed.cards.filter((card) => card.task.id === chat.taskID);
      expect(cards, "one card for the task").toHaveLength(1);
      expect(cards[0].approvals, "holding all ten").toHaveLength(10);
      const card = homeSection(page, "Needs you")
        .getByRole("article")
        .filter({ has: page.getByRole("checkbox", { name: /^Include / }) });
      await expect(card.getByText("For", { exact: true })).toBeVisible();
      await expect(
        card.getByText(cards[0].task.title, { exact: true }),
        "the card names the task it is for",
      ).toBeVisible();
      await expect(
        card.getByText("10 folders. Untick any to leave out.", {
          exact: true,
        }),
        "the parts pane says how many and offers no pick, since none opens",
      ).toBeVisible();
      await expect(
        includeToggles(region),
        "the first three parts show",
      ).toHaveCount(3);
      // A folder's name is its title and all it has, so its row does not
      // open: no chevron, no button beside the tick.
      await expect(partRow(region, "Client 2")).toBeVisible();
      await expect(
        partRow(region, "Client 2").getByRole("button"),
        "a part with nothing more to show does not open",
      ).toHaveCount(0);
      await expect(
        region.getByRole("button", { name: "Show 7 more", exact: true }),
      ).toBeVisible();
      await showEveryPart(region);
      await expect(includeToggles(region), "a tick for each").toHaveCount(10);
      await expect(
        region,
        "the card is worded for the person, with no tool words",
      ).not.toContainText(/\b(subtasks?|blocks?|sandbox)\b/i);
      for (const name of leftOut) {
        await includeToggle(region, name).click();
        await expect(includeToggle(region, name)).not.toBeChecked();
      }
      const button = approveButton(region);
      await expect(button, "the button counts what is ticked").toHaveText(
        / 8 of 10$/,
      );
      const [response] = await Promise.all([
        page.waitForResponse((r) => isReviewAction(r.request())),
        button.click(),
      ]);
      expect(response.status(), "the answers should land").toBe(200);
      const body = reviewActionBody(response.request());
      expect(body.surface).toBe("home");
      expect(
        body.reviews.map((review) => review.approved).sort(),
        "one request: eight approved and two declined",
      ).toEqual([...Array(2).fill(false), ...Array(8).fill(true)]);
      // Off Home until J5.5: Home refetches its feed every minute, and a
      // result card it shows reads as seen, which takes it off Home.
      await page.goto("/library");
    });

    await test.step("J5.4 eight folders are made, the two left out are not, and the task is done", async () => {
      const task = await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE",
        "the task should finish once the answers are in",
        MODEL_TURN_TIMEOUT,
      );
      expect([task.result?.sent, task.result?.not_sent]).toEqual([8, 2]);
      const names = await folderNames(page);
      expect(
        clients.filter((client) => names.includes(client)),
        "the eight ticked folders exist",
      ).toEqual(clients.filter((client) => !leftOut.includes(client)));
      const links = await approvalLinks(chat.taskID);
      expect(
        links
          .filter((link) => link.state === "rejected")
          .map((link) =>
            leftOut.find((name) => link.headline.endsWith(`“${name}”`)),
          )
          .sort(),
        "the two declined are the two left out",
      ).toEqual(leftOut);
      expect(
        links.filter((link) => link.state === "approved"),
        "the other eight approved",
      ).toHaveLength(8);
      // What the expert was told: a declined result for each of the two
      // left out, and only for them. The scripted model checks the wake turn
      // carried the decline (task-approvals-ten.json).
      const leftOutCalls = links
        .filter((link) =>
          leftOut.some((name) => link.headline.endsWith(`“${name}”`)),
        )
        .map((link) => link.tool_call_id)
        .sort();
      expect(
        new Set(leftOutCalls.filter(Boolean)).size,
        "the two left out are two calls, each with its id",
      ).toBe(2);
      const told = await heldResults(chat.sessionID);
      expect(
        told
          .filter((row) => row.outcome === "rejected")
          .map((row) => row.tool_call_id)
          .sort(),
        "the expert is told the two left out were declined, and nothing else",
      ).toEqual(leftOutCalls);
      expect(
        told.filter((row) => row.outcome === "approved"),
        "and told the eight ran",
      ).toHaveLength(8);
    });

    await test.step("J5.5 Home's result card says 8 created, 2 not created", async () => {
      // Before the chat shows the result, which marks it seen.
      await openTasksHome(page);
      await expect(
        yourTasks(page),
        "Home's result card counts the answers",
      ).toContainText("8 created, 2 not created");
    });

    await test.step("J5.6 the chat's card says 8 created, 2 not created, and the expert names the two", async () => {
      await openChat(page, chat.sessionID);
      const card = taskCard(page, chat.taskID);
      await expect(card).toHaveAttribute("data-status", "done", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(card, "the card counts the answers").toContainText(
        "8 created, 2 not created",
      );
      await expect(
        page.getByText(approvalsTen.turns[2].text!, { exact: true }),
        "the expert's reply names the two left out",
      ).toBeVisible();
    });

    await test.step("J5.6b the answered line names the expert whose chat it is, never Otto", async () => {
      const answered = page.getByText(/^Approval answered: /);
      await expect(answered.first()).toBeVisible();
      const lines = (await answered.allTextContents()).join(" ");
      expect(lines, "the eight sent went to the expert").toContain(
        `Results sent to ${chat.expert.name}.`,
      );
      expect(lines, "the two left out went nowhere").toContain(
        `Declined; nothing was sent to ${chat.expert.name}.`,
      );
      expect(lines, "Otto is not this chat's expert").not.toContain("Otto");
    });

    await test.step("J5.7 each model turn ran once and was charged as billed", async () => {
      await expectChatSettled(page, chat.sessionID);
      expectEachTurnOnce(await readJournal(run.nonce), approvalsTen);
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce]);
    });
  });
  test("J6. an approved action that fails leaves the task Stuck with a way to try again, never Done", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-approval-fails");
    let folderID = "";
    await test.step("J6.0 the person has a folder", async () => {
      folderID = await createFolder(page, `Old journey ${Date.now()}`);
    });
    const chat = await startApprovalTask(
      page,
      "J6",
      `Delete the folder ${folderID} please. ${run.marker}`,
      approvalFails,
      1,
    );

    await test.step("J6.3 the folder goes before the person approves, and they approve in the chat", async () => {
      const gone = await page.request.delete(
        `/api/proxy/api/library/folders/${folderID}`,
      );
      expect(gone.status(), "the folder should be deleted first").toBe(204);
      const card = taskCard(page, chat.taskID);
      const approve = card.getByRole("button", {
        name: /^Delete it$|^Approve$/,
      });
      await expect(approve, "the card should ask for the OK").toBeVisible();
      const [request] = await Promise.all([
        page.waitForRequest(isReviewAction),
        approve.click(),
      ]);
      expect(reviewActionBody(request).surface, "answered in the chat").toBe(
        "chat",
      );
    });

    await test.step("J6.4 the approved call fails: the task is Stuck, its step failed, never finished", async () => {
      const task = await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "STUCK",
        "the task should be stuck once the approved call fails",
        MODEL_TURN_TIMEOUT,
      );
      expect(task.result?.failed, "one action failed").toBe(1);
      expect(
        task.steps.map((step) => step.state),
        "the step in progress is marked failed",
      ).toEqual(["failed", "todo"]);
      const links = await approvalLinks(chat.taskID);
      expect(links.map((link) => link.state)).toEqual(["failed"]);
      const detail = await taskDetail(page, chat.taskID);
      expect(
        detail.events.map((event) => event.kind),
        "the task never finished",
      ).not.toContain("finished");
    });

    await test.step("J6.5 the chat's card says Stuck and offers to try again", async () => {
      await expectChatSettled(page, chat.sessionID);
      const card = taskCard(page, chat.taskID);
      await expect(card).toHaveAttribute("data-status", "stuck", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(
        card,
        "the card tells the person the action failed",
      ).toContainText("1 failed");
      await expect(
        stuckNotice(card).getByRole("button", {
          name: `Ask ${chat.expert.name} to try again`,
        }),
        "the stuck card offers a retry",
      ).toBeEnabled();
    });

    await test.step("J6.6 trying again starts the expert's turn, and the task is still not Done", async () => {
      const card = taskCard(page, chat.taskID);
      await stuckNotice(card)
        .getByRole("button", { name: `Ask ${chat.expert.name} to try again` })
        .click();
      await expect(
        page.getByText(approvalFails.turns[3].text!, { exact: true }),
        "the expert should answer the retry",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await expectChatSettled(page, chat.sessionID);
      await waitForKeeper(chat.taskID, "the keeper should read past the retry");
      const detail = await taskDetail(page, chat.taskID);
      expect(detail.status, "a failed action never reads as Done").not.toBe(
        "DONE",
      );
      expect(detail.events.map((event) => event.kind)).not.toContain(
        "finished",
      );
    });

    await test.step("J6.7 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(run.nonce), approvalFails);
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce]);
    });
  });

  test("J15. an approval that arrives while Home shows a result is in front under Needs you, and the result stays under Ready for you", async ({
    page,
    context,
    journeyUser,
    heldReplies,
  }) => {
    // The focus read below falls back to Home's minute read if the browser
    // does not read the feed on the event.
    test.setTimeout(JOURNEY_TIMEOUT + FEED_MINUTE_READ);
    const chat = await startReportTask(page, "J15");
    const held = scriptedRun("task-todo-held");
    const folder = `Journey ${Date.now()}`;
    const run = scriptedRun("task-approval-one");
    let resultAsk = "";

    // The person is away from the chat and from Home when the task
    // finishes, so its result is still new when Home opens: the chat's card,
    // or Home's own read, would mark it seen.
    await test.step("J15.2b the expert works on while the person is away, and the task is done", async () => {
      heldReplies.hold(held.nonce);
      await sendMessage(page, `Go on and finish it. ${held.marker}`);
      await expect(
        page.getByText(/^Nearly there/),
        "the held reply should have started",
      ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
      await page.goto("/library");
      await heldReplies.release(held.nonce);
      await expectChatSettled(page, chat.sessionID);
      await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE",
        "the task should be done",
        KEEPER_TIMEOUT,
      );
    });

    await test.step("J15.3 Home shows the result card under Ready for you", async () => {
      let resultCard: HomeCard | undefined;
      await expect
        .poll(
          async () => {
            resultCard = (await homeFeed(page)).cards.find(
              (card) => card.task.id === chat.taskID,
            );
            return resultCard?.kind ?? null;
          },
          {
            message: "Home's feed should hold the result",
            timeout: KEEPER_TIMEOUT,
          },
        )
        .toBe("result");
      resultAsk = resultCard!.ask;
      await openTasksHome(page);
      const ready = homeSection(page, "Ready for you");
      await expect(
        ready.getByRole("article", { name: resultAsk }),
        "the result should sit under Ready for you",
      ).toBeVisible();
      await expect(
        ready.getByRole("button", { name: "Open report.md" }),
      ).toBeVisible();
    });

    await test.step("J15.4 in a second tab, the same expert asks for an OK", async () => {
      const second = await context.newPage();
      const approval = await askForApproval(
        second,
        chat.expert,
        `Make a folder named "${folder}" for this. ${run.marker}`,
        approvalOne,
        1,
      );
      expect(approval.taskID, "a task of its own").not.toBe(chat.taskID);
    });

    await test.step("J15.5 back on Home, the ask is in front under Needs you, and the result stays under Ready for you", async () => {
      await page.bringToFront();
      const read = page.waitForResponse(
        (response) =>
          new URL(response.url()).pathname === "/api/proxy/api/tasks/home" &&
          response.request().method() === "GET" &&
          response.ok(),
        { timeout: FEED_MINUTE_READ },
      );
      // React Query reads its focus from the window's visibilitychange.
      await page.evaluate(() =>
        window.dispatchEvent(new Event("visibilitychange")),
      );
      await read;
      await expect(
        homeSection(page, "Needs you").getByRole("article", {
          name: `OK to create a library folder “${folder}”?`,
        }),
        "the new ask should be the card in front under Needs you",
      ).toBeVisible();
      await expect(
        homeSection(page, "Ready for you").getByRole("article", {
          name: resultAsk,
        }),
        "the result should stay under Ready for you, never a step",
      ).toBeVisible();
      await expect(
        homeHeading(page),
        "the heading should count the ask in front",
      ).toHaveText("One decision is waiting");
    });

    await test.step("J15.6 each model turn ran once and was charged as billed", async () => {
      expectEachTurnOnce(await readJournal(chat.nonce), todoStart);
      expectEachTurnOnce(await readJournal(held.nonce), todoHeld);
      expectEachTurnOnce(await readJournal(run.nonce), approvalOne);
      await expectChargedWhatWasBilled(
        journeyUser.id!,
        [chat.nonce, held.nonce, run.nonce],
        { followUps: [held.nonce] },
      );
    });
  });
  test("J16. five folders, two declined: the task ends Done with 3 created, 2 not created, and Home stops saying working", async ({
    page,
    journeyUser,
  }) => {
    test.setTimeout(JOURNEY_TIMEOUT);
    const run = scriptedRun("task-approvals-declined");
    const folders = Array.from({ length: 5 }, (_, i) => `Test ${i + 1}`);
    const declined = ["Test 2", "Test 4"];
    const chat = await startApprovalTask(
      page,
      "J16",
      `Plan it as a to-do list, then create folders Test 1 to Test 5. ${run.marker}`,
      approvalsDeclined,
      5,
    );

    await test.step("J16.3 on Home, the person sends three of the five", async () => {
      const region = await openTasksHome(page);
      await expect(
        includeToggles(region),
        "the first three parts show",
      ).toHaveCount(3);
      await showEveryPart(region);
      await expect(includeToggles(region), "a tick for each").toHaveCount(5);
      for (const name of declined) {
        await includeToggle(region, name).click();
        await expect(includeToggle(region, name)).not.toBeChecked();
      }
      const button = approveButton(region);
      await expect(button, "the button counts what is ticked").toHaveText(
        / 3 of 5$/,
      );
      const [response] = await Promise.all([
        page.waitForResponse((r) => isReviewAction(r.request())),
        button.click(),
      ]);
      expect(response.status(), "the answers should land").toBe(200);
      expect(
        reviewActionBody(response.request())
          .reviews.map((review) => review.approved)
          .sort(),
        "one request: three approved and two declined",
      ).toEqual([false, false, true, true, true]);
      // Off Home until J16.5: a result card Home shows reads as seen.
      await page.goto("/library");
    });

    await test.step("J16.4 the expert leaves the two declined parts open, and the task is done all the same", async () => {
      const task = await waitForTask(
        page,
        chat.sessionID,
        (t) => t.status === "DONE",
        "the task should finish once the answers are in, its declined parts closed",
        MODEL_TURN_TIMEOUT,
      );
      expect([task.result?.sent, task.result?.not_sent]).toEqual([3, 2]);
      expect(
        task.steps.map((step) => [step.name, step.state]),
        "the declined parts are kept as to do, never in progress",
      ).toEqual([
        ["Plan the folders", "done"],
        ["Create folder Test 1", "done"],
        ["Create folder Test 2 (you declined, not created)", "todo"],
        ["Create folder Test 3", "done"],
        ["Create folder Test 4", "todo"],
        ["Create folder Test 5", "done"],
      ]);
      const names = await folderNames(page);
      expect(
        folders.filter((name) => names.includes(name)),
        "only the three sent folders exist",
      ).toEqual(["Test 1", "Test 3", "Test 5"]);
    });

    await test.step("J16.5 Home's result card says 3 created, 2 not created, and the expert is not working", async () => {
      const feed = await homeFeed(page);
      const row = feed.team.find(
        (member) => member.expert?.id === chat.expert.id,
      );
      expect(row?.state, "the team row has the result").toBe("new_result");
      expect(feed.summary.working, "nobody works").toBe(0);
      await openTasksHome(page);
      await expect(
        yourTasks(page),
        "Home's result card counts the answers",
      ).toContainText("3 created, 2 not created");
      await expect
        .poll(() => teamMemberLine(page, chat.expert.name), {
          message: "the team row should not say the expert works",
        })
        .toMatch(/^(New result|Ready)$/);
    });

    await test.step("J16.6 the chat's card is done, with no step in progress", async () => {
      await openChat(page, chat.sessionID);
      const card = taskCard(page, chat.taskID);
      await expect(card).toHaveAttribute("data-status", "done", {
        timeout: KEEPER_TIMEOUT,
      });
      await expect(card, "the card counts the answers").toContainText(
        "3 created, 2 not created",
      );
      await card
        .getByRole("button", { name: /to-do list: 4 of 6 done/ })
        .click();
      const step = (state: string) =>
        card.locator(`[data-testid="expert-task-step"][data-state="${state}"]`);
      await expect(
        card.getByTestId("expert-task-step"),
        "every step shows",
      ).toHaveCount(6);
      await expect(
        step("todo"),
        "the two declined parts are to do",
      ).toHaveCount(2);
      await expect(
        step("doing"),
        "no step is in progress on a done card",
      ).toHaveCount(0);
      await expect(
        page.getByText(approvalsDeclined.turns[2].text!, { exact: true }),
        "the expert's reply names the two declined",
      ).toBeVisible();
    });

    await test.step("J16.7 each model turn ran once and was charged as billed", async () => {
      await expectChatSettled(page, chat.sessionID);
      expectEachTurnOnce(await readJournal(run.nonce), approvalsDeclined);
      await expectChargedWhatWasBilled(journeyUser.id!, [run.nonce]);
    });
  });
});

// ── Steps several journeys share ──────────────────────────────────────

/**
 * Checks a jump to a task's card (Home's "Open in chat", a link with
 * `#task-<id>`) has landed as a person needs it: on the card, which takes
 * focus; the card's heading wholly in view, under the Expert's header pill;
 * the wrapper around the chat's scroll area not scrolled (it hides its
 * overflow, so a scrolled wrapper pushes the chat up over a blank pane the
 * wheel cannot move); and, with `wheel`, the wheel low in the pane scrolls
 * the chat. With `soft`, each check is recorded and the journey goes on.
 */
async function expectLandedOnCard(
  page: Page,
  taskID: string,
  { wheel = true, soft = false }: { wheel?: boolean; soft?: boolean } = {},
) {
  const check = soft ? expect.configure({ soft: true }) : expect;
  const card = taskCard(page, taskID);
  await expect(card, "the card should be on the page").toBeVisible({
    timeout: KEEPER_TIMEOUT,
  });
  const log = page.getByRole("log");
  await expectScrollSettled(log);
  // The jump gives the card focus, so a keyboard or screen reader lands
  // there too; it keeps it while nothing else is asked for.
  await check
    .poll(
      () =>
        card.evaluate(
          (el) =>
            el.hasAttribute("data-jump-highlight") ||
            document.activeElement === el,
        ),
      {
        message:
          "the chat should land on the card and give it focus (the link's #task- mark has to reach the chat)",
        timeout: 10_000,
      },
    )
    .toBe(true);
  await expectScrollSettled(log);
  await check
    .poll(() => log.evaluate((el) => el.scrollTop), {
      message:
        "the wrapper around the chat's scroll area should not be scrolled: it hides its overflow, so the chat is pushed up over a blank pane",
      timeout: 5_000,
    })
    .toBe(0);
  check(
    await log.evaluate((el) => el.scrollHeight - el.clientHeight),
    "nothing in the chat should make the wrapper around its scroll area taller than the pane",
  ).toBe(0);
  const heading = card.getByRole("heading", { level: 3 });
  await check(
    heading,
    "the card's heading should be wholly in view",
  ).toBeInViewport({ ratio: 1, timeout: 5_000 });
  const pill = page
    .getByTestId("expert-thread-header")
    .locator(":scope > div > div")
    .first();
  if (await pill.isVisible()) {
    const [headingBox, pillBox] = await Promise.all([
      heading.boundingBox(),
      pill.boundingBox(),
    ]);
    check(
      (headingBox?.y ?? 0) >= (pillBox?.y ?? 0) + (pillBox?.height ?? 0),
      "the card's heading should sit under the Expert's header pill",
    ).toBe(true);
  }
  if (!wheel) return;
  const scroller = log.locator(":scope > div").first();
  const before = await scroller.evaluate((el) => el.scrollTop);
  check(before, "the chat has room to scroll up").toBeGreaterThan(0);
  // The lowest point of the pane the chat itself draws (with the chat pushed
  // up, the part left blank), above anything that floats over its foot.
  const point = await log.evaluate((el) => {
    const box = el.getBoundingClientRect();
    const x = box.left + box.width * 0.3;
    for (let y = box.bottom - 24; y > box.top + 100; y -= 16) {
      const hit = document.elementFromPoint(x, y);
      if (hit && el.contains(hit) && !hit.closest("button")) return { x, y };
    }
    return { x, y: box.top + box.height / 2 };
  });
  await page.mouse.move(point.x, point.y);
  await page.mouse.wheel(0, -400);
  await check
    .poll(() => scroller.evaluate((el) => el.scrollTop), {
      message: "the wheel low in the pane should scroll the chat up",
      timeout: 5_000,
    })
    .toBeLessThan(before);
}

/** Waits until neither the chat's log nor its scroll area moves between
 *  two reads, so a smooth landing has finished. */
async function expectScrollSettled(log: Locator) {
  let last = "";
  await expect
    .poll(
      async () => {
        const now = await log.evaluate(
          (el) =>
            `${el.scrollTop}/${(el.firstElementChild as HTMLElement | null)?.scrollTop ?? 0}`,
        );
        const same = now === last;
        last = now;
        return same;
      },
      {
        message: "the chat should stop scrolling",
        intervals: [400],
        timeout: 15_000,
      },
    )
    .toBe(true);
}

async function expectTasksOn(page: Page) {
  const flags = await servedFlags(page);
  expect(flags["expert-tasks"], "the backend should serve tasks on").toBe(true);
  const home = await page.request.get("/api/proxy/api/tasks/home");
  expect(home.status(), "the tasks API should answer").toBe(200);
}

/** Adds *text* to the expert's voice, which their system prompt carries:
 *  where a journey's marker rides when the platform writes the message. */
async function addToVoice(page: Page, expertID: string, text: string) {
  const read = await page.request.get(`/api/proxy/api/experts/${expertID}`);
  expect(read.ok(), `reading expert ${expertID}: ${read.status()}`).toBe(true);
  const soul = (await read.json()) as {
    name: string;
    identity: string;
    voice_preferences: string;
    boundaries: string;
  };
  const saved = await page.request.patch(
    `/api/proxy/api/experts/${expertID}/soul`,
    {
      data: {
        name: soul.name,
        identity: soul.identity,
        voice_preferences: `${soul.voice_preferences}\n\n${text}`.trim(),
        boundaries: soul.boundaries,
      },
    },
  );
  expect(saved.ok(), `saving the voice: ${saved.status()}`).toBe(true);
}

/**
 * An expert's opening question closed quietly: cancelled for its own reason,
 * gone from the chat, not finished this week and not on Home, and the expert
 * no longer needs the person.
 */
async function expectClosedQuietly(
  page: Page,
  sessionID: string,
  taskID: string,
  expertID: string,
) {
  await expect
    .poll(async () => (await taskDetail(page, taskID)).status, {
      message: "the keeper should close the opening question",
      timeout: KEEPER_TIMEOUT,
    })
    .toMatch(/^(DONE|CANCELLED)$/);
  const closed = await taskDetail(page, taskID);
  expect(
    closed.status,
    "the opening question closes quietly, never as a finished task",
  ).toBe("CANCELLED");
  expect(
    closed.events
      .filter((event) => event.kind === "status_changed")
      .map((event) => event.data.reason),
    "it closes for its own reason",
  ).toContain("setup_closed");
  expect(
    (await chatTasks(page, sessionID)).tasks,
    "the chat lists no task",
  ).toEqual([]);
  await expect(taskCards(page), "the chat shows no task card").toHaveCount(0, {
    timeout: KEEPER_TIMEOUT,
  });
  const feed = await homeFeed(page);
  expect(
    {
      finishedThisWeek: feed.finished_this_week,
      listed: feed.finished.some((t) => t.id === taskID),
      cards: feed.cards.filter((c) => c.task.id === taskID).map((c) => c.kind),
    },
    "Home counts nothing finished and shows nothing for it",
  ).toEqual({ finishedThisWeek: 0, listed: false, cards: [] });
  const row = feed.team.find((member) => member.expert?.id === expertID);
  expect(row?.state, "the expert no longer needs you").not.toBe("needs_you");
  const region = await openTasksHome(page);
  await expect(
    region.getByRole("button", { name: /finished this week/ }),
    "Home says nothing was finished this week",
  ).toHaveCount(0);
}

/** Hires the first roster expert by name, through the API, set up. */
async function hireExpert(page: Page): Promise<Expert> {
  const templates = (await listTemplates(page)).sort((a, b) =>
    a.name.localeCompare(b.name),
  );
  expect(templates.length, "the roster should be published").toBeGreaterThan(0);
  const expert = await hireThroughAPI(page, templates[0].id);
  return waitForSetup(page, expert.id);
}

/**
 * Steps 1 and 2 of the report journeys: tasks on, an expert hired, and in a
 * new chat with them the expert writes a three-step to-do list, which starts
 * a task the chat shows.
 */
async function startReportTask(page: Page, journey: string) {
  const run = scriptedRun("task-todo-start");
  let expert = {} as Expert;
  let sessionID = "";
  let taskID = "";
  await test.step(`${journey}.1 tasks are on and an expert is hired`, async () => {
    await expectTasksOn(page);
    expert = await hireExpert(page);
  });
  await test.step(`${journey}.2 asked for the report, the expert writes a to-do list and the chat shows its task`, async () => {
    sessionID = await createChat(page, { expertID: expert.id });
    await openChat(page, sessionID);
    const ask = `Write the weekly report. ${run.marker}`;
    await sendMessage(page, ask);
    await expect(
      page.getByText(todoStart.turns[1].text!, { exact: true }),
      "the expert should say it started",
    ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
    await expectChatSettled(page, sessionID);
    const task = await waitForTask(
      page,
      sessionID,
      (t) => t.status === "WORKING" && t.steps_total === 3,
      "the to-do list should start a working task with three steps",
      KEEPER_TIMEOUT,
    );
    expect(task.origin).toBe("TODO_LIST");
    expect(task.expert?.id, "the task is the expert's").toBe(expert.id);
    expect(task.start_text).toBe(ask);
    taskID = task.id;
    await expect(
      taskCard(page, taskID),
      "the chat should show the task's card",
    ).toBeVisible({ timeout: KEEPER_TIMEOUT });
    await expect(taskCards(page), "one task card").toHaveCount(1);
  });
  return { expert, sessionID, taskID, nonce: run.nonce };
}

/**
 * Steps 1 and 2 of the approval journeys: tasks and auto mode on, an expert
 * hired, and in a new chat with them in Ask first, the expert's turn parks
 * `cards` approval cards and the task waits on the person.
 */
async function startApprovalTask(
  page: Page,
  journey: string,
  message: string,
  script: ModelScript,
  cards: number,
) {
  let expert = {} as Expert;
  let asked = { sessionID: "", taskID: "", title: "" };
  await test.step(`${journey}.1 tasks and approvals are on and an expert is hired`, async () => {
    await expectTasksOn(page);
    const flags = await servedFlags(page);
    expect(flags["copilot-auto-mode"], "approvals should be on").toBe(true);
    expert = await hireExpert(page);
  });
  await test.step(`${journey}.2 the expert asks for an OK in the chat and the task waits on the person`, async () => {
    asked = await askForApproval(page, expert, message, script, cards);
  });
  return { expert, ...asked };
}

/**
 * In a new chat with `expert` in Ask first, `message` makes the expert's
 * turn park `cards` approval cards, and the task waits on the person.
 */
async function askForApproval(
  page: Page,
  expert: Expert,
  message: string,
  script: ModelScript,
  cards: number,
) {
  const sessionID = await createChat(page, {
    expertID: expert.id,
    autopilotMode: "ask_first",
  });
  await openChat(page, sessionID);
  await sendMessage(page, message);
  await expect(
    page.getByText(script.turns[1].text!, { exact: true }),
    "the expert should ask for the OK",
  ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
  await expectChatSettled(page, sessionID);
  const task = await waitForTask(
    page,
    sessionID,
    (t) => t.status === "NEEDS_YOU" && t.approvals.length === cards,
    `the task should wait on ${cards} approval(s)`,
    KEEPER_TIMEOUT,
  );
  expect(task.expert?.id).toBe(expert.id);
  const reviews = await chatReviews(sessionID);
  expect(
    reviews.map((review) => review.status),
    "the cards wait for the person",
  ).toEqual(Array(cards).fill("WAITING"));
  return { sessionID, taskID: task.id, title: task.title };
}

async function createFolder(page: Page, name: string) {
  const response = await page.request.post("/api/proxy/api/library/folders", {
    data: { name },
  });
  expect(
    response.status(),
    `creating folder ${name}: ${await response.text()}`,
  ).toBe(201);
  return ((await response.json()) as { id: string }).id;
}

async function folderNames(page: Page) {
  const response = await page.request.get("/api/proxy/api/library/folders");
  expect(response.ok(), `GET folders: ${response.status()}`).toBe(true);
  const body = (await response.json()) as { folders: { name: string }[] };
  return body.folders.map((folder) => folder.name);
}

function pick(task: {
  title: string;
  status: string;
  steps: unknown;
  standing: string | null;
}) {
  return {
    title: task.title,
    status: task.status,
    steps: task.steps,
    standing: task.standing,
  };
}

// A next run as Home's team row and Every week say it: "Fri, 8:00 AM",
// "Today, 8:00 AM", or past the week "Feb 29, 12:00 AM"; never "Next ...".
const NEXT_RUN_TEXT =
  /^(Today|Mon|Tue|Wed|Thu|Fri|Sat|Sun|[A-Z][a-z]{2} \d{1,2}), \d{1,2}:\d{2}\s(AM|PM)$/;
// The chat's Scheduled card: "Next run Fri, Dec 18, 8:00 AM. Nothing to do
// until then."
const SCHEDULED_CARD_NEXT_RUN =
  /^Next run (Mon|Tue|Wed|Thu|Fri|Sat|Sun), [A-Z][a-z]{2} \d{1,2}, \d{1,2}:\d{2}\s(AM|PM)\. Nothing to do until then\.$/;

/** At 390 px, In motion's one row puts the meter under the words, as wide
 *  as them, and holds the title to two lines; back at 1280 the meter sits
 *  right of the words again. Checked softly, then the window is put back. */
async function expectMotionRowAtPhoneWidth(page: Page) {
  const motion = homeSection(page, "In motion");
  const meter = motion.getByRole("progressbar");
  const titleID = await meter.getAttribute("aria-labelledby");
  const title = page.locator(`[id="${titleID}"]`);
  const original = page.viewportSize();
  await page.setViewportSize({ width: 390, height: 844 });
  try {
    await expect(meter).toBeVisible();
    const [titleBox, meterBox] = await Promise.all([
      title.boundingBox(),
      meter.boundingBox(),
    ]);
    expect
      .soft(
        meterBox!.y,
        "at 390 px the meter sits under the title, not beside it",
      )
      .toBeGreaterThanOrEqual(titleBox!.y + titleBox!.height);
    expect
      .soft(
        Math.abs(meterBox!.width - titleBox!.width),
        `at 390 px the meter (${meterBox!.width}px) is as wide as the words (${titleBox!.width}px)`,
      )
      .toBeLessThan(2);
    expect
      .soft(
        await title.evaluate((el) => getComputedStyle(el).webkitLineClamp),
        "at 390 px the title holds to two lines",
      )
      .toBe("2");
  } finally {
    if (original) await page.setViewportSize(original);
  }
  await expect(meter).toBeVisible();
  const [titleBox, meterBox] = await Promise.all([
    title.boundingBox(),
    meter.boundingBox(),
  ]);
  expect
    .soft(meterBox!.x, "at 1280 px the meter sits right of the words")
    .toBeGreaterThanOrEqual(titleBox!.x + titleBox!.width);
  expect
    .soft(
      await title.evaluate((el) => getComputedStyle(el).webkitLineClamp),
      "at 1280 px the title is not clamped",
    )
    .not.toBe("2");
}

/** Home, read again after a result was seen: the result still shows under
 *  Ready for you (its file row named *file*), with no New mark, and the
 *  section does not count it as new. */
async function expectSeenResultStays(
  page: Page,
  file: string,
  { soft = false }: { soft?: boolean } = {},
) {
  function check(actual: Locator, message: string) {
    return soft ? expect.soft(actual, message) : expect(actual, message);
  }
  const ready = homeSection(page, "Ready for you");
  await check(
    ready.getByRole("button", { name: file, exact: true }),
    "the result seen today stays under Ready for you",
  ).toBeVisible();
  await check(
    yourTasks(page).getByText("New", { exact: true }),
    "a seen result has no New mark",
  ).toHaveCount(0);
  await check(
    ready.getByText(/^\d+ new$/),
    "Ready for you counts only new results",
  ).toHaveCount(0);
}

/** The quiet day's idea card (named by its *ask*): "Yes, start" and
 *  "Another idea" are as wide as their words, on one line, at 1280 and at
 *  390 px, never stretched across the card. */
async function expectCompactIdeaButtons(page: Page, ask: string) {
  const card = yourTasks(page).getByRole("article", { name: ask, exact: true });
  await expect(card, "the idea's card shows").toBeVisible();
  const start = card.getByRole("button", { name: "Yes, start", exact: true });
  const another = card.getByRole("button", {
    name: "Another idea",
    exact: true,
  });
  const original = page.viewportSize();
  try {
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: width === 390 ? 844 : 720 });
      await expect(start).toBeVisible();
      const [cardBox, startBox, anotherBox] = await Promise.all([
        card.boundingBox(),
        start.boundingBox(),
        another.boundingBox(),
      ]);
      expect
        .soft(
          Math.abs(startBox!.y - anotherBox!.y),
          `at ${width} px the two buttons sit on one line`,
        )
        .toBeLessThan(2);
      expect(
        startBox!.width + anotherBox!.width,
        `at ${width} px the buttons (${startBox!.width}px and ${anotherBox!.width}px) are as wide as their words, not the card (${cardBox!.width}px)`,
      ).toBeLessThan(cardBox!.width * (width === 390 ? 0.8 : 0.6));
    }
  } finally {
    if (original) await page.setViewportSize(original);
  }
}

/** A task's next step as its row offers it: the question, the button, the
 *  repeat and whether it was answered; null with none. */
function repeatOf(task: Task | undefined) {
  const step = task?.next_step;
  if (!step) return null;
  return {
    ask: step.ask,
    button: step.button,
    cron: step.cron,
    state: step.state,
  };
}

/** Checks `scope` offers the repeat as the next-step row every card shows:
 *  a row named by its question, with the server's button for every Friday
 *  at 8:00 and "Not now" beside it. */
async function expectRepeatRow(scope: Locator, ask: string, message: string) {
  const row = scope.getByRole("group", { name: ask, exact: true });
  await expect(row, message).toBeVisible({ timeout: KEEPER_TIMEOUT });
  await expect(
    row.getByRole("button", { name: FRIDAY_AT_EIGHT.button, exact: true }),
    "the row's button names the repeat",
  ).toBeVisible();
  await expect(
    row.getByRole("button", { name: "Not now", exact: true }),
  ).toBeVisible();
}

/** Checks Home shows the scheduled task `taskID` as `expert`'s, never
 *  Otto's: the feed's owner, the team row, and the name its Every week row
 *  starts with. */
async function expectRepeatIsTheExperts(
  page: Page,
  taskID: string,
  expert: Expert,
) {
  const feed = await homeFeed(page);
  const scheduled = feed.scheduled.find((t) => t.id === taskID);
  expect(scheduled?.status, "Home lists the repeat under Every week").toBe(
    "SCHEDULED",
  );
  expect(
    scheduled?.expert?.id ?? "Otto",
    "Home lists the repeat as the expert's",
  ).toBe(expert.id);
  expect(
    feed.team.find((member) => member.expert?.id === expert.id)?.state,
    "the team row has the expert scheduled",
  ).toBe("scheduled");
  expect(
    feed.team
      .filter((member) => member.expert === null)
      .map((member) => member.state),
    "Otto has nothing scheduled",
  ).not.toContain("scheduled");
  await openTasksHome(page);
  const row = homeSection(page, "Every week")
    .getByRole("listitem")
    .filter({ hasText: scheduled!.title });
  await expect(row, "Every week lists the repeat").toHaveCount(1);
  const name = expert.name.trim().split(/\s+/)[0];
  await expect(row, "Every week names the expert who runs it").toContainText(
    `${name}.`,
  );
  await expect(row, "Every week never says Otto runs it").not.toContainText(
    "Otto.",
  );
}
