import { getAnswerNextStepMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import { assistantRow, chatTasks, taskView, userRow } from "./fixtures";

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) =>
  (await import("./chatMocks")).flagMock(importOriginal as never),
);
vi.mock(
  "use-stick-to-bottom",
  async () => (await import("./chatMocks")).stickToBottomMock,
);
vi.mock(
  "@/components/organisms/Conversation/Conversation",
  async () => (await import("./chatMocks")).conversationMock,
);
vi.mock(
  "../../ChatMessagesContainer/components/ChainMessageParts",
  async () => (await import("./chatMocks")).chainMock,
);
vi.mock(
  "../../ChatMessagesContainer/components/AssistantMessageActions",
  async () => (await import("./chatMocks")).actionsMock,
);
vi.mock(
  "framer-motion",
  async () =>
    (await import("../../ExpertTaskCard/__tests__/framerMotionMock"))
      .framerMotionMock,
);

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I need one thing from you to keep going."),
];
beforeEach(() => {
  flags.tasks = true;
  chatActions.onSend.mockReset();
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

/** Serves the list from a variable the test changes as the server would. */
function serveLive(initial: TaskView[]) {
  const state = { tasks: initial };
  serveChat({ tasks: () => chatTasks(state.tasks) });
  return state;
}

describe("the next step a finished task offers", () => {
  const done = taskView({
    status: "DONE",
    live_status: "DONE",
    seen: true,
    result: { summary: "10 follow-ups sent." },
    next_step: {
      ask: "Want me to check for replies every weekday?",
      button: "Yes, every weekday",
      title: "Check for replies",
      prompt: "Check for replies",
      cron: "0 9 * * 1-5",
      state: "offered",
    },
  });

  test("the next step is a quiet row with a secondary button and a ghost Not now", async () => {
    serveLive([done]);
    renderChat(ROWS);
    const card = await findCard();

    // Home's row: named by its question, under a hairline, at the card's foot.
    const row = within(card).getByRole("group", {
      name: "Want me to check for replies every weekday?",
    });
    expect(row.className).toMatch(/(^|\s)border-t(\s|$)/);
    expect(row.className).toMatch(/(^|\s)border-separator(\s|$)/);
    expect(card.lastElementChild?.contains(row)).toBe(true);
    const yes = within(row).getByRole("button", { name: "Yes, every weekday" });
    expect(yes.classList.contains("bg-surface")).toBe(true);
    expect(yes.classList.contains("bg-action")).toBe(false);
    const notNow = within(row).getByRole("button", { name: "Not now" });
    expect(notNow.classList.contains("bg-surface")).toBe(false);
    expect(notNow.classList.contains("bg-action")).toBe(false);
    // No tinted box and no face of its own: the card's header names who asks.
    const tinted = [row, ...row.querySelectorAll("*")].filter((element) =>
      /brand|accent|(info|warning|success)-surface/.test(
        element.getAttribute("class") ?? "",
      ),
    );
    expect(tinted).toEqual([]);
    expect(within(row).queryByRole("img")).toBeNull();
  });

  test.each([
    ["Yes, every weekday", true, "accepted"],
    ["Not now", false, "declined"],
  ] as const)(
    "%s sends that answer, and focus lands on the card",
    async (button, accept, state) => {
      const live = serveLive([done]);
      const answers: boolean[] = [];
      server.use(
        getAnswerNextStepMockHandler(async ({ request }) => {
          answers.push(((await request.json()) as { accept: boolean }).accept);
          live.tasks = [{ ...done, next_step: { ...done.next_step!, state } }];
          return { task: live.tasks[0], next_task: null, turn_started: accept };
        }),
      );
      renderChat(ROWS);
      await userEvent.click(
        await screen.findByRole("button", { name: button }),
      );
      await waitFor(() => expect(answers).toEqual([accept]));
      await waitFor(() =>
        expect(screen.queryByRole("button", { name: button })).toBeNull(),
      );
      expect(chatActions.onBackendTurn).toHaveBeenCalledTimes(accept ? 1 : 0);
      const card = await findCard();
      await waitFor(() => expect(document.activeElement).toBe(card));
    },
  );
});
