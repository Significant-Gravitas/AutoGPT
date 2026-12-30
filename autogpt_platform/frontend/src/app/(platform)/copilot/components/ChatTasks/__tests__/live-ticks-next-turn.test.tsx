import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { ChatRow } from "../rowFacts";
import { flags, renderChat, serveChat, tasksRequests } from "./chatHarness";
import {
  assistantRow,
  chatTasks,
  taskView,
  todoPart,
  userRow,
} from "./fixtures";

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

// A follow-up the person queued starts the next turn as soon as one ends,
// before the keeper has written the record, which still has 1 of 3 done.

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I'm on it."),
  userRow(4, "Go ahead."),
];

const STEPS = [
  "Find the quotes nobody answered",
  "Write a follow-up to each person",
  "Send the follow-ups you approve",
];

function ticks(...states: string[]) {
  return todoPart(
    STEPS.map((content, i) => ({
      content,
      status: states[i],
      activeForm: i === 2 ? "Sending the follow-ups" : undefined,
    })),
  );
}

function answer(seq: number, parts: ChatRow["parts"]) {
  return { ...assistantRow(seq, ""), parts } as ChatRow;
}

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

async function stepCount() {
  const card = await screen.findByRole("article", {
    name: "Follow up on 10 open quotes",
  });
  return within(card).getByText(/to-do list/).textContent;
}

async function endTurnThenAskAgain() {
  const state = { tasks: [taskView({ start_sequence: 2 })] };
  serveChat({ tasks: () => chatTasks(state.tasks) });
  const rows = [
    ...ROWS,
    answer(5, [ticks("completed", "completed", "in_progress")]),
  ];
  const view = renderChat(rows, { status: "streaming" });
  expect(await stepCount()).toBe("Max's to-do list: 2 of 3 done");
  view.rerenderChat(rows, { status: "ready" });
  await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(1));
  const next = [...rows, userRow(6, "Also cc Dana on each one.")];
  view.rerenderChat(next, { status: "submitted" });
  return { view, next, state };
}

describe("the ticks a turn ended with, once the next turn starts", () => {
  test("hold until the keeper has written the record", async () => {
    const { view, next, state } = await endTurnThenAskAgain();
    expect(await stepCount()).toBe("Max's to-do list: 2 of 3 done");

    const replied = [...next, assistantRow(7, "Will do.")];
    view.rerenderChat(replied, { status: "streaming" });
    expect(await stepCount()).toBe("Max's to-do list: 2 of 3 done");
    view.rerenderChat(replied, { status: "ready" });
    expect(await stepCount()).toBe("Max's to-do list: 2 of 3 done");

    state.tasks = [
      taskView({
        start_sequence: 2,
        standing: "Sending the follow-ups you approved",
        steps: [
          { name: STEPS[0], state: "done" },
          { name: STEPS[1], state: "done" },
          { name: STEPS[2], state: "doing" },
        ],
        updated_at: new Date("2026-12-04T09:30:00Z"),
      }),
    ];
    expect(
      await screen.findByText(
        "Sending the follow-ups you approved",
        undefined,
        { timeout: 4000 },
      ),
    ).toBeDefined();
    expect(await stepCount()).toBe("Max's to-do list: 2 of 3 done");
  });

  test("never go back under the next turn's own list", async () => {
    const { view, next } = await endTurnThenAskAgain();
    // The next turn writes its list again with the second step still open.
    view.rerenderChat(
      [...next, answer(7, [ticks("completed", "in_progress", "pending")])],
      { status: "streaming" },
    );
    expect(await stepCount()).toBe("Max's to-do list: 2 of 3 done");

    view.rerenderChat(
      [...next, answer(7, [ticks("completed", "completed", "completed")])],
      { status: "streaming" },
    );
    expect(await stepCount()).toBe("Max's to-do list: 3 of 3 done");
  });
});
