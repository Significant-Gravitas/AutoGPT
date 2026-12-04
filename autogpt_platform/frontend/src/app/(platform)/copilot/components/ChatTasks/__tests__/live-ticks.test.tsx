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

const ROWS = [
  userRow(0, "What's a good length for a subject line?"),
  assistantRow(1, "Six to nine words."),
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I'm on it."),
  userRow(4, "Go ahead."),
];

// Two of three done in the running turn; the record still has one.
const TICKS = todoPart([
  { content: "Find the quotes nobody answered", status: "completed" },
  { content: "Write a follow-up to each person", status: "completed" },
  {
    content: "Send the follow-ups you approve",
    status: "in_progress",
    activeForm: "Sending the follow-ups",
  },
]);

function liveAnswer(parts: ChatRow["parts"]) {
  return { ...assistantRow(5, ""), id: "live-answer", parts } as ChatRow;
}

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

function stepCount(card: HTMLElement) {
  return within(card).getByText(/to-do list/).textContent;
}

async function findCard(name = "Follow up on 10 open quotes") {
  return screen.findByRole("article", { name });
}

describe("the latest turn's ticks on the card", () => {
  test("stay when the turn ends, until the record catches up", async () => {
    const state = { tasks: [taskView({ start_sequence: 2 })] };
    serveChat({ tasks: () => chatTasks(state.tasks) });
    const rows = [...ROWS, liveAnswer([TICKS])];
    const view = renderChat(rows, { status: "streaming" });
    const card = await findCard();
    expect(stepCount(card)).toBe("Max's to-do list: 2 of 3 done");

    view.rerenderChat(rows, { status: "ready" });
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(1));
    expect(stepCount(await findCard())).toBe("Max's to-do list: 2 of 3 done");
    expect(within(card).getByText("Sending the follow-ups")).toBeDefined();

    state.tasks = [
      taskView({
        start_sequence: 2,
        standing: "Sending the follow-ups you approved",
        steps: [
          { name: "Find the quotes nobody answered", state: "done" },
          { name: "Write a follow-up to each person", state: "done" },
          { name: "Send the follow-ups you approve", state: "doing" },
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
    expect(stepCount(await findCard())).toBe("Max's to-do list: 2 of 3 done");
  });

  test("come from the whole turn when a follow-up split its reply", async () => {
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    const live = liveAnswer([
      TICKS,
      {
        type: "data-pending-drained",
        id: "hint-0",
        data: {
          drainedCount: 1,
          messages: [{ id: "pm-1", content: "Also include last week's." }],
        },
      } as unknown as ChatRow["parts"][number],
      { type: "text", text: "Adding last week's too.", state: "done" },
    ]);
    renderChat([...ROWS, live], { status: "streaming" });
    expect(await screen.findByText("Also include last week's.")).toBeDefined();
    expect(stepCount(await findCard())).toBe("Max's to-do list: 2 of 3 done");
  });

  test("go only to the newest open task", async () => {
    const older = taskView({
      id: "task-0",
      title: "Find a subject line",
      start_sequence: 0,
      created_at: new Date("2026-12-04T08:00:00Z"),
    });
    serveChat({
      tasks: chatTasks([older, taskView({ start_sequence: 2 })]),
    });
    renderChat([...ROWS, liveAnswer([TICKS])], { status: "streaming" });
    expect(stepCount(await findCard())).toBe("Max's to-do list: 2 of 3 done");
    expect(stepCount(await findCard("Find a subject line"))).toBe(
      "Max's to-do list: 1 of 3 done",
    );
  });
});
