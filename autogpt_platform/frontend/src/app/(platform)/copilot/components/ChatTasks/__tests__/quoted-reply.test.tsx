import { cleanup, screen, within } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { flags, renderChat, serveChat } from "./chatHarness";
import {
  SESSION,
  assistantRow,
  backgroundRow,
  chatTasks,
  resultRow,
  taskView,
  userRow,
  wakeRow,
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

const ASK = "Can you follow up on the quotes nobody answered?";
const OLDER = [
  userRow(2, ASK),
  assistantRow(3, "I need one thing from you to keep going."),
];
const NEWER = [
  userRow(4, "Different topic: how fast should I answer a quote?"),
  assistantRow(5, "One working day."),
  wakeRow(6),
  resultRow(7, "review-1"),
  assistantRow(8, "All 10 are sent. I'll tell you here when someone replies."),
];
const TASK = taskView({
  start_sequence: 2,
  approvals: [
    { review_id: "review-1", tool_call_id: "call-1", waiting: false },
  ],
});

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

describe("an Expert's update after the person moved on", () => {
  test("quotes the message where its task started, above the update", async () => {
    serveChat({ tasks: chatTasks([TASK]) });
    renderChat([...OLDER, ...NEWER]);
    const quote = await screen.findByRole("button", {
      name: `Jump to where this task started: ${ASK}`,
    });
    expect(within(quote).getByText("You")).toBeDefined();
    const update = screen.getByText(/All 10 are sent/);
    expect(
      quote.compareDocumentPosition(update) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(screen.getAllByTestId("task-quote")).toHaveLength(1);
  });

  const UPDATE = assistantRow(8, "Here is where it stands.");
  test.each([
    ["declined", [wakeRow(6), resultRow(7, "review-1", "rejected"), UPDATE]],
    ["failed", [wakeRow(6), resultRow(7, "review-1", "failed"), UPDATE]],
    ["a background result", [backgroundRow(8, "Here is where it stands.")]],
  ] as const)("quotes the start on an update after %s", async (_, rows) => {
    serveChat({ tasks: chatTasks([TASK]) });
    renderChat([...OLDER, ...NEWER.slice(0, 2), ...rows]);
    const quote = await screen.findByRole("button", {
      name: `Jump to where this task started: ${ASK}`,
    });
    const update = screen.getByText("Here is where it stands.");
    expect(
      quote.compareDocumentPosition(update) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  test("quotes the start on the update that finished it", async () => {
    const done = taskView({
      ...TASK,
      status: "DONE",
      live_status: "DONE",
      seen: true,
      finished_at: new Date("2026-12-04T09:31:00Z"),
    });
    const turnStats = new Map([
      [`${SESSION}-seq-8`, { createdAt: "2026-12-04T09:30:00Z" }],
    ]);
    serveChat({ tasks: chatTasks([done]) });
    renderChat([...OLDER, ...NEWER], { turnStats });
    expect(
      await screen.findByRole("button", {
        name: `Jump to where this task started: ${ASK}`,
      }),
    ).toBeDefined();
  });
});
