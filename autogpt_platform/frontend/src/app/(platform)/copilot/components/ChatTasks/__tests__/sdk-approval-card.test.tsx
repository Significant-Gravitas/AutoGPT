import type { TaskView } from "@/app/api/__generated__/models/taskView";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { folder, heldReview } from "../../ApprovalQueue/__tests__/fixtures";
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import { assistantRow, chatTasks, taskView, userRow } from "./fixtures";
import parked from "./sdkApprovalCard.json";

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

// The card and the task as the API gives them for an approval the Claude
// Agent SDK engine parked: written by the backend's
// sdk_approval_card_db_test.py, so the two cannot drift.
const ROWS = [
  userRow(2, "Post 'Ship it' to my Discord DMs"),
  assistantRow(3, "I need your OK before I post it."),
];
const CARD_QUEUE = "What Max needs for Follow up on 10 open quotes";

function parkedCard() {
  const review = heldReview({
    id: "sdk",
    tool: parked.review.payload.tool,
    args: { content: "Ship it" },
    headline: {
      ask: "Post a message",
      object: "Ship it",
      object_key: "content",
    },
  });
  return {
    ...review,
    node_exec_id: parked.review.node_exec_id,
    payload: {
      ...(review.payload as object),
      tool_call_id: parked.review.payload.tool_call_id,
    },
  };
}

function askingTask() {
  const status = parked.task.status as TaskView["status"];
  return taskView({
    start_sequence: 2,
    status,
    live_status: status,
    waiting_on: parked.task.waiting_on,
    approvals: parked.task.approvals,
  });
}

beforeEach(() => {
  flags.tasks = true;
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

test("an approval the SDK engine parked sits in its task's card, not in the chat's queue", async () => {
  serveChat({
    reviews: [parkedCard(), folder("other", "Invoices")],
    tasks: chatTasks([askingTask()]),
  });
  renderChat(ROWS);
  const card = await screen.findByRole("article", {
    name: "Follow up on 10 open quotes",
  });
  const ask = await within(card).findByRole("region", { name: CARD_QUEUE });
  // One approval asks its own question, as Home asks it.
  expect(within(card).getByText(/^OK to .+\?$/)).toBeDefined();
  expect(within(ask).getByText("Ship it")).toBeDefined();
  const queue = await waitFor(
    () =>
      screen.queryByRole("region", { name: "Waiting for you" }) as HTMLElement,
  );
  expect(card.contains(queue)).toBe(false);
  expect(within(queue).getByText("Invoices")).toBeDefined();
  expect(within(queue).queryByText("Ship it")).toBeNull();
});
