import { getPostV2ProcessReviewActionMockHandler200 } from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import {
  chatActions,
  flags,
  renderChat,
  serveChat,
  tasksRequests,
} from "./chatHarness";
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
const CARD_QUEUE = "What Max needs for Follow up on 10 open quotes";
const QUOTES = folder("q1", "Quotes");

function waitingOn(reviewId: string, overrides = {}) {
  return taskView({
    start_sequence: 2,
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    waiting_on: "Your OK on 1 action",
    approvals: [
      { review_id: reviewId, tool_call_id: "call-q1", waiting: true },
    ],
    ...overrides,
  });
}

beforeEach(() => {
  flags.tasks = true;
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

function chatQueue() {
  return screen.queryByRole("region", { name: "Waiting for you" });
}

/** Records each answer the chat sends to the review endpoint. */
function recordAnswers() {
  const posted: { reviews: { node_exec_id: string; approved: boolean }[] }[] =
    [];
  server.use(
    getPostV2ProcessReviewActionMockHandler200(async ({ request }) => {
      posted.push((await request.json()) as (typeof posted)[number]);
      return { approved_count: 1, rejected_count: 0, failed_count: 0 };
    }),
  );
  return posted;
}

describe("approvals the task waits on", () => {
  test("sit in the card under the task's name, with the ask and buttons that say what happens", async () => {
    serveChat({
      reviews: [QUOTES, folder("other", "Invoices")],
      tasks: chatTasks([waitingOn(QUOTES.node_exec_id)]),
    });
    renderChat(ROWS);
    const card = await findCard();
    const ask = await within(card).findByRole("region", { name: CARD_QUEUE });
    expect(within(card).getByText("Your OK on 1 action")).toBeDefined();
    expect(within(ask).getByText("Quotes")).toBeDefined();
    expect(
      within(ask).getByRole("button", { name: "Create it" }),
    ).toBeDefined();
    expect(
      within(ask).getByRole("button", { name: "Don't create it" }),
    ).toBeDefined();
    const queue = await waitFor(() => chatQueue() as HTMLElement);
    expect(card.contains(queue)).toBe(false);
    expect(within(queue).getByText("Invoices")).toBeDefined();
    expect(within(queue).queryByText("Quotes")).toBeNull();
    expect(
      within(queue).getByRole("button", { name: "Approve" }),
    ).toBeDefined();
  });

  test("an MCP tool's card, which names no call, sits in the card too", async () => {
    const launch = folder("mcp", "Launch");
    const noCall = {
      ...launch,
      payload: { ...(launch.payload as object), tool_call_id: "" },
    };
    serveChat({
      reviews: [noCall, folder("other", "Invoices")],
      tasks: chatTasks([waitingOn(noCall.node_exec_id)]),
    });
    renderChat(ROWS);
    const card = await findCard();
    const ask = await within(card).findByRole("region", { name: CARD_QUEUE });
    expect(within(ask).getByText("Launch")).toBeDefined();
    const queue = await waitFor(() => chatQueue() as HTMLElement);
    expect(within(queue).getByText("Invoices")).toBeDefined();
    expect(within(queue).queryByText("Launch")).toBeNull();
  });

  test("answering on the card sends it, follows the turn and reads the task again", async () => {
    serveChat({
      reviews: [QUOTES],
      tasks: chatTasks([waitingOn(QUOTES.node_exec_id)]),
    });
    const posted = recordAnswers();
    renderChat(ROWS);
    const ask = await within(await findCard()).findByRole("region", {
      name: CARD_QUEUE,
    });
    const before = tasksRequests.length;
    await userEvent.click(
      within(ask).getByRole("button", { name: "Create it" }),
    );
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0].reviews).toEqual([
      expect.objectContaining({
        node_exec_id: QUOTES.node_exec_id,
        approved: true,
      }),
    ]);
    await waitFor(() => expect(chatActions.onBackendTurn).toHaveBeenCalled());
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(before));
  });

  test("turning it down on the card sends a no and reads the task again", async () => {
    serveChat({
      reviews: [QUOTES],
      tasks: chatTasks([waitingOn(QUOTES.node_exec_id)]),
    });
    const posted = recordAnswers();
    renderChat(ROWS);
    const ask = await within(await findCard()).findByRole("region", {
      name: CARD_QUEUE,
    });
    const before = tasksRequests.length;
    await userEvent.click(
      within(ask).getByRole("button", { name: "Don't create it" }),
    );
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0].reviews).toEqual([
      expect.objectContaining({ approved: false }),
    ]);
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(before));
  });

  test("while a turn runs, the card still asks and does not say you can leave", async () => {
    serveChat({
      reviews: [QUOTES],
      tasks: chatTasks([waitingOn(QUOTES.node_exec_id)]),
    });
    renderChat(
      [
        ...ROWS,
        userRow(4, "Quick question first."),
        assistantRow(5, "Sure, ask away."),
      ],
      { status: "streaming" },
    );
    const card = await findCard();
    expect(card.dataset.status).toBe("needs_you");
    expect(
      await within(card).findByRole("region", { name: CARD_QUEUE }),
    ).toBeDefined();
    expect(within(card).queryByText(/You can leave/)).toBeNull();
    expect(chatQueue()).toBeNull();
  });

  test("an approval whose card is not on screen stays in the chat's queue", async () => {
    serveChat({
      reviews: [QUOTES],
      tasks: chatTasks([waitingOn(QUOTES.node_exec_id, { start_sequence: 1 })]),
    });
    renderChat(ROWS, { hasMoreMessages: true, onLoadMore: vi.fn() });
    const queue = await screen.findByRole("region", {
      name: "Waiting for you",
    });
    expect(within(queue).getByText("Quotes")).toBeDefined();
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
  });
});
