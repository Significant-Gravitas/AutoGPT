import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import type { ChatTasksResponse } from "@/app/api/__generated__/models/chatTasksResponse";
import { flags, renderChat, serveChat } from "./chatHarness";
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

// The flag provider waits for the session before it answers, so a chat
// opened cold from Home or an email draws its approvals with tasks off, then
// turns tasks on while the task list is still on its way.

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I'm on it."),
];
const QUOTES = folder("q1", "Quotes");
const INVOICES = folder("other", "Invoices");

function waitingOnQuotes() {
  return taskView({
    start_sequence: 2,
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    approvals: [
      {
        review_id: QUOTES.node_exec_id,
        tool_call_id: "call-q1",
        waiting: true,
      },
    ],
  });
}

function serveSlowTasks(body: ChatTasksResponse) {
  server.use(
    http.get("/api/proxy/api/tasks/chat/:sessionId", async () => {
      await delay(300);
      return HttpResponse.json(body);
    }),
  );
}

beforeEach(() => {
  flags.tasks = false;
});

afterEach(() => {
  cleanup();
  flags.tasks = true;
});

function settle(ms = 300) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function showQueueThenTurnTasksOn() {
  const view = renderChat(ROWS);
  const queue = await screen.findByRole("region", { name: "Waiting for you" });
  expect(within(queue).getByText("Quotes")).toBeDefined();
  expect(within(queue).getByText("Invoices")).toBeDefined();
  flags.tasks = true;
  view.rerenderChat(ROWS);
}

function queueOutside(card?: HTMLElement) {
  return screen
    .getAllByRole("region", { name: "Waiting for you" })
    .find((region) => !card?.contains(region));
}

describe("when the tasks flag answers after the chat's approvals", () => {
  test("every approval stays answerable in the chat's queue", async () => {
    serveChat({ reviews: [QUOTES, INVOICES] });
    serveSlowTasks(chatTasks([]));
    await showQueueThenTurnTasksOn();

    const queue = await screen.findByRole("region", {
      name: "Waiting for you",
    });
    await waitFor(() => expect(within(queue).getByText("Invoices")));
    await settle();
    expect(screen.queryByText(/Answered elsewhere/)).toBeNull();
    expect(
      within(queue).getAllByRole("button", { name: "Approve" }),
    ).toHaveLength(2);
    expect(
      within(queue).getAllByRole("button", { name: "Reject" }),
    ).toHaveLength(2);
  });

  test("one moves into its task's card, the other stays answerable", async () => {
    serveChat({ reviews: [QUOTES, INVOICES] });
    serveSlowTasks(chatTasks([waitingOnQuotes()]));
    await showQueueThenTurnTasksOn();

    const card = await screen.findByRole("article", {
      name: "Follow up on 10 open quotes",
    });
    expect(await within(card).findByText("Quotes")).toBeDefined();
    await settle();
    expect(screen.queryByText(/Answered elsewhere/)).toBeNull();
    const queue = queueOutside(card);
    expect(queue).toBeDefined();
    expect(within(queue!).queryByText("Quotes")).toBeNull();
    expect(within(queue!).getByText("Invoices")).toBeDefined();
    expect(
      within(queue!).getByRole("button", { name: "Approve" }),
    ).toBeDefined();
    expect(
      within(queue!).getByRole("button", { name: "Reject" }),
    ).toBeDefined();
  });

  test("one answered on Home while the list loads reads as answered elsewhere", async () => {
    serveChat({ reviews: [QUOTES, INVOICES] });
    // Slower than the queue's poll, so Home's answer lands during the wait.
    server.use(
      http.get("/api/proxy/api/tasks/chat/:sessionId", async () => {
        await delay(2500);
        return HttpResponse.json(chatTasks([]));
      }),
    );
    await showQueueThenTurnTasksOn();
    serveChat({ reviews: [INVOICES] });

    expect(
      await screen.findByText(/Answered elsewhere/, undefined, {
        timeout: 4000,
      }),
    ).toBeDefined();
    const queue = queueOutside();
    expect(within(queue!).getByText("Invoices")).toBeDefined();
    expect(screen.getAllByText(/Answered elsewhere/)).toHaveLength(1);
    expect(
      within(queue!).getAllByRole("button", { name: "Approve" }),
    ).toHaveLength(1);
  }, 10_000);
});
