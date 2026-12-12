import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import { flags, renderChat, serveChat, tasksRequests } from "./chatHarness";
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
  assistantRow(3, "I'm on it."),
];
const QUOTES = folder("q1", "Quotes");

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

const originalScroll = Element.prototype.scrollIntoView;
let scrolled: Element[];

beforeEach(() => {
  flags.tasks = true;
  scrolled = [];
  Element.prototype.scrollIntoView = function scrollIntoView(this: Element) {
    scrolled.push(this);
  };
});

afterEach(() => {
  Element.prototype.scrollIntoView = originalScroll;
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

/** Lets the queue's timers run: a receipt shows at once, Close and continue
 *  with it. */
function settle(ms = 300) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

describe("an approval moving into its task's card", () => {
  test("on load, it goes straight to the card and never reads as answered", async () => {
    serveChat({ reviews: [QUOTES] });
    server.use(
      http.get("/api/proxy/api/tasks/chat/:sessionId", async () => {
        await delay(300);
        return HttpResponse.json(chatTasks([waitingOnQuotes()]));
      }),
    );
    renderChat(ROWS);
    await settle(150);
    expect(screen.queryByText("Quotes")).toBeNull();
    const card = await findCard();
    expect(await within(card).findByText("Quotes")).toBeDefined();
    await settle();
    expect(screen.queryByText(/Answered elsewhere/)).toBeNull();
    expect(screen.getAllByText("Quotes")).toHaveLength(1);
  });

  test("when a turn ends and the card takes it, the chat's queue says nothing was answered", async () => {
    const state = { tasks: [taskView({ start_sequence: 2 })] };
    serveChat({
      reviews: [QUOTES, folder("other", "Invoices")],
      tasks: () => chatTasks(state.tasks),
    });
    const view = renderChat(ROWS, { status: "streaming" });
    await findCard();
    await waitFor(() => expect(screen.getByText("Quotes")).toBeDefined());
    state.tasks = [waitingOnQuotes()];
    view.rerenderChat(ROWS, { status: "ready" });
    const card = await findCard();
    expect(await within(card).findByText("Quotes")).toBeDefined();
    await settle();
    expect(screen.queryByText(/Answered elsewhere/)).toBeNull();
    expect(
      screen.queryByRole("button", { name: /close and continue/i }),
    ).toBeNull();
    expect(tasksRequests.length).toBeGreaterThan(1);
  });
});

describe("an approval the card does not ask for", () => {
  test("stays in the chat's queue while the record has not caught up", async () => {
    // The keeper links the approval before it marks the task as waiting.
    const working = {
      ...waitingOnQuotes(),
      status: "WORKING",
      live_status: "WORKING",
    } as const;
    serveChat({ reviews: [QUOTES], tasks: chatTasks([working]) });
    renderChat(ROWS);
    const queue = await screen.findByRole("region", {
      name: "Waiting for you",
    });
    expect(within(queue).getByText("Quotes")).toBeDefined();
    const card = await findCard();
    expect(card.dataset.status).toBe("working");
    expect(within(card).queryByText("Quotes")).toBeNull();
  });
});

describe("a card that asks, above the end of the chat", () => {
  const LATER = [
    userRow(4, "Different topic: how fast should I answer a quote?"),
    assistantRow(5, "One working day."),
    userRow(6, "OK, send the follow-ups now."),
    assistantRow(7, "Here they are. I need your OK to send them."),
  ];

  test("leaves a pointer at the end that goes up to it", async () => {
    serveChat({ reviews: [QUOTES], tasks: chatTasks([waitingOnQuotes()]) });
    renderChat([...ROWS, ...LATER]);
    const pointer = await screen.findByTestId("task-ask-pointer");
    expect(pointer.textContent).toBe(
      "Max needs your OK on “Follow up on 10 open quotes”.Go to the task",
    );
    const last = screen.getByText(
      "Here they are. I need your OK to send them.",
    );
    expect(
      last.compareDocumentPosition(pointer) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    await userEvent.click(
      within(pointer).getByRole("button", { name: "Go to the task" }),
    );
    const card = await findCard();
    await waitFor(() => expect(scrolled).toEqual([card]));
    expect(document.activeElement).toBe(card);
  });

  test("at the end of the chat it needs no pointer", async () => {
    serveChat({ reviews: [QUOTES], tasks: chatTasks([waitingOnQuotes()]) });
    renderChat(ROWS);
    const card = await findCard();
    expect(await within(card).findByText("Quotes")).toBeDefined();
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
  });
});
