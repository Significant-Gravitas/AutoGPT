import { getMarkTaskSeenMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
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
import {
  SESSION,
  assistantRow,
  chatTasks,
  taskView,
  todoPart,
  userRow,
} from "./fixtures";
import { flags, renderChat, serveChat, tasksRequests } from "./chatHarness";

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
const ROWS = [
  userRow(0, "What's a good length for a subject line?"),
  assistantRow(1, "Six to nine words."),
  userRow(2, ASK),
  assistantRow(3, "I'm on it."),
];

// An observer that sees every element at once, as a card on screen would be.
class ShownAtOnce {
  constructor(private callback: IntersectionObserverCallback) {}
  observe(element: Element) {
    this.callback(
      [{ isIntersecting: true, target: element } as IntersectionObserverEntry],
      this as unknown as IntersectionObserver,
    );
  }
  disconnect() {}
  unobserve() {}
}

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

describe("the task card in its chat", () => {
  test("follows the reply to the message that started it", async () => {
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    renderChat(ROWS);

    const card = await findCard();
    expect(card.id).toBe("task-task-1");
    const reply = screen.getByText("I'm on it.");
    expect(
      reply.compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(within(card).getByText("Max, Sales Development Rep")).toBeDefined();
    expect(
      within(card).getByText("Status: Working, step 2 of 4"),
    ).toBeDefined();
    expect(tasksRequests).toEqual([`/api/proxy/api/tasks/chat/${SESSION}`]);
  });

  test.each([
    [
      {
        status: "NEEDS_YOU",
        live_status: "NEEDS_YOU",
        waiting_on: "Which list should I use?",
      },
      "Status: Your call, step 3 of 4",
      "Which list should I use?",
    ],
    [
      {
        status: "STUCK",
        live_status: "STUCK",
        waiting_on: "9 sent, 1 failed.",
      },
      "Status: Stuck",
      "9 sent, 1 failed.",
    ],
    [
      {
        status: "SCHEDULED",
        live_status: "SCHEDULED",
        next_run_at: new Date("2026-12-08T09:00:00Z"),
      },
      "Status: Scheduled",
      null,
    ],
    [
      { status: "CANCELLED", live_status: "CANCELLED" },
      "Status: Cancelled",
      null,
    ],
  ] as const)(
    "shows %o as its own state",
    async (overrides, statusLine, line) => {
      serveChat({ tasks: chatTasks([taskView({ ...overrides })]) });
      renderChat(ROWS);
      const card = await findCard();
      expect(within(card).getByText(statusLine)).toBeDefined();
      if (line) expect(within(card).getByText(line)).toBeDefined();
    },
  );

  test("a finished task shows its result and is marked seen once shown", async () => {
    const seen: string[] = [];
    vi.stubGlobal("IntersectionObserver", ShownAtOnce);
    serveChat({
      tasks: chatTasks([
        taskView({
          status: "DONE",
          live_status: "DONE",
          result: {
            summary: "10 follow-ups sent.",
            files: [{ id: "file-1", name: "follow-ups.csv" }],
          },
        }),
      ]),
    });
    server.use(
      getMarkTaskSeenMockHandler(({ params }) => {
        seen.push(String(params.taskId));
        return taskView({ status: "DONE", live_status: "DONE", seen: true });
      }),
    );
    renderChat(ROWS);
    const card = await findCard();
    expect(within(card).getByText("10 follow-ups sent.")).toBeDefined();
    expect(within(card).getByText("follow-ups.csv")).toBeDefined();
    await waitFor(() => expect(seen).toEqual(["task-1"]));
    vi.unstubAllGlobals();
  });

  test("while a turn runs, the turn's ticks move the steps forward only", async () => {
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    const live = {
      ...assistantRow(5, ""),
      id: "live-answer",
      parts: [
        todoPart([
          { content: "Find the quotes nobody answered", status: "pending" },
          { content: "Write a follow-up to each person", status: "completed" },
          {
            content: "Send the follow-ups you approve",
            status: "in_progress",
            activeForm: "Sending the follow-ups",
          },
        ]),
      ],
    };
    renderChat([...ROWS, userRow(4, "Go ahead."), live], {
      status: "streaming",
    });
    const card = await findCard();
    expect(within(card).getByText("Sending the follow-ups")).toBeDefined();
    expect(
      within(card).getByText("Max's to-do list: 2 of 3 done"),
    ).toBeDefined();
  });

  test("the chat's tasks are read again when a turn ends", async () => {
    serveChat({ tasks: chatTasks([taskView()]) });
    const view = renderChat(ROWS, { status: "streaming" });
    await findCard();
    const before = tasksRequests.length;
    view.rerenderChat(ROWS, { status: "ready" });
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(before));
  });
});

describe("the chat's tasks while they load or fail", () => {
  test("a link to a task shows its card loading, then scrolls to it", async () => {
    window.location.hash = "#task-task-1";
    const scrolled: Element[] = [];
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function scrollIntoView(this: Element) {
      scrolled.push(this);
    };
    serveChat();
    server.use(
      http.get("/api/proxy/api/tasks/chat/:sessionId", async () => {
        await delay(100);
        return HttpResponse.json(chatTasks([taskView()]));
      }),
    );
    try {
      renderChat(ROWS);
      expect(
        await screen.findByRole("status", { name: "Loading the task" }),
      ).toBeDefined();
      const card = await findCard();
      await waitFor(() => expect(scrolled).toEqual([card]));
      expect(document.activeElement).toBe(card);
      expect(
        screen.queryByRole("status", { name: "Loading the task" }),
      ).toBeNull();
    } finally {
      Element.prototype.scrollIntoView = original;
      window.location.hash = "";
    }
  });

  test("a failed load says so and tries again", async () => {
    serveChat();
    let fail = true;
    server.use(
      http.get("/api/proxy/api/tasks/chat/:sessionId", () =>
        fail
          ? HttpResponse.json({ detail: "Boom" }, { status: 500 })
          : HttpResponse.json(chatTasks([taskView()])),
      ),
    );
    renderChat(ROWS);
    // One retry, a second apart, before the card says it failed.
    expect(
      await screen.findByTestId("expert-task-card-error", undefined, {
        timeout: 8000,
      }),
    ).toBeDefined();
    fail = false;
    await userEvent.click(screen.getByRole("button", { name: /try again/i }));
    expect(await findCard()).toBeDefined();
  });

  test("a chat with no task offers to track it", async () => {
    serveChat({ tasks: chatTasks() });
    renderChat(ROWS);
    expect(
      await screen.findByRole("button", { name: "Track this chat" }),
    ).toBeDefined();
    expect(screen.queryByRole("article")).toBeNull();
  });
});
