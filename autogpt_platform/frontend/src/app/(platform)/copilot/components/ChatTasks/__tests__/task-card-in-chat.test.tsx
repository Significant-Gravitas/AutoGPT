import { getMarkTaskSeenMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import { server } from "@/mocks/mock-server";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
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
import { ShownAtOnce, ShownInLaterReport } from "./chatMocks";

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

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  vi.unstubAllGlobals();
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

/** A client that sends a failed report again at once, not after the
 *  backoff a browser waits. */
function retryAtOnce() {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retryDelay: 0 },
    },
  });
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
    expect(within(card).getByText("Status: Working")).toBeDefined();
    expect(tasksRequests).toEqual([`/api/proxy/api/tasks/chat/${SESSION}`]);
  });

  test.each([
    [
      {
        status: "NEEDS_YOU",
        live_status: "NEEDS_YOU",
        waiting_on: "Which list should I use?",
      },
      "Status: Needs you",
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
      // The weekday, the date and the time (the tests run in UTC).
      "Next run Tue, Dec 8, 9:00 AM. Nothing to do until then.",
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
  });

  test("a finished task is marked seen when a later report in the same call shows it", async () => {
    const seen: string[] = [];
    vi.stubGlobal("IntersectionObserver", ShownInLaterReport);
    serveChat({
      tasks: chatTasks([taskView({ status: "DONE", live_status: "DONE" })]),
    });
    server.use(
      getMarkTaskSeenMockHandler(({ params }) => {
        seen.push(String(params.taskId));
        return taskView({ status: "DONE", live_status: "DONE", seen: true });
      }),
    );
    renderChat(ROWS);
    await findCard();
    await waitFor(() => expect(seen).toEqual(["task-1"]));
  });

  test("a finished task is still marked seen when the first report fails", async () => {
    const seen: string[] = [];
    vi.stubGlobal("IntersectionObserver", ShownAtOnce);
    serveChat({
      tasks: chatTasks([taskView({ status: "DONE", live_status: "DONE" })]),
    });
    server.use(
      http.post("/api/proxy/api/tasks/:taskId/seen", ({ params }) => {
        seen.push(String(params.taskId));
        return seen.length === 1
          ? HttpResponse.json({ detail: "Boom" }, { status: 503 })
          : HttpResponse.json(
              taskView({ status: "DONE", live_status: "DONE", seen: true }),
            );
      }),
    );
    renderChat(ROWS, {}, { queryClient: retryAtOnce() });
    await findCard();
    await waitFor(() => expect(seen).toEqual(["task-1", "task-1"]));
    // The second report landed: the chat reads its tasks again.
    await waitFor(() => expect(tasksRequests).toHaveLength(2));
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

  describe("one file row in the chat", () => {
    const FILE = "0b6c3d4e-1f2a-4b5c-8d9e-0f1a2b3c4d5e";
    const done = taskView({
      start_sequence: 2,
      status: "DONE",
      live_status: "DONE",
      steps_done: 3,
      result: {
        summary: "The follow-ups are written.",
        files: [{ id: FILE, name: "follow-ups.md" }],
      },
    });

    test("the card leaves out a file the reply right above it already shows", async () => {
      serveChat({ tasks: chatTasks([done]) });
      renderChat([
        ...ROWS.slice(0, 3),
        assistantRow(3, `They are in [follow-ups.md](workspace://${FILE}).`),
      ]);
      const card = await findCard();
      expect(
        within(card).getByText("The follow-ups are written."),
      ).toBeDefined();
      expect(
        within(card).queryByRole("button", { name: "Open follow-ups.md" }),
      ).toBeNull();
    });

    test("a file the reply above does not show stays on the card", async () => {
      serveChat({ tasks: chatTasks([done]) });
      renderChat(ROWS);
      const card = await findCard();
      expect(
        within(card).getByRole("button", { name: "Open follow-ups.md" }),
      ).toBeDefined();
    });
  });
});
