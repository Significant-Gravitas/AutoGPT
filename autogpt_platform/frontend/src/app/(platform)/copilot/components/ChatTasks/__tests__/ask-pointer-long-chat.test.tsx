import { getMarkTaskSeenMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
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
import { flags, renderChat, serveChat, tasksRequests } from "./chatHarness";
import { ShownAtOnce } from "./chatMocks";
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

// A chat long enough that the message which started the task is on a page
// not loaded yet, so the task's card is not on screen.
const OLDER = [
  userRow(2, "Can you write this week's report?"),
  assistantRow(3, "On it. I'll put it in your files."),
];
const NEWER = [
  userRow(4, "Different topic: how fast should I answer a quote?"),
  assistantRow(5, "One working day."),
  userRow(6, "And a follow-up after a week?"),
  assistantRow(7, "Yes, one short one."),
];
const TITLE = "Write this week's report";
const QUOTES = folder("q1", "Quotes");

function report(overrides = {}) {
  return taskView({ start_sequence: 2, title: TITLE, ...overrides });
}

const DONE = report({
  status: "DONE",
  live_status: "DONE",
  result: { summary: "", files: [{ id: "file-1", name: "report.md" }] },
  next_step: {
    ask: "Want me to write this report every week?",
    button: "Yes, every Monday at 9:00 AM",
    title: "Write this report every week",
    prompt: "Write it every week.",
    state: "offered",
  },
});

const originalScroll = Element.prototype.scrollIntoView;

beforeEach(() => {
  flags.tasks = true;
  Element.prototype.scrollIntoView = function scrollIntoView() {};
});

afterEach(() => {
  Element.prototype.scrollIntoView = originalScroll;
  vi.unstubAllGlobals();
  cleanup();
});

async function findPointer() {
  return screen.findByTestId("task-ask-pointer");
}

/** The tasks marked seen, by id, with every element on screen at once. */
function captureSeen() {
  const seen: string[] = [];
  vi.stubGlobal("IntersectionObserver", ShownAtOnce);
  server.use(
    getMarkTaskSeenMockHandler(({ params }) => {
      seen.push(String(params.taskId));
      return report({ status: "DONE", live_status: "DONE", seen: true });
    }),
  );
  return seen;
}

describe("a task whose card is above the loaded messages", () => {
  test("a finished task's offer is named at the end, and Go to the task pages its card in", async () => {
    serveChat({ tasks: chatTasks([DONE]) });
    // Async, as the chat's own loader is: the jump must not hand its promise
    // to React as an effect's clean-up.
    const onLoadMore = vi.fn(async () => {});
    const view = renderChat(NEWER, { hasMoreMessages: true, onLoadMore });

    const pointer = await findPointer();
    expect(screen.getAllByTestId("task-ask-pointer")).toHaveLength(1);
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
    expect(pointer.textContent).toContain(
      `Max finished “${TITLE}”. report.md is ready.`,
    );
    expect(pointer.textContent).toContain(
      "Max asks: Want me to write this report every week?",
    );

    await userEvent.click(
      within(pointer).getByRole("button", { name: "Go to the task" }),
    );
    await waitFor(() => expect(onLoadMore).toHaveBeenCalledTimes(1));
    view.rerenderChat([...OLDER, ...NEWER], {
      hasMoreMessages: false,
      onLoadMore,
    });
    const card = await screen.findByRole("article", { name: TITLE });
    await waitFor(() => expect(document.activeElement).toBe(card));
    expect(onLoadMore).toHaveBeenCalledTimes(1);
    expect(screen.queryByText(/Something went wrong/)).toBeNull();
  });

  test("a finished task offering a next step is marked seen once its pointer shows", async () => {
    const seen = captureSeen();
    serveChat({ tasks: chatTasks([DONE]) });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });

    await findPointer();
    await waitFor(() => expect(seen).toEqual(["task-1"]));
  });

  test("a finished task with no next step whose card is not loaded gets a pointer and is marked seen", async () => {
    const seen = captureSeen();
    serveChat({ tasks: chatTasks([{ ...DONE, next_step: null }]) });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });

    const pointer = await findPointer();
    expect(pointer.textContent).toContain(
      `Max finished “${TITLE}”. report.md is ready.`,
    );
    expect(pointer.textContent).not.toContain("Max asks:");
    await waitFor(() => expect(seen).toEqual(["task-1"]));
  });

  test("a finished pointer stays for the visit once the server reads it as seen", async () => {
    let seenOnServer = false;
    vi.stubGlobal("IntersectionObserver", ShownAtOnce);
    server.use(
      getMarkTaskSeenMockHandler(() => {
        seenOnServer = true;
        return report({ status: "DONE", live_status: "DONE", seen: true });
      }),
    );
    serveChat({
      tasks: () =>
        chatTasks([{ ...DONE, next_step: null, seen: seenOnServer }]),
    });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });

    await findPointer();
    await waitFor(() => expect(seenOnServer).toBe(true));
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(1));
    await new Promise((resolve) => setTimeout(resolve, 300));
    const pointer = screen.getByTestId("task-ask-pointer");
    expect(
      within(pointer).getByRole("button", { name: "Go to the task" }),
    ).toBeDefined();
  });

  test("a finished task already seen gets no pointer and is not marked again", async () => {
    const seen = captureSeen();
    serveChat({
      tasks: chatTasks([{ ...DONE, next_step: null, seen: true }]),
    });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });

    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(0));
    await screen.findByText("Yes, one short one.");
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
    expect(seen).toEqual([]);
  });

  test("a stuck task says so at the end", async () => {
    serveChat({
      tasks: chatTasks([report({ status: "STUCK", live_status: "STUCK" })]),
    });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });
    expect((await findPointer()).textContent).toContain(
      `Max is stuck on “${TITLE}”.`,
    );
  });

  test("while the chat runs, the open task gets no pointer: the chip above the message box names it", async () => {
    serveChat({ tasks: chatTasks([report()]) });
    renderChat(NEWER, {
      status: "streaming",
      hasMoreMessages: true,
      onLoadMore: vi.fn(),
    });
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(0));
    await screen.findByText("Yes, one short one.");
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
    expect(screen.queryByText(/is working on/)).toBeNull();
  });

  test("an open task with no turn running gets no pointer", async () => {
    serveChat({ tasks: chatTasks([report()]) });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(0));
    await screen.findByText("Yes, one short one.");
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
  });

  test("a task waiting for an approval gets no pointer, and the approval stays in the chat's queue", async () => {
    serveChat({
      reviews: [QUOTES],
      tasks: chatTasks([
        report({
          status: "NEEDS_YOU",
          live_status: "NEEDS_YOU",
          waiting_on: "Your OK on 1 action",
          approvals: [
            {
              review_id: QUOTES.node_exec_id,
              tool_call_id: "call-q1",
              waiting: true,
            },
          ],
        }),
      ]),
    });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });
    const queue = await screen.findByRole("region", {
      name: "Waiting for you",
    });
    expect(within(queue).getByText("Quotes")).toBeDefined();
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
  });

  test("with tasks off the end of the chat shows nothing", async () => {
    flags.tasks = false;
    serveChat({ tasks: chatTasks([DONE]) });
    renderChat(NEWER, { hasMoreMessages: true, onLoadMore: vi.fn() });
    await screen.findByText("Yes, one short one.");
    expect(tasksRequests).toEqual([]);
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
  });
});
