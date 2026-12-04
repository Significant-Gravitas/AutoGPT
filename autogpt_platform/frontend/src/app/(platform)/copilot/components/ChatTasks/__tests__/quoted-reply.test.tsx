import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { JUMP_ATTRIBUTE } from "../../ExpertTaskCard/jumpHighlight";
import { reducedMotion } from "../../ExpertTaskCard/__tests__/framerMotionMock";
import { flags, renderChat, serveChat } from "./chatHarness";
import {
  SESSION,
  assistantRow,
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
  reducedMotion.value = false;
  cleanup();
});

function startBubble() {
  const row = document.querySelector(`[data-message-id="${SESSION}-seq-2"]`);
  return row?.firstElementChild ?? null;
}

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

  test("picking the quote jumps to the start and its card and marks them", async () => {
    serveChat({ tasks: chatTasks([TASK]) });
    renderChat([...OLDER, ...NEWER]);
    await userEvent.click(
      await screen.findByRole("button", {
        name: `Jump to where this task started: ${ASK}`,
      }),
    );
    const card = await screen.findByRole("article", {
      name: "Follow up on 10 open quotes",
    });
    await waitFor(() => expect(scrolled[0]).toBe(startBubble()));
    expect(startBubble()?.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(card.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(document.activeElement).toBe(card);
  });

  test("with reduced motion the jump does not glide or fade", async () => {
    reducedMotion.value = true;
    const calls: unknown[] = [];
    Element.prototype.scrollIntoView = function scrollIntoView(
      options?: boolean | ScrollIntoViewOptions,
    ) {
      calls.push(options);
    };
    serveChat({ tasks: chatTasks([TASK]) });
    renderChat([...OLDER, ...NEWER]);
    await userEvent.click(await screen.findByTestId("task-quote"));
    await waitFor(() =>
      expect(calls).toEqual([{ behavior: "auto", block: "center" }]),
    );
    expect(startBubble()?.classList.contains("transition-shadow")).toBe(false);
  });

  test("when the start is not loaded yet, the jump pages older messages in", async () => {
    serveChat({ tasks: chatTasks([TASK]) });
    const onLoadMore = vi.fn();
    const view = renderChat(NEWER, { hasMoreMessages: true, onLoadMore });
    const quote = await screen.findByRole("button", {
      name: "Jump to the task: Follow up on 10 open quotes",
    });
    expect(within(quote).getByText("Task")).toBeDefined();
    await userEvent.click(quote);
    await waitFor(() => expect(onLoadMore).toHaveBeenCalledTimes(1));
    view.rerenderChat([...OLDER, ...NEWER], {
      hasMoreMessages: false,
      onLoadMore,
    });
    await waitFor(() => expect(scrolled[0]).toBe(startBubble()));
    expect(onLoadMore).toHaveBeenCalledTimes(1);
  });

  test("a task with no start message quotes its title and jumps to its card", async () => {
    const task = taskView({
      start_sequence: null,
      start_message_id: null,
      created_at: new Date("2026-12-04T09:00:00Z"),
    });
    const turnStats = new Map([
      [`${SESSION}-seq-3`, { createdAt: "2026-12-04T08:59:00Z" }],
      [`${SESSION}-seq-4`, { createdAt: "2026-12-04T09:10:00Z" }],
      [`${SESSION}-seq-8`, { createdAt: "2026-12-04T09:20:00Z" }],
    ]);
    serveChat({ tasks: chatTasks([task]) });
    renderChat([...OLDER, ...NEWER], { turnStats });
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Jump to the task: Follow up on 10 open quotes",
      }),
    );
    const card = await screen.findByRole("article", {
      name: "Follow up on 10 open quotes",
    });
    await waitFor(() => expect(scrolled[0]).toBe(card));
    expect(card.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
  });

  test("the quote is a button a keyboard reaches and presses", async () => {
    serveChat({ tasks: chatTasks([TASK]) });
    renderChat([...OLDER, ...NEWER]);
    const quote = await screen.findByTestId("task-quote");
    quote.focus();
    await userEvent.keyboard("{Enter}");
    await waitFor(() => expect(scrolled[0]).toBe(startBubble()));
  });
});
