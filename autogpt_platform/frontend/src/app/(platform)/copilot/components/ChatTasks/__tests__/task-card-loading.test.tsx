import { server } from "@/mocks/mock-server";
import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ChatMessagesContainer } from "../../ChatMessagesContainer/ChatMessagesContainer";
import { assistantRow, chatTasks, taskView, userRow } from "./fixtures";
import {
  chatProps,
  flags,
  renderChat,
  scrollAreaScrolls,
  scrollLog,
  serveChat,
} from "./chatHarness";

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
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

describe("the chat's tasks while they load or fail", () => {
  test("a link to a task shows its card loading, then scrolls the chat to it", async () => {
    window.location.hash = "#task-task-1";
    const scrolledIntoView: Element[] = [];
    scrollLog.length = 0;
    scrollAreaScrolls.length = 0;
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function scrollIntoView(this: Element) {
      scrolledIntoView.push(this);
      scrollLog.push("scroll");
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
      // Only the chat's own scroll area moves, by offset, once.
      await waitFor(() =>
        expect(scrollAreaScrolls).toEqual([
          { top: expect.any(Number), behavior: "smooth" },
        ]),
      );
      // scrollIntoView would also scroll the wrapper around the scroll
      // area, leaving the chat pushed up over a blank pane.
      expect(scrolledIntoView).toEqual([]);
      expect(document.activeElement).toBe(card);
      // The chat lets go of its end first, or new content pulls it back.
      expect(scrollLog[0]).toBe("release");
      expect(scrollLog.at(-1)).toBe("scroll");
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

  test("a chat whose tasks are off for this person (404) shows nothing", async () => {
    serveChat();
    let asked = 0;
    server.use(
      http.get("/api/proxy/api/tasks/chat/:sessionId", () => {
        asked += 1;
        return HttpResponse.json({ detail: "Not found" }, { status: 404 });
      }),
    );
    renderChat(ROWS);
    // Asked once more, as the server's check can time out, then left be.
    await waitFor(() => expect(asked).toBe(2), { timeout: 4000 });
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(screen.queryByTestId("expert-task-card-error")).toBeNull();
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
    expect(screen.queryByRole("button", { name: /track/i })).toBeNull();
  });

  test("with tasks on, the chat's scroll area holds what it draws, so screen-reader text cannot make the wrapper around it scroll", async () => {
    serveChat({ tasks: chatTasks([taskView()]) });
    renderChat(ROWS);
    await findCard();
    expect(
      screen.getByTestId("chat-scroller").className.split(/\s+/),
    ).toContain("relative");
  });

  test("with tasks off, the chat's scroll area is as on dev", async () => {
    flags.tasks = false;
    serveChat();
    renderChat(ROWS);
    expect(await screen.findByText("Six to nine words.")).toBeDefined();
    expect(screen.getByTestId("chat-scroller").className).not.toContain(
      "relative",
    );
  });

  test("with tasks on, the Expert's header chip sits clear of the room the chat keeps at its top, where a jump lands a card", async () => {
    serveChat({ tasks: chatTasks([taskView()]) });
    renderChat(ROWS);
    await findCard();
    const chipRow = screen.getByTestId(
      "expert-thread-header",
    ).firstElementChild;
    expect(chipRow?.className.split(/\s+/)).toContain("top-2");
    expect(chipRow?.className.split(/\s+/)).not.toContain("top-3");
  });

  test("with tasks off, the Expert's header chip sits as on dev", async () => {
    flags.tasks = false;
    serveChat();
    renderChat(ROWS);
    expect(await screen.findByText("Six to nine words.")).toBeDefined();
    const chipRow = screen.getByTestId(
      "expert-thread-header",
    ).firstElementChild;
    expect(chipRow?.className.split(/\s+/)).toContain("top-3");
    expect(chipRow?.className.split(/\s+/)).not.toContain("top-2");
  });

  test.each(["copilot", "builder"] as const)(
    "a plain chat (%s) stays a chat: no card and no way to track it",
    async (surface) => {
      let asked = 0;
      serveChat({
        tasks: () => {
          asked += 1;
          return chatTasks();
        },
      });
      render(
        <CopilotChatActionsProvider onSend={vi.fn()} chatSurface={surface}>
          <ChatMessagesContainer {...chatProps(ROWS)} />
        </CopilotChatActionsProvider>,
      );
      await waitFor(() => expect(asked).toBe(1));
      expect(screen.getByText("Six to nine words.")).toBeDefined();
      expect(screen.queryByTestId("expert-task-card")).toBeNull();
      expect(screen.queryByRole("button", { name: /track/i })).toBeNull();
    },
  );
});
