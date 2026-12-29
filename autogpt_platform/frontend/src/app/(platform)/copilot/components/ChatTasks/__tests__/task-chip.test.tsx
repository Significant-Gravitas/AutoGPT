import {
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ChatMessagesContainer } from "../../ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { JUMP_ATTRIBUTE } from "../../ExpertTaskCard/jumpHighlight";
import { TaskChip } from "../components/TaskChip/TaskChip";
import type { ChatRow } from "../rowFacts";
import {
  chatActions,
  chatProps,
  flags,
  serveChat,
  tasksRequests,
} from "./chatHarness";
import {
  SESSION,
  assistantRow,
  chatTasks,
  taskView,
  todoPart,
  userRow,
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

const TITLE = "Follow up on 10 open quotes";
const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I'm on it."),
  userRow(4, "Different topic: how fast should I answer a quote?"),
  assistantRow(5, "One working day."),
];

// Two of three done in the running turn; the record still has one.
const TICKS = todoPart([
  { content: "Find the quotes nobody answered", status: "completed" },
  { content: "Write a follow-up to each person", status: "completed" },
  {
    content: "Send the follow-ups you approve",
    status: "in_progress",
    activeForm: "Sending the follow-ups",
  },
]);

const originalScroll = Element.prototype.scrollIntoView;

beforeEach(() => {
  flags.tasks = true;
  Element.prototype.scrollIntoView = function scrollIntoView() {};
});

afterEach(() => {
  Element.prototype.scrollIntoView = originalScroll;
  cleanup();
});

// The chat with the composer's chip, as ChatContainer lays them out: the
// transcript, then the chip above the message box.
function renderChatWithChip(
  messages: ChatRow[],
  overrides: Parameters<typeof chatProps>[1] = {},
) {
  return render(
    <CopilotChatActionsProvider
      onSend={chatActions.onSend}
      onBackendTurn={chatActions.onBackendTurn}
    >
      <ChatMessagesContainer {...chatProps(messages, overrides)} />
      <TaskChip sessionId={SESSION} />
    </CopilotChatActionsProvider>,
  );
}

function findChip() {
  return screen.findByTestId("task-chip");
}

function count(text: string | null) {
  return /(\d+) of (\d+) done/.exec(text ?? "")?.slice(1);
}

describe("the chip above the message box", () => {
  test("with tasks on, the bar above the message box is a chip naming the task that jumps to its card", async () => {
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    renderChatWithChip(ROWS);

    const chip = await findChip();
    expect(chip.tagName).toBe("BUTTON");
    expect(chip.textContent).toContain(`1 of 3 done: ${TITLE}`);
    expect(
      within(chip).getByTestId("task-status-dot").dataset.tone,
    ).toBeDefined();

    await userEvent.click(chip);
    const card = await screen.findByRole("article", { name: TITLE });
    await waitFor(() => expect(document.activeElement).toBe(card));
    expect(card.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
  });

  test("the chip's count matches the card's and never says tasks", async () => {
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    const live = {
      ...assistantRow(6, ""),
      id: "live-answer",
      parts: [TICKS],
    } as ChatRow;
    renderChatWithChip([...ROWS, live], { status: "streaming" });

    const card = await screen.findByRole("article", { name: TITLE });
    const summary = within(card).getByText(/to-do list/).textContent;
    expect(count(summary)).toEqual(["2", "3"]);
    await waitFor(async () =>
      expect(count((await findChip()).textContent)).toEqual(count(summary)),
    );
    const chip = await findChip();
    expect(chip.textContent).not.toMatch(/tasks?\b/i);
    // A turn works on it, so its dot pulses.
    expect(
      within(chip)
        .getByTestId("task-status-dot")
        .classList.contains("motion-safe:animate-pulse"),
    ).toBe(true);
  });

  test("a task that needs the person says so in words, not by its dot alone", async () => {
    serveChat({
      tasks: chatTasks([
        taskView({
          start_sequence: 2,
          status: "NEEDS_YOU",
          live_status: "NEEDS_YOU",
          waiting_on: "Your OK on 1 action",
        }),
      ]),
    });
    renderChatWithChip(ROWS);

    const chip = await screen.findByRole("button", {
      name: new RegExp(`^Needs you: ${TITLE}\\b`),
    });
    expect(within(chip).getByTestId("task-status-dot").dataset.tone).toBe(
      "needs_you",
    );
    // A narrow screen cuts the title, never what the task needs.
    expect(within(chip).getByText("Needs you").className).not.toMatch(
      /truncate/,
    );
    expect(within(chip).getByText(TITLE).className).toMatch(/truncate/);
  });

  test("no open task, no chip", async () => {
    serveChat({
      tasks: chatTasks([
        taskView({
          start_sequence: 2,
          status: "DONE",
          live_status: "DONE",
          seen: true,
        }),
      ]),
    });
    renderChatWithChip(ROWS);

    await screen.findByRole("article", { name: TITLE });
    await waitFor(() => expect(tasksRequests.length).toBeGreaterThan(0));
    expect(screen.queryByTestId("task-chip")).toBeNull();
  });

  test("with tasks off there is no chip", async () => {
    flags.tasks = false;
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    renderChatWithChip(ROWS);

    await screen.findByText("One working day.");
    expect(screen.queryByTestId("task-chip")).toBeNull();
  });
});
