import {
  act,
  cleanup,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import type { UIMessage } from "ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useTaskChipStore } from "../../ChatTasks/taskChipStore";
import { ChatContainer, type ChatContainerProps } from "../ChatContainer";

// The bar above the message box: dev's to-do bar with tasks off, the chip
// that names the chat's task with tasks on.

const enabledFlags = vi.hoisted(() => new Set<string>());
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) => enabledFlags.has(flag),
  };
});

vi.mock("../../ChatMessagesContainer/ChatMessagesContainer", () => ({
  ChatMessagesContainer: () => <div data-testid="chat-messages-container" />,
}));

vi.mock("@/app/(platform)/copilot/components/ChatInput/ChatInput", () => ({
  ChatInput: () => <input data-testid="chat-input" />,
}));

vi.mock("../../UsageLimits/useIsUsageLimitReached", () => ({
  useIsUsageLimitReached: () => false,
}));

class MockResizeObserver {
  observe() {}
  disconnect() {}
  unobserve() {}
}

const SESSION = "session-123";

// A reply that wrote a to-do list of three with the first one done.
const MESSAGES = [
  { id: "u1", role: "user", parts: [{ type: "text", text: "Plan my week" }] },
  {
    id: "a1",
    role: "assistant",
    parts: [
      {
        type: "tool-TodoWrite",
        toolCallId: "todo-1",
        state: "output-available",
        input: {
          todos: [
            { content: "Read the inbox", status: "completed" },
            { content: "Sort the replies", status: "in_progress" },
            { content: "Write the summary", status: "pending" },
          ],
        },
        output: "Todos updated",
      },
    ],
  },
] as unknown as UIMessage[];

const props: ChatContainerProps = {
  createTeamId: null,
  onCreateTeamChange: vi.fn(),
  isTeamContextReady: true,
  canSelectCreateTeam: false,
  messages: MESSAGES,
  status: "ready",
  error: undefined,
  sessionId: SESSION,
  isLoadingSession: false,
  isCreatingSession: false,
  onCreateSession: vi.fn(),
  onSend: vi.fn(),
  onStop: vi.fn(),
};

beforeEach(() => {
  enabledFlags.clear();
  useTaskChipStore.setState({ chips: {}, jumpAsked: null });
  vi.stubGlobal("ResizeObserver", MockResizeObserver);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the bar above the message box", () => {
  it("with tasks off and the bar's flag on, the to-do bar shows as on dev", () => {
    enabledFlags.add("task-progress-bar");
    render(<ChatContainer {...props} />);

    expect(screen.getByText("2/3")).toBeDefined();
    expect(screen.queryByTestId("task-chip")).toBeNull();
  });

  it("with tasks on, the bar never shows, whatever its flag says, and the chip names the task", () => {
    enabledFlags.add("task-progress-bar");
    enabledFlags.add("expert-tasks");
    render(<ChatContainer {...props} />);

    expect(screen.queryByText("2/3")).toBeNull();
    expect(screen.queryByText("Task Progress")).toBeNull();
    expect(screen.queryByText("All tasks complete")).toBeNull();
    expect(screen.queryByTestId("task-chip")).toBeNull();

    act(() =>
      useTaskChipStore.getState().show(SESSION, {
        taskId: "task-1",
        lead: "1 of 3 done",
        title: "Plan my week",
        label: "1 of 3 done: Plan my week",
        tone: "working",
        live: false,
      }),
    );
    const chip = screen.getByTestId("task-chip");
    expect(within(chip).getByText("1 of 3 done")).toBeDefined();
    expect(within(chip).getByText("Plan my week")).toBeDefined();

    act(() => chip.click());
    expect(useTaskChipStore.getState().jumpAsked).toEqual({
      sessionId: SESSION,
      taskId: "task-1",
    });
  });

  it("with tasks on and the composer tab, the chip sits above the tab, which keeps its place on the message box", () => {
    enabledFlags.add("expert-tasks");
    render(<ChatContainer {...props} floatingControls="newLayout" />);
    act(() =>
      useTaskChipStore.getState().show(SESSION, {
        taskId: "task-1",
        lead: "1 of 3 done",
        title: "Plan my week",
        label: "1 of 3 done: Plan my week",
        tone: "working",
        live: false,
      }),
    );

    const chip = screen.getByTestId("task-chip");
    const tab = screen.getByRole("button", { name: "Open workspace files" });
    const input = screen.getByTestId("chat-input");
    expect(
      chip.compareDocumentPosition(tab) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      tab.compareDocumentPosition(input) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("in a chat with a team's Expert, which takes no tasks, the bar shows as with tasks off and no chip does", () => {
    enabledFlags.add("task-progress-bar");
    enabledFlags.add("expert-tasks");
    render(<ChatContainer {...props} isTeamExpertChat />);
    act(() =>
      useTaskChipStore.getState().show(SESSION, {
        taskId: "task-1",
        lead: "1 of 3 done",
        title: "Plan my week",
        label: "1 of 3 done: Plan my week",
        tone: "working",
        live: false,
      }),
    );

    expect(screen.getByText("2/3")).toBeDefined();
    expect(screen.queryByTestId("task-chip")).toBeNull();
  });

  it("a chip for another chat does not show here", () => {
    enabledFlags.add("expert-tasks");
    render(<ChatContainer {...props} />);
    act(() =>
      useTaskChipStore.getState().show("another-chat", {
        taskId: "task-2",
        lead: "0 of 2 done",
        title: "Something else",
        label: "0 of 2 done: Something else",
        tone: "working",
        live: false,
      }),
    );
    expect(screen.queryByTestId("task-chip")).toBeNull();
  });
});
