import {
  getGetTaskMockHandler,
  getStopTrackingTaskMockHandler,
  getTrackChatMockHandler,
} from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import {
  SESSION,
  assistantRow,
  chatTasks,
  taskView,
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

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I need one thing from you to keep going."),
];
const CANCELLED = { status: "CANCELLED", live_status: "CANCELLED" } as const;
const TO_SAM = {
  to_task_id: "task-sam",
  to_session_id: "chat-sam",
  to_expert_id: "expert-sam",
};

beforeEach(() => {
  flags.tasks = true;
  chatActions.onSend.mockReset();
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

/** Serves the list from a variable the test changes as the server would. */
function serveLive(initial: TaskView[]) {
  const state = { tasks: initial };
  serveChat({ tasks: () => chatTasks(state.tasks) });
  return state;
}

/** The closed task's log: why it closed, and where it went if it moved. */
function cancelLog(reason: string, moved?: Record<string, unknown>) {
  const at = new Date();
  return getGetTaskMockHandler({
    ...taskView(CANCELLED),
    events: [
      ...(moved
        ? [{ id: "e1", kind: "reassigned", data: moved, created_at: at }]
        : []),
      { id: "e2", kind: "cancelled", data: { reason }, created_at: at },
    ],
  });
}

/** Picks "Stop tracking" from the card's menu by keyboard. */
async function stopFromMenu(card: HTMLElement) {
  within(card).getByRole("button", { name: "More for this task" }).focus();
  await userEvent.keyboard("{Enter}");
  (await screen.findByRole("menuitem", { name: "Stop tracking" })).focus();
  await userEvent.keyboard("{Enter}");
}

describe("stop tracking and track again", () => {
  test("stopping makes it a plain chat again, and tracking starts a task in it", async () => {
    const state = serveLive([taskView()]);
    const stopped: string[] = [];
    const tracked: unknown[] = [];
    server.use(
      getStopTrackingTaskMockHandler(({ params }) => {
        stopped.push(String(params.taskId));
        state.tasks = [taskView(CANCELLED)];
        return state.tasks[0];
      }),
      cancelLog("untracked"),
      getTrackChatMockHandler(async ({ request }) => {
        tracked.push(await request.json());
        const next = taskView({ id: "task-2", origin: "TRACKED" });
        state.tasks = [state.tasks[0], next];
        return next;
      }),
    );
    renderChat(ROWS);
    const card = await findCard();
    await stopFromMenu(card);
    expect(await within(card).findByText("Stopped tracking")).toBeDefined();
    expect(stopped).toEqual(["task-1"]);
    expect(
      within(card).getByText(
        "Max will answer here in the chat and nothing shows on Home.",
      ),
    ).toBeDefined();
    await waitFor(() => expect(document.activeElement).toBe(card));

    await userEvent.click(
      await within(card).findByRole("button", { name: "Track this chat" }),
    );
    await waitFor(() =>
      expect(screen.getAllByTestId("expert-task-card")).toHaveLength(2),
    );
    expect(tracked).toEqual([{ session_id: SESSION }]);
    expect(
      within(card).queryByRole("button", { name: "Track this chat" }),
    ).toBeNull();
    await waitFor(() => expect(document.activeElement?.id).toBe("task-task-2"));
  });

  test("a card another tab already gave away says so, whatever was picked here", async () => {
    const handed = { from_session_id: "chat-otto" };
    const state = serveLive([taskView(handed)]);
    server.use(
      // Already closed: the server answers with the task as it is.
      getStopTrackingTaskMockHandler(() => {
        state.tasks = [taskView({ ...CANCELLED, ...handed })];
        return state.tasks[0];
      }),
      cancelLog("reassigned", TO_SAM),
    );
    renderChat(ROWS);
    const card = await findCard();
    await stopFromMenu(card);
    expect(await within(card).findByText("Given to Sam")).toBeDefined();
    expect(
      within(card).getByRole("link", { name: "Open Sam's chat" }),
    ).toBeDefined();
    expect(
      within(card).queryByRole("button", { name: "Track this chat" }),
    ).toBeNull();
  });

  test("a stop that fails leaves the card as it was", async () => {
    serveLive([taskView()]);
    server.use(
      http.post("/api/proxy/api/tasks/:taskId/stop-tracking", () =>
        HttpResponse.json({ detail: "Boom" }, { status: 500 }),
      ),
    );
    renderChat(ROWS);
    const card = await findCard();
    await stopFromMenu(card);
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(card.dataset.status).toBe("working");
    expect(within(card).queryByText("Stopped tracking")).toBeNull();
  });

  test("a stuck task's button says it asks the Expert to try again", async () => {
    const stuck = { status: "STUCK", live_status: "STUCK" } as const;
    serveChat({
      tasks: chatTasks([
        taskView({ ...stuck, waiting_on: "9 sent, 1 failed." }),
      ]),
    });
    renderChat(ROWS);
    await userEvent.click(
      await screen.findByRole("button", { name: "Ask Max to try again" }),
    );
    expect(chatActions.onSend).toHaveBeenCalledWith("Please try that again.");
  });
});
