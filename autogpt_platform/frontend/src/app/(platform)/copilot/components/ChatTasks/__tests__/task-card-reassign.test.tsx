import { getGetTaskMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import { getListChatTasksQueryKey } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import {
  SAM,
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

describe("giving the task to someone else from its own chat", () => {
  const moved = new Date("2026-12-04T10:00:00Z");

  test("the new owner's pointer takes its place and focus; every task list is read again", async () => {
    const state = { tasks: [taskView()], pointers: [] as TaskView[] };
    serveChat({ tasks: () => chatTasks(state.tasks, state.pointers) });
    const bodies: unknown[] = [];
    server.use(
      http.post(
        "/api/proxy/api/tasks/:taskId/reassign",
        async ({ request }) => {
          bodies.push(await request.json());
          const next = taskView({
            id: "task-sam",
            expert: SAM,
            session_id: "chat-sam",
            from_session_id: SESSION,
            created_at: moved,
          });
          state.tasks = [taskView({ ...CANCELLED, finished_at: moved })];
          state.pointers = [next];
          return HttpResponse.json(next);
        },
      ),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const otherChat = getListChatTasksQueryKey("chat-otto");
    queryClient.setQueryData(otherChat, { status: 200, data: chatTasks() });
    renderChat(ROWS, {}, { queryClient });
    const card = await findCard();
    await userEvent.click(
      within(card).getByRole("button", { name: "More for this task" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Give it to someone else" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: /^Give it to Sam,/ }),
    );
    const pointer = await screen.findByTestId("task-pointer-card");
    expect(bodies).toEqual([{ expert_id: "expert-sam" }]);
    expect(within(pointer).getByText("It runs in Sam's chat.")).toBeDefined();
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(pointer));
    expect(queryClient.getQueryState(otherChat)?.isInvalidated).toBe(true);
  });

  test("a task that repeats on a schedule is not offered to anyone else", async () => {
    const scheduled = {
      status: "SCHEDULED",
      live_status: "SCHEDULED",
    } as const;
    serveChat({
      tasks: chatTasks([taskView({ ...scheduled, origin: "SCHEDULE" })]),
    });
    renderChat(ROWS);
    const card = await findCard();
    await userEvent.click(
      within(card).getByRole("button", { name: "More for this task" }),
    );
    expect(
      await screen.findByRole("menuitem", { name: "Stop tracking" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("menuitem", { name: "Give it to someone else" }),
    ).toBeNull();
  });

  test("a task handed out from another chat says who has it now", async () => {
    const closed = { ...CANCELLED, finished_at: moved };
    serveChat({
      tasks: chatTasks([taskView({ ...closed, from_session_id: "chat-otto" })]),
    });
    server.use(cancelLog("reassigned", TO_SAM));
    renderChat(ROWS);
    const card = await findCard();
    expect(await within(card).findByText("Given to Sam")).toBeDefined();
    expect(
      within(card)
        .getByRole("link", { name: "Open Sam's chat" })
        .getAttribute("href"),
    ).toBe("/copilot?sessionId=chat-sam#task-task-sam");
    expect(within(card).getByText("Status: Given to Sam")).toBeDefined();
  });
});
