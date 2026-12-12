import { getTrackChatMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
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
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { SESSION_LIST_QUERY_KEY } from "../../../useSessionList";
import { flags, renderChat, serveChat } from "./chatHarness";
import {
  OTTO_SESSION,
  chatTasks,
  handoffRow,
  taskView,
  userRow,
} from "./fixtures";

const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast }),
}));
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

const TITLE = "Follow up with yesterday's quote requests";
const ROWS = [
  { ...userRow(0, "Can someone follow up?"), id: `${OTTO_SESSION}-seq-0` },
  handoffRow(1, "chat-max"),
];
const STOPPED_AT = new Date("2026-12-04T10:00:00Z");

function pointer(overrides: Partial<TaskView> = {}) {
  return taskView({
    id: "task-max",
    title: TITLE,
    session_id: "chat-max",
    from_session_id: OTTO_SESSION,
    origin: "HANDOFF",
    standing: "Reading the 8 requests",
    ...overrides,
  });
}

const stopped = pointer({
  status: "CANCELLED",
  live_status: "CANCELLED",
  cancel_reason: "untracked",
  finished_at: STOPPED_AT,
});

function tracked(overrides: Partial<TaskView> = {}) {
  return pointer({
    id: "task-again",
    origin: "TRACKED",
    created_at: new Date("2026-12-04T11:00:00Z"),
    ...overrides,
  });
}

beforeEach(() => {
  flags.tasks = true;
  toast.mockReset();
});

afterEach(() => {
  cleanup();
});

describe("tracking a stopped pointer again from Otto's chat", () => {
  test("Track it tracks Max's chat from here, and the pointer comes back", async () => {
    const state = { pointers: [stopped] };
    serveChat({ tasks: () => chatTasks([], state.pointers) });
    const bodies: unknown[] = [];
    server.use(
      getTrackChatMockHandler(async ({ request }) => {
        bodies.push(await request.json());
        state.pointers = [stopped, tracked()];
        return tracked();
      }),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    queryClient.setQueryData(SESSION_LIST_QUERY_KEY, {
      pages: [],
      pageParams: [],
    });
    renderChat(ROWS, { sessionID: OTTO_SESSION }, { queryClient });

    const card = await screen.findByRole("article", { name: TITLE });
    expect(within(card).getByText("Stopped tracking")).toBeDefined();
    await userEvent.click(
      within(card).getByRole("button", { name: "Track it" }),
    );

    await waitFor(() =>
      expect(bodies).toEqual([
        { session_id: "chat-max", from_session_id: OTTO_SESSION },
      ]),
    );
    await waitFor(() =>
      expect(document.activeElement?.id).toBe("task-task-again"),
    );
    const cards = screen.getAllByTestId("task-pointer-card");
    expect(cards).toHaveLength(1);
    expect(cards[0].dataset.status).toBe("working");
    expect(
      within(cards[0]).queryByRole("button", { name: "Track it" }),
    ).toBeNull();
    expect(
      within(cards[0]).getByRole("button", { name: "Stop tracking" }),
    ).toBeDefined();
    expect(toast).not.toHaveBeenCalled();
    // The sidebar reads its chats again.
    expect(
      queryClient.getQueryState(SESSION_LIST_QUERY_KEY)?.isInvalidated,
    ).toBe(true);
  });

  test("a chat with a task of its own shows it here in the stopped one's place", async () => {
    // Max started a new to-do list after the stop: the server points that
    // task from here, so the stopped pointer and its "nothing shows on
    // Home" give way to it.
    const own = tracked({ id: "task-own", origin: "TODO_LIST" });
    const state = { pointers: [stopped] };
    serveChat({ tasks: () => chatTasks([], state.pointers) });
    server.use(
      getTrackChatMockHandler(() => {
        state.pointers = [stopped, own];
        return own;
      }),
    );
    renderChat(ROWS, { sessionID: OTTO_SESSION });

    const card = await screen.findByRole("article", { name: TITLE });
    await userEvent.click(
      within(card).getByRole("button", { name: "Track it" }),
    );

    await waitFor(() =>
      expect(document.activeElement?.id).toBe("task-task-own"),
    );
    const cards = screen.getAllByTestId("task-pointer-card");
    expect(cards).toHaveLength(1);
    expect(screen.queryByText("Stopped tracking")).toBeNull();
    expect(toast).not.toHaveBeenCalled();
  });

  test("a chat handed out from another chat says it is tracked already", async () => {
    serveChat({ tasks: () => chatTasks([], [stopped]) });
    server.use(
      getTrackChatMockHandler(
        tracked({
          id: "task-own",
          from_session_id: "chat-other",
          origin: "TODO_LIST",
        }),
      ),
    );
    renderChat(ROWS, { sessionID: OTTO_SESSION });

    const card = await screen.findByRole("article", { name: TITLE });
    await userEvent.click(
      within(card).getByRole("button", { name: "Track it" }),
    );

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Max's chat is tracked already" }),
      ),
    );
  });

  test("a pointer given to someone else offers no Track it", async () => {
    serveChat({
      tasks: () =>
        chatTasks(
          [],
          [pointer({ status: "CANCELLED", live_status: "CANCELLED" })],
        ),
    });
    renderChat(ROWS, { sessionID: OTTO_SESSION });

    const card = await screen.findByRole("article", { name: TITLE });
    expect(within(card).queryByRole("button", { name: "Track it" })).toBeNull();
  });
});
