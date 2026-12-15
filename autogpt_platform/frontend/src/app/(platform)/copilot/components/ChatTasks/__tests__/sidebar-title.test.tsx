import { RecentChats } from "@/components/layout/AppSidebar/components/RecentChats/RecentChats";
import {
  type SidebarChat,
  type SidebarRequest,
  sidebarBackend,
} from "@/components/layout/AppSidebar/components/RecentChats/__tests__/sidebarBackend";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { server } from "@/mocks/mock-server";
import { Key, storage } from "@/services/storage/local-storage";
import { QueryClient } from "@tanstack/react-query";
import {
  act,
  cleanup,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ChatMessagesContainer } from "../../ChatMessagesContainer/ChatMessagesContainer";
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
// The first reply, still running: the ask, then the to-do list it wrote.
const ROWS = [
  userRow(0, "Can you follow up on the quotes nobody answered?"),
  {
    ...assistantRow(1, ""),
    id: "live-answer",
    parts: [
      todoPart([
        { content: "Find the quotes nobody answered", status: "in_progress" },
        { content: "Write a follow-up to each person", status: "pending" },
      ]),
    ],
  } as ChatRow,
];

// What the server holds: the chat in the sidebar's read, and the chat's
// tasks. The task's short title and the chat's own land together.
const backend = {
  chats: [] as SidebarChat[],
  tasks: chatTasks(),
};
let sidebarRequests: SidebarRequest[] = [];

function sidebarReads() {
  return sidebarRequests.filter((request) => request.path === "session-groups")
    .length;
}

function titleLands() {
  backend.chats = [{ id: SESSION, title: TITLE, expert_id: "expert-max" }];
  backend.tasks = chatTasks([taskView({ title: TITLE, start_sequence: 0 })]);
}

function tree(status: "streaming" | "ready") {
  return (
    <>
      <nav aria-label="Chats">
        <SidebarProvider>
          <RecentChats />
        </SidebarProvider>
      </nav>
      <CopilotChatActionsProvider
        onSend={chatActions.onSend}
        onBackendTurn={chatActions.onBackendTurn}
      >
        <ChatMessagesContainer {...chatProps(ROWS, { status })} />
      </CopilotChatActionsProvider>
    </>
  );
}

// One client for the whole test: without it, each rerender hands the hooks
// a new, empty client while the queries stay on the first.
function renderSidebarAndChat(status: "streaming" | "ready") {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(tree(status), { queryClient });
}

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 200));
  });
}

function sidebar() {
  return within(screen.getByRole("navigation", { name: "Chats" }));
}

/** Runs the chat's next read of its tasks, three seconds on while the
 *  reply runs and no task is open, and lets what it set off land. */
async function nextTaskRead() {
  const before = tasksRequests.length;
  await act(async () => {
    vi.advanceTimersByTime(3_000);
  });
  await vi.waitFor(() => expect(tasksRequests.length).toBeGreaterThan(before));
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 50));
  });
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  flags.tasks = true;
  storage.clean(Key.RECENT_CHATS_COLLAPSED_GROUPS);
  backend.chats = [{ id: SESSION, title: "", expert_id: "expert-max" }];
  backend.tasks = chatTasks();
  sidebarRequests = [];
  serveChat({ tasks: () => backend.tasks });
  server.use(...sidebarBackend(() => backend.chats, sidebarRequests));
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  server.resetHandlers();
});

describe("the sidebar during a task's first reply", () => {
  test("names the chat as soon as its task card shows the title", async () => {
    renderSidebarAndChat("streaming");
    expect(await sidebar().findByText("Untitled chat")).toBeDefined();
    const readsBefore = sidebarReads();

    titleLands();
    await nextTaskRead();

    expect(await screen.findByRole("article", { name: TITLE })).toBeDefined();
    // Long before the sidebar's own ten-second read.
    expect(await sidebar().findByText(TITLE)).toBeDefined();
    expect(sidebar().queryByText("Untitled chat")).toBeNull();
    expect(sidebarReads()).toBe(readsBefore + 1);
  });

  test("reads the chats once, not again, while the chat's title is still on its way", async () => {
    renderSidebarAndChat("streaming");
    expect(await sidebar().findByText("Untitled chat")).toBeDefined();
    const readsBefore = sidebarReads();

    backend.tasks = chatTasks([taskView({ title: TITLE, start_sequence: 0 })]);
    await nextTaskRead();
    expect(await screen.findByRole("article", { name: TITLE })).toBeDefined();
    await vi.waitFor(() => expect(sidebarReads()).toBe(readsBefore + 1));
    await settle();

    expect(sidebarReads()).toBe(readsBefore + 1);
    expect(sidebar().getByText("Untitled chat")).toBeDefined();
  });

  test("reads the chats once per title, even when the chat stops and runs again", async () => {
    const view = renderSidebarAndChat("streaming");
    expect(await sidebar().findByText("Untitled chat")).toBeDefined();
    const readsBefore = sidebarReads();

    backend.tasks = chatTasks([taskView({ title: TITLE, start_sequence: 0 })]);
    await nextTaskRead();
    expect(await screen.findByRole("article", { name: TITLE })).toBeDefined();
    await vi.waitFor(() => expect(sidebarReads()).toBe(readsBefore + 1));

    view.rerender(tree("ready"));
    await settle();
    view.rerender(tree("streaming"));
    await settle();

    expect(sidebarReads()).toBe(readsBefore + 1);
  });

  test("leaves a chat the sidebar already names to its own reads", async () => {
    backend.chats = [
      { id: SESSION, title: "Quotes follow-up", expert_id: "expert-max" },
    ];
    renderSidebarAndChat("streaming");
    expect(await sidebar().findByText("Quotes follow-up")).toBeDefined();
    const readsBefore = sidebarReads();

    backend.tasks = chatTasks([taskView({ title: TITLE, start_sequence: 0 })]);
    await nextTaskRead();
    expect(await screen.findByRole("article", { name: TITLE })).toBeDefined();
    await settle();

    expect(sidebarReads()).toBe(readsBefore);
  });

  test("leaves the sidebar to its own reads once the reply has ended", async () => {
    backend.tasks = chatTasks([taskView({ title: TITLE, start_sequence: 0 })]);
    renderSidebarAndChat("ready");
    expect(await sidebar().findByText("Untitled chat")).toBeDefined();
    expect(await screen.findByRole("article", { name: TITLE })).toBeDefined();
    await settle();

    expect(sidebarReads()).toBe(1);
  });

  test("with tasks off, the sidebar waits for its own read as before", async () => {
    flags.tasks = false;
    renderSidebarAndChat("streaming");
    expect(await sidebar().findByText("Untitled chat")).toBeDefined();

    titleLands();
    await act(async () => {
      vi.advanceTimersByTime(3_000);
    });
    await settle();

    expect(tasksRequests).toHaveLength(0);
    expect(sidebarReads()).toBe(1);
    expect(sidebar().getByText("Untitled chat")).toBeDefined();
  });
});
