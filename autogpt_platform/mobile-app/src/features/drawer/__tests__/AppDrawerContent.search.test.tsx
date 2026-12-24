import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";
import { router } from "expo-router";
import type { DrawerContentComponentProps } from "expo-router/drawer";

import { openHome } from "@/features/home/openHome";
import { listSessionsPage, type SessionSummary } from "@/lib/api/chat";
import { listExperts, type Expert } from "@/lib/api/experts";
import { listRoutines, type Routine } from "@/lib/api/routines";
import { searchBucket, type GlobalSearchResponse } from "@/lib/api/search";

import { AppDrawerContent } from "../AppDrawerContent";

jest.mock("expo-router", () => ({
  router: { navigate: jest.fn(), push: jest.fn() },
  usePathname: () => "/",
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("@/lib/session", () => ({
  queryClient: { prefetchQuery: jest.fn() },
  signOut: jest.fn(),
}));
jest.mock("@/lib/auth/nativeSession", () => ({ useSession: () => null }));
jest.mock("@/features/home/openHome", () => ({ openHome: jest.fn() }));
jest.mock("@/features/chats/useChatActions", () => ({
  useChatActions: () => ({
    openMenu: jest.fn(),
    renameTarget: null,
    closeRename: jest.fn(),
    submitRename: jest.fn(),
    toast: null,
  }),
}));
jest.mock("@/components/Toast", () => ({ Toast: () => null }));
jest.mock("@/features/chats/components/RenameChatSheet", () => ({
  RenameChatSheet: () => null,
}));
// Stands in for the viewer: shows which file it opened.
jest.mock("@/features/files/components/FileViewer", () => {
  const { Text } = jest.requireActual<typeof import("react-native")>("react-native");
  return {
    FileViewer: ({ file }: { file: { name: string } | null }) =>
      file ? <Text>{`Viewing ${file.name}`}</Text> : null,
  };
});
jest.mock("@/features/files/components/FileThumbnail", () => ({ FileThumbnail: () => null }));
jest.mock("@/lib/api/chat", () => ({
  ...jest.requireActual("@/lib/api/chat"),
  listSessionsPage: jest.fn(),
  prefetchSession: jest.fn(),
}));
jest.mock("@/lib/api/experts", () => ({
  ...jest.requireActual("@/lib/api/experts"),
  listExperts: jest.fn(),
}));
jest.mock("@/lib/api/routines", () => ({
  ...jest.requireActual("@/lib/api/routines"),
  listRoutines: jest.fn(),
}));
jest.mock("@/lib/api/search", () => ({
  ...jest.requireActual("@/lib/api/search"),
  searchBucket: jest.fn(),
}));

const mina: Expert = {
  id: "mina",
  name: "Mina",
  avatar_url: null,
  role: "Marketing",
  job_title: "Launch planner",
  tagline: null,
  categories: [],
  last_run_at: null,
  last_run_status: null,
  schedules_paused_at: null,
  setup_status: "ready",
  source_template_id: null,
};
const sam: Expert = { ...mina, id: "sam", name: "Sam", job_title: "Bookkeeper" };

function chat(id: string, title: string, expertID: string | null): SessionSummary {
  return {
    id,
    title,
    expert_id: expertID,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:00Z",
    is_processing: false,
    is_pinned: false,
  };
}

const weeklyPlan: Routine = {
  id: "weekly",
  title: "Weekly plan review",
  prompt: "Review the plan",
  crons: [],
  run_at: null,
  asks: [],
  enabled: false,
  customized: true,
};

const fileHits: GlobalSearchResponse = {
  agents: [],
  chats: [],
  files: [
    {
      id: "file-1",
      type: "workspace_file",
      title: "plan.md",
      subtitle: "text/markdown",
      metadata: { path: "/plan.md", mime_type: "text/markdown", size_bytes: 2048 },
      score: 0.9,
      updated_at: "2026-12-01T00:00:00Z",
    },
  ],
};

let client: QueryClient;
// The drawer navigator's state; each opening of the drawer is a new entry.
let drawerState: { history: { type: string; status?: string }[] };
const navigation = {
  closeDrawer: jest.fn(),
  getState: () => drawerState,
} as unknown as DrawerContentComponentProps["navigation"];

function openDrawer() {
  drawerState = { history: [{ type: "route" }, { type: "drawer", status: "open" }] };
}

async function renderDrawer() {
  await render(
    <QueryClientProvider client={client}>
      <AppDrawerContent navigation={navigation} />
    </QueryClientProvider>,
  );
  await screen.findByText("Launch plan");
  await fireEvent.press(screen.getByRole("button", { name: "Search" }));
}

async function type(text: string) {
  await fireEvent.changeText(screen.getByLabelText("Search"), text);
}

beforeEach(() => {
  openDrawer();
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity } },
  });
  jest.mocked(listSessionsPage).mockResolvedValue({
    sessions: [chat("chat-mina", "Launch plan", "mina"), chat("chat-otto", "Taxes", null)],
    total: 2,
  });
  jest.mocked(listExperts).mockResolvedValue([mina, sam]);
  jest.mocked(listRoutines).mockImplementation(async (expertID) =>
    expertID === "mina" ? [weeklyPlan] : [],
  );
  jest.mocked(searchBucket).mockResolvedValue(fileHits);
});

afterEach(async () => {
  await cleanup();
  client.clear();
  jest.clearAllMocks();
});

it("searches chats, experts, files and routines at once, asking the server for files only after typing settles", async () => {
  await renderDrawer();
  await type("p");
  await type("pl");
  await type("plan");

  expect(await screen.findByText("Weekly plan review")).toBeTruthy();
  expect(await screen.findByText("plan.md", undefined, { timeout: 3000 })).toBeTruthy();
  expect(screen.getAllByText("Launch plan").length).toBeGreaterThan(0);
  expect(screen.getByText("Mina")).toBeTruthy();
  for (const heading of ["Chats", "Experts", "Files", "Routines"]) {
    expect(screen.getByRole("header", { name: heading })).toBeTruthy();
  }
  expect(screen.queryByText("Sam")).toBeNull();
  // A slow runner can let a partial word settle too; the search that counts is the last.
  await waitFor(() =>
    expect(searchBucket).toHaveBeenLastCalledWith("files", "plan", expect.anything()),
  );
});

it("narrows to experts without asking the server, and opens a chat with the one tapped", async () => {
  await renderDrawer();
  await fireEvent.press(screen.getByRole("button", { name: "Search experts" }));
  await type("book");

  await fireEvent.press(await screen.findByText("Sam"));

  expect(screen.queryByRole("header", { name: "Experts" })).toBeNull();
  expect(openHome).toHaveBeenCalledWith("sam");
  expect(searchBucket).not.toHaveBeenCalled();
  expect(listRoutines).not.toHaveBeenCalled();
});

it("opens a file it found in the viewer", async () => {
  await renderDrawer();
  await fireEvent.press(screen.getByRole("button", { name: "Search files" }));
  await type("plan");

  await fireEvent.press(await screen.findByText("plan.md", undefined, { timeout: 3000 }));

  expect(screen.getByText("Viewing plan.md")).toBeTruthy();
  expect(screen.queryByText("Weekly plan review")).toBeNull();
});

it("opens a routine in its expert's latest chat, where the panel shows it", async () => {
  await renderDrawer();
  await fireEvent.press(screen.getByRole("button", { name: "Search routines" }));
  await type("weekly");

  await fireEvent.press(await screen.findByText("Weekly plan review"));

  await waitFor(() =>
    expect(router.navigate).toHaveBeenCalledWith({
      pathname: "/chat/[sessionId]",
      params: { sessionId: "chat-mina" },
    }),
  );
  expect(listSessionsPage).toHaveBeenCalledWith({
    expertID: "mina",
    limit: 1,
    pinnedFirst: false,
  });
  expect(searchBucket).not.toHaveBeenCalled();
});

it("stays where the person went if they leave before a routine's chat is found", async () => {
  await renderDrawer();
  await fireEvent.press(screen.getByRole("button", { name: "Search routines" }));
  await type("weekly");
  let answer: (page: { sessions: SessionSummary[]; total: number }) => void = () => undefined;
  jest.mocked(listSessionsPage).mockReturnValueOnce(
    new Promise((resolve) => {
      answer = resolve;
    }),
  );

  await fireEvent.press(await screen.findByText("Weekly plan review"));
  await fireEvent.press(screen.getByText("New chat"));
  await act(async () => {
    answer({ sessions: [chat("chat-mina", "Launch plan", "mina")], total: 1 });
  });

  expect(openHome).toHaveBeenCalledWith(null);
  expect(router.navigate).not.toHaveBeenCalled();
});

it("stays on the file opened while a routine's chat was being found", async () => {
  await renderDrawer();
  await type("plan");
  let answer: (page: { sessions: SessionSummary[]; total: number }) => void = () => undefined;
  jest.mocked(listSessionsPage).mockReturnValueOnce(
    new Promise((resolve) => {
      answer = resolve;
    }),
  );

  await fireEvent.press(await screen.findByText("Weekly plan review"));
  await fireEvent.press(await screen.findByText("plan.md", undefined, { timeout: 3000 }));
  await act(async () => {
    answer({ sessions: [chat("chat-mina", "Launch plan", "mina")], total: 1 });
  });

  expect(screen.getByText("Viewing plan.md")).toBeTruthy();
  expect(router.navigate).not.toHaveBeenCalled();
});

it.each([
  ["swiped shut", () => (drawerState = { history: [{ type: "route" }] })],
  ["swiped shut and opened again", openDrawer],
])("stays put if the drawer was %s before a routine's chat was found", async (_, change) => {
  await renderDrawer();
  await fireEvent.press(screen.getByRole("button", { name: "Search routines" }));
  await type("weekly");
  let answer: (page: { sessions: SessionSummary[]; total: number }) => void = () => undefined;
  jest.mocked(listSessionsPage).mockReturnValueOnce(
    new Promise((resolve) => {
      answer = resolve;
    }),
  );

  await fireEvent.press(await screen.findByText("Weekly plan review"));
  change();
  await act(async () => {
    answer({ sessions: [chat("chat-mina", "Launch plan", "mina")], total: 1 });
  });

  expect(router.navigate).not.toHaveBeenCalled();
  expect(openHome).not.toHaveBeenCalled();
});

it("says when nothing in the scope matches", async () => {
  await renderDrawer();
  await fireEvent.press(screen.getByRole("button", { name: "Search chats" }));
  await type("zzz");

  expect(await screen.findByText("No chats match.")).toBeTruthy();
});
