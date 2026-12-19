import { getGetV2GetSpecificBlocksMockHandler } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV2ListLibraryFoldersMockHandler } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import {
  getGetV1GetExecutionDetailsMockHandler,
  getGetV1ListAllExecutionsMockHandler,
  getGetV1ListGraphExecutionsMockHandler,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getDeleteV2DeleteLibraryAgentMockHandler,
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { beforeEach, expect, onTestFinished, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import WorkflowPage from "../agents/[id]/page";
import LibraryPage from "../page";

const toast = vi.fn();

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast }),
}));

const INBOX_ID = "lib-inbox";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "lib-inbox" }),
  usePathname: () => "/library",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

// happy-dom never ends an exit, so the All tab's grid would stay on the page,
// frozen, after a switch to Favorites. Without the exit, it leaves at once.
vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  AnimatePresence: ({ children }: { children: ReactNode }) => children,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "u@example.com" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));

type User = ReturnType<typeof userEvent.setup>;

function makeAgent(overrides: Partial<LibraryAgent>): LibraryAgent {
  return { ...getGetV2ListLibraryAgentsResponseMock().agents[0], ...overrides };
}

const INBOX = makeAgent({
  id: INBOX_ID,
  graph_id: "graph-inbox",
  graph_version: 1,
  name: "Inbox digest",
  is_favorite: true,
  folder_id: null,
});
// A second favorite, so a count after the delete reads "Favorites 1": never
// the stale "Favorites 2", nor the "Favorites" of a list still loading.
const WEEKLY = makeAgent({
  id: "lib-weekly",
  graph_id: "graph-weekly",
  graph_version: 1,
  name: "Weekly report",
  is_favorite: true,
  folder_id: null,
});

const run: GraphExecutionMeta = {
  id: "run-a",
  user_id: "user-1",
  graph_id: INBOX.graph_id,
  graph_version: 1,
  inputs: {},
  credential_inputs: {},
  nodes_input_masks: {},
  preset_id: null,
  status: AgentExecutionStatus.COMPLETED,
  started_at: new Date(Date.now() - 60_000),
  ended_at: new Date(Date.now() - 60_000),
  stats: { node_exec_count: 1, node_error_count: 0 },
};

let library: LibraryAgent[] = [];
let workflowRuns: GraphExecutionMeta[] = [];
let favoritesReads = 0;
let firstFavoritesReadHeld: Promise<void> | null = null;

function listPage(agents: LibraryAgent[], pageSize: number) {
  return {
    agents,
    pagination: {
      total_items: agents.length,
      total_pages: 1,
      current_page: 1,
      page_size: pageSize,
    },
  };
}

beforeEach(() => {
  toast.mockClear();
  library = [INBOX, WEEKLY];
  workflowRuns = [];
  favoritesReads = 0;
  firstFavoritesReadHeld = null;
  setTabIntroSeen("agents", "user-1");
  server.use(
    // Before the workflow's own read, whose path would match it too.
    getGetV2ListFavoriteLibraryAgentsMockHandler(async () => {
      favoritesReads += 1;
      // What the list held when the read arrived.
      const answer = listPage(
        library.filter(({ is_favorite }) => is_favorite),
        10,
      );
      if (favoritesReads === 1 && firstFavoritesReadHeld) {
        await firstFavoritesReadHeld;
      }
      return answer;
    }),
    getGetV2ListLibraryAgentsMockHandler(() => listPage(library, 20)),
    getDeleteV2DeleteLibraryAgentMockHandler(
      ({ params }: { params: Record<string, string> }) => {
        library = library.filter(({ id }) => id !== params.libraryAgentId);
      },
    ),
    getGetV2ListLibraryFoldersMockHandler({
      folders: [],
      pagination: {
        total_items: 0,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    }),
    getGetV1ListAllExecutionsMockHandler([]),
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        ...INBOX,
        input_schema: { type: "object", properties: {} },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    getGetV1ListGraphExecutionsMockHandler(() => ({
      executions: workflowRuns,
      pagination: {
        total_items: workflowRuns.length,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    })),
    getGetV1GetExecutionDetailsMockHandler(() => ({
      ...run,
      inputs: {},
      outputs: { result: ["Output of run-a"] },
      node_executions: [],
    })),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListPresetsMockHandler({
      presets: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 100,
      },
    }),
    getGetV2GetSpecificBlocksMockHandler([]),
  );
});

// The app's client: a list read in the last minute counts as fresh, so
// nothing reads it again on its own.
function appQueryClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
}

function holdFirstFavoritesRead() {
  let release = () => {};
  firstFavoritesReadHeld = new Promise<void>((resolve) => {
    release = resolve;
  });
  onTestFinished(() => release());
  return release;
}

function favoritesTabLabel() {
  return screen.getByRole("tab", { name: /^Favorites\b/ }).textContent;
}

function card(agentID: string) {
  return (
    screen
      .queryAllByTestId("library-agent-card")
      .find((element) => element.getAttribute("data-agent-id") === agentID) ??
    null
  );
}

async function confirmDelete(user: User) {
  const dialog = await screen.findByRole("dialog");
  await user.click(
    within(dialog).getByRole("button", { name: "Delete Workflow" }),
  );
}

async function deleteThroughCard(user: User, agentID: string) {
  await waitFor(() => expect(card(agentID)).not.toBeNull());
  await user.click(
    within(card(agentID)!).getByRole("button", { name: "More actions" }),
  );
  await user.click(
    await screen.findByRole("menuitem", { name: "Delete workflow" }),
  );
  await confirmDelete(user);
}

test("deleting a favorite through its card on the Favorites tab takes it off the tab and its count", async () => {
  const user = userEvent.setup();
  render(<LibraryPage />, { queryClient: appQueryClient() });
  await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 2"));
  await user.click(screen.getByRole("tab", { name: /^Favorites\b/ }));

  await deleteThroughCard(user, INBOX_ID);

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({ title: "Workflow deleted" }),
  );
  await waitFor(() => expect(card(INBOX_ID)).toBeNull());
  await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 1"));
  expect(card("lib-weekly")).not.toBeNull();
});

test("deleting a favorite through its card on the All tab takes it off the Favorites count", async () => {
  const user = userEvent.setup();
  render(<LibraryPage />, { queryClient: appQueryClient() });
  await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 2"));

  await deleteThroughCard(user, INBOX_ID);

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({ title: "Workflow deleted" }),
  );
  await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 1"));
  await waitFor(() => expect(card(INBOX_ID)).toBeNull());
  expect(card("lib-weekly")).not.toBeNull();
});

test("a favorites read sent before the delete doesn't bring the deleted favorite back", async () => {
  // What it reads on arrival: both favorites.
  const releaseFirstRead = holdFirstFavoritesRead();
  const queryClient = appQueryClient();
  const user = userEvent.setup();
  render(<LibraryPage />, { queryClient });

  await deleteThroughCard(user, INBOX_ID);
  await waitFor(() => expect(queryClient.isMutating()).toBe(0));
  releaseFirstRead();

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({ title: "Workflow deleted" }),
  );
  await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 1"));
  expect(favoritesReads).toBe(2);
});

const deleteOnWorkflowPage: Record<
  string,
  { runs: GraphExecutionMeta[]; deleteThrough: (user: User) => Promise<void> }
> = {
  "its first-run screen": {
    runs: [],
    deleteThrough: async (user) => {
      await user.click(
        await screen.findByRole("button", { name: "Delete workflow" }),
      );
      await confirmDelete(user);
    },
  },
  "a task's menu": {
    runs: [run],
    deleteThrough: async (user) => {
      const taskActions = (
        await screen.findByRole("link", { name: "View task details" })
      ).parentElement as HTMLElement;
      await user.click(
        within(taskActions).getByRole("button", { name: "More actions" }),
      );
      await user.click(
        await screen.findByRole("menuitem", { name: "Delete workflow" }),
      );
      await confirmDelete(user);
    },
  },
};

test.each(Object.entries(deleteOnWorkflowPage))(
  "a favorite deleted on its workflow page through %s is off the Favorites count back in the Library",
  async (_, { runs, deleteThrough }) => {
    workflowRuns = runs;
    const queryClient = appQueryClient();
    const user = userEvent.setup();
    const firstVisit = render(<LibraryPage />, { queryClient });
    await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 2"));
    firstVisit.unmount();

    const workflowPage = render(
      <NuqsTestingAdapter hasMemory>
        <WorkflowPage />
      </NuqsTestingAdapter>,
      { queryClient },
    );
    await deleteThrough(user);
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({ title: "Workflow deleted" }),
    );
    workflowPage.unmount();

    render(<LibraryPage />, { queryClient });
    await waitFor(() => expect(card("lib-weekly")).not.toBeNull());
    // Both cards come from the same list, read again before the workflow's
    // page went back, so its first render already leaves the workflow out.
    expect(card(INBOX_ID)).toBeNull();
    // Favorites were only marked stale, so they are read as the page opens.
    await waitFor(() => expect(favoritesTabLabel()).toBe("Favorites 1"));
  },
);
