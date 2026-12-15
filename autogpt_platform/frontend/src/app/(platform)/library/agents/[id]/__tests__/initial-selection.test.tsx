import { getGetV2GetSpecificBlocksMockHandler } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListGraphExecutionsQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV1GetExecutionDetailsMockHandler,
  getGetV1ListGraphExecutionsMockHandler,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphQueryKey } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { ResolvedPage } from "@/app/api/__generated__/models/resolvedPage";
import { server } from "@/mocks/mock-server";
import { FlagResolutionContext } from "@/services/feature-flags/flag-resolution";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import {
  notifyManager,
  QueryClient,
  type QueryKey,
} from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { beforeEach, expect, onTestFinished, test, vi } from "vitest";
import AgentLibraryPage from "../page";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "library-agent" }),
  usePathname: () => "/library/agents/library-agent",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "u@example.com" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const flags = vi.hoisted(() => ({
  // Undefined: the flags answer leaves the Pages flag out.
  pages: false as boolean | undefined,
  // The flags request answers once this settles.
  answer: Promise.resolve(),
}));

// Flags are mocked at their one seam, so the real hooks decide when they are
// known. Every flag but Pages answers with its default.
vi.mock("@/services/feature-flags/flag-source", async () => {
  const { useQuery } = await import("@tanstack/react-query");
  return {
    useFlagSource(key: string) {
      const answer = useQuery({
        queryKey: ["test-flags-answer"],
        queryFn: () => flags.answer.then(() => true),
      });
      if (!answer.isSuccess) {
        return { value: undefined, resolved: false, arrived: false };
      }
      if (key !== "pages") {
        return { value: undefined, resolved: true, arrived: true };
      }
      return {
        value: flags.pages,
        resolved: flags.pages !== undefined,
        arrived: true,
      };
    },
  };
});

beforeEach(() => {
  flags.pages = false;
  flags.answer = Promise.resolve();
});

// Holds the flags answer until the test releases it.
function holdFlags() {
  let release = () => {};
  flags.answer = new Promise<void>((resolve) => {
    release = resolve;
  });
  onTestFinished(() => release());
  return release;
}

const GRAPH_ID = "graph-1";

type List = "tasks" | "schedules";

const LIST_KEYS: Record<List, QueryKey> = {
  tasks: getGetV1ListGraphExecutionsQueryKey(GRAPH_ID),
  schedules: getGetV1ListExecutionSchedulesForAGraphQueryKey(GRAPH_ID),
};

const schedule: GraphExecutionJobInfo = {
  id: "schedule-1",
  name: "Every morning",
  user_id: "user-1",
  graph_id: GRAPH_ID,
  graph_version: 1,
  cron: "0 8 * * *",
  timezone: "UTC",
  next_run_time: new Date(Date.now() + 60 * 60_000).toISOString(),
  input_data: {},
  input_credentials: {},
};

function makeRun(id: string, minutesAgo: number): GraphExecutionMeta {
  const startedAt = new Date(Date.now() - minutesAgo * 60_000);
  return {
    id,
    user_id: "user-1",
    graph_id: GRAPH_ID,
    graph_version: 1,
    inputs: {},
    credential_inputs: {},
    nodes_input_masks: {},
    preset_id: null,
    status: AgentExecutionStatus.COMPLETED,
    started_at: startedAt,
    ended_at: startedAt,
    stats: { node_exec_count: 1, node_error_count: 0 },
  };
}

function outputOf(runID: string) {
  return `Output of ${runID}`;
}

const PINNED_PAGE: ResolvedPage = {
  id: "page-1",
  title: "Morning digest",
  revision: 1,
  pinned_library_agent_id: "library-agent",
  chat_session_id: "chat-1",
  has_previous: false,
  sections: [{ kind: "text", index: 0, heading: null, body: "Your digest." }],
};

// Serves a workflow with one schedule, holding the answer of `held` until
// the test releases it.
function serveWorkflow(
  runs: GraphExecutionMeta[],
  held?: List,
  { failTasks = false, pinnedPage = false } = {},
) {
  let release = () => {};
  const heldAnswer = new Promise<void>((resolve) => {
    release = resolve;
  });
  onTestFinished(() => release());

  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: GRAPH_ID,
        graph_version: 1,
        name: "Morning digest",
        input_schema: { type: "object", properties: {} },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    getGetV1ListGraphExecutionsMockHandler(async () => {
      if (held === "tasks") await heldAnswer;
      if (failTasks) {
        throw HttpResponse.json({ detail: "Server error" }, { status: 500 });
      }
      return {
        executions: runs,
        pagination: {
          total_items: runs.length,
          total_pages: 1,
          current_page: 1,
          page_size: 20,
        },
      };
    }),
    getGetV1GetExecutionDetailsMockHandler(({ params }) => {
      const run = runs.find(({ id }) => id === params.graphExecId);
      if (!run) {
        throw HttpResponse.json({ detail: "Not found" }, { status: 404 });
      }
      return {
        ...run,
        inputs: {},
        outputs: { result: [outputOf(run.id)] },
        node_executions: [],
      };
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler(async () => {
      if (held === "schedules") await heldAnswer;
      return [schedule];
    }),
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
    http.get("/api/proxy/api/pages/pinned/:libraryAgentId", () =>
      pinnedPage
        ? HttpResponse.json(PINNED_PAGE)
        : HttpResponse.json({ detail: "Not found" }, { status: 404 }),
    ),
  );

  return release;
}

// Opened from the Library, so the URL names no tab or item yet. Without
// `flagFallback` the flags' 5 s fallback never starts, so only an answer can open anything.
function renderWorkflowPage({ flagFallback = true } = {}) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
  render(
    <FlagResolutionContext.Provider value={flagFallback}>
      <NuqsTestingAdapter hasMemory onUrlUpdate={onUrlUpdate}>
        <AgentLibraryPage />
      </NuqsTestingAdapter>
    </FlagResolutionContext.Provider>,
    { queryClient },
  );

  return {
    async waitForAnswer(list: List) {
      await waitFor(() =>
        expect(
          queryClient
            .getQueryCache()
            .findAll({ queryKey: LIST_KEYS[list] })
            .some((query) => query.state.status === "success"),
        ).toBe(true),
      );
      // React Query tells the page in its next notification flush. Waiting
      // for that flush, however it is scheduled, means the page has rendered
      // the answer and picked what to open.
      await act(
        () => new Promise<void>((resolve) => notifyManager.schedule(resolve)),
      );
    },
    openedInURL() {
      const params = onUrlUpdate.mock.lastCall?.[0].searchParams;
      return { tab: params?.get("activeTab"), item: params?.get("activeItem") };
    },
  };
}

const ORDERS: Array<[string, List, List]> = [
  ["the schedules answer first", "schedules", "tasks"],
  ["the task list answers first", "tasks", "schedules"],
];

test.each(ORDERS)(
  "a workflow with tasks and a schedule opens on its latest task when %s",
  async (_, first, held) => {
    // Newest first, as the API lists them.
    const release = serveWorkflow(
      [makeRun("run-new", 1), makeRun("run-old", 5)],
      held,
    );
    const page = renderWorkflowPage();

    await page.waitForAnswer(first);
    release();

    expect(await screen.findByText(outputOf("run-new"))).toBeDefined();
    expect(
      await screen.findByRole("tab", { name: /^Tasks/, selected: true }),
    ).toBeDefined();
    expect(screen.queryByText("Next run")).toBeNull();
    await waitFor(() =>
      expect(page.openedInURL()).toEqual({ tab: "runs", item: "run-new" }),
    );
  },
);

test.each(ORDERS)(
  "a workflow with no tasks opens on its first schedule when %s",
  async (_, first, held) => {
    const release = serveWorkflow([], held);
    const page = renderWorkflowPage();

    await page.waitForAnswer(first);
    release();

    expect(await screen.findByText("Next run")).toBeDefined();
    expect(
      await screen.findByRole("tab", { name: /^Scheduled/, selected: true }),
    ).toBeDefined();
    await waitFor(() =>
      expect(page.openedInURL()).toEqual({
        tab: "scheduled",
        item: schedule.id,
      }),
    );
  },
);

test("a workflow whose task list fails shows the error and doesn't open its schedule", async () => {
  serveWorkflow([], undefined, { failTasks: true });
  const page = renderWorkflowPage();

  expect(await screen.findByText("Something went wrong")).toBeDefined();
  await page.waitForAnswer("schedules");
  expect(screen.queryByText("Next run")).toBeNull();
  expect(page.openedInURL().item).not.toBe(schedule.id);
});

test.each(ORDERS)(
  "a workflow with a page, a schedule and no tasks stays on its page when %s",
  async (_, first, held) => {
    flags.pages = true;
    const release = serveWorkflow([], held, { pinnedPage: true });
    const page = renderWorkflowPage();

    await page.waitForAnswer(first);
    expect(page.openedInURL().item).toBeFalsy();
    release();
    await page.waitForAnswer(held);

    expect(await screen.findByTestId("page")).toBeDefined();
    expect(screen.queryByText("Next run")).toBeNull();
    expect(page.openedInURL().item).toBeFalsy();
  },
);

test("a cold load whose tasks answer before the flags opens on the pinned page once the flag is on", async () => {
  flags.pages = true;
  const answerFlags = holdFlags();
  serveWorkflow([makeRun("run-new", 1)], undefined, { pinnedPage: true });
  const page = renderWorkflowPage();

  await page.waitForAnswer("tasks");
  expect(page.openedInURL().item).toBeFalsy();
  answerFlags();

  expect(await screen.findByTestId("page")).toBeDefined();
  expect(page.openedInURL().item).toBeFalsy();
});

test("a cold load whose flags answer without the Pages flag opens on the latest task as soon as they land", async () => {
  flags.pages = undefined;
  const answerFlags = holdFlags();
  serveWorkflow([makeRun("run-new", 1)], undefined, { pinnedPage: true });
  // The fallback never fires, however slow the runner: the answer alone opens the task.
  const page = renderWorkflowPage({ flagFallback: false });

  await page.waitForAnswer("tasks");
  expect(page.openedInURL().item).toBeFalsy();
  answerFlags();

  await waitFor(() =>
    expect(page.openedInURL()).toEqual({ tab: "runs", item: "run-new" }),
  );
});
