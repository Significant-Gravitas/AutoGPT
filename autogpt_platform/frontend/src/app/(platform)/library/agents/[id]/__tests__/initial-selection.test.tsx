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
import { server } from "@/mocks/mock-server";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import {
  notifyManager,
  QueryClient,
  type QueryKey,
} from "@tanstack/react-query";
import { HttpResponse } from "msw";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { expect, onTestFinished, test, vi } from "vitest";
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

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));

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

// Serves a workflow with one schedule, holding the answer of `held` until
// the test releases it.
function serveWorkflow(
  runs: GraphExecutionMeta[],
  held?: List,
  { failTasks = false } = {},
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
  );

  return release;
}

// Opened from the Library, so the URL names no tab or item yet.
function renderWorkflowPage(
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  }),
) {
  const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
  const { unmount, rerender } = render(
    <NuqsTestingAdapter hasMemory onUrlUpdate={onUrlUpdate}>
      {null}
    </NuqsTestingAdapter>,
    { queryClient },
  );
  rerender(
    <NuqsTestingAdapter hasMemory onUrlUpdate={onUrlUpdate}>
      <AgentLibraryPage />
    </NuqsTestingAdapter>,
  );

  return {
    unmount,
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

test("reopening a cached schedule-only workflow never reads its schedule as a task", async () => {
  serveWorkflow([]);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const firstVisit = renderWorkflowPage(queryClient);
  expect(await screen.findByText("Next run")).toBeDefined();
  await waitFor(() =>
    expect(firstVisit.openedInURL()).toEqual({
      tab: "scheduled",
      item: schedule.id,
    }),
  );
  firstVisit.unmount();

  const readTask = vi.fn(() => {
    throw HttpResponse.json({ detail: "Not found" }, { status: 404 });
  });
  server.use(getGetV1GetExecutionDetailsMockHandler(readTask));
  const nextVisit = renderWorkflowPage(queryClient);

  expect(await screen.findByText("Next run")).toBeDefined();
  await waitFor(() =>
    expect(nextVisit.openedInURL()).toEqual({
      tab: "scheduled",
      item: schedule.id,
    }),
  );
  expect(readTask).not.toHaveBeenCalled();
});

test("a workflow whose task list fails shows the error and doesn't open its schedule", async () => {
  serveWorkflow([], undefined, { failTasks: true });
  const page = renderWorkflowPage();

  expect(await screen.findByText("Something went wrong")).toBeDefined();
  await page.waitForAnswer("schedules");
  expect(screen.queryByText("Next run")).toBeNull();
  expect(page.openedInURL().item).not.toBe(schedule.id);
});
