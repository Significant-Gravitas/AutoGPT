import { getGetV2GetSpecificBlocksMockHandler } from "@/app/api/__generated__/endpoints/default/default.msw";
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
import {
  getDeleteV1DeleteExecutionScheduleMockHandler,
  getGetV1ListExecutionSchedulesForAGraphMockHandler,
  getPostV1CreateExecutionScheduleMockHandler,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { HttpResponse } from "msw";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { beforeEach, expect, onTestFinished, test, vi } from "vitest";
import AgentLibraryPage from "../page";

const toast = vi.fn();

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast }),
}));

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

type User = ReturnType<typeof userEvent.setup>;
type DeleteThrough = (user: User, id: string) => Promise<void>;

// The workflow has a task, so it keeps its sidebar when no schedule is left.
const run: GraphExecutionMeta = {
  id: "run-a",
  user_id: "user-1",
  graph_id: GRAPH_ID,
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

function makeSchedule(id: string, name: string): GraphExecutionJobInfo {
  return {
    id,
    name,
    user_id: "user-1",
    graph_id: GRAPH_ID,
    graph_version: 1,
    cron: "0 8 * * *",
    timezone: "UTC",
    next_run_time: new Date(Date.now() + 60 * 60_000).toISOString(),
    input_data: {},
    input_credentials: {},
  };
}

const MORNING = makeSchedule("sched-1", "Every morning");
const EVENING = makeSchedule("sched-2", "Every evening");
const WEEKLY = makeSchedule("sched-3", "Every week");

let listedSchedules: GraphExecutionJobInfo[] = [];
let scheduleReads = 0;
let scheduleReadsHeld: Promise<void> | null = null;
let scheduleReadsFail = false;

beforeEach(() => {
  toast.mockClear();
  listedSchedules = [];
  scheduleReads = 0;
  scheduleReadsHeld = null;
  scheduleReadsFail = false;
  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: GRAPH_ID,
        graph_version: 1,
        name: "Inbox digest",
        input_schema: { type: "object", properties: {} },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    getGetV1ListGraphExecutionsMockHandler({
      executions: [run],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    }),
    getGetV1GetExecutionDetailsMockHandler(() => ({
      ...run,
      inputs: {},
      outputs: {},
      node_executions: [],
    })),
    getGetV1ListExecutionSchedulesForAGraphMockHandler(async () => {
      scheduleReads += 1;
      if (scheduleReadsHeld) await scheduleReadsHeld;
      if (scheduleReadsFail) {
        throw HttpResponse.json({ detail: "Server error" }, { status: 500 });
      }
      return listedSchedules;
    }),
    getDeleteV1DeleteExecutionScheduleMockHandler(({ params }) => {
      listedSchedules = listedSchedules.filter(
        ({ id }) => id !== params.scheduleId,
      );
      return {};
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
});

function renderPage(searchParams: string, queryClient?: QueryClient) {
  const user = userEvent.setup();
  const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
  render(
    <NuqsTestingAdapter
      hasMemory
      onUrlUpdate={onUrlUpdate}
      searchParams={searchParams}
    >
      <AgentLibraryPage />
    </NuqsTestingAdapter>,
    { queryClient },
  );
  return {
    user,
    // The URL is written only once the selection changes.
    urlParam: (name: string) =>
      (
        onUrlUpdate.mock.lastCall?.[0].searchParams ??
        new URLSearchParams(searchParams)
      ).get(name),
    urlWrites: () => onUrlUpdate.mock.calls.length,
    selectedSince: (write: number) =>
      onUrlUpdate.mock.calls
        .slice(write)
        .map(([event]) => event.searchParams.get("activeItem")),
  };
}

// Schedule reads wait until the test releases them, so the page first acts
// on the list it already has.
function holdScheduleReads() {
  let release = () => {};
  scheduleReadsHeld = new Promise<void>((resolve) => {
    release = () => {
      scheduleReadsHeld = null;
      resolve();
    };
  });
  onTestFinished(() => release());
  return release;
}

// Runs what the page does next: effects, and the selection they pick.
async function letThePageReact() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
}

async function confirmInDialog(user: User, confirm: string) {
  const dialog = await screen.findByRole("dialog");
  await user.click(within(dialog).getByRole("button", { name: confirm }));
}

async function clickWhenEnabled(user: User, name: string) {
  const button = await screen.findByRole("button", { name });
  await waitFor(() => expect(button.hasAttribute("disabled")).toBe(false));
  await user.click(button);
}

const deleteSchedule: Record<string, DeleteThrough> = {
  "its view": async (user) => {
    await user.click(
      await screen.findByRole("button", { name: "Delete schedule" }),
    );
    await confirmInDialog(user, "Delete Schedule");
  },
  "its sidebar row": async (user, id) => {
    const row = await screen.findByTestId(`library-schedule-item-${id}`);
    await user.click(within(row).getByRole("button", { name: "More actions" }));
    await user.click(
      await screen.findByRole("menuitem", { name: "Delete schedule" }),
    );
    await confirmInDialog(user, "Delete Schedule");
  },
};

test.each(Object.entries(deleteSchedule))(
  "deleting the workflow's only schedule through %s leaves the Scheduled tab empty",
  async (_, deleteThrough) => {
    listedSchedules = [MORNING];
    const page = renderPage("activeTab=scheduled&activeItem=sched-1");
    expect(await screen.findByText("Next run")).toBeDefined();
    const beforeDelete = page.urlWrites();

    const releaseReads = holdScheduleReads();
    await deleteThrough(page.user, "sched-1");
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({ title: "Schedule deleted" }),
    );
    // While the list still holds the deleted schedule, an emptied selection
    // would pick it again.
    await letThePageReact();
    releaseReads();

    expect(await screen.findByText("Nothing scheduled yet")).toBeDefined();
    expect(screen.queryByText("Every morning")).toBeNull();
    expect(screen.queryByText("Something went wrong")).toBeNull();
    await waitFor(() => expect(page.urlParam("activeItem")).toBeNull());
    expect(page.urlParam("activeTab")).toBe("scheduled");
    expect(page.selectedSince(beforeDelete)).not.toContain("sched-1");
  },
);

test.each(Object.entries(deleteSchedule))(
  "a delete through %s keeps its dialog busy until the list is read again",
  async (_, deleteThrough) => {
    listedSchedules = [MORNING, EVENING];
    const page = renderPage("activeTab=scheduled&activeItem=sched-1");
    expect(await screen.findByText("Next run")).toBeDefined();

    const releaseReads = holdScheduleReads();
    await deleteThrough(page.user, "sched-1");
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({ title: "Schedule deleted" }),
    );
    await letThePageReact();
    // Clicked again now, the delete would be sent a second time.
    const dialog = screen.getByRole("dialog");
    expect(
      within(dialog)
        .getByRole("button", { name: /Delete Schedule/ })
        .hasAttribute("disabled"),
    ).toBe(true);
    releaseReads();

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(page.urlParam("activeItem")).toBe("sched-2"));
  },
);

test.each(Object.entries(deleteSchedule))(
  "a delete through %s whose list read fails still hands the selection to a schedule left",
  async (_, deleteThrough) => {
    listedSchedules = [MORNING, EVENING];
    const page = renderPage("activeTab=scheduled&activeItem=sched-1");
    expect(await screen.findByText("Next run")).toBeDefined();
    const beforeDelete = page.urlWrites();

    scheduleReadsFail = true;
    await deleteThrough(page.user, "sched-1");

    await waitFor(() => expect(page.urlParam("activeItem")).toBe("sched-2"));
    expect(page.selectedSince(beforeDelete)).not.toContain("sched-1");
    expect(screen.queryByText("Every morning")).toBeNull();
    expect(toast).toHaveBeenCalledWith({ title: "Schedule deleted" });
  },
);

// Each selected schedule deleted below is the first of its list: a selection
// emptied against the list from before the delete would pick it again.
test.each(Object.entries(deleteSchedule))(
  "deleting the selected schedule through %s selects the schedule left",
  async (_, deleteThrough) => {
    listedSchedules = [MORNING, EVENING];
    const page = renderPage("activeTab=scheduled&activeItem=sched-1");
    expect(await screen.findByText("Next run")).toBeDefined();
    const beforeDelete = page.urlWrites();

    await deleteThrough(page.user, "sched-1");

    await waitFor(() => expect(page.urlParam("activeItem")).toBe("sched-2"));
    expect(page.urlParam("activeTab")).toBe("scheduled");
    await waitFor(() => expect(screen.queryByText("Every morning")).toBeNull());
    expect((await screen.findAllByText("Every evening")).length).toBe(2);
    expect(screen.queryByText("Something went wrong")).toBeNull();
    expect(page.selectedSince(beforeDelete)).not.toContain("sched-1");
    expect(toast).toHaveBeenCalledWith({ title: "Schedule deleted" });
  },
);

test("deleting a schedule that isn't selected through its sidebar row keeps the selection", async () => {
  listedSchedules = [MORNING, EVENING, WEEKLY];
  const page = renderPage("activeTab=scheduled&activeItem=sched-2");
  expect(await screen.findByText("Next run")).toBeDefined();

  await deleteSchedule["its sidebar row"](page.user, "sched-3");

  await waitFor(() =>
    expect(screen.queryByTestId("library-schedule-item-sched-3")).toBeNull(),
  );
  expect(toast).toHaveBeenCalledWith({ title: "Schedule deleted" });
  await letThePageReact();
  // Not sched-1: the first schedule is what an emptied selection falls back to.
  expect(screen.getAllByText("Every evening")).toHaveLength(2);
  expect(page.urlParam("activeItem")).toBe("sched-2");
});

function holdTheDelete() {
  let release = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  onTestFinished(() => release());
  server.use(
    getDeleteV1DeleteExecutionScheduleMockHandler(async ({ params }) => {
      await held;
      listedSchedules = listedSchedules.filter(
        ({ id }) => id !== params.scheduleId,
      );
      return {};
    }),
  );
  return release;
}

// A delete waits on its request, then on the schedule list it reads again.
const deleteWaits: Record<string, () => () => void> = {
  "the delete request": holdTheDelete,
  "the list read after it": holdScheduleReads,
};

test.each(
  Object.entries(deleteSchedule).flatMap(([path, deleteThrough]) =>
    Object.entries(deleteWaits).map(
      ([wait, hold]) => [path, wait, deleteThrough, hold] as const,
    ),
  ),
)(
  "selecting another schedule while a delete through %s waits on %s keeps the new selection",
  async (_, __, deleteThrough, hold) => {
    listedSchedules = [MORNING, EVENING, WEEKLY];
    const page = renderPage("activeTab=scheduled&activeItem=sched-2");
    expect(await screen.findByText("Next run")).toBeDefined();

    const release = hold();
    await deleteThrough(page.user, "sched-2");
    await page.user.keyboard("{Escape}");
    // Not sched-1: the first schedule is what an emptied selection falls
    // back to.
    await page.user.click(screen.getByTestId("library-schedule-item-sched-3"));
    expect(await screen.findAllByText("Every week")).toHaveLength(2);

    release();

    await waitFor(() =>
      expect(screen.queryByTestId("library-schedule-item-sched-2")).toBeNull(),
    );
    expect(toast).toHaveBeenCalledWith({ title: "Schedule deleted" });
    await letThePageReact();
    expect(screen.getAllByText("Every week")).toHaveLength(2);
    expect(page.urlParam("activeItem")).toBe("sched-3");
  },
);

test("a link to a schedule that no longer exists opens the first schedule left", async () => {
  listedSchedules = [EVENING, WEEKLY];
  const page = renderPage("activeTab=scheduled&activeItem=sched-1");

  await waitFor(() => expect(page.urlParam("activeItem")).toBe("sched-2"));
  expect(page.urlParam("activeTab")).toBe("scheduled");
  expect(await screen.findByText("Next run")).toBeDefined();
  expect(await screen.findAllByText("Every evening")).toHaveLength(2);
  expect(screen.queryByText("Something went wrong")).toBeNull();
});

test("a link to a schedule made since the list was last read opens it", async () => {
  // As the app's client keeps it: read in the last minute, so still fresh.
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  queryClient.setQueryData(
    getGetV1ListExecutionSchedulesForAGraphQueryKey(GRAPH_ID),
    { status: 200, data: [EVENING], headers: new Headers() },
  );
  listedSchedules = [MORNING, EVENING];
  const page = renderPage(
    "activeTab=scheduled&activeItem=sched-1",
    queryClient,
  );

  expect(await screen.findAllByText("Every morning")).toHaveLength(2);
  expect(page.urlParam("activeItem")).toBe("sched-1");
  expect(page.selectedSince(0)).toEqual([]);
});

test("a link to a schedule that no longer exists shows the empty Scheduled tab when none is left", async () => {
  const page = renderPage("activeTab=scheduled&activeItem=sched-1");

  expect(await screen.findByText("Nothing scheduled yet")).toBeDefined();
  await waitFor(() => expect(page.urlParam("activeItem")).toBeNull());
  expect(page.urlParam("activeTab")).toBe("scheduled");
  expect(screen.queryByText("Something went wrong")).toBeNull();
});

test("a new schedule stays selected while the schedule list catches up", async () => {
  const created = makeSchedule("sched-new", "Hourly digest");
  server.use(
    getPostV1CreateExecutionScheduleMockHandler(() => {
      listedSchedules = [created];
      return created;
    }),
  );
  const page = renderPage("activeTab=runs");
  await clickWhenEnabled(page.user, "New workflow task");
  await clickWhenEnabled(page.user, "Schedule Task");

  const releaseReads = holdScheduleReads();
  const readsBeforeSchedule = scheduleReads;
  await clickWhenEnabled(page.user, "Schedule");

  await waitFor(() => expect(page.urlParam("activeItem")).toBe("sched-new"));
  expect(page.urlParam("activeTab")).toBe("scheduled");
  // The list read from before the schedule was made doesn't hold it yet.
  await letThePageReact();
  expect(page.urlParam("activeItem")).toBe("sched-new");
  releaseReads();

  expect(await screen.findAllByText("Hourly digest")).toHaveLength(2);
  expect(page.urlParam("activeItem")).toBe("sched-new");
  expect(screen.queryByText("Something went wrong")).toBeNull();
  // The read the schedule's creation started is the one the page waits for.
  expect(scheduleReads - readsBeforeSchedule).toBe(1);
});
