import {
  getDeleteV1DeleteExecutionScheduleMockHandler,
  getDeleteV1DeleteExecutionScheduleMockHandler422,
  getGetV1ListExecutionSchedulesForAUserMockHandler,
  getListCopilotFollowupSchedulesMockHandler,
  getListPausedScheduledChatsMockHandler,
  getResumeScheduledChatMockHandler,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import type { CopilotTurnJobInfo } from "@/app/api/__generated__/models/copilotTurnJobInfo";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { server } from "@/mocks/mock-server";
import { focusManager, QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import FollowupsPage from "../page";

const pushMock = vi.fn();
vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: pushMock,
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/library/followups",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "user-1" } }),
}));

const toastMock = vi.fn();
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return {
    ...actual,
    useToast: () => ({ toast: toastMock }),
  };
});

function makeFollowup(
  overrides: Partial<CopilotTurnJobInfo>,
): CopilotTurnJobInfo {
  const runAt = new Date(Date.now() + 60 * 60 * 1000);
  return {
    id: "sched-1",
    name: "copilot-followup",
    user_id: "user-1",
    session_id: "session-abcdef0123",
    message: "Check the build status and report back",
    cron: null,
    run_at: runAt,
    next_run_time: runAt.toISOString(),
    kind: "copilot_turn",
    timezone: "UTC",
    cap_retry_count: 0,
    ...overrides,
  };
}

function makeGraphSchedule(
  overrides: Partial<GraphExecutionJobInfo>,
): GraphExecutionJobInfo {
  return {
    id: "graph-sched-1",
    name: "Daily summary",
    user_id: "user-1",
    graph_id: "graph-abc",
    graph_version: 1,
    agent_name: "Daily summary agent",
    cron: "0 9 * * *",
    input_data: {},
    next_run_time: new Date(Date.now() + 2 * 60 * 60 * 1000).toISOString(),
    kind: "graph",
    timezone: "UTC",
    ...overrides,
  };
}

// Default zero-graph-schedules handler so tests that only care about
// followups don't have to mock the graph-schedules endpoint too.  The
// page now fetches BOTH on mount (unified Scheduled view).
function defaultGraphSchedulesHandler() {
  return getGetV1ListExecutionSchedulesForAUserMockHandler([]);
}

const SCHEDULES_UNAVAILABLE =
  "Schedules are temporarily unavailable — your schedules are safe and will run once it's back.";

// What the backend answers while the scheduler restarts on a deploy. Returns
// how many schedule reads it has answered, and when it first answered one.
function serveSchedulerOutage() {
  let reads = 0;
  let lastAnsweredAt: number | undefined;
  function schedulerOut() {
    reads += 1;
    lastAnsweredAt = Date.now();
    return HttpResponse.json(
      {
        message: "Failed to process GET /api/schedules",
        detail: "Schedules are temporarily unavailable. Try again in a moment.",
        hint: "Retry in 15 seconds.",
      },
      { status: 503, headers: { "Retry-After": "15" } },
    );
  }
  server.use(
    http.get(
      "http://localhost:3000/api/proxy/api/schedules/followups",
      schedulerOut,
    ),
    http.get("http://localhost:3000/api/proxy/api/schedules", schedulerOut),
  );
  return {
    reads: () => reads,
    lastAnsweredAt: () => lastAnsweredAt ?? Date.now(),
  };
}

describe("FollowupsPage", () => {
  beforeEach(() => {
    toastMock.mockClear();
    pushMock.mockClear();
    // Nothing paused unless a test says so.
    server.use(getListPausedScheduledChatsMockHandler([]));
  });

  afterEach(() => {
    server.resetHandlers();
  });

  test("renders empty state when no follow-ups exist", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    expect(await screen.findByTestId("followups-empty")).toBeDefined();
    expect(screen.queryByTestId("followups-list")).toBeNull();
  });

  test("renders one row per follow-up returned by the API", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", message: "First follow-up message" }),
        makeFollowup({
          id: "f2",
          message: "Second follow-up message",
          session_id: "session-zzzzzzzzzz",
        }),
      ]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    const rows = await screen.findAllByTestId("followup-row");
    expect(rows).toHaveLength(2);
    expect(rows[0].getAttribute("data-followup-id")).toBe("f1");
    expect(rows[1].getAttribute("data-followup-id")).toBe("f2");
    expect(screen.getByText("First follow-up message")).toBeDefined();
    expect(screen.getByText("Second follow-up message")).toBeDefined();
  });

  test("session link points to /copilot with the session id query param", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", session_id: "session-abcdef0123" }),
      ]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("followup-row");
    const link = within(row).getByTestId("followup-open-session");
    expect(link.getAttribute("href")).toBe(
      "/copilot?sessionId=session-abcdef0123&organizationId=__personal__&teamId=__org_home__",
    );
  });

  test("renders a fresh-chat sentinel row (session_id=null) without a session link", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", session_id: null as unknown as string }),
      ]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("followup-row");
    // No clickable session link when there is no target session yet.
    expect(within(row).queryByTestId("followup-open-session")).toBeNull();
    // Renders the "New chat" pill instead so the user can tell the
    // follow-up will spawn a fresh conversation at fire time.
    expect(within(row).getByText("New chat")).toBeDefined();
    // Delete still works on the sentinel row.
    expect(within(row).getByTestId("followup-delete-button")).toBeDefined();
  });

  test("Cancel button opens the confirmation dialog and calls the delete API", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([makeFollowup({ id: "f1" })]),
      defaultGraphSchedulesHandler(),
      getDeleteV1DeleteExecutionScheduleMockHandler(),
    );

    render(<FollowupsPage />);

    const cancelButton = await screen.findByTestId("followup-delete-button");
    fireEvent.click(cancelButton);

    const confirmButton = await screen.findByTestId("followup-confirm-delete");
    fireEvent.click(confirmButton);

    await vi.waitFor(() => {
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Follow-up deleted" }),
      );
    });
  });

  test("unified page renders graph schedule rows alongside copilot followups", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", message: "First follow-up message" }),
      ]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({ id: "g1", agent_name: "Nightly cleanup" }),
      ]),
    );

    render(<FollowupsPage />);

    // Followup row still renders.
    expect(await screen.findByText("First follow-up message")).toBeDefined();
    // Graph-kind row renders with its agent name + the "Workflow run" badge.
    expect(screen.getByText("Nightly cleanup")).toBeDefined();
    const graphRow = screen.getByTestId("schedule-row");
    expect(graphRow.getAttribute("data-schedule-kind")).toBe("graph");
    expect(
      within(graphRow).getByTestId("schedule-kind-badge").textContent,
    ).toBe("Workflow run");
  });

  test("shows a destructive toast when the delete API fails", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([makeFollowup({ id: "f1" })]),
      defaultGraphSchedulesHandler(),
      getDeleteV1DeleteExecutionScheduleMockHandler422(),
    );

    render(<FollowupsPage />);

    const cancelButton = await screen.findByTestId("followup-delete-button");
    fireEvent.click(cancelButton);

    const confirmButton = await screen.findByTestId("followup-confirm-delete");
    fireEvent.click(confirmButton);

    await vi.waitFor(() => {
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Failed to delete follow-up",
          variant: "destructive",
        }),
      );
    });
  });

  test("graph row: cron is humanized when present, falls back to 'Runs once' when null", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({
          id: "g-cron",
          agent_name: "Daily summary",
          cron: "0 9 * * *",
        }),
        makeGraphSchedule({
          id: "g-once",
          agent_name: "One shot",
          // Backend returns null for one-shot graph schedules; the
          // generated type says ``string`` but we exercise the runtime
          // null-guard in `useGraphScheduleListItem` so cast through.
          cron: null as unknown as string,
        }),
      ]),
    );

    render(<FollowupsPage />);

    const rows = await screen.findAllByTestId("schedule-row");
    expect(rows).toHaveLength(2);
    // Recurring schedule humanizes the cron expression — the cron lib
    // turns ``0 9 * * *`` into a phrase starting with "At 9:00 AM" or
    // similar. We only assert the row does NOT render the raw cron
    // string or "Runs once".
    const cronRow = rows.find(
      (r) => r.getAttribute("data-schedule-id") === "g-cron",
    )!;
    expect(within(cronRow).queryByText("Runs once")).toBeNull();
    expect(within(cronRow).queryByText("0 9 * * *")).toBeNull();
    // One-shot (cron=null) renders the "Runs once" label.
    const onceRow = rows.find(
      (r) => r.getAttribute("data-schedule-id") === "g-once",
    )!;
    expect(within(onceRow).getByText("Runs once")).toBeDefined();
  });

  test("graph row: agentLabel falls back to schedule name then 'Scheduled workflow' when agent_name missing", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({
          id: "g-fallback-name",
          agent_name: "" as unknown as string,
          name: "My schedule name",
        }),
        makeGraphSchedule({
          id: "g-fallback-default",
          agent_name: "" as unknown as string,
          name: "",
        }),
      ]),
    );

    render(<FollowupsPage />);

    // Second-tier fallback: schedule name renders when agent_name is empty.
    expect(await screen.findByText("My schedule name")).toBeDefined();
    // Final fallback: the literal "Scheduled workflow" renders when BOTH
    // agent_name and name are empty.
    expect(screen.getByText("Scheduled workflow")).toBeDefined();
  });

  test("graph row: clicking View opens the dialog with graph metadata", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({
          id: "g-view",
          agent_name: "Nightly cleanup",
          graph_id: "graph-xyz",
          graph_version: 7,
        }),
      ]),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("schedule-row");
    fireEvent.click(within(row).getByTestId("schedule-view-button"));

    // Dialog renders graph_id + version line.
    expect(await screen.findByText(/graph-xyz/)).toBeDefined();
    expect(screen.getByText(/v7/)).toBeDefined();
  });

  test("graph row: delete success path shows the success toast", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({ id: "g-del" }),
      ]),
      getDeleteV1DeleteExecutionScheduleMockHandler(),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("schedule-row");
    fireEvent.click(within(row).getByTestId("schedule-delete-button"));

    const confirmButton = await screen.findByTestId("schedule-confirm-delete");
    fireEvent.click(confirmButton);

    await vi.waitFor(() => {
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Schedule deleted" }),
      );
    });
  });

  test("graph row: delete error path shows the destructive toast", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({ id: "g-del-err" }),
      ]),
      getDeleteV1DeleteExecutionScheduleMockHandler422(),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("schedule-row");
    fireEvent.click(within(row).getByTestId("schedule-delete-button"));

    const confirmButton = await screen.findByTestId("schedule-confirm-delete");
    fireEvent.click(confirmButton);

    await vi.waitFor(() => {
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Failed to delete schedule",
          variant: "destructive",
        }),
      );
    });
  });

  test("only owners can delete graph schedules", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({ id: "owned", agent_name: "Owned agent" }),
        makeGraphSchedule({
          id: "team-visible",
          user_id: "another-user",
          agent_name: "Team agent",
        }),
      ]),
    );

    render(<FollowupsPage />);

    const rows = await screen.findAllByTestId("schedule-row");
    const ownedRow = rows.find((row) =>
      row.textContent?.includes("Owned agent"),
    );
    const teamRow = rows.find((row) => row.textContent?.includes("Team agent"));

    expect(
      within(ownedRow!).getByTestId("schedule-delete-button"),
    ).toBeDefined();
    expect(within(teamRow!).queryByTestId("schedule-delete-button")).toBeNull();
  });

  test("does not render another user's copilot follow-up", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "owned", message: "Owned follow-up" }),
        makeFollowup({
          id: "team-visible",
          user_id: "another-user",
          message: "Team follow-up",
        }),
      ]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    const rows = await screen.findAllByTestId("followup-row");
    const ownedRow = rows[0];

    expect(rows).toHaveLength(1);
    expect(screen.queryByText("Team follow-up")).toBeNull();
    expect(
      within(ownedRow).getByTestId("followup-delete-button"),
    ).toBeDefined();
  });

  test("header shows New scheduled task button in empty state and starts the guided flow", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);
    await screen.findByTestId("followups-empty");

    fireEvent.click(screen.getByTestId("schedule-new-button"));

    await vi.waitFor(() => {
      expect(pushMock).toHaveBeenCalledWith(
        expect.stringContaining("/home#prompt="),
      );
    });
    const url = pushMock.mock.calls[0][0] as string;
    expect(decodeURIComponent(url.split("#prompt=")[1])).toContain(
      "I want to create a new scheduled task",
    );
  });

  test("empty state shows the spec copy", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    const empty = await screen.findByTestId("followups-empty");
    expect(empty.textContent).toContain("Nothing scheduled yet");
    expect(empty.textContent).toContain("schedule a workflow from the builder");
  });

  test("copilot follow-up rows show a New chat badge when they fire into a new chat", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", session_id: null as unknown as string }),
      ]),
      defaultGraphSchedulesHandler(),
    );

    render(<FollowupsPage />);

    const badge = await screen.findByTestId("followup-kind-badge");
    expect(badge.textContent).toBe("New chat");
  });

  test("unified page sorts items by next_run_time ascending", async () => {
    const soon = new Date(Date.now() + 5 * 60 * 1000).toISOString(); // 5 min
    const later = new Date(Date.now() + 2 * 60 * 60 * 1000).toISOString(); // 2 h
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({
          id: "f-later",
          message: "Later followup",
          next_run_time: later,
        }),
      ]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({
          id: "g-soon",
          agent_name: "Sooner agent",
          next_run_time: soon,
        }),
      ]),
    );

    render(<FollowupsPage />);

    const list = await screen.findByTestId("followups-list");
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(2);
    // Sooner graph schedule comes first; later followup second.
    expect(within(items[0]).getByText("Sooner agent")).toBeDefined();
    expect(within(items[1]).getByText("Later followup")).toBeDefined();
  });

  test("one failed source keeps the other's schedules visible with a partial-error warning", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", message: "Still visible followup" }),
      ]),
      http.get("http://localhost:3000/api/proxy/api/schedules", () =>
        HttpResponse.error(),
      ),
    );

    render(<FollowupsPage />);

    const list = await screen.findByTestId("followups-list");
    expect(within(list).getByText("Still visible followup")).toBeDefined();
    expect(await screen.findByTestId("schedules-partial-error")).toBeDefined();
  });

  test("shows the full error state only when both sources fail", async () => {
    server.use(
      http.get("http://localhost:3000/api/proxy/api/schedules/followups", () =>
        HttpResponse.error(),
      ),
      http.get("http://localhost:3000/api/proxy/api/schedules", () =>
        HttpResponse.error(),
      ),
    );

    render(<FollowupsPage />);

    expect(await screen.findByText(/scheduled items/i)).toBeDefined();
    expect(screen.queryByTestId("followups-list")).toBeNull();
    expect(screen.queryByTestId("schedules-partial-error")).toBeNull();
  });

  test("a scheduler outage reads as temporarily unavailable, not an error or an empty list", async () => {
    serveSchedulerOutage();

    render(<FollowupsPage />);
    // The polite live region is there before the reads settle, so the text
    // that later lands in it is announced.
    const region = screen.getByTestId("schedules-unavailable-status");
    expect(region.getAttribute("role")).toBe("status");

    expect(await screen.findByTestId("schedules-unavailable")).toBeDefined();
    expect(within(region).getByText(SCHEDULES_UNAVAILABLE)).toBeDefined();
    expect(screen.queryByText("Something went wrong")).toBeNull();
    expect(screen.queryByTestId("followups-empty")).toBeNull();

    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", message: "Back after the restart" }),
      ]),
      defaultGraphSchedulesHandler(),
    );
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));

    const list = await screen.findByTestId("followups-list");
    expect(within(list).getByText("Back after the restart")).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByTestId("schedules-unavailable")).toBeNull(),
    );
  });

  test("an outage rechecks on its own once the scheduler's Retry-After has passed", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => {
      vi.useRealTimers();
    });
    const outage = serveSchedulerOutage();
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(<FollowupsPage />, { queryClient });
    expect(await screen.findByTestId("schedules-unavailable")).toBeDefined();
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    // Nothing asks again well before Retry-After: 5 s after the last 503
    // neither list has been read again, nor is a read on its way. The
    // recheck is 15 s after the last read, so a slow runner still has a
    // 10 s margin before it fires.
    const answered = outage.reads();
    await act(async () => {
      vi.advanceTimersByTime(
        Math.max(0, outage.lastAnsweredAt() + 5_000 - Date.now()),
      );
    });
    expect(queryClient.isFetching()).toBe(0);
    expect(outage.reads()).toBe(answered);

    server.use(
      getListCopilotFollowupSchedulesMockHandler([
        makeFollowup({ id: "f1", message: "Back after the restart" }),
      ]),
      defaultGraphSchedulesHandler(),
    );
    await act(async () => {
      vi.advanceTimersByTime(11_000);
    });

    const list = await screen.findByTestId("followups-list");
    expect(within(list).getByText("Back after the restart")).toBeDefined();
    expect(screen.queryByTestId("schedules-unavailable")).toBeNull();
  });

  test("a 503 isn't retried at once nor refetched on focus, while another error is retried", async () => {
    const outage = serveSchedulerOutage();
    let failures = 0;
    server.use(
      http.get("http://localhost:3000/api/proxy/api/schedules", () => {
        failures += 1;
        return HttpResponse.json(
          { detail: "The jobstore query failed" },
          { status: 500 },
        );
      }),
    );
    // The app's own retries, without their delay.
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: 3, retryDelay: 0 } },
    });

    render(<FollowupsPage />, { queryClient });

    expect(await screen.findByText("Something went wrong")).toBeDefined();
    // The 500 was tried four times; the 503 once.
    expect(failures).toBe(4);
    expect(outage.reads()).toBe(1);

    onTestFinished(() => focusManager.setFocused(undefined));
    act(() => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(outage.reads()).toBe(1);
  });

  test("a real failure outranks the outage notice when nothing loaded", async () => {
    server.use(
      http.get("http://localhost:3000/api/proxy/api/schedules/followups", () =>
        HttpResponse.json(
          {
            detail:
              "Schedules are temporarily unavailable. Try again in a moment.",
          },
          { status: 503 },
        ),
      ),
      http.get("http://localhost:3000/api/proxy/api/schedules", () =>
        HttpResponse.json(
          { detail: "The jobstore query failed" },
          { status: 500 },
        ),
      ),
    );

    render(<FollowupsPage />);

    expect(await screen.findByText("Something went wrong")).toBeDefined();
    expect(screen.queryByTestId("schedules-unavailable")).toBeNull();
  });

  test("a recheck still waiting on the scheduler keeps the notice, not a spinner", async () => {
    serveSchedulerOutage();
    render(<FollowupsPage />);
    expect(await screen.findByTestId("schedules-unavailable")).toBeDefined();

    let release!: () => void;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    onTestFinished(() => release());
    let waiting = 0;
    async function heldEmptyList() {
      waiting += 1;
      await held;
      return HttpResponse.json([]);
    }
    server.use(
      http.get(
        "http://localhost:3000/api/proxy/api/schedules/followups",
        heldEmptyList,
      ),
      http.get("http://localhost:3000/api/proxy/api/schedules", heldEmptyList),
    );
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));

    await waitFor(() => expect(waiting).toBe(2));
    expect(screen.getByTestId("schedules-unavailable")).toBeDefined();
    expect(screen.queryByTestId("followups-loading")).toBeNull();

    release();
    expect(await screen.findByTestId("followups-empty")).toBeDefined();
    expect(screen.queryByTestId("schedules-unavailable")).toBeNull();
  });

  test("an outage of one list keeps the other's schedules and says the rest are unavailable", async () => {
    server.use(
      http.get("http://localhost:3000/api/proxy/api/schedules/followups", () =>
        HttpResponse.json(
          {
            detail:
              "Schedules are temporarily unavailable. Try again in a moment.",
          },
          { status: 503 },
        ),
      ),
      getGetV1ListExecutionSchedulesForAUserMockHandler([
        makeGraphSchedule({ id: "g1", agent_name: "Still listed" }),
      ]),
    );

    render(<FollowupsPage />);

    const list = await screen.findByTestId("followups-list");
    expect(within(list).getByText(/Still listed/)).toBeDefined();
    expect(await screen.findByTestId("schedules-unavailable")).toBeDefined();
    expect(screen.queryByTestId("schedules-partial-error")).toBeNull();
  });

  test("a paused list that fails to load is an error, not the empty state", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
      http.get(
        "http://localhost:3000/api/proxy/api/schedules/followups/paused",
        () => HttpResponse.error(),
      ),
    );

    render(<FollowupsPage />);

    expect(await screen.findByText(/scheduled items/i)).toBeDefined();
    expect(screen.queryByTestId("followups-empty")).toBeNull();
  });

  test("a paused chat stays listed when the schedules fail to load", async () => {
    server.use(
      http.get("http://localhost:3000/api/proxy/api/schedules/followups", () =>
        HttpResponse.error(),
      ),
      http.get("http://localhost:3000/api/proxy/api/schedules", () =>
        HttpResponse.error(),
      ),
      getListPausedScheduledChatsMockHandler([
        {
          schedule_key: "routine-1",
          title: "Discord monitor",
          session_id: "session-1",
          reason: "chat_link",
          provider: "discord",
          summary: "Paused: can't post to Discord",
          paused_at: new Date("2026-10-11T12:00:00Z"),
        },
      ]),
    );

    render(<FollowupsPage />);

    expect(await screen.findByTestId("paused-chat-row")).toBeDefined();
    expect(await screen.findByTestId("schedules-partial-error")).toBeDefined();
  });

  test("lists a paused scheduled chat with why, and Resume resumes it", async () => {
    let resumedKey: string | null = null;
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
      getListPausedScheduledChatsMockHandler([
        {
          schedule_key: "routine-1",
          title: "Discord monitor",
          session_id: "session-1",
          reason: "chat_link",
          provider: "discord",
          summary: "Paused: can't post to Discord",
          paused_at: new Date("2026-10-11T12:00:00Z"),
        },
      ]),
      getResumeScheduledChatMockHandler(({ params }) => {
        resumedKey = String(params.scheduleKey);
        return { resumed: true };
      }),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("paused-chat-row");
    expect(within(row).getByText("Discord monitor")).toBeDefined();
    expect(
      within(row).getByText("Paused: can't post to Discord"),
    ).toBeDefined();
    // A paused chat is still something scheduled: no empty state.
    expect(screen.queryByTestId("followups-empty")).toBeNull();

    const invalidate = vi.spyOn(QueryClient.prototype, "invalidateQueries");
    fireEvent.click(
      within(row).getByRole("button", { name: "Resume Discord monitor" }),
    );
    await waitFor(() => expect(resumedKey).toBe("routine-1"));
    // Home lists the paused chat under Needs you, so it is refreshed too.
    await waitFor(() =>
      expect(invalidate).toHaveBeenCalledWith({
        queryKey: getGetHomeDashboardQueryKey(),
      }),
    );
    invalidate.mockRestore();
  });

  test("a paused follow-up can be deleted from its row", async () => {
    let deletedID: string | null = null;
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
      getListPausedScheduledChatsMockHandler([
        {
          schedule_key: "sched-1",
          title: "Discord monitor",
          session_id: "session-1",
          reason: "connection",
          provider: "discord",
          summary: "Paused: can't use Discord",
          paused_at: new Date("2026-10-11T12:00:00Z"),
          routine: false,
        },
      ]),
      getDeleteV1DeleteExecutionScheduleMockHandler(({ params }) => {
        deletedID = String(params.scheduleId);
        return { id: deletedID };
      }),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("paused-chat-row");
    fireEvent.click(
      within(row).getByRole("button", { name: "Delete Discord monitor" }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Yes, delete" }));

    await waitFor(() => expect(deletedID).toBe("sched-1"));
  });

  test("a paused follow-up whose schedule was gone already reads as deleted", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
      getListPausedScheduledChatsMockHandler([
        {
          schedule_key: "sched-1",
          title: "Discord monitor",
          session_id: "session-1",
          reason: "connection",
          provider: "discord",
          summary: "Paused: can't use Discord",
          paused_at: new Date("2026-10-11T12:00:00Z"),
          routine: false,
        },
      ]),
      http.delete("*/api/schedules/:scheduleId", () =>
        HttpResponse.json(
          { detail: "Schedule #sched-1 not found" },
          { status: 404 },
        ),
      ),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("paused-chat-row");
    fireEvent.click(
      within(row).getByRole("button", { name: "Delete Discord monitor" }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Yes, delete" }));

    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Scheduled chat deleted" }),
      ),
    );
    expect(toastMock).not.toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    );
  });

  test("a paused routine offers no Delete: it goes with its expert", async () => {
    server.use(
      getListCopilotFollowupSchedulesMockHandler([]),
      defaultGraphSchedulesHandler(),
      getListPausedScheduledChatsMockHandler([
        {
          schedule_key: "routine-1",
          title: "Morning sweep",
          session_id: "session-1",
          reason: "connection",
          provider: "discord",
          summary: "Paused: can't use Discord",
          paused_at: new Date("2026-10-11T12:00:00Z"),
          routine: true,
        },
      ]),
    );

    render(<FollowupsPage />);

    const row = await screen.findByTestId("paused-chat-row");
    expect(
      within(row).getByRole("button", { name: "Resume Morning sweep" }),
    ).toBeDefined();
    expect(
      within(row).queryByRole("button", { name: "Delete Morning sweep" }),
    ).toBeNull();
  });
});
