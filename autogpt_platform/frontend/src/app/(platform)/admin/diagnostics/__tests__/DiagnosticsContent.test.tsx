import {
  render,
  screen,
  cleanup,
  fireEvent,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DiagnosticsContent } from "../components/DiagnosticsContent";

// Mock the generated API hooks directly so useDiagnosticsContent code is exercised
const mockExecQuery = vi.fn();
const mockAgentQuery = vi.fn();
const mockScheduleQuery = vi.fn();
const mockMemoryQuery = vi.fn();
const mockMemoryHealthArgs = vi.fn();

vi.mock("@/app/api/__generated__/endpoints/admin/admin", () => ({
  useGetV2GetExecutionDiagnostics: () => mockExecQuery(),
  useGetV2GetAgentDiagnostics: () => mockAgentQuery(),
  useGetV2GetScheduleDiagnostics: () => mockScheduleQuery(),
  useGetV2GetMemoryHealth: (...args: unknown[]) => {
    mockMemoryHealthArgs(...args);
    return mockMemoryQuery();
  },
  getGetV2GetMemoryHealthQueryKey: (params?: { refresh?: boolean }) => [
    "/api/admin/memory/health",
    ...(params ? [params] : []),
  ],
  useGetV2ListRunningExecutions: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  useGetV2ListOrphanedExecutions: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  useGetV2ListFailedExecutions: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  useGetV2ListLongRunningExecutions: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  useGetV2ListStuckQueuedExecutions: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  useGetV2ListInvalidExecutions: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  usePostV2StopSingleExecution: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2StopMultipleExecutions: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2StopAllLongRunningExecutions: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2CleanupOrphanedExecutions: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2CleanupAllOrphanedExecutions: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2CleanupAllStuckQueuedExecutions: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2RequeueStuckExecution: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  usePostV2RequeueAllStuckQueuedExecutions: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
  useGetV2ListAllUserSchedules: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  useGetV2ListOrphanedSchedules: () => ({
    data: undefined,
    isLoading: false,
    error: null,
    refetch: vi.fn(),
  }),
  usePostV2CleanupOrphanedSchedules: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
}));

afterEach(() => {
  cleanup();
  mockExecQuery.mockReset();
  mockAgentQuery.mockReset();
  mockScheduleQuery.mockReset();
  mockMemoryQuery.mockReset();
  mockMemoryHealthArgs.mockReset();
});

const executionData = {
  running_executions: 10,
  queued_executions_db: 5,
  queued_executions_rabbitmq: 3,
  cancel_queue_depth: 0,
  orphaned_running: 2,
  orphaned_queued: 1,
  failed_count_1h: 5,
  failed_count_24h: 20,
  failure_rate_24h: 0.83,
  stuck_running_24h: 3,
  stuck_running_1h: 5,
  oldest_running_hours: 26.5,
  stuck_queued_1h: 2,
  queued_never_started: 1,
  invalid_queued_with_start: 1,
  invalid_running_without_start: 1,
  completed_1h: 50,
  completed_24h: 1200,
  throughput_per_hour: 50.0,
  timestamp: "2026-04-17T00:00:00Z",
};

const agentData = {
  agents_with_active_executions: 7,
  timestamp: "2026-04-17T00:00:00Z",
};

const scheduleData = {
  total_schedules: 15,
  user_schedules: 10,
  system_schedules: 5,
  orphaned_deleted_graph: 2,
  orphaned_no_library_access: 1,
  orphaned_invalid_credentials: 0,
  orphaned_validation_failed: 0,
  total_orphaned: 3,
  schedules_next_hour: 4,
  schedules_next_24h: 8,
  total_runs_next_hour: 12,
  total_runs_next_24h: 48,
  timestamp: "2026-04-17T00:00:00Z",
};

const healthyMemory = {
  healthy: true,
  checks: [
    { name: "Memory database", ok: true },
    { name: "Embeddings (search and saving)", ok: true },
    { name: "Fact extraction", ok: true },
  ],
};

const brokenMemory = {
  healthy: false,
  checks: [
    { name: "Memory database", ok: true },
    {
      name: "Embeddings (search and saving)",
      ok: false,
      message: "Memory is not set up: there is no API key for embeddings.",
    },
    { name: "Fact extraction", ok: true },
  ],
};

describe("DiagnosticsContent", () => {
  it("shows loading state", () => {
    renderContent({
      exec: queryResult({ isLoading: true }),
      agent: queryResult({ isLoading: true }),
      schedule: queryResult({ isLoading: true }),
    });
    expect(screen.getByText("Loading diagnostics...")).toBeDefined();
  });

  it("shows error state with retry", () => {
    renderContent({
      exec: queryResult({
        isError: true,
        error: { status: 500, message: "Server error" },
      }),
      agent: queryResult(),
      schedule: queryResult(),
    });
    expect(screen.getByText("Try Again")).toBeDefined();
  });

  it("renders system diagnostics heading with data", () => {
    renderContent();
    expect(screen.getByText("System Diagnostics")).toBeDefined();
    expect(screen.getByText("Refresh")).toBeDefined();
  });

  it("renders execution queue status cards", () => {
    renderContent();
    expect(screen.getByText("Execution Queue Status")).toBeDefined();
    expect(screen.getByText("Running Executions")).toBeDefined();
    expect(screen.getByText("Queued in Database")).toBeDefined();
    expect(screen.getByText("Queued in RabbitMQ")).toBeDefined();
  });

  it("renders throughput metrics", () => {
    renderContent();
    expect(screen.getByText("System Throughput")).toBeDefined();
    expect(screen.getByText("Completed (24h)")).toBeDefined();
    expect(screen.getByText("Throughput Rate")).toBeDefined();
    expect(screen.getByText("50.0")).toBeDefined();
  });

  it("renders schedule summary card", () => {
    renderContent();
    expect(screen.getByText("User Schedules")).toBeDefined();
    expect(screen.getByText("Upcoming Runs (1h)")).toBeDefined();
    expect(screen.getByText("Upcoming Runs (24h)")).toBeDefined();
  });

  it("renders alert cards for critical issues", () => {
    renderContent();
    expect(screen.getByText("Orphaned Executions")).toBeDefined();
    expect(screen.getByText("Failed Executions (24h)")).toBeDefined();
    expect(screen.getByText("Long-Running Executions")).toBeDefined();
    expect(screen.getByText("Orphaned Schedules")).toBeDefined();
    expect(screen.getByText("Invalid States (Data Corruption)")).toBeDefined();
  });

  it("hides alert cards when counts are zero", () => {
    renderContent({
      exec: loaded({
        ...executionData,
        orphaned_running: 0,
        orphaned_queued: 0,
        failed_count_24h: 0,
        stuck_running_24h: 0,
        invalid_queued_with_start: 0,
        invalid_running_without_start: 0,
      }),
      schedule: loaded({ ...scheduleData, total_orphaned: 0 }),
    });
    expect(screen.queryByText("Orphaned Executions")).toBeNull();
    expect(screen.queryByText("Failed Executions (24h)")).toBeNull();
    expect(screen.queryByText("Long-Running Executions")).toBeNull();
    expect(screen.queryByText("Orphaned Schedules")).toBeNull();
    expect(screen.queryByText("Invalid States (Data Corruption)")).toBeNull();
  });

  it("renders diagnostic information section", () => {
    renderContent();
    expect(screen.getByText("Diagnostic Information")).toBeDefined();
    expect(screen.getByText("Throughput Metrics:")).toBeDefined();
    expect(screen.getByText("Queue Health:")).toBeDefined();
  });

  it("shows no data message when execution data is null", () => {
    renderContent({
      exec: queryResult(),
      agent: queryResult(),
      schedule: queryResult(),
    });
    const noDataMessages = screen.getAllByText("No data available");
    expect(noDataMessages.length).toBeGreaterThanOrEqual(1);
  });

  it("shows RabbitMQ error state when depth is -1", () => {
    renderContent({
      exec: loaded({ ...executionData, queued_executions_rabbitmq: -1 }),
    });
    const errorTexts = screen.getAllByText("Error");
    expect(errorTexts.length).toBeGreaterThanOrEqual(1);
  });

  it("renders completed 24h and 1h values", () => {
    renderContent();
    expect(screen.getByText("1200")).toBeDefined();
    expect(screen.getByText("50 in last hour")).toBeDefined();
  });

  it("renders schedule metric values", () => {
    renderContent();
    expect(screen.getByText("12")).toBeDefined();
    expect(screen.getByText("48")).toBeDefined();
  });

  it("renders oldest running hours in alert card", () => {
    renderContent();
    expect(screen.getByText(/oldest:.*26h/)).toBeDefined();
  });

  it("renders cancel queue depth error when -1", () => {
    renderContent({
      exec: loaded({ ...executionData, cancel_queue_depth: -1 }),
    });
    const errorTexts = screen.getAllByText("Error");
    expect(errorTexts.length).toBeGreaterThanOrEqual(1);
  });

  it("renders stuck queued count in queue status card", () => {
    renderContent();
    expect(screen.getByText(/2 stuck/)).toBeDefined();
  });

  it("renders schedule orphaned count in card", () => {
    renderContent();
    expect(screen.getByText(/3 orphaned/)).toBeDefined();
  });

  it.each([
    ["orphaned", "Orphaned Executions"],
    ["failed", "Failed Executions (24h)"],
    ["long-running", "Long-Running Executions"],
    ["orphaned schedules", "Orphaned Schedules"],
    ["invalid states", "Invalid States (Data Corruption)"],
  ])("clicking %s alert card does not crash", (_, cardTitle) => {
    renderContent();
    fireEvent.click(screen.getByText(cardTitle));
  });

  it("renders orphan detail text in schedule alert", () => {
    renderContent();
    expect(screen.getByText(/2 deleted graph/)).toBeDefined();
    expect(screen.getByText(/1 no access/)).toBeDefined();
  });

  it("renders failure rate in failed alert card", () => {
    renderContent();
    expect(screen.getByText(/0.8\/hr rate/)).toBeDefined();
  });

  it("renders click to view text on alert cards", () => {
    renderContent();
    const clickTexts = screen.getAllByText(/Click to view/);
    expect(clickTexts.length).toBeGreaterThanOrEqual(3);
  });

  it("renders schedule next hour count", () => {
    renderContent();
    expect(screen.getByText(/from 4 schedules/)).toBeDefined();
  });

  it("shows error state when only the agent query errors (coalesces error)", () => {
    renderContent({
      exec: queryResult(),
      agent: queryResult({
        isError: true,
        error: { status: 500, message: "agent boom" },
      }),
      schedule: queryResult(),
    });
    expect(screen.getByText("Try Again")).toBeDefined();
  });

  it("shows error state when only the schedule query errors (coalesces error)", () => {
    renderContent({
      exec: queryResult(),
      agent: queryResult(),
      schedule: queryResult({
        isError: true,
        error: { status: 503, message: "schedule boom" },
      }),
    });
    expect(screen.getByText("Try Again")).toBeDefined();
  });

  it("shows memory as healthy when every check passes", () => {
    renderContent();
    expect(screen.getByText("Memory: healthy")).toBeDefined();
    expect(screen.getByText(/fact extraction all answered/)).toBeDefined();
  });

  it("names what is wrong when memory is not working", () => {
    renderContent({ memory: loaded(brokenMemory) });
    expect(screen.getByText("Memory: not working")).toBeDefined();
    expect(screen.getByText("Memory: not working").className).toContain(
      "text-error-foreground",
    );
    expect(screen.getByText(/no API key for embeddings/)).toBeDefined();
    expect(screen.queryByText(/Memory database:/)).toBeNull();
  });

  it("says so when the memory check itself fails, and keeps the page", () => {
    renderContent({ memory: queryResult({ isError: true }) });
    expect(screen.getByText("Memory: could not be checked")).toBeDefined();
    expect(
      screen.getByText("Memory: could not be checked").className,
    ).toContain("text-warning-foreground");
    expect(screen.getByText("System Diagnostics")).toBeDefined();
  });

  it("shows a checking state while memory is being checked", () => {
    renderContent({ memory: queryResult({ isLoading: true }) });
    expect(screen.getByText("Checking memory...")).toBeDefined();
  });

  it("loads memory from the probe cache, then Refresh asks again", () => {
    const refetchMemory = vi.fn();
    renderContent({
      memory: loaded(healthyMemory, { refetch: refetchMemory }),
    });
    expect(mockMemoryHealthArgs).toHaveBeenCalledWith(
      undefined,
      expect.anything(),
    );
    fireEvent.click(screen.getByText("Refresh"));
    expect(mockMemoryHealthArgs).toHaveBeenCalledWith(
      { refresh: true },
      expect.anything(),
    );
  });

  it("asks memory again when Refresh follows a remount", () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const invalidate = vi.spyOn(client, "invalidateQueries");
    mockExecQuery.mockReturnValue(loaded(executionData));
    mockAgentQuery.mockReturnValue(loaded(agentData));
    mockScheduleQuery.mockReturnValue(loaded(scheduleData));
    mockMemoryQuery.mockReturnValue(loaded(healthyMemory));
    render(<DiagnosticsContent />, { queryClient: client });
    fireEvent.click(screen.getByText("Refresh"));
    expect(invalidate).toHaveBeenCalledWith({
      queryKey: ["/api/admin/memory/health", { refresh: true }],
    });
    cleanup();
    invalidate.mockClear();
    render(<DiagnosticsContent />, { queryClient: client });
    fireEvent.click(screen.getByText("Refresh"));
    expect(invalidate).toHaveBeenCalledWith({
      queryKey: ["/api/admin/memory/health", { refresh: true }],
    });
    invalidate.mockRestore();
  });

  it("clicking Refresh button calls all refetch functions", () => {
    const refetchExec = vi.fn();
    const refetchAgent = vi.fn();
    const refetchSchedule = vi.fn();
    renderContent({
      exec: loaded(executionData, { refetch: refetchExec }),
      agent: loaded(agentData, { refetch: refetchAgent }),
      schedule: loaded(scheduleData, { refetch: refetchSchedule }),
    });
    fireEvent.click(screen.getByText("Refresh"));
    expect(refetchExec).toHaveBeenCalled();
    expect(refetchAgent).toHaveBeenCalled();
    expect(refetchSchedule).toHaveBeenCalled();
  });
});

function renderContent({
  exec = loaded(executionData),
  agent = loaded(agentData),
  schedule = loaded(scheduleData),
  memory = loaded(healthyMemory),
} = {}) {
  mockExecQuery.mockReturnValue(exec);
  mockAgentQuery.mockReturnValue(agent);
  mockScheduleQuery.mockReturnValue(schedule);
  mockMemoryQuery.mockReturnValue(memory);
  return render(<DiagnosticsContent />);
}

function loaded(data: object, overrides = {}) {
  return queryResult({ data: { data }, ...overrides });
}

function queryResult(overrides = {}) {
  return {
    data: undefined,
    isLoading: false,
    isError: false,
    error: null,
    refetch: vi.fn(),
    ...overrides,
  };
}
