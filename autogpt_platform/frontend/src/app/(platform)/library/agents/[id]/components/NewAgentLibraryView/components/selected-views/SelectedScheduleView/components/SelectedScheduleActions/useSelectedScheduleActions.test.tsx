import { getPostV1ExecuteGraphAgentMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV1ListExecutionSchedulesForAGraphQueryKey } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { getDeleteV1DeleteExecutionScheduleMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import * as invalidateSchedules from "@/services/schedules/invalidate-schedules";
import { act, renderHook, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { afterEach, describe, expect, onTestFinished, test, vi } from "vitest";
import { useSelectedScheduleActions } from "./useSelectedScheduleActions";

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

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

const agent = {
  id: "lib-1",
  graph_id: "graph-xyz",
  graph_version: 1,
  name: "My agent",
} as unknown as LibraryAgent;

const schedule = {
  id: "sched-1",
  graph_id: "graph-xyz",
  graph_version: 1,
  input_data: { topic: "news" },
  input_credentials: {},
} as unknown as GraphExecutionJobInfo;

afterEach(() => {
  toastMock.mockClear();
  server.resetHandlers();
});

describe("useSelectedScheduleActions", () => {
  test("handleDelete refreshes every schedule list, then hands on the deleted schedule's ID", async () => {
    server.use(getDeleteV1DeleteExecutionScheduleMockHandler());
    const invalidateSpy = vi.spyOn(
      invalidateSchedules,
      "invalidateAllScheduleQueries",
    );
    const refetchSpy = vi.spyOn(QueryClient.prototype, "refetchQueries");
    onTestFinished(() => {
      invalidateSpy.mockRestore();
      refetchSpy.mockRestore();
    });
    const onDeleted = vi.fn();

    const { result } = renderHook(
      () =>
        useSelectedScheduleActions({
          agent,
          scheduleId: "sched-1",
          onDeleted,
        }),
      { wrapper },
    );

    act(() => {
      result.current.handleDelete();
    });

    await waitFor(() => expect(onDeleted).toHaveBeenCalledWith("sched-1"));
    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Schedule deleted" }),
    );
    // The workflow's own list, cached in its organization and team, is read
    // again before the selection moves on.
    expect(refetchSpy).toHaveBeenCalledWith({
      queryKey: getTeamScopedQueryKey(
        getGetV1ListExecutionSchedulesForAGraphQueryKey("graph-xyz"),
        null,
        null,
      ),
    });
    expect(invalidateSpy).toHaveBeenCalledWith(expect.anything());
  });

  test("openInBuilderHref opens the workflow's active version in the builder", () => {
    const { result } = renderHook(
      () =>
        useSelectedScheduleActions({
          agent,
          scheduleId: "sched-1",
        }),
      { wrapper },
    );
    expect(result.current.openInBuilderHref).toBe(
      "/build?flowID=graph-xyz&organizationId=__personal__&teamId=__org_home__",
    );
  });

  test("handleRunNow without a loaded schedule surfaces a destructive toast", async () => {
    const { result } = renderHook(
      () =>
        useSelectedScheduleActions({
          agent,
          scheduleId: "sched-1",
        }),
      { wrapper },
    );

    await act(async () => {
      await result.current.handleRunNow();
    });

    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Schedule not loaded",
        variant: "destructive",
      }),
    );
  });

  test("handleRunNow selects the new run", async () => {
    server.use(
      getPostV1ExecuteGraphAgentMockHandler({
        id: "run-1",
        graph_id: "graph-xyz",
      } as GraphExecutionMeta),
    );
    const onSelectRun = vi.fn();

    const { result } = renderHook(
      () =>
        useSelectedScheduleActions({
          agent,
          scheduleId: "sched-1",
          schedule,
          onSelectRun,
        }),
      { wrapper },
    );

    await act(async () => {
      await result.current.handleRunNow();
    });

    await waitFor(() => {
      expect(onSelectRun).toHaveBeenCalledWith("run-1");
    });
  });
});
