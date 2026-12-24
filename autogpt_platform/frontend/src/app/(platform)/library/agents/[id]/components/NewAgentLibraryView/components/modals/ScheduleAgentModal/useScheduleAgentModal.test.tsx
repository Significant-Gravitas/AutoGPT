import { getPostV1CreateExecutionScheduleMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import * as invalidateSchedules from "@/services/schedules/invalidate-schedules";
import { act, renderHook, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { validateSchedule } from "./components/ModalScheduleSection/helpers";
import { useScheduleAgentModal } from "./useScheduleAgentModal";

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
  recommended_schedule_cron: null,
} as unknown as LibraryAgent;

beforeEach(() => {
  window.localStorage.clear();
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: true,
  });
});

afterEach(() => {
  toastMock.mockClear();
  vi.restoreAllMocks();
  server.resetHandlers();
});

describe("useScheduleAgentModal", () => {
  test.each([
    ["196-character", "w".repeat(196), `Run ${"w".repeat(196)}`],
    ["197-character", "w".repeat(197), `Run ${"w".repeat(195)}…`],
    ["500-character", "w".repeat(500), `Run ${"w".repeat(195)}…`],
    ["196-emoji", "😀".repeat(196), `Run ${"😀".repeat(196)}`],
  ])(
    "a %s workflow name gets a default schedule name the form accepts",
    (_, name, expected) => {
      const { result } = renderHook(
        () => useScheduleAgentModal({ ...agent, name }, {}, {}),
        { wrapper },
      );

      expect(result.current.scheduleName).toBe(expected);
      expect(
        validateSchedule({ scheduleName: result.current.scheduleName }),
      ).toEqual({});
    },
  );

  test("create schedule invalidates ALL schedule queries on success so unified page + briefing pill refresh", async () => {
    server.use(getPostV1CreateExecutionScheduleMockHandler());
    const invalidateSpy = vi.spyOn(
      invalidateSchedules,
      "invalidateAllScheduleQueries",
    );

    const { result } = renderHook(() => useScheduleAgentModal(agent, {}, {}), {
      wrapper,
    });

    await act(async () => {
      await result.current.handleSchedule("My schedule", "0 9 * * *");
    });

    await waitFor(() => {
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Schedule created" }),
      );
    });
    expect(invalidateSpy).toHaveBeenCalledWith(expect.anything(), "graph-xyz");
  });

  test.each([409, 503, 400])(
    "refreshes schedules after a %i response only if the create may have succeeded",
    async (status) => {
      server.use(
        http.post("/api/proxy/api/graphs/:graphId/schedules", () =>
          HttpResponse.json({ detail: "Create failed" }, { status }),
        ),
      );
      const invalidateSpy = vi.spyOn(
        invalidateSchedules,
        "invalidateAllScheduleQueries",
      );
      const { result } = renderHook(
        () => useScheduleAgentModal(agent, {}, {}),
        {
          wrapper,
        },
      );

      await act(async () => {
        await expect(
          result.current.handleSchedule("My schedule", "0 9 * * *"),
        ).rejects.toThrow();
      });

      if (status === 400) {
        expect(invalidateSpy).not.toHaveBeenCalled();
      } else {
        expect(invalidateSpy).toHaveBeenCalledExactlyOnceWith(
          expect.anything(),
          "graph-xyz",
        );
      }
    },
  );

  test("empty schedule name surfaces destructive toast and rejects without firing mutation", async () => {
    const { result } = renderHook(() => useScheduleAgentModal(agent, {}, {}), {
      wrapper,
    });

    await expect(
      result.current.handleSchedule("   ", "0 9 * * *"),
    ).rejects.toThrow("Schedule name required");
    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    );
  });
});
