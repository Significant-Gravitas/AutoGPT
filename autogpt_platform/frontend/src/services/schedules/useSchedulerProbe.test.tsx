import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { describe, expect, test, vi } from "vitest";
import { getGetV1ListExecutionSchedulesForAUserQueryKey } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { server } from "@/mocks/mock-server";
import { renderHook, waitFor } from "@/tests/integrations/test-utils";
import { useSchedulerProbe } from "./useSchedulerProbe";

describe("useSchedulerProbe", () => {
  test("recovers from a cached success once the probe answers again", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    // A success cached before the outage: its timestamp predates the unknown
    // period, so it must not count — until the probe answers again.
    queryClient.setQueryData(
      getGetV1ListExecutionSchedulesForAUserQueryKey(),
      [],
      { updatedAt: Date.now() - 60_000 },
    );
    // Hold the fresh probe answer open, so the test pins that the cached
    // success alone cannot trigger recovery while the new answer is still
    // pending.
    let releaseProbe = () => {};
    let probeRequested = false;
    const probeAnswered = new Promise<void>((resolve) => {
      releaseProbe = () => resolve();
    });
    server.use(
      http.get("/api/proxy/api/schedules", async () => {
        probeRequested = true;
        await probeAnswered;
        return HttpResponse.json([]);
      }),
    );

    const wrapper = function ProbeWrapper({
      children,
    }: {
      children: ReactNode;
    }) {
      return (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      );
    };
    try {
      const { result, rerender } = renderHook(() => useSchedulerProbe(true), {
        wrapper,
      });

      // The probe has started but not answered. The hook only re-evaluates
      // its recovery predicate on a render, so re-render while the cached
      // pre-outage success is still the only answer: it must not count.
      await waitFor(() => expect(probeRequested).toBe(true), {
        timeout: 5_000,
      });
      rerender();
      expect(result.current.recovered).toBeNull();

      // The mount re-read answers after the schedules went unknown, so the
      // cached pre-outage success is replaced by a fresh one.
      releaseProbe();
      await waitFor(() => expect(result.current.recovered).not.toBeNull(), {
        timeout: 5_000,
      });
    } finally {
      // Never leave the held response pending: it would outlive the test.
      releaseProbe();
    }
  });

  test("re-reads with cancelRefetch: false once the probe answers", async () => {
    server.use(
      http.get("/api/proxy/api/schedules", () => HttpResponse.json([])),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const wrapper = function ProbeWrapper({
      children,
    }: {
      children: ReactNode;
    }) {
      return (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      );
    };
    const refetch = vi.fn(() => Promise.resolve());
    renderHook(() => useSchedulerProbe(true, refetch), { wrapper });
    await waitFor(
      () => expect(refetch).toHaveBeenCalledWith({ cancelRefetch: false }),
      { timeout: 5_000 },
    );
  });

  test("does not re-read while its schedules are known", async () => {
    server.use(
      http.get("/api/proxy/api/schedules", () => HttpResponse.json([])),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const wrapper = function ProbeWrapper({
      children,
    }: {
      children: ReactNode;
    }) {
      return (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      );
    };
    const refetch = vi.fn(() => Promise.resolve());
    renderHook(() => useSchedulerProbe(false, refetch), { wrapper });
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(refetch).not.toHaveBeenCalled();
  });
});
