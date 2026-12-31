import { server } from "@/mocks/mock-server";
import { act, renderHook, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { createElement } from "react";
import { expect, onTestFinished, test, vi } from "vitest";
import { SETUP_POLL_MS, useTeamExperts } from "./useTeamExperts";

test("asks again while an expert is set up, until teams' experts are closed", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  onTestFinished(() => void vi.useRealTimers());
  let asked = 0;
  server.use(
    http.get("*/api/orgs/org/workspaces/team/experts", () => {
      asked += 1;
      return asked > 2
        ? HttpResponse.json({ detail: "Closed" }, { status: 403 })
        : HttpResponse.json({
            experts: [{ id: "maria", setup_status: "installing" }],
            permissions: {},
          });
    }),
  );
  const client = new QueryClient();
  const { result } = renderHook(() => useTeamExperts("org", "team"), {
    wrapper: ({ children }) =>
      createElement(QueryClientProvider, { client }, children),
  });
  await waitFor(() => expect(result.current.experts).toHaveLength(1));

  await act(() => vi.advanceTimersByTimeAsync(SETUP_POLL_MS));
  await waitFor(() => expect(asked).toBe(2));
  await act(() => vi.advanceTimersByTimeAsync(SETUP_POLL_MS));
  await waitFor(() => expect(result.current.isClosed).toBe(true));

  await act(() => vi.advanceTimersByTimeAsync(3 * SETUP_POLL_MS));
  expect(asked).toBe(3);
});
