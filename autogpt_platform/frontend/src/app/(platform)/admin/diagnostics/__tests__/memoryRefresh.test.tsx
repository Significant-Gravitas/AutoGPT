import {
  getGetV2GetAgentDiagnosticsMockHandler,
  getGetV2GetExecutionDiagnosticsMockHandler,
  getGetV2GetMemoryHealthMockHandler,
  getGetV2GetScheduleDiagnosticsMockHandler,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { beforeEach, describe, expect, it } from "vitest";
import { DiagnosticsContent } from "../components/DiagnosticsContent";

const healthy = {
  healthy: true,
  checks: [{ name: "Memory database", ok: true, message: null }],
};
const CACHED = null;
const RECHECK = "true";

let loads: (string | null)[] = [];

beforeEach(() => {
  loads = [];
  server.use(
    getGetV2GetExecutionDiagnosticsMockHandler(),
    getGetV2GetAgentDiagnosticsMockHandler(),
    getGetV2GetScheduleDiagnosticsMockHandler(),
    getGetV2GetMemoryHealthMockHandler(({ request }) => {
      loads.push(new URL(request.url).searchParams.get("refresh"));
      return healthy;
    }),
  );
});

describe("memory checks on the diagnostics page", () => {
  it("pays for a new check on each press of Refresh, and on no other load", async () => {
    const queryClient = newQueryClient();
    render(<DiagnosticsContent />, { queryClient });
    await screen.findByText("Memory: healthy");
    expect(loads).toEqual([CACHED]);

    fireEvent.click(screen.getByText("Refresh"));
    await waitFor(() => expect(loads).toEqual([CACHED, RECHECK]));
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    await queryClient.invalidateQueries();
    expect(loads).toEqual([CACHED, RECHECK, CACHED]);

    cleanup();
    render(<DiagnosticsContent />, { queryClient });
    await waitFor(() => expect(loads).toHaveLength(4));
    expect(loads[3]).toBe(CACHED);
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    fireEvent.click(screen.getByText("Refresh"));
    await waitFor(() => expect(loads).toHaveLength(5));
    expect(loads[4]).toBe(RECHECK);
  });

  it("checks again when Refresh is pressed during the first load", async () => {
    let answerFirst = () => {};
    const firstAnswered = new Promise<void>((resolve) => {
      answerFirst = resolve;
    });
    server.use(
      getGetV2GetMemoryHealthMockHandler(async ({ request }) => {
        loads.push(new URL(request.url).searchParams.get("refresh"));
        if (loads.length === 1) await firstAnswered;
        return healthy;
      }),
    );
    render(<DiagnosticsContent />, { queryClient: newQueryClient() });
    const refresh = await screen.findByText("Refresh");
    await waitFor(() => expect(loads).toEqual([CACHED]));

    fireEvent.click(refresh);

    await screen.findByText("Memory: healthy");
    expect(loads).toEqual([CACHED, RECHECK]);
    answerFirst();
  });
});

function newQueryClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } });
}
