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
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it } from "vitest";
import { DiagnosticsContent } from "../components/DiagnosticsContent";

const healthy = {
  healthy: true,
  checks: [{ name: "Memory database", ok: true, message: null }],
};
const broken = {
  healthy: false,
  checks: [{ name: "Memory database", ok: false, message: "No answer." }],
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

  it.each([
    ["the last answer", () => HttpResponse.json(healthy), "Memory: healthy"],
    [
      "a failed check",
      () => new HttpResponse(null, { status: 500 }),
      "Memory: could not be checked",
    ],
  ])(
    "says a new check is running, and keeps %s until it answers",
    async (_, secondAnswer, shown) => {
      const answers = [() => HttpResponse.json(healthy), secondAnswer];
      let answerThird = () => {};
      const thirdAnswered = new Promise<void>((resolve) => {
        answerThird = resolve;
      });
      server.use(
        http.get("/api/proxy/api/admin/memory/health", async () => {
          const answer = answers.shift();
          if (answer) return answer();
          await thirdAnswered;
          return HttpResponse.json(broken);
        }),
      );
      const queryClient = newQueryClient();
      render(<DiagnosticsContent />, { queryClient });
      await screen.findByText("Memory: healthy");
      expect(screen.queryByText("Checking again...")).toBeNull();
      fireEvent.click(screen.getByText("Refresh"));
      await waitFor(() => expect(answers).toHaveLength(0));
      await screen.findByText(shown);
      await waitFor(() =>
        expect(screen.queryByText("Checking again...")).toBeNull(),
      );

      fireEvent.click(screen.getByText("Refresh"));

      await screen.findByText("Checking again...");
      expect(screen.getByText(shown)).toBeDefined();
      answerThird();
      await screen.findByText("Memory: not working");
      expect(screen.queryByText("Checking again...")).toBeNull();
    },
  );

  it("keeps saying the first check failed while it checks again", async () => {
    let answerSecond = () => {};
    const secondAnswered = new Promise<void>((resolve) => {
      answerSecond = resolve;
    });
    let asked = 0;
    server.use(
      http.get("/api/proxy/api/admin/memory/health", async () => {
        asked += 1;
        if (asked === 1) return new HttpResponse(null, { status: 500 });
        await secondAnswered;
        return HttpResponse.json(healthy);
      }),
    );
    render(<DiagnosticsContent />, { queryClient: newQueryClient() });
    await screen.findByText("Memory: could not be checked");

    fireEvent.click(screen.getByText("Refresh"));

    await screen.findByText("Checking again...");
    expect(screen.getByText("Memory: could not be checked")).toBeDefined();
    answerSecond();
    await screen.findByText("Memory: healthy");
  });
});

function newQueryClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } });
}
