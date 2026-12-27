import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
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

// The app's own retry policy, which retries a failed read three times with a
// backoff of a second and more.
let queryClient: QueryClient;

beforeEach(() => {
  queryClient = new QueryClient();
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    isLoaded: true,
  });
});

afterEach(() => {
  queryClient.clear();
  resetClientRequestFailureLog();
});

test("a workflow the person can't open is refused at once, not after retries", async () => {
  let reads = 0;
  server.use(
    http.get("*/api/library/agents/library-agent", () => {
      reads += 1;
      return HttpResponse.json(
        { detail: "Library agent #library-agent not found" },
        { status: 404 },
      );
    }),
  );

  render(
    <NuqsTestingAdapter hasMemory>
      <AgentLibraryPage />
    </NuqsTestingAdapter>,
    { queryClient },
  );

  expect(await screen.findByText("Something went wrong")).toBeDefined();
  // The page's read and the tab title's each end at their first 404. A read
  // that retried would still be fetching, waiting out its backoff.
  await waitFor(() => {
    const workflowReads = queryClient.getQueryCache().findAll({
      predicate: (query) =>
        query.queryKey[0] === "/api/library/agents/library-agent",
    });
    expect(workflowReads).toHaveLength(2);
    for (const read of workflowReads) {
      expect(read.state.status).toBe("error");
      expect(read.state.fetchFailureCount).toBe(1);
    }
  });
  expect(reads).toBe(2);
});
