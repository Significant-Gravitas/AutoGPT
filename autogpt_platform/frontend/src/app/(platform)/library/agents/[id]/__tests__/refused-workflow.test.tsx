import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen } from "@/tests/integrations/test-utils";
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

beforeEach(() => {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    isLoaded: true,
  });
});

afterEach(() => {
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
    // The app's own retry policy, which retries a failed read three times
    // with a backoff of a second and more.
    { queryClient: new QueryClient() },
  );

  expect(await screen.findByText("Something went wrong")).toBeDefined();
  // Past the first retry's one-second backoff: still one read for the page
  // and one for the tab's title, as a 404 isn't retried.
  await new Promise((resolve) => setTimeout(resolve, 1500));
  expect(reads).toBe(2);
});
