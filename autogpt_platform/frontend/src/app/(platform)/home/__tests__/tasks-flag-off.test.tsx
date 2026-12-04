import { http, HttpResponse } from "msw";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { EmptySession } from "@/app/(platform)/copilot/components/EmptySession/EmptySession";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { makeDashboard } from "./heldItems";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: true }),
}));

// Every flag answered: tasks off, the rest null (their defaults).
function serveTasksOff() {
  const flags: Record<string, unknown> = Object.fromEntries(
    Object.values(Flag).map((flag) => [flag, null]),
  );
  flags[Flag.EXPERT_TASKS] = false;
  server.use(getGetFeatureFlagsMockHandler({ flags, configured: true }));
}

const requestedPaths: string[] = [];
function recordPath({ request }: { request: Request }) {
  requestedPaths.push(new URL(request.url).pathname);
}

beforeEach(() => {
  requestedPaths.length = 0;
  server.events.on("request:start", recordPath);
  useAuthStore.setState({
    user: { id: "user-1" } as User,
    isUserLoading: false,
  });
  serveTasksOff();
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
  );
});

afterEach(() => {
  server.events.removeListener("request:start", recordPath);
  useAuthStore.setState(useAuthStore.getInitialState());
});

test("with tasks off, Home is today's Home and asks for no tasks", async () => {
  const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
  render(
    <Wrapper>
      <EmptySession
        isCreatingSession={false}
        onCreateSession={() => {}}
        onSend={() => {}}
      />
    </Wrapper>,
  );

  await waitFor(() =>
    expect(requestedPaths).toContain("/api/proxy/api/feature-flags"),
  );
  expect(
    await screen.findByRole("heading", { name: "Your recap" }),
  ).toBeDefined();
  expect(screen.getByRole("heading", { name: "Recent work" })).toBeDefined();
  expect(screen.getByRole("heading", { name: "Your team" })).toBeDefined();
  expect(screen.getByRole("heading", { name: "Now & next" })).toBeDefined();
  expect(
    requestedPaths.filter((path) => path.startsWith("/api/proxy/api/tasks")),
  ).toEqual([]);
});
