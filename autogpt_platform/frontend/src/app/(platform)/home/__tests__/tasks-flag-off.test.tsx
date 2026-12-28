import { delay, http, HttpResponse } from "msw";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { EmptySession } from "@/app/(platform)/copilot/components/EmptySession/EmptySession";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { getGetHomeFeedMockHandler200 } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { trialWeekFeed } from "../components/HomeTasksFeed/__fixtures__/feedReceipt";
import { trialFirstTaskWaitingFeed } from "../components/HomeTasksFeed/__fixtures__/feedReceiptStates";
import { homeFeed } from "../components/HomeTasksFeed/__fixtures__/feeds";
import { makeDashboard } from "./heldItems";

const { capture } = vi.hoisted(() => ({ capture: vi.fn() }));
vi.mock("posthog-js", () => ({ default: { capture } }));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: true }),
}));

// Every flag answered: tasks off (or on), the rest null (their defaults),
// after `wait` ms.
function serveTasksOff(tasks = false, wait = 0) {
  const flags: Record<string, unknown> = Object.fromEntries(
    Object.values(Flag).map((flag) => [flag, null]),
  );
  flags[Flag.EXPERT_TASKS] = tasks;
  server.use(
    getGetFeatureFlagsMockHandler(async () => {
      await delay(wait);
      return { flags, configured: true };
    }),
  );
}

const requestedPaths: string[] = [];
function recordPath({ request }: { request: Request }) {
  requestedPaths.push(new URL(request.url).pathname);
}

beforeEach(() => {
  capture.mockReset();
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
        createTeamId={null}
        onCreateTeamChange={() => {}}
        isTeamContextReady
        canSelectCreateTeam={false}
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
  expect(
    capture.mock.calls.filter(([event]) =>
      String(event).startsWith("home_task_card_"),
    ),
  ).toEqual([]);
});

test.each([
  ["a week with work", trialWeekFeed],
  ["a first task waiting on the person", trialFirstTaskWaitingFeed],
])(
  "with tasks off, a trial's last day keeps today's Home, with no receipt (%s)",
  async (_, feed) => {
    // The feed would lead with the receipt, were it ever asked for.
    server.use(getGetHomeFeedMockHandler200(feed));
    const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
    render(
      <Wrapper>
        <EmptySession
          createTeamId={null}
          onCreateTeamChange={() => {}}
          isTeamContextReady
          canSelectCreateTeam={false}
          isCreatingSession={false}
          onCreateSession={() => {}}
          onSend={() => {}}
        />
      </Wrapper>,
    );

    expect(
      await screen.findByRole("heading", { name: "Your recap" }),
    ).toBeDefined();
    expect(screen.queryByText(/Your trial ends/)).toBeNull();
    expect(screen.queryByText("Keep my team")).toBeNull();
    expect(screen.queryByText(/needs you before a task can finish/)).toBeNull();
    expect(screen.queryByText(/always-on task/)).toBeNull();
    expect(
      requestedPaths.filter((path) => path.startsWith("/api/proxy/api/tasks")),
    ).toEqual([]);
  },
);

test("with tasks off, Home draws today's Home before the flag answers", async () => {
  let answerFlags = () => {};
  const flagsAnswered = new Promise<void>((resolve) => {
    answerFlags = resolve;
  });
  const flags: Record<string, unknown> = Object.fromEntries(
    Object.values(Flag).map((flag) => [flag, null]),
  );
  flags[Flag.EXPERT_TASKS] = false;
  let flagsServed = false;
  server.use(
    getGetFeatureFlagsMockHandler(async () => {
      await flagsAnswered;
      flagsServed = true;
      return { flags, configured: true };
    }),
  );
  const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
  try {
    render(
      <Wrapper>
        <EmptySession
          createTeamId={null}
          onCreateTeamChange={() => {}}
          isTeamContextReady
          canSelectCreateTeam={false}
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
    expect(screen.queryByRole("region", { name: "Your tasks" })).toBeNull();
  } finally {
    answerFlags();
  }
  await waitFor(() => expect(flagsServed).toBe(true));
  // A tasks Home mounted by the answer would ask for its feed within this.
  await expect(
    waitFor(() => expect(tasksRequests()).not.toEqual([]), { timeout: 1000 }),
  ).rejects.toThrow();
  expect(screen.getByRole("heading", { name: "Your recap" })).toBeDefined();
});

test("with tasks on, a Home view is counted once when today's Home showed first", async () => {
  serveTasksOff(true, 600);
  server.use(getGetHomeFeedMockHandler200(homeFeed()));
  const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
  render(
    <Wrapper>
      <EmptySession
        createTeamId={null}
        onCreateTeamChange={() => {}}
        isTeamContextReady
        canSelectCreateTeam={false}
        isCreatingSession={false}
        onCreateSession={() => {}}
        onSend={() => {}}
      />
    </Wrapper>,
  );

  expect(
    await screen.findByRole("heading", { name: "Your recap" }),
  ).toBeDefined();
  await waitFor(() => expect(homeViews()).toBe(1));
  expect(
    await screen.findByRole("region", { name: "Your tasks" }),
  ).toBeDefined();
  await waitFor(() =>
    expect(requestedPaths).toContain("/api/proxy/api/tasks/home"),
  );
  // The feed's own count would land once its answer renders.
  await expect(
    waitFor(() => expect(homeViews()).toBeGreaterThan(1), { timeout: 1000 }),
  ).rejects.toThrow();
});

function tasksRequests() {
  return requestedPaths.filter((path) =>
    path.startsWith("/api/proxy/api/tasks"),
  );
}

function homeViews() {
  return capture.mock.calls.filter(([event]) => event === "home_viewed").length;
}

test("with tasks on, the tasks Home takes today's Home's place once the flag answers", async () => {
  serveTasksOff(true, 300);
  server.use(getGetHomeFeedMockHandler200(homeFeed()));
  const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
  render(
    <Wrapper>
      <EmptySession
        createTeamId={null}
        onCreateTeamChange={() => {}}
        isTeamContextReady
        canSelectCreateTeam={false}
        isCreatingSession={false}
        onCreateSession={() => {}}
        onSend={() => {}}
      />
    </Wrapper>,
  );

  expect(
    await screen.findByRole("region", { name: "Your tasks" }),
  ).toBeDefined();
  expect(screen.queryByRole("heading", { name: "Your recap" })).toBeNull();
});
