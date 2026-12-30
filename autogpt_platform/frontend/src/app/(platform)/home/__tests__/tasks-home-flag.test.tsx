import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { getGetBrainDumpSuggestedTasksMockHandler200 } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { EmptySession } from "@/app/(platform)/copilot/components/EmptySession/EmptySession";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { makeDashboard } from "./heldItems";
import {
  homeFeed,
  idea,
  max,
  member,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { serveFeeds } from "./taskFeed";

const flags = vi.hoisted(() => ({ tasks: false }));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: true }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === actual.Flag.EXPERT_TASKS ? flags.tasks : false,
    useFlagStatus: (flag: string) => ({
      enabled: flag === actual.Flag.EXPERT_TASKS ? flags.tasks : false,
      ready: true,
      answered: true,
    }),
  };
});

function renderHome() {
  const onStartTask = vi.fn(async (_message: string) => "chat-new");
  const Wrapper = withNuqsTestingAdapter({ searchParams: "", hasMemory: true });
  const view = render(
    <Wrapper>
      <EmptySession
        createTeamId={null}
        onCreateTeamChange={() => {}}
        isTeamContextReady
        canSelectCreateTeam={false}
        isCreatingSession={false}
        onCreateSession={() => {}}
        onSend={vi.fn()}
        onStartTask={onStartTask}
      />
    </Wrapper>,
  );
  return { ...view, onStartTask };
}

function recordRequests() {
  const paths: string[] = [];
  function record({ request }: { request: Request }) {
    paths.push(new URL(request.url).pathname);
  }
  server.events.on("request:start", record);
  return {
    paths,
    stop: () => server.events.removeListener("request:start", record),
  };
}

beforeEach(() => {
  server.use(
    getListExpertIdentitiesMockHandler([]),
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
  );
});

afterEach(() => {
  flags.tasks = false;
});

describe("Home with tasks off", () => {
  test("is today's Home: the recap, and no tasks request", async () => {
    const requests = recordRequests();
    try {
      renderHome();

      expect(
        await screen.findByRole("heading", { name: "Your recap" }),
      ).toBeDefined();
      expect(screen.getByRole("heading", { name: "Now & next" })).toBeDefined();
      expect(screen.queryByRole("region", { name: "Your tasks" })).toBeNull();
      await waitFor(() =>
        expect(requests.paths).toContain("/api/proxy/api/home"),
      );
      expect(
        requests.paths.filter((path) => path.includes("/api/tasks")),
      ).toEqual([]);
    } finally {
      requests.stop();
    }
  });
});

describe("Home with tasks on", () => {
  test("keeps the message box and shows the tasks in place of the recap", async () => {
    flags.tasks = true;
    serveFeeds(homeFeed());
    renderHome();

    expect(
      await screen.findByRole("region", { name: "Your tasks" }),
    ).toBeDefined();
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
    expect(screen.getByPlaceholderText(/What's your role/)).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Your recap" })).toBeNull();
    expect(screen.queryByRole("heading", { name: "Now & next" })).toBeNull();
  });

  test("Message Max closes Max's sheet and puts the cursor in the message box, addressed to Max", async () => {
    flags.tasks = true;
    server.use(
      getListExpertIdentitiesMockHandler([
        {
          id: "expert-max",
          name: "Max",
          role: "Sales",
          avatar_url: null,
        } as never,
      ]),
    );
    serveFeeds(
      homeFeed({ team: [member(max, "ready"), member(null, "ready")] }),
    );
    const user = userEvent.setup();
    renderHome();

    const team = await screen.findByRole("region", { name: "Your team" });
    await user.click(within(team).getByRole("button", { name: /^Max,/ }));
    const sheet = await screen.findByRole("dialog", { name: /Max/ });
    await user.click(
      within(sheet).getByRole("button", { name: "Message Max" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() =>
      expect(document.activeElement?.id).toBe("chat-input-empty"),
    );
    expect(
      screen.getByRole("button", { name: "Sending to Max — change recipient" }),
    ).toBeDefined();
  });

  test("a first visit starts the lead starter through the suggestions", async () => {
    flags.tasks = true;
    const berlin = idea("s-berlin", "Find 20 design agencies in Berlin", null);
    const digest = idea("s-digest", "A digest of yesterday's orders", null);
    server.use(
      getGetBrainDumpSuggestedTasksMockHandler200({
        stored: true,
        tasks: [
          { id: "s-berlin", title: berlin.title, prompt: berlin.prompt },
          { id: "s-digest", title: digest.title, prompt: digest.prompt },
        ],
      }),
    );
    serveFeeds(homeFeed({ idea: berlin, other_ideas: [digest] }));
    const user = userEvent.setup();
    const { onStartTask } = renderHome();

    expect(
      await screen.findByRole("heading", { name: "Your team is ready" }),
    ).toBeDefined();
    expect(
      screen.getByText("Two ideas from what you told Otto. Pick one to start."),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: "Suggested first tasks" }),
    ).toBeNull();
    expect(screen.getByText("Or start with")).toBeDefined();

    expect(
      screen.getByRole("heading", {
        name: "Want me to find 20 design agencies in Berlin?",
      }),
    ).toBeDefined();
    // Suggested tasks carry no plan, so the starter shows none it would
    // have to make up.
    expect(screen.queryByText(/^What .* will do$/)).toBeNull();
    await user.click(screen.getByRole("button", { name: "Yes, start" }));
    await waitFor(() =>
      expect(onStartTask).toHaveBeenCalledWith(berlin.prompt),
    );
  });
});
