import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getGetV2ListSessionsMockHandler } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV1ListAllExecutionsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2GetWorkspaceDetailsMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
  getGetV2ListWorkspacesMockHandler,
  getPostV2RecordWorkspaceUseMockHandler,
  getPostV2SelfJoinOpenWorkspaceMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { EXECUTION_REFETCH_THROTTLE_MS } from "@/hooks/useExecutionEvents";
import BackendAPI from "@/lib/autogpt-server-api/client";
import { getLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { PLAIN_TITLE_ATTRIBUTE } from "@/services/analytics/page-title";
import { TEAM_HEADER_NAME } from "@/services/org-team/header-names";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import { tabTitle } from "@/tests/integrations/tab-title";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";

import {
  DESIGN,
  GENERAL,
  OPS,
  ORG_ID,
  openCompany,
} from "../../__tests__/fixtures";
import { renderPage } from "../../__tests__/render-page";
import TeamPlacePage from "../page";

const ME = "user-me";

const route = vi.hoisted(() => ({
  teamId: "team-design",
  push: vi.fn(),
}));

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: route.teamId }),
    useRouter: () => ({
      push: route.push,
      replace: vi.fn(),
      prefetch: vi.fn(),
    }),
    usePathname: () => `/teams/${route.teamId}`,
    useSearchParams: () => new URLSearchParams(),
    notFound: () => {
      throw new Error("NEXT_NOT_FOUND");
    },
  };
});

function chat(fields: Partial<SessionSummaryResponse> & { id: string }) {
  return {
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-02T10:00:00Z",
    title: null,
    chat_status: "idle",
    is_processing: false,
    source_platform: null,
    is_pinned: false,
    is_multiplayer: false,
    expert_id: null,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    ...fields,
  } satisfies SessionSummaryResponse;
}

const OWN_CHAT = chat({ id: "chat-own", title: "Plan the Q1 launch" });
const WORKFLOW = {
  ...getGetV2ListLibraryAgentsResponseMock().agents[0],
  id: "lib-design",
  name: "Banner resizer",
  organization_id: ORG_ID,
  team_id: DESIGN.id,
};

/** A run of Design's workflow. */
function run(status: string) {
  return {
    id: "run-1",
    user_id: ME,
    graph_id: WORKFLOW.graph_id,
    graph_version: 1,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    status,
    started_at: "2026-12-02T10:00:00Z",
    ended_at: status === "RUNNING" ? null : "2026-12-02T10:01:00Z",
  };
}

interface Seen {
  method: string;
  path: string;
  team: string | null;
}

/** Every request the page sends, with the team it names. */
function recordRequests() {
  const seen: Seen[] = [];
  function onStart({ request }: { request: Request }) {
    seen.push({
      method: request.method,
      path: new URL(request.url).pathname,
      team: request.headers.get(TEAM_HEADER_NAME),
    });
  }
  server.events.on("request:start", onStart);
  return {
    seen,
    stop: () => server.events.removeListener("request:start", onStart),
  };
}

function openTeam(team: TeamResponse | (() => TeamResponse)) {
  route.teamId = typeof team === "function" ? team().id : team.id;
  server.use(
    getGetV2GetWorkspaceDetailsMockHandler(
      typeof team === "function" ? () => team() : team,
    ),
  );
}

let recorded: ReturnType<typeof recordRequests>;

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  window.localStorage.clear();
  route.push.mockClear();
  openCompany();
  useAuthStore.setState({
    user: { id: ME, email: "me@acme.test", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  server.use(
    getPostV2RecordWorkspaceUseMockHandler(),
    getGetV2ListWorkspaceMembersMockHandler([]),
    getGetV2ListSessionsMockHandler({
      sessions: [OWN_CHAT],
      total: 1,
    }),
    getGetV2ListLibraryAgentsMockHandler({
      agents: [WORKFLOW],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 24,
      },
    }),
    getGetV1ListAllExecutionsMockHandler200([]),
  );
  recorded = recordRequests();
});

afterEach(() => {
  recorded.stop();
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

function usesRecorded() {
  return recorded.seen.filter(
    (each) => each.method === "POST" && each.path.endsWith("/used"),
  );
}

function teamReads(teamID: string) {
  return recorded.seen.filter(
    (each) =>
      each.method === "GET" &&
      each.path === `/api/proxy/api/orgs/${ORG_ID}/workspaces/${teamID}`,
  );
}

// Takes the wait out of the hook's retries. The hook's own retry rule decides
// how many there are; `retry: 3` applies only if that rule is removed.
function retryingQueryClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: 3, retryDelay: 0 } },
  });
}

// The team list, read again after joining or leaving, can't be read.
function teamListUnreadable() {
  server.use(
    http.get("/api/proxy/api/orgs/:orgId/workspaces", () =>
      HttpResponse.error(),
    ),
  );
}

describe("A member's team place", () => {
  it("opens on Chats, and only its chat, file, workflow and run requests name the team", async () => {
    openTeam(DESIGN);

    renderPage(<TeamPlacePage />);

    const own = await screen.findByRole("region", { name: "Only you" });
    expect(await within(own).findByText("Plan the Q1 launch")).toBeDefined();
    expect(
      screen.getByRole("tab", { name: "Chats", selected: true }),
    ).toBeDefined();

    await userEvent.click(screen.getByRole("tab", { name: "Workflows" }));
    expect(await screen.findByText("Banner resizer")).toBeDefined();

    const scoped = recorded.seen.filter((each) => each.team);
    expect(new Set(scoped.map((each) => each.team))).toEqual(
      new Set([DESIGN.id]),
    );
    expect(
      scoped.every(
        (each) =>
          each.path.startsWith("/api/proxy/api/chat/sessions") ||
          each.path === "/api/proxy/api/workspace/files" ||
          each.path === "/api/proxy/api/executions" ||
          each.path === "/api/proxy/api/library/agents",
      ),
    ).toBe(true);
    expect(scoped.map((each) => each.path)).toContain(
      "/api/proxy/api/chat/sessions",
    );
    expect(scoped.map((each) => each.path)).toContain(
      "/api/proxy/api/library/agents",
    );
    await waitFor(() => expect(usesRecorded()).toHaveLength(1));
  });

  it("names the tab after the team, and scripts read only that it is one", async () => {
    openTeam(DESIGN);
    renderPage(<TeamPlacePage />);

    await waitFor(() =>
      expect(tabTitle()).toBe("Design · Acme – AutoGPT Platform"),
    );
    expect(
      document.querySelector("title")?.getAttribute(PLAIN_TITLE_ATTRIBUTE),
    ).toBe("Team – AutoGPT Platform");
    // Scripts and Next's announcer read the same for every team, so it is said.
    expect(
      await screen.findByText("Design · Acme – AutoGPT Platform", {
        selector: "[role=status]",
      }),
    ).toBeDefined();
  });

  it("shows a workflow running in this team, whatever runs elsewhere", async () => {
    openTeam(DESIGN);
    server.use(
      http.get("/api/proxy/api/executions", ({ request }) =>
        HttpResponse.json(
          request.headers.get(TEAM_HEADER_NAME) === DESIGN.id
            ? [run("RUNNING")]
            : [],
        ),
      ),
    );

    renderPage(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );

    expect(await screen.findByText("Running")).toBeDefined();
  });

  it("follows a run of this team's workflows as it starts and finishes", async () => {
    const followed: unknown[][] = [];
    let onEvent: (run: unknown) => void = () => undefined;
    const spies = [
      vi
        .spyOn(BackendAPI.prototype, "connectWebSocket")
        .mockResolvedValue(undefined),
      vi
        .spyOn(BackendAPI.prototype, "onWebSocketConnect")
        .mockImplementation((handler) => {
          handler();
          return () => undefined;
        }),
      vi
        .spyOn(BackendAPI.prototype, "subscribeToGraphExecutions")
        .mockImplementation(async (...scope) => {
          followed.push(scope);
        }),
      vi
        .spyOn(BackendAPI.prototype, "onWebSocketMessage")
        .mockImplementation((method, handler) => {
          if (method === "graph_execution_event") {
            onEvent = handler as (run: unknown) => void;
          }
          return () => undefined;
        }),
    ];
    onTestFinished(() => spies.forEach((spy) => spy.mockRestore()));
    let runs: ReturnType<typeof run>[] = [];
    openTeam(DESIGN);
    server.use(
      getGetV2ListLibraryAgentsMockHandler({
        agents: [
          WORKFLOW,
          { ...WORKFLOW, id: "lib-ops", graph_id: "g-ops", team_id: OPS.id },
        ],
        pagination: {
          total_items: 2,
          total_pages: 1,
          current_page: 1,
          page_size: 24,
        },
      }),
      http.get("/api/proxy/api/executions", () => HttpResponse.json(runs)),
    );

    renderPage(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );
    await waitFor(() =>
      expect(followed).toEqual([[WORKFLOW.graph_id, ORG_ID, DESIGN.id]]),
    );
    expect(screen.queryByText("Running")).toBeNull();

    // The second event waits until the first one's window is over.
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    runs = [run("RUNNING")];
    act(() => onEvent(runs[0]));
    expect(await screen.findByText("Running")).toBeDefined();

    runs = [run("COMPLETED")];
    act(() => onEvent(runs[0]));
    await act(() => vi.advanceTimersByTimeAsync(EXECUTION_REFETCH_THROTTLE_MS));
    await waitFor(() => expect(screen.queryByText("Running")).toBeNull());
  });

  it("offers to copy one of its workflows into the team first", async () => {
    openTeam(DESIGN);
    syncMemberTeams(ORG_ID, [GENERAL, DESIGN]);

    renderPage(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );
    expect(getLastUsedTeam(ORG_ID)).toBeNull();
    await userEvent.click(
      await screen.findByRole("button", { name: "More actions" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Duplicate workflow" }),
    );

    expect(
      await screen.findByRole("button", { name: "Duplicate to Design" }),
    ).toBeDefined();
  });

  it("doesn't leave a run that finished while the connection was lost as running", async () => {
    const onReconnect = new Set<() => void>();
    const listen = vi
      .spyOn(BackendAPI.prototype, "onWebSocketReconnect")
      .mockImplementation((handler) => {
        onReconnect.add(handler);
        return () => onReconnect.delete(handler);
      });
    onTestFinished(() => listen.mockRestore());
    let status = "RUNNING";
    openTeam(DESIGN);
    server.use(
      http.get("/api/proxy/api/executions", ({ request }) =>
        HttpResponse.json(
          request.headers.get(TEAM_HEADER_NAME) === DESIGN.id
            ? [run(status)]
            : [],
        ),
      ),
    );

    renderPage(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );
    expect(await screen.findByText("Running")).toBeDefined();

    status = "COMPLETED";
    act(() => onReconnect.forEach((handler) => handler()));

    await waitFor(() => expect(screen.queryByText("Running")).toBeNull());
  });

  it("reads the team again when reading it fails for another reason", async () => {
    let failures = 1;
    route.teamId = DESIGN.id;
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () =>
        failures-- > 0
          ? HttpResponse.json({ detail: "Try again" }, { status: 500 })
          : HttpResponse.json(DESIGN),
      ),
    );

    renderPage(<TeamPlacePage />, { queryClient: retryingQueryClient() });

    expect(
      await screen.findByRole("tab", { name: "Chats", selected: true }),
    ).toBeDefined();
    expect(teamReads(DESIGN.id)).toHaveLength(2);
  });
});

describe("A team place for someone not in the team", () => {
  it("asks to join an open team, records nothing, and opens it once joined", async () => {
    let joined = false;
    openTeam(() => ({ ...OPS, is_member: joined }));
    server.use(
      getPostV2SelfJoinOpenWorkspaceMockHandler(() => {
        joined = true;
        return { ...OPS, is_member: true };
      }),
      getGetV2ListWorkspacesMockHandler(() => [
        GENERAL,
        DESIGN,
        { ...OPS, is_member: joined },
      ]),
    );

    renderPage(<TeamPlacePage />);
    expect(await screen.findByText("You're not in Ops")).toBeDefined();
    expect(usesRecorded()).toHaveLength(0);
    expect(
      recorded.seen.filter(
        (each) =>
          each.path.startsWith("/api/proxy/api/chat") ||
          each.path.startsWith("/api/proxy/api/library"),
      ),
    ).toHaveLength(0);

    await userEvent.click(screen.getByRole("button", { name: "Join Ops" }));

    expect(await screen.findByRole("tab", { name: "Chats" })).toBeDefined();
    await waitFor(() => expect(usesRecorded()).toHaveLength(1));
  });

  it("opens the team once joined, even when the team list can't be read again", async () => {
    let joined = false;
    openTeam(() => ({ ...OPS, is_member: joined }));
    server.use(
      getPostV2SelfJoinOpenWorkspaceMockHandler(() => {
        joined = true;
        return { ...OPS, is_member: true };
      }),
    );
    teamListUnreadable();

    renderPage(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Join Ops" }),
    );

    expect(await screen.findByRole("tab", { name: "Chats" })).toBeDefined();
  });

  it("says a team the server hides isn't available, after asking once", async () => {
    route.teamId = "team-gone";
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () =>
        HttpResponse.json({ detail: "Workspace not found" }, { status: 404 }),
      ),
    );

    renderPage(<TeamPlacePage />, { queryClient: retryingQueryClient() });

    expect(
      await screen.findByText("This team isn't available to you"),
    ).toBeDefined();
    expect(screen.getByRole("link", { name: "All teams" })).toBeDefined();
    expect(teamReads("team-gone")).toHaveLength(1);
    expect(usesRecorded()).toHaveLength(0);
  });
});

describe("A team place outside a company", () => {
  it("is not found with organizations off", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    openTeam(DESIGN);

    expect(() => renderPage(<TeamPlacePage />)).toThrow("NEXT_NOT_FOUND");
    expect(recorded.seen).toHaveLength(0);
  });

  it("is not found in somebody else's personal organization", () => {
    openCompany(true);
    useOrgTeamStore.setState({ personalOrgID: "org-own" });
    openTeam(DESIGN);

    expect(() => renderPage(<TeamPlacePage />)).toThrow("NEXT_NOT_FOUND");
    expect(recorded.seen).toHaveLength(0);
  });
});
