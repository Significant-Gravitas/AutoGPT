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
  getPostV2LeaveWorkspaceMockHandler,
  getPostV2RecordWorkspaceUseMockHandler,
  getPostV2SelfJoinOpenWorkspaceMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import BackendAPI from "@/lib/autogpt-server-api/client";
import { getLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { TEAM_HEADER_NAME } from "@/services/org-team/header-names";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import {
  DESIGN,
  GENERAL,
  OPS,
  ORG_ID,
  openCompany,
} from "../../__tests__/fixtures";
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

async function confirmLeave() {
  await userEvent.click(await screen.findByRole("tab", { name: "Members" }));
  await userEvent.click(
    await screen.findByRole("button", { name: "Leave team" }),
  );
  const dialog = await screen.findByRole("dialog");
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Leave team" }),
  );
}

describe("A member's team place", () => {
  it("opens on Chats, and only its chat, file, workflow and run requests name the team", async () => {
    openTeam(DESIGN);

    render(<TeamPlacePage />);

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

  it("offers to copy one of its workflows into the team first", async () => {
    openTeam(DESIGN);
    syncMemberTeams(ORG_ID, [GENERAL, DESIGN]);

    render(<TeamPlacePage />);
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

  it("says everyone is in General and offers no Leave there", async () => {
    openTeam(GENERAL);
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        {
          id: "tm-1",
          user_id: ME,
          email: "me@acme.test",
          name: "Me Myself",
          is_admin: false,
          is_billing_manager: false,
          joined_at: new Date("2026-01-01T00:00:00Z"),
        },
      ]),
    );

    render(<TeamPlacePage />);
    await userEvent.click(await screen.findByRole("tab", { name: "Members" }));

    expect(
      await screen.findByText(/^Everyone at Acme is in General/),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Leave team" })).toBeNull();
  });

  it("offers Leave on a team other than General", async () => {
    openTeam(DESIGN);
    server.use(getGetV2ListWorkspaceMembersMockHandler([]));

    render(<TeamPlacePage />);
    await userEvent.click(await screen.findByRole("tab", { name: "Members" }));

    expect(
      await screen.findByRole("button", { name: "Leave team" }),
    ).toBeDefined();
  });

  it("leaving drops the team from their teams, reads it again and goes to All teams", async () => {
    let left = false;
    openTeam(() => ({ ...DESIGN, is_member: !left }));
    syncMemberTeams(ORG_ID, [GENERAL, DESIGN]);
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([]),
      getPostV2LeaveWorkspaceMockHandler(() => {
        left = true;
      }),
      getGetV2ListWorkspacesMockHandler(() => [
        GENERAL,
        { ...DESIGN, is_member: !left },
      ]),
    );

    render(<TeamPlacePage />);
    await confirmLeave();

    await waitFor(() => expect(route.push).toHaveBeenCalledWith("/teams"));
    expect(useOrgTeamStore.getState().teams.map((each) => each.id)).toEqual([
      GENERAL.id,
    ]);
    expect(await screen.findByText("You're not in Design")).toBeDefined();
  });

  it("goes to All teams after leaving, the team read again, when the team list can't be read", async () => {
    let left = false;
    openTeam(() => ({ ...DESIGN, is_member: !left }));
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([]),
      getPostV2LeaveWorkspaceMockHandler(() => {
        left = true;
      }),
    );
    teamListUnreadable();

    render(<TeamPlacePage />);
    await confirmLeave();

    await waitFor(() => expect(route.push).toHaveBeenCalledWith("/teams"));
    expect(await screen.findByText("You're not in Design")).toBeDefined();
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

    render(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );

    expect(await screen.findByText("Running")).toBeDefined();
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

    render(<TeamPlacePage />);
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

    render(<TeamPlacePage />, { queryClient: retryingQueryClient() });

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

    render(<TeamPlacePage />);
    expect(await screen.findByText("You're not in Ops")).toBeDefined();
    expect(usesRecorded()).toHaveLength(0);
    expect(
      recorded.seen.filter(
        (each) =>
          each.path.startsWith("/api/proxy/api/chat") ||
          each.path.startsWith("/api/proxy/api/library"),
      ),
    ).toHaveLength(0);

    await userEvent.click(screen.getByRole("button", { name: "Join team" }));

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

    render(<TeamPlacePage />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Join team" }),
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

    render(<TeamPlacePage />, { queryClient: retryingQueryClient() });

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

    expect(() => render(<TeamPlacePage />)).toThrow("NEXT_NOT_FOUND");
    expect(recorded.seen).toHaveLength(0);
  });

  it("is not found in somebody else's personal organization", () => {
    openCompany(true);
    useOrgTeamStore.setState({ personalOrgID: "org-own" });
    openTeam(DESIGN);

    expect(() => render(<TeamPlacePage />)).toThrow("NEXT_NOT_FOUND");
    expect(recorded.seen).toHaveLength(0);
  });
});
