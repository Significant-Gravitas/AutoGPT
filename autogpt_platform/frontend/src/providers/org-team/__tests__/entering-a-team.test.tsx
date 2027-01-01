import { getGetV2ListWorkspacesQueryOptions } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { Providers } from "@/app/providers";
import { useTeamPlacesNav } from "@/components/layout/AppSidebar/components/TeamPlacesNav/useTeamPlacesNav";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";
import { AccountMenuPlaces } from "@/components/layout/Navbar/components/AccountMenu/components/AccountMenuPlaces";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useLibraryAgents } from "@/hooks/useLibraryAgents/useLibraryAgents";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEnterJoinedOrganization } from "@/services/org-team/useEnterJoinedOrganization";
import { Key, storage } from "@/services/storage/local-storage";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { type ReactNode, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Opening a team organization, with the account's flags asked for over the
// network as in production: the Playwright journeys force them on, so they
// never see an app that is still waiting for the answer.

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("@/providers/posthog/posthog-provider", () => ({
  PostHogProvider: ({ children }: { children: ReactNode }) => children,
  PostHogPageViewTracker: () => null,
  PostHogUserTracker: () => null,
}));
vi.mock("@/components/monitor/SentryUserTracker", () => ({
  SentryUserTracker: () => null,
}));
vi.mock("@/services/analytics/AdsConversionTracker", () => ({
  AdsConversionTracker: () => null,
}));
vi.mock("@/services/analytics/AttributionReporter", () => ({
  AttributionReporter: () => null,
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => {
    const { user, isUserLoading } = useAuthStore();
    return { user, isUserLoading, isLoggedIn: Boolean(user) };
  },
}));
vi.mock("next-themes", () => ({
  ThemeProvider: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("nuqs/adapters/next/app", () => ({
  NuqsAdapter: ({ children }: { children: ReactNode }) => children,
}));

// The page open, which a test moves on as the router would once a navigation
// lands.
const page = vi.hoisted(() => {
  const listeners = new Set<() => void>();
  return {
    pathname: "/library",
    asked: [] as string[],
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    goTo(pathname: string) {
      page.pathname = pathname;
      window.history.replaceState({}, "", pathname);
      listeners.forEach((listener) => listener());
    },
  };
});
vi.mock("next/navigation", async () => {
  const { useSyncExternalStore } = await import("react");
  return {
    useRouter: () => ({
      replace: (href: string) => void page.asked.push(href),
      push: vi.fn(),
      prefetch: vi.fn(),
      refresh: vi.fn(),
    }),
    usePathname: () =>
      useSyncExternalStore(page.subscribe, () => page.pathname),
    useSearchParams: () => new URLSearchParams("sort=updatedAt"),
    useParams: () => ({}),
  };
});

const PERSONAL = {
  id: "personal-1",
  name: "Sam",
  slug: "sam",
  is_personal: true,
  avatar_url: null,
  description: null,
  member_count: 1,
  created_at: "2026-01-01T00:00:00Z",
};
const TEAM = {
  ...PERSONAL,
  id: "acme",
  name: "Acme",
  slug: "acme",
  is_personal: false,
  member_count: 4,
};

const OTHER_TEAM = { ...TEAM, id: "globex", name: "Globex", slug: "globex" };

// Past the time the app gives the flag service to answer (5 s).
const LATE_MS = 6_000;
const FLAGS_TAKE_MS = 2_700;

interface Sent {
  path: string;
  org: string | null;
  team: string | null;
}

let sent: Sent[] = [];
let orgs = [PERSONAL];
let flags: { flags: Record<string, unknown>; configured: boolean };
let flagsTakeMs = 0;
let teamsTakeMs = 0;

function record({ request }: { request: Request }) {
  sent.push({
    path: new URL(request.url).pathname.replace("/api/proxy", ""),
    org: request.headers.get("X-Org-Id"),
    team: request.headers.get("X-Team-Id"),
  });
}

function sentTo(path: string) {
  return sent.filter((request) => request.path === path);
}

function wait(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function generalOf(orgID: string) {
  return {
    id: `${orgID}-general`,
    org_id: orgID,
    is_default: true,
    is_member: true,
    name: "General",
    slug: "general",
    description: null,
    join_policy: "OPEN",
    member_count: 1,
    created_at: "2026-01-01T00:00:00Z",
  };
}

const DESIGN = {
  ...generalOf(TEAM.id),
  id: `${TEAM.id}-design`,
  name: "Design",
  is_default: false,
};

function App() {
  const { agents } = useLibraryAgents();
  const { teamCount } = useTeamPlacesNav();
  const { enterJoinedOrganization } = useEnterJoinedOrganization();
  const [isCreateOpen, setIsCreateOpen] = useState(false);
  return (
    <>
      <AccountMenuPlaces person={{}} onSwitch={() => {}} onStart={() => {}} />
      <ul aria-label="Workflows">
        {agents.map((agent) => (
          <li key={agent.id}>{agent.name}</li>
        ))}
      </ul>
      <span data-testid="team-count">{teamCount}</span>
      <button onClick={() => void enterJoinedOrganization(TEAM.id)}>
        Accept the invitation
      </button>
      <button onClick={() => void enterJoinedOrganization(OTHER_TEAM.id)}>
        Accept the other invitation
      </button>
      <button onClick={() => setIsCreateOpen(true)}>Create one</button>
      <CreateOrgDialog open={isCreateOpen} onOpenChange={setIsCreateOpen} />
      <Toaster />
    </>
  );
}

async function pass(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

async function until(check: () => void) {
  await act(() => vi.waitFor(check, { timeout: 5_000 }));
}

async function openApp() {
  await act(async () => {
    render(
      <Providers>
        <App />
      </Providers>,
    );
    await vi.advanceTimersByTimeAsync(0);
  });
  await until(() =>
    expect(useOrgTeamStore.getState().isLoaded, "the workspace loads").toBe(
      true,
    ),
  );
}

function orgRow(name: string) {
  return screen.getByRole("button", { name: new RegExp(`^.?${name}`) });
}

async function pickTeam() {
  await act(async () => {
    fireEvent.click(orgRow(TEAM.name));
  });
}

function expectInTeam() {
  expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM.id);
  expect(storage.get(Key.ACTIVE_ORG)).toBe(TEAM.id);
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"],
  });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  page.asked = [];
  page.goTo("/library");
  sent = [];
  orgs = [PERSONAL, TEAM];
  flags = { flags: { SHOW_ORG_SETTINGS: true }, configured: true };
  flagsTakeMs = 0;
  teamsTakeMs = 0;
  window.localStorage.clear();
  storage.set(Key.ACTIVE_ORG, PERSONAL.id);
  useAuthStore.setState({
    user: {
      id: "sam",
      email: "sam@example.com",
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  server.events.on("request:start", record);
  server.use(
    http.get("*/api/feature-flags", async () => {
      await wait(flagsTakeMs);
      return HttpResponse.json(flags);
    }),
    http.get("*/api/orgs", () => HttpResponse.json(orgs)),
    http.post("*/api/orgs", () => {
      orgs = [PERSONAL, TEAM];
      return HttpResponse.json(TEAM);
    }),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        ...PERSONAL,
        default_team: generalOf(PERSONAL.id),
        can_create_organization: true,
      }),
    ),
    http.get("*/api/orgs/:orgID/workspaces", async ({ params }) => {
      await wait(teamsTakeMs);
      return HttpResponse.json([generalOf(String(params.orgID))]);
    }),
    http.get("*/api/library/agents", ({ request }) => {
      const orgID = request.headers.get("X-Org-Id");
      const name = orgID === TEAM.id ? "Team report" : "My own report";
      return HttpResponse.json({
        agents: [{ id: name, name, graph_id: name, organization_id: orgID }],
        pagination: {
          total_items: 1,
          total_pages: 1,
          current_page: 1,
          page_size: 100,
        },
      });
    }),
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
  );
});

afterEach(async () => {
  // Lets the requests still held open answer.
  await pass(LATE_MS);
  cleanup();
  server.events.removeListener("request:start", record);
  getQueryClient().clear();
  vi.useRealTimers();
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

describe("switching to a team once the page has been open a while", () => {
  it("stays in the team while the flags are asked for again, and after", async () => {
    await openApp();
    await until(() => expect(screen.getByText("My own report")).toBeDefined());
    await pass(LATE_MS);
    flagsTakeMs = FLAGS_TAKE_MS;
    sent = [];

    await pickTeam();
    expectInTeam();
    // The flag service hasn't answered yet.
    await pass(1_000);
    expectInTeam();
    await pass(FLAGS_TAKE_MS);
    await until(() => expect(screen.getByText("Team report")).toBeDefined());

    expectInTeam();
    expect(screen.queryByText("My own report")).toBeNull();
    // Personal never opened again on the way.
    expect(sentTo(`/api/orgs/${PERSONAL.id}/workspaces`)).toEqual([]);
    expect(screen.getByTestId("account-menu-place").dataset.orgId).toBe(
      TEAM.id,
    );
  });

  it("stays in the team when the flag service stops answering", async () => {
    await openApp();
    await pickTeam();
    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    await pass(LATE_MS);

    flags = { flags: {}, configured: true };
    void getQueryClient().invalidateQueries();
    await pass(LATE_MS);

    expectInTeam();
    expect(useOrgTeamStore.getState().isLoaded).toBe(true);
  });

  it("goes back to Personal when the server says organizations are off", async () => {
    await openApp();
    await pickTeam();
    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    await pass(LATE_MS);

    flags = { flags: { SHOW_ORG_SETTINGS: false }, configured: true };
    void getQueryClient().invalidateQueries();

    await until(() => {
      expect(useOrgTeamStore.getState()).toMatchObject({
        activeOrgID: PERSONAL.id,
        isLoaded: true,
      });
      expect(screen.getByText("My own report")).toBeDefined();
    });
    expect(screen.queryByText("Team report")).toBeNull();
    expect(storage.get(Key.ACTIVE_ORG)).toBeNull();
  });
});

describe("switching from the Library, before Home has opened", () => {
  function askedByThePage() {
    return sent.filter((request) =>
      request.path.startsWith("/api/library/agents"),
    );
  }

  beforeEach(async () => {
    await openApp();
    await until(() => expect(screen.getByText("My own report")).toBeDefined());
    teamsTakeMs = 4_000;
    sent = [];
    await pickTeam();
  });

  it("asks for nothing the page being left lists until Home opens, then once in the team", async () => {
    await pass(2_000);

    expect(page.asked).toEqual(["/home"]);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM.id);
    expect(screen.queryByText("My own report")).toBeNull();
    // In either organization: one asked in the old one would be thrown away.
    expect(askedByThePage()).toEqual([]);

    act(() => page.goTo("/home"));
    await until(() => expect(screen.getByText("Team report")).toBeDefined());

    // Without waiting for the teams.
    expect(useOrgTeamStore.getState().isLoaded).toBe(false);
    expect(askedByThePage()).toEqual([
      { path: "/api/library/agents", org: TEAM.id, team: null },
    ]);
  });

  it("asks once the teams have loaded if Home takes longer", async () => {
    await pass(teamsTakeMs);

    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    expect(page.pathname).toBe("/library");
  });
});

describe("a page that writes to its URL while a switch is leaving it", () => {
  // As a filter kept in the address does: the URL stays the same, and the
  // navigation to Home is cancelled all the same.
  function writeURL() {
    window.history.replaceState({ written: true }, "", "/library");
  }

  beforeEach(async () => {
    await openApp();
    await pickTeam();
    await pass(1_000);
    expect(page.asked).toEqual(["/home"]);
  });

  it("goes to Home again, once, however late the write", async () => {
    // The organization is long open.
    await pass(LATE_MS);
    writeURL();
    await pass(1_000);
    expect(page.asked).toEqual(["/home", "/home"]);

    writeURL();
    await pass(1_000);
    expect(page.asked).toEqual(["/home", "/home"]);
  });

  it("asks for Home once when nothing wrote to the URL, however long it takes", async () => {
    await pass(LATE_MS * 2);

    expect(page.asked).toEqual(["/home"]);
  });

  it.each([
    { what: "clicked something", act: () => fireEvent.click(document.body) },
    {
      what: "pressed Enter",
      act: () => fireEvent.keyDown(document.body, { key: "Enter" }),
    },
    { what: "gone back", act: () => fireEvent.popState(window) },
    { what: "reached another page", act: () => page.goTo("/marketplace") },
  ])("leaves the person where they went once they have $what", async (then) => {
    act(() => void then.act());
    writeURL();
    await pass(1_000);

    expect(page.asked).toEqual(["/home"]);
  });
});

describe("joining a team", () => {
  it("enters it, though organizations were off for the account until now", async () => {
    orgs = [PERSONAL];
    flags = { flags: { SHOW_ORG_SETTINGS: false }, configured: true };
    await openApp();
    await pass(LATE_MS);

    // Joining is what turns organizations on.
    orgs = [PERSONAL, TEAM];
    flags = { flags: { SHOW_ORG_SETTINGS: true }, configured: true };
    flagsTakeMs = FLAGS_TAKE_MS;
    fireEvent.click(screen.getByText("Accept the invitation"));
    await pass(FLAGS_TAKE_MS);
    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    await pass(LATE_MS);

    expectInTeam();
  });
});

describe("an open still waiting for the flags", () => {
  let opened: (string | null)[];
  let stopWatching: () => void;

  beforeEach(async () => {
    orgs = [PERSONAL];
    flags = { flags: { SHOW_ORG_SETTINGS: false }, configured: true };
    await openApp();
    opened = [];
    stopWatching = useOrgTeamStore.subscribe(({ activeOrgID }) => {
      if (activeOrgID !== opened.at(-1)) opened.push(activeOrgID);
    });
    orgs = [PERSONAL, TEAM, OTHER_TEAM];
    flags = { flags: { SHOW_ORG_SETTINGS: true }, configured: true };
    flagsTakeMs = FLAGS_TAKE_MS;
    fireEvent.click(screen.getByText("Accept the invitation"));
    await pass(1_000);
  });

  afterEach(() => {
    stopWatching();
  });

  it.each([
    { where: "goes to another page", then: [] },
    { where: "goes to another page and back", then: ["/library"] },
  ])("is dropped when the person $where", async ({ then }) => {
    for (const path of ["/marketplace", ...then]) act(() => page.goTo(path));
    await pass(LATE_MS);

    expect(opened).not.toContain(TEAM.id);
  });

  it("gives way to another organization picked meanwhile", async () => {
    fireEvent.click(screen.getByText("Accept the other invitation"));
    await pass(LATE_MS);

    expect(opened).not.toContain(TEAM.id);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(OTHER_TEAM.id);
  });
});

describe("creating a team", () => {
  async function createTeam() {
    fireEvent.click(screen.getByText("Create one"));
    fireEvent.change(screen.getByLabelText("Name"), {
      target: { value: TEAM.name },
    });
    const dialog = within(screen.getByRole("dialog"));
    fireEvent.click(
      dialog.getByRole("button", { name: "Create organization" }),
    );
  }

  it("confirms the creation at once, before the organization opens", async () => {
    orgs = [PERSONAL];
    await openApp();
    teamsTakeMs = 4_000;

    await createTeam();
    await until(() =>
      expect(screen.getByText('Organization "Acme" created')).toBeDefined(),
    );
    expect(screen.queryByText("You're working in it now.")).toBeNull();

    act(() => page.goTo("/home"));
    await until(() =>
      expect(screen.getByText("You're working in it now.")).toBeDefined(),
    );
    expect(screen.getAllByText('Organization "Acme" created')).toHaveLength(1);
  });

  it("only confirms the creation when the organization closes again", async () => {
    orgs = [PERSONAL];
    await openApp();
    flags = { flags: { SHOW_ORG_SETTINGS: false }, configured: true };
    flagsTakeMs = 1_000;

    await createTeam();
    await pass(LATE_MS);

    await until(() =>
      expect(screen.getByText('Organization "Acme" created')).toBeDefined(),
    );
    expect(screen.queryByText("You're working in it now.")).toBeNull();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
  });

  it("enters it, says so, and lists it in the menu without a reload", async () => {
    orgs = [PERSONAL];
    await openApp();
    await pass(LATE_MS);
    flagsTakeMs = FLAGS_TAKE_MS;

    await createTeam();
    await pass(FLAGS_TAKE_MS);

    await until(() =>
      expect(screen.getByText('Organization "Acme" created')).toBeDefined(),
    );
    expect(screen.getByText("You're working in it now.")).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();

    await pass(FLAGS_TAKE_MS);
    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    expectInTeam();
    expect(screen.getByTestId("account-menu-place").dataset.orgId).toBe(
      TEAM.id,
    );
  });
});

describe("reloading inside a team", () => {
  beforeEach(() => {
    storage.set(Key.ACTIVE_ORG, TEAM.id);
    teamsTakeMs = 4_000;
  });

  async function reload() {
    await act(async () => {
      render(
        <Providers>
          <App />
        </Providers>,
      );
      await vi.advanceTimersByTimeAsync(0);
    });
  }

  it("shows the team's workflows while its list of teams is still loading, and asks for that list once", async () => {
    await reload();

    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    expect(useOrgTeamStore.getState()).toMatchObject({
      isLoaded: false,
      teams: [],
    });

    await pass(teamsTakeMs);
    await until(() =>
      expect(screen.getByTestId("team-count").textContent).toBe("1"),
    );
    expect(sentTo(`/api/orgs/${TEAM.id}/workspaces`)).toHaveLength(1);
    expect(sentTo("/api/library/agents")).toEqual([
      { path: "/api/library/agents", org: TEAM.id, team: null },
    ]);
  });

  it("opens the organization's home, with no team active, though a team was saved", async () => {
    storage.set(Key.ACTIVE_TEAM, `${TEAM.id}-design`);
    await reload();

    await until(() => expect(screen.getByText("Team report")).toBeDefined());
    expect(useOrgTeamStore.getState().activeTeamID).toBeNull();
    await pass(teamsTakeMs);
    await until(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));

    // The early answer is what the page still shows: nothing asked in a team,
    // and nothing asked again.
    expect(useOrgTeamStore.getState().activeTeamID).toBeNull();
    expect(sentTo("/api/library/agents")).toEqual([
      { path: "/api/library/agents", org: TEAM.id, team: null },
    ]);
  });

  it.each([
    {
      where: "Settings read again",
      read: () =>
        getQueryClient().fetchQuery(
          getGetV2ListWorkspacesQueryOptions(TEAM.id),
        ),
    },
    {
      where: "a team page read after a join",
      read: async () => syncMemberTeams(TEAM.id, [generalOf(TEAM.id), DESIGN]),
    },
  ])(
    "keeps the newer list of teams $where while the first was loading",
    async ({ read }) => {
      let requests = 0;
      server.use(
        http.get("*/api/orgs/:orgID/workspaces", async () => {
          requests += 1;
          if (requests > 1)
            return HttpResponse.json([generalOf(TEAM.id), DESIGN]);
          await wait(teamsTakeMs);
          return HttpResponse.json([generalOf(TEAM.id)]);
        }),
      );
      await reload();
      await until(() => expect(screen.getByText("Team report")).toBeDefined());

      await act(async () => void (await read()));
      await pass(teamsTakeMs);
      await until(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));

      await until(() =>
        expect(screen.getByTestId("team-count").textContent).toBe("2"),
      );
      expect(useOrgTeamStore.getState().teams.map(({ id }) => id)).toEqual([
        `${TEAM.id}-general`,
        DESIGN.id,
      ]);
    },
  );

  it("asks a saved organization the person has left only whether they are in it", async () => {
    orgs = [PERSONAL];
    await reload();

    await until(() => expect(screen.getByText("My own report")).toBeDefined());
    await until(() =>
      expect(
        sent
          .filter((request) => request.org === TEAM.id)
          .map(({ path }) => path),
      ).toEqual([`/api/orgs/${TEAM.id}`]),
    );
    expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL.id);
  });

  it("falls back to Personal when the team refuses the early requests", async () => {
    server.use(
      http.get("*/api/library/agents", ({ request }) =>
        request.headers.get("X-Org-Id") === TEAM.id
          ? HttpResponse.json(
              { detail: "User is not an active member of this organization" },
              { status: 403 },
            )
          : HttpResponse.json({
              agents: [{ id: "mine", name: "My own report", graph_id: "mine" }],
              pagination: {
                total_items: 1,
                total_pages: 1,
                current_page: 1,
                page_size: 100,
              },
            }),
      ),
    );
    await reload();

    await until(() => expect(screen.getByText("My own report")).toBeDefined());
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
    expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL.id);
  });
});
