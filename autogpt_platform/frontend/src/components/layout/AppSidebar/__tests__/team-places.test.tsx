import { getGetV2ListSessionGroupsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV2ListWorkspacesMockHandler200 } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { server } from "@/mocks/mock-server";
import type { Flag } from "@/services/feature-flags/use-get-flag";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import { markTeamUsed } from "@/services/org-team/team-use";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AppSidebar } from "../AppSidebar";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "lena@example.com", role: "user" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

// The global next/link mock only exports `default`; AppSidebar also imports
// `useLinkStatus`.
vi.mock("next/link", () => ({
  __esModule: true,
  default: ({
    children,
    href,
    ...props
  }: {
    children: ReactNode;
    href: string;
  }) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
  useLinkStatus: () => ({ pending: false }),
}));

const page = vi.hoisted(() => ({ pathname: "/home" }));

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => page.pathname,
    useSearchParams: () => new URLSearchParams(),
  };
});

const flags = vi.hoisted(() => ({ orgsOn: true }));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: Flag) =>
      flag === actual.Flag.SHOW_ORG_SETTINGS && flags.orgsOn,
  };
});

const ORG_ID = "org-acme";
const NOW = Date.parse("2026-12-14T12:00:00Z");

function team(
  name: string,
  minutesAgo: number | null,
  fields: Partial<TeamResponse> = {},
): TeamResponse {
  return {
    id: `team-${name.toLowerCase()}`,
    name,
    slug: null,
    description: null,
    is_default: false,
    join_policy: "OPEN",
    org_id: ORG_ID,
    member_count: 3,
    is_member: true,
    created_at: new Date("2026-01-01T00:00:00Z"),
    is_team_admin: false,
    last_used_at:
      minutesAgo === null ? null : new Date(NOW - minutesAgo * 60_000),
    workflow_count: null,
    admins: null,
    ...fields,
  };
}

// Lena is in eight teams, General among them, used an hour apart: Design
// most recently, Finance longest ago.
const GENERAL = team("General", 600, { is_default: true });
const MEMBER_TEAMS = [
  GENERAL,
  ...["Design", "Engineering", "Marketing", "Ops", "Sales", "Support"].map(
    (name, index) => team(name, (index + 1) * 60),
  ),
  team("Finance", 420, { join_policy: "PRIVATE" }),
];
// Teams she may look at but isn't in. Research's time is the newest of all.
const LOOKED_AT = [
  team("Research", 1, { is_member: false }),
  team("Legal", null, { is_member: false }),
];

function openCompany(teams: TeamResponse[]) {
  server.use(getGetV2ListWorkspacesMockHandler200(teams));
  act(() => {
    useOrgTeamStore.setState({
      activeOrgID: ORG_ID,
      orgs: [
        {
          id: ORG_ID,
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 12,
        },
      ],
      teams: [],
      listedTeamIDs: null,
      isLoaded: true,
    });
    syncMemberTeams(ORG_ID, teams);
  });
}

function renderSidebar() {
  return render(
    <SidebarProvider>
      <AppSidebar />
    </SidebarProvider>,
  );
}

function teamsGroup() {
  const label = screen.getByRole("button", { name: "Teams" });
  const group = label.closest<HTMLElement>('[data-sidebar="group"]');
  if (!group) throw new Error("the Teams group has no container");
  return group;
}

// Each row's accessible name, top to bottom.
function rowNames() {
  const names: string[] = [];
  within(teamsGroup()).getAllByRole("link", {
    name: (name) => {
      names.push(name);
      return true;
    },
  });
  return names;
}

// Once the team list has answered, the All teams row says its length.
async function shownCount(count: number) {
  await waitFor(() =>
    expect(rowNames().at(-1)).toMatch(
      new RegExp(`^All teams, ${count} teams?$`),
    ),
  );
}

function mainLinks() {
  const home = screen.getByRole("link", { name: "Home" });
  const menu = home.closest<HTMLElement>('[data-sidebar="menu"]');
  if (!menu) throw new Error("the main links have no menu");
  return within(menu)
    .getAllByRole("link")
    .map((link) => link.getAttribute("href"));
}

let used: string[] = [];

beforeEach(() => {
  flags.orgsOn = true;
  page.pathname = "/home";
  used = [];
  server.use(
    getGetV2ListSessionGroupsMockHandler200({ groups: [], pinned: [] }),
    http.post("*/api/orgs/:orgId/workspaces/:wsId/used", ({ params }) => {
      used.push(String(params.wsId));
      return new HttpResponse(null, { status: 204 });
    }),
  );
});

afterEach(() => {
  act(() => useOrgTeamStore.getState().clearContext());
  server.resetHandlers();
});

describe("AppSidebar — teams", () => {
  it("with organizations off, has no Teams group and no Workflows link, even in a company", async () => {
    flags.orgsOn = false;
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();

    await screen.findByRole("link", { name: "Marketplace" });
    expect(mainLinks()).toEqual(["/home", "/marketplace", "/build"]);
    expect(screen.queryByRole("button", { name: "Teams" })).toBeNull();
    expect(
      screen
        .queryAllByRole("link")
        .filter((link) => link.getAttribute("href")?.startsWith("/teams")),
    ).toEqual([]);
  });

  it("in a personal organization with organizations on, has the Workflows link and no Teams group", async () => {
    act(() => {
      useOrgTeamStore.setState({
        activeOrgID: "org-lena",
        orgs: [
          {
            id: "org-lena",
            name: "Lena",
            slug: "lena",
            avatarUrl: null,
            isPersonal: true,
            memberCount: 1,
          },
        ],
      });
      useOrgTeamStore.getState().setTeams([
        {
          id: "team-lena",
          name: "Default",
          slug: null,
          isDefault: true,
          joinPolicy: "OPEN",
          orgId: "org-lena",
          lastUsedAt: null,
        },
      ]);
    });
    renderSidebar();

    await screen.findByRole("link", { name: "Marketplace" });
    expect(mainLinks()).toEqual([
      "/home",
      "/library",
      "/marketplace",
      "/build",
    ]);
    expect(screen.queryByRole("button", { name: "Teams" })).toBeNull();
  });

  it("lists General, then the four teams used most recently, then All teams with every team she can see", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();

    await shownCount(10);
    expect(rowNames()).toEqual([
      "General Everyone",
      "Design",
      "Engineering",
      "Marketing",
      "Ops",
      "All teams, 10 teams",
    ]);
    expect(mainLinks()).toContain("/library");
  });

  it("never lists a team she only looks at, however recently it was used", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();

    await shownCount(10);
    expect(
      within(teamsGroup()).queryByRole("link", { name: "Research" }),
    ).toBeNull();
  });

  it("gives someone only in General no team rows, only All teams", async () => {
    openCompany([GENERAL, ...LOOKED_AT]);
    renderSidebar();

    await shownCount(3);
    expect(rowNames()).toEqual(["All teams, 3 teams"]);
  });

  it("keeps a listed team where it is when she uses it, and lists an unlisted one second", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();
    await shownCount(10);

    act(() => markTeamUsed(ORG_ID, "team-design"));
    act(() => markTeamUsed(ORG_ID, "team-marketing"));
    expect(rowNames()).toEqual([
      "General Everyone",
      "Design",
      "Engineering",
      "Marketing",
      "Ops",
      "All teams, 10 teams",
    ]);

    act(() => markTeamUsed(ORG_ID, "team-finance"));
    expect(rowNames()).toEqual([
      "General Everyone",
      "Finance Private team",
      "Design",
      "Engineering",
      "Marketing",
      "All teams, 10 teams",
    ]);
    await waitFor(() =>
      expect(used).toEqual(["team-design", "team-marketing", "team-finance"]),
    );
  });

  it("tells the server of every use but a second one of the team it told it of last", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();
    await shownCount(10);

    // Design is already her newest, which the server hears of all the same.
    act(() => markTeamUsed(ORG_ID, "team-design"));
    act(() => markTeamUsed(ORG_ID, "team-design"));
    act(() => markTeamUsed(ORG_ID, "team-sales"));
    act(() => markTeamUsed(ORG_ID, "team-design"));

    await waitFor(() =>
      expect(used).toEqual(["team-design", "team-sales", "team-design"]),
    );
  });

  it("tells the server again of a team whose last use it failed to record", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();
    await shownCount(10);
    let failures = 1;
    server.use(
      http.post("*/api/orgs/:orgId/workspaces/:wsId/used", ({ params }) => {
        used.push(String(params.wsId));
        return failures-- > 0
          ? HttpResponse.json({ detail: "Try again" }, { status: 503 })
          : new HttpResponse(null, { status: 204 });
      }),
    );

    act(() => markTeamUsed(ORG_ID, "team-design"));
    // Once the failed send is known, using Design again tells the server.
    await waitFor(() =>
      expect(useOrgTeamStore.getState().lastSentTeamUse).toBeNull(),
    );
    act(() => markTeamUsed(ORG_ID, "team-design"));

    await waitFor(() => expect(used).toEqual(["team-design", "team-design"]));
  });

  it("fills the place of a listed team she leaves with the most recently used of the rest", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();
    await shownCount(10);

    // She leaves Design: the team list, read again, has her outside it.
    act(() =>
      syncMemberTeams(ORG_ID, [
        ...MEMBER_TEAMS.map((each) =>
          each.id === "team-design" ? { ...each, is_member: false } : each,
        ),
        ...LOOKED_AT,
      ]),
    );

    expect(rowNames().slice(0, 5)).toEqual([
      "General Everyone",
      "Engineering",
      "Marketing",
      "Ops",
      "Sales",
    ]);
  });

  it("holds the order for the visit when the team list is read again, as joining a team does", async () => {
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();
    await shownCount(10);
    act(() => markTeamUsed(ORG_ID, "team-finance"));

    // She joins Research, so its time is now when she joined it, the newest.
    // The list as the server sends it again still has Finance's older time.
    const joined = team("Research", 0);
    act(() => syncMemberTeams(ORG_ID, [...MEMBER_TEAMS, joined]));

    expect(rowNames().slice(0, 5)).toEqual([
      "General Everyone",
      "Finance Private team",
      "Design",
      "Engineering",
      "Marketing",
    ]);
    await waitFor(() => expect(used).toEqual(["team-finance"]));
  });

  it.each([
    ["/teams/team-engineering", "Engineering"],
    ["/teams", "All teams, 10 teams"],
    // Sales isn't listed, and Research is a team she only looks at.
    ["/teams/team-sales", "All teams, 10 teams"],
    ["/teams/team-research", "All teams, 10 teams"],
  ])("on %s, lights %s", async (pathname, lit) => {
    page.pathname = pathname;
    openCompany([...MEMBER_TEAMS, ...LOOKED_AT]);
    renderSidebar();

    await shownCount(10);
    const active: string[] = [];
    within(teamsGroup()).getAllByRole("link", {
      name: (name, link) => {
        if (link?.getAttribute("data-active") === "true") active.push(name);
        return true;
      },
    });
    expect(active).toEqual([lit]);
  });
});
