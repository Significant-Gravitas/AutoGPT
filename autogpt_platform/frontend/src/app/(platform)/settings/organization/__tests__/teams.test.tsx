import { normalizeTeam } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  getDeleteV2DeleteWorkspaceMockHandler,
  getDeleteV2RemoveMemberFromWorkspaceMockHandler,
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2ListOrganizationAliasesMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
  getGetV2ListWorkspacesMockHandler,
  getPatchV2UpdateWorkspaceMemberRoleMockHandler,
  getPatchV2UpdateWorkspaceMockHandler,
  getPostV2AddMemberToWorkspaceMockHandler,
  getPostV2CreateWorkspaceMockHandler,
  getPostV2LeaveWorkspaceMockHandler,
  getPostV2SelfJoinOpenWorkspaceMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  getGetV2ListPendingInvitationsForCurrentUserMockHandler,
  getGetV2ListPendingInvitationsMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import OrganizationSettingsPage from "../page";

const teamDeleteToggle = vi.hoisted(() => ({ showDelete: false }));

vi.mock("../components/TeamsSection/helpers", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("../components/TeamsSection/helpers")>();
  return {
    ...actual,
    get SHOW_DELETE_TEAM() {
      return teamDeleteToggle.showDelete;
    },
  };
});

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useSearchParams: () => new URLSearchParams(),
    useRouter: () => ({
      push: vi.fn(),
      replace: vi.fn(),
      prefetch: vi.fn(),
      back: vi.fn(),
      forward: vi.fn(),
      refresh: vi.fn(),
    }),
    usePathname: () => "/settings/organization",
    useParams: () => ({}),
  };
});

const OWNER_USER_ID = "user-owner";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: OWNER_USER_ID },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const TEAM_ORG = {
  id: "org-company",
  name: "Acme Inc",
  slug: "acme",
  avatar_url: null,
  description: "We make everything",
  is_personal: false,
  member_count: 3,
  created_at: new Date("2026-01-01T00:00:00Z"),
};

const OWNER_MEMBER: OrgMemberResponse = {
  id: "m-1",
  user_id: OWNER_USER_ID,
  email: "jane@acme.test",
  name: "Jane",
  is_owner: true,
  is_admin: true,
  is_billing_manager: false,
  joined_at: new Date("2026-01-01T00:00:00Z"),
};

const BOB_MEMBER: OrgMemberResponse = {
  ...OWNER_MEMBER,
  id: "m-2",
  user_id: "user-bob",
  email: "bob@acme.test",
  name: "Bob",
  is_owner: false,
  is_admin: false,
};

const CARL_MEMBER: OrgMemberResponse = {
  ...BOB_MEMBER,
  id: "m-3",
  user_id: "user-carl",
  email: "carl@acme.test",
  name: "Carl",
};

const DEFAULT_TEAM: TeamResponse = {
  id: "team-default",
  name: "General",
  slug: "general",
  description: null,
  is_default: true,
  join_policy: "OPEN",
  org_id: TEAM_ORG.id,
  member_count: 2,
  is_member: true,
  created_at: new Date("2026-01-01T00:00:00Z"),
};

const OPEN_TEAM: TeamResponse = {
  ...DEFAULT_TEAM,
  id: "team-open",
  name: "Marketing",
  slug: "marketing",
  is_default: false,
  join_policy: "OPEN",
  member_count: 4,
};

const PRIVATE_TEAM: TeamResponse = {
  ...DEFAULT_TEAM,
  id: "team-private",
  name: "Skunkworks",
  slug: null,
  is_default: false,
  join_policy: "PRIVATE",
  member_count: 1,
};

function teamMember(over: Partial<TeamMemberResponse>): TeamMemberResponse {
  return {
    id: `tm-${over.user_id}`,
    user_id: "user-x",
    email: "x@acme.test",
    name: "X",
    is_admin: false,
    is_billing_manager: false,
    joined_at: new Date("2026-01-01T00:00:00Z"),
    ...over,
  };
}

function seedActiveOrg() {
  useOrgTeamStore.setState({
    activeOrgID: TEAM_ORG.id,
    activeTeamID: null,
    orgs: [
      {
        id: TEAM_ORG.id,
        name: TEAM_ORG.name,
        slug: TEAM_ORG.slug,
        avatarUrl: null,
        isPersonal: false,
        memberCount: 3,
      },
    ],
    teams: [],
    isLoaded: true,
  });
}

interface MockOrgArgs {
  members?: OrgMemberResponse[];
  teams?: TeamResponse[];
}

function mockOrg({
  members = [OWNER_MEMBER, BOB_MEMBER, CARL_MEMBER],
  teams = [DEFAULT_TEAM, OPEN_TEAM, PRIVATE_TEAM],
}: MockOrgArgs = {}) {
  server.use(
    getGetV2GetOrganizationDetailsMockHandler(TEAM_ORG),
    getGetV2ListOrganizationMembersMockHandler(members),
    getGetV2ListWorkspacesMockHandler(teams),
    getGetV2ListOrganizationAliasesMockHandler([]),
    getGetV2ListPendingInvitationsMockHandler([]),
    getGetV2ListPendingInvitationsForCurrentUserMockHandler([]),
  );
}

async function showTeamsTab() {
  const tab = await screen.findByRole("tab", { name: "Teams" });
  if (tab.getAttribute("data-state") !== "active") await userEvent.click(tab);
  return screen.findByTestId("org-teams-section");
}

// The teams list resolves from its own query, a tick after the page's
// org/members queries settle the section. Await the row before using it.
// Scope to the teams section — the invitations section also lists team
// names (its pre-assign selector), so a page-wide lookup is ambiguous.
async function teamRow(teamName: string) {
  const section = await showTeamsTab();
  const label = await within(section).findByText(teamName);
  return label.closest("li") as HTMLElement;
}

// A team row's actions now live behind a "..." kebab. Radix opens the menu on
// pointerdown and portals its items to the document body, so open via the
// trigger, then reach the item at the screen level (not scoped to the row).
async function openTeamMenu(teamName: string) {
  const row = await teamRow(teamName);
  fireEvent.pointerDown(within(row).getByTestId("team-actions-button"), {
    button: 0,
  });
  await screen.findByRole("menuitem", { name: "Manage" });
}

async function openManagePanel(teamName: string) {
  await openTeamMenu(teamName);
  fireEvent.click(screen.getByRole("menuitem", { name: "Manage" }));
  return screen.findByTestId("team-manage-panel");
}

// Expanding a row lazily reveals its member list via the chevron toggle on the
// row body. Returns the row so assertions can stay scoped to that team.
async function expandTeamMembers(teamName: string) {
  const row = await teamRow(teamName);
  await userEvent.click(within(row).getByTestId("team-expand-button"));
  return row;
}

describe("TeamsSection", () => {
  beforeEach(() => {
    window.localStorage.clear();
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    teamDeleteToggle.showDelete = false;
    seedActiveOrg();
  });

  it("labels each team with a single neutral Default or Private badge", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    const section = await showTeamsTab();
    await within(section).findByText("Marketing");
    expect(within(section).getByText("Teams (3)")).toBeDefined();
    expect(within(section).getAllByTestId("org-team-row")).toHaveLength(3);
    expect(within(section).getByText("General")).toBeDefined();
    expect(within(section).getByText("Marketing")).toBeDefined();
    expect(within(section).getByText("Skunkworks")).toBeDefined();
    // One neutral badge per team: "Default" on the default team, "Private" on
    // private teams, and nothing on open non-default teams (Marketing).
    expect(within(section).getByText("Default")).toBeDefined();
    expect(within(section).getByText("Private")).toBeDefined();
    expect(within(section).queryByText("Open")).toBeNull();
    expect(within(section).getByText("4 members")).toBeDefined();
  });

  it("creates a team from the dialog (posts to the API)", async () => {
    const createSpy = vi.fn();
    mockOrg();
    server.use(
      getPostV2CreateWorkspaceMockHandler(() => {
        createSpy();
        return { ...OPEN_TEAM, id: "team-new", name: "Engineering" };
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    await userEvent.click(screen.getByTestId("create-team-button"));

    const dialog = await screen.findByRole("dialog");
    await userEvent.type(
      within(dialog).getByPlaceholderText("Engineering"),
      "Engineering",
    );
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Create team" }),
    );

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("joins an open team from its kebab menu and offers it on create screens at once", async () => {
    const joinSpy = vi.fn();
    const rosterTeamHeaders: (string | null)[] = [];
    let joined = false;
    mockOrg({
      teams: [DEFAULT_TEAM, { ...OPEN_TEAM, is_member: false }, PRIVATE_TEAM],
    });
    server.use(
      getGetV2ListWorkspacesMockHandler(() => [
        DEFAULT_TEAM,
        {
          ...OPEN_TEAM,
          is_member: joined,
          member_count: joined ? 5 : 4,
        },
        { ...PRIVATE_TEAM, is_member: false },
      ]),
      // Everyone in the organization may read an open team's members.
      http.get(
        "*/api/orgs/:orgId/workspaces/team-open/members",
        ({ request }) => {
          rosterTeamHeaders.push(request.headers.get("X-Team-Id"));
          return HttpResponse.json([
            ...(joined
              ? [teamMember({ user_id: OWNER_USER_ID, name: "Jane" })]
              : []),
            teamMember({ user_id: "user-bob", name: "Bob" }),
          ]);
        },
      ),
      getPostV2SelfJoinOpenWorkspaceMockHandler(() => {
        joinSpy();
        joined = true;
        return OPEN_TEAM;
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");
    expect(await within(row).findByText("Bob")).toBeDefined();
    await openTeamMenu("Marketing");
    fireEvent.click(screen.getByRole("menuitem", { name: "Join" }));

    await waitFor(() => {
      expect(joinSpy).toHaveBeenCalledTimes(1);
    });
    await waitFor(() => {
      expect(
        within(row).getAllByTestId("team-member-preview-row"),
      ).toHaveLength(2);
    });
    // The create screens' team pickers read the store.
    await waitFor(() => {
      expect(useOrgTeamStore.getState().teams.map((team) => team.id)).toEqual([
        DEFAULT_TEAM.id,
        OPEN_TEAM.id,
      ]);
    });
    // Read in the organization's scope: a team header needs membership.
    expect(rosterTeamHeaders.length).toBeGreaterThan(0);
    expect(rosterTeamHeaders.every((header) => header === null)).toBe(true);
  });

  it("never offers a Join action on the auto-joined default team", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    await openTeamMenu("General");
    // The menu opened (Manage is present) but Join is withheld on the default
    // team, which members already belong to.
    expect(screen.queryByRole("menuitem", { name: "Join" })).toBeNull();
  });

  it("opens a member team's place from its menu, and links to All teams", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    const section = await showTeamsTab();
    expect(
      within(section)
        .getByRole("link", { name: "All teams" })
        .getAttribute("href"),
    ).toBe("/teams");
    await openTeamMenu("Marketing");
    expect(
      screen.getByRole("menuitem", { name: "Open" }).getAttribute("href"),
    ).toBe("/teams/team-open");
  });

  it("offers no Open on a team the caller isn't in", async () => {
    mockOrg({ teams: [DEFAULT_TEAM, { ...OPEN_TEAM, is_member: false }] });
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    await openTeamMenu("Marketing");
    expect(screen.queryByRole("menuitem", { name: "Open" })).toBeNull();
  });

  it("offers no way to delete a team while deleting stays hidden", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    await openTeamMenu("Skunkworks");
    expect(screen.queryByRole("menuitem", { name: "Delete" })).toBeNull();
  });

  it("deletes a non-default team after confirmation", async () => {
    teamDeleteToggle.showDelete = true;
    const deleteSpy = vi.fn();
    mockOrg();
    server.use(
      getDeleteV2DeleteWorkspaceMockHandler(() => {
        deleteSpy();
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    await openTeamMenu("Skunkworks");
    fireEvent.click(screen.getByRole("menuitem", { name: "Delete" }));

    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Delete team" }),
    );

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("lets an org billing manager see teams but not create one", async () => {
    mockOrg({
      members: [
        { ...OWNER_MEMBER, user_id: "someone-else" },
        { ...BOB_MEMBER, user_id: OWNER_USER_ID, is_billing_manager: true },
      ],
    });
    render(<OrganizationSettingsPage />);

    expect(await teamRow("Marketing")).toBeDefined();
    expect(screen.queryByTestId("create-team-button")).toBeNull();
  });

  it("hides create and delete controls from a plain org member", async () => {
    teamDeleteToggle.showDelete = true;
    mockOrg({
      members: [
        { ...OWNER_MEMBER, user_id: "someone-else" },
        { ...BOB_MEMBER, user_id: OWNER_USER_ID },
      ],
    });
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    expect(screen.queryByTestId("create-team-button")).toBeNull();
    // A plain member's team kebab exposes Manage but never Delete.
    await openTeamMenu("Skunkworks");
    expect(screen.queryByRole("menuitem", { name: "Delete" })).toBeNull();
  });

  it("shows admin management affordances in the manage panel for a team admin", async () => {
    // A plain member of the organization who administers this team.
    mockOrg({
      members: [
        { ...OWNER_MEMBER, user_id: "someone-else" },
        { ...BOB_MEMBER, user_id: OWNER_USER_ID },
        CARL_MEMBER,
      ],
    });
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    expect(
      await within(panel).findByRole("button", { name: "Save changes" }),
    ).toBeDefined();
    expect(
      await within(panel).findByRole("combobox", { name: "Add a member" }),
    ).toBeDefined();
    expect(within(panel).getByTestId("team-leave-button")).toBeDefined();
  });

  it("collapses the manage panel from its Done button", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");
    await userEvent.click(within(panel).getByTestId("team-done-button"));

    await waitFor(() => {
      expect(screen.queryByTestId("team-manage-panel")).toBeNull();
    });
  });

  it("shows a read-only view with a Leave action to a plain member", async () => {
    mockOrg({
      members: [
        { ...OWNER_MEMBER, user_id: "someone-else" },
        { ...BOB_MEMBER, user_id: OWNER_USER_ID },
      ],
    });
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: false }),
        teamMember({ user_id: "user-carl", name: "Carl", is_admin: true }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    expect(await within(panel).findByTestId("team-leave-button")).toBeDefined();
    expect(
      within(panel).queryByRole("button", { name: "Save changes" }),
    ).toBeNull();
    expect(
      within(panel).queryByRole("combobox", { name: "Add a member" }),
    ).toBeNull();
  });

  it("gives an organization admin the manage controls in a team they don't administer", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: false }),
        teamMember({ user_id: "user-carl", name: "Carl", is_admin: true }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    expect(
      await within(panel).findByRole("combobox", { name: "Add a member" }),
    ).toBeDefined();
    expect(
      within(panel).getByRole("button", { name: "Save changes" }),
    ).toBeDefined();
    const carlRow = within(panel)
      .getByText("Carl")
      .closest("li") as HTMLElement;
    expect(
      within(carlRow).getByRole("button", { name: "Remove" }),
    ).toBeDefined();
  });

  it("shows an organization admin who is in a private team they aren't in, and lets them change it", async () => {
    mockOrg();
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/team-private/members", () =>
        HttpResponse.json([
          teamMember({ user_id: "user-carl", name: "Carl", is_admin: true }),
        ]),
      ),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Skunkworks");

    const carlRow = (await within(panel).findByText("Carl")).closest(
      "li",
    ) as HTMLElement;
    expect(
      within(carlRow).getByRole("button", { name: "Remove" }),
    ).toBeDefined();
    expect(
      within(panel).getByRole("combobox", { name: "Add a member" }),
    ).toBeDefined();
    expect(within(panel).queryByText(/ask a team admin to add you/)).toBeNull();
  });

  it("renames a team in the organization's scope, without a team header", async () => {
    const patchSpy = vi.fn();
    let sentTeamHeader: string | null | undefined;
    let sentOrgHeader: string | null | undefined;
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
      ]),
      getPatchV2UpdateWorkspaceMockHandler((info) => {
        patchSpy();
        sentTeamHeader = info.request.headers.get("X-Team-Id");
        sentOrgHeader = info.request.headers.get("X-Org-Id");
        return { ...OPEN_TEAM, name: "Growth" };
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    const nameInput = await within(panel).findByLabelText("Name");
    await userEvent.clear(nameInput);
    await userEvent.type(nameInput, "Growth");
    await userEvent.click(
      within(panel).getByRole("button", { name: "Save changes" }),
    );

    await waitFor(() => {
      expect(patchSpy).toHaveBeenCalledTimes(1);
    });
    expect(sentTeamHeader).toBeNull();
    expect(sentOrgHeader).toBe(TEAM_ORG.id);
  });

  it("adds an org member to the team from the manage panel", async () => {
    const addSpy = vi.fn();
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
      ]),
      getPostV2AddMemberToWorkspaceMockHandler(() => {
        addSpy();
        return teamMember({ user_id: "user-bob", name: "Bob" });
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    const combo = await within(panel).findByRole("combobox", {
      name: "Add a member",
    });
    fireEvent.click(combo);
    fireEvent.click(await screen.findByRole("option", { name: "Bob" }));
    await userEvent.click(within(panel).getByRole("button", { name: "Add" }));

    await waitFor(() => {
      expect(addSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("removes a team member after confirmation", async () => {
    const removeSpy = vi.fn();
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
        teamMember({ user_id: "user-carl", name: "Carl" }),
      ]),
      getDeleteV2RemoveMemberFromWorkspaceMockHandler(() => {
        removeSpy();
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    const carlRow = (await within(panel).findByText("Carl")).closest(
      "li",
    ) as HTMLElement;
    await userEvent.click(
      within(carlRow).getByRole("button", { name: "Remove" }),
    );

    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Remove member" }),
    );

    await waitFor(() => {
      expect(removeSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("lets a non-admin leave a team without touching global active-team state", async () => {
    const leaveSpy = vi.fn();
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: false }),
      ]),
      getPostV2LeaveWorkspaceMockHandler(() => {
        leaveSpy();
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const panel = await openManagePanel("Marketing");

    await userEvent.click(
      await within(panel).findByTestId("team-leave-button"),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Leave team" }),
    );

    await waitFor(() => {
      expect(leaveSpy).toHaveBeenCalledTimes(1);
    });
    expect(useOrgTeamStore.getState().activeTeamID).toBeNull();
  });

  it("keeps member lists collapsed until a row is expanded", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({
          user_id: "user-bob",
          name: "Bob",
          email: "bob@acme.test",
        }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    const section = await showTeamsTab();
    await within(section).findByText("Marketing");

    // Nothing is fetched or shown until the caller expands a row.
    expect(within(section).queryByTestId("team-members-preview")).toBeNull();
    expect(within(section).queryByText("bob@acme.test")).toBeNull();

    const row = await expandTeamMembers("Marketing");
    expect(await within(row).findByText("bob@acme.test")).toBeDefined();
  });

  it("reveals the team's members when a row is expanded", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({
          user_id: "user-bob",
          name: "Bob",
          email: "bob@acme.test",
        }),
        teamMember({
          user_id: "user-carl",
          name: "Carl",
          email: "carl@acme.test",
        }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");

    const preview = await within(row).findByTestId("team-members-preview");
    expect(await within(preview).findByText("Bob")).toBeDefined();
    expect(within(preview).getByText("Carl")).toBeDefined();
    expect(within(preview).getByText("bob@acme.test")).toBeDefined();
  });

  it("badges admins in the expanded member list and leaves plain members unbadged", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: "user-bob", name: "Bob", is_admin: true }),
        teamMember({ user_id: "user-carl", name: "Carl", is_admin: false }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");

    const bobRow = (await within(row).findByText("Bob")).closest(
      "li",
    ) as HTMLElement;
    expect(within(bobRow).getByText("Admin")).toBeDefined();

    const carlRow = within(row).getByText("Carl").closest("li") as HTMLElement;
    expect(within(carlRow).queryByText("Admin")).toBeNull();
  });

  it("shows a muted private hint when the member list is forbidden", async () => {
    mockOrg();
    // The private-team gate returns 403 for a team the caller can't inspect;
    // scope the override to the private team so open teams still resolve.
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/team-private/members", () =>
        HttpResponse.json({ detail: "Forbidden" }, { status: 403 }),
      ),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Skunkworks");

    expect(
      await within(row).findByText(
        "Private — ask a team admin to add you to see its members.",
      ),
    ).toBeDefined();
    // A denied roster stays inline — no error toast or card.
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("lets the caller leave a non-default team from the expanded roster", async () => {
    const leaveSpy = vi.fn();
    let left = false;
    mockOrg();
    useOrgTeamStore.setState({
      teams: [DEFAULT_TEAM, OPEN_TEAM].map(normalizeTeam),
    });
    server.use(
      getGetV2ListWorkspacesMockHandler(() => [
        DEFAULT_TEAM,
        { ...OPEN_TEAM, is_member: !left },
        { ...PRIVATE_TEAM, is_member: false },
      ]),
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane" }),
        teamMember({ user_id: "user-carl", name: "Carl", is_admin: true }),
      ]),
      getPostV2LeaveWorkspaceMockHandler(() => {
        leaveSpy();
        left = true;
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");
    const preview = await within(row).findByTestId("team-members-preview");

    // The caller's own row is the only one that exposes a Leave affordance.
    await userEvent.click(
      within(preview).getByTestId("team-preview-leave-button"),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Leave team" }),
    );

    await waitFor(() => {
      expect(leaveSpy).toHaveBeenCalledTimes(1);
    });
    // The create screens' team pickers stop offering the team at once.
    await waitFor(() => {
      expect(useOrgTeamStore.getState().teams.map((team) => team.id)).toEqual([
        DEFAULT_TEAM.id,
      ]);
    });
  });

  it("hides the roster Leave action on the auto-joined default team", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane" }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("General");
    const preview = await within(row).findByTestId("team-members-preview");

    await within(preview).findByText("Jane (you)");
    // Members are auto-joined to the default team, so leaving it is not offered.
    expect(
      within(preview).queryByTestId("team-preview-leave-button"),
    ).toBeNull();
  });

  it("promotes a team member to admin from the roster kebab, in the organization's scope", async () => {
    let sentBody: Record<string, unknown> | undefined;
    let sentTeamHeader: string | null | undefined;
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
        teamMember({ user_id: "user-bob", name: "Bob", is_admin: false }),
      ]),
      getPatchV2UpdateWorkspaceMemberRoleMockHandler(async (info) => {
        sentBody = (await info.request.json()) as Record<string, unknown>;
        sentTeamHeader = info.request.headers.get("X-Team-Id");
        return teamMember({ user_id: "user-bob", name: "Bob", is_admin: true });
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");
    const preview = await within(row).findByTestId("team-members-preview");

    const bobRow = (await within(preview).findByText("Bob")).closest(
      "li",
    ) as HTMLElement;
    fireEvent.pointerDown(
      within(bobRow).getByTestId("team-member-actions-button"),
      { button: 0 },
    );
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Promote to team admin" }),
    );

    await waitFor(() => {
      expect(sentBody).toBeDefined();
    });
    expect(sentBody).toEqual({ is_admin: true });
    expect(sentTeamHeader).toBeNull();
  });

  it("removes a team member from the roster kebab after confirmation", async () => {
    const removeSpy = vi.fn();
    mockOrg();
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "Jane", is_admin: true }),
        teamMember({ user_id: "user-bob", name: "Bob" }),
      ]),
      getDeleteV2RemoveMemberFromWorkspaceMockHandler(() => {
        removeSpy();
      }),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");
    const preview = await within(row).findByTestId("team-members-preview");

    const bobRow = (await within(preview).findByText("Bob")).closest(
      "li",
    ) as HTMLElement;
    fireEvent.pointerDown(
      within(bobRow).getByTestId("team-member-actions-button"),
      { button: 0 },
    );
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Remove from team" }),
    );

    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Remove member" }),
    );

    await waitFor(() => {
      expect(removeSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("hides roster management kebabs from a non-manager", async () => {
    // Caller is a plain org member (not admin/owner)...
    mockOrg({
      members: [
        { ...OWNER_MEMBER, user_id: "someone-else" },
        { ...BOB_MEMBER, user_id: OWNER_USER_ID },
      ],
    });
    // ...and a plain member of the team (own roster row is_admin=false).
    server.use(
      getGetV2ListWorkspaceMembersMockHandler([
        teamMember({ user_id: OWNER_USER_ID, name: "You", is_admin: false }),
        teamMember({ user_id: "user-carl", name: "Carl", is_admin: false }),
      ]),
    );
    render(<OrganizationSettingsPage />);

    await showTeamsTab();
    const row = await expandTeamMembers("Marketing");
    const preview = await within(row).findByTestId("team-members-preview");

    await within(preview).findByText("Carl");
    // No manage rights → other members' rows expose no kebab.
    expect(
      within(preview).queryByTestId("team-member-actions-button"),
    ).toBeNull();
  });
});
