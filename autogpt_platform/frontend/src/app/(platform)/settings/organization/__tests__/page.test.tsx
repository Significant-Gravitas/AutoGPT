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
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getDeleteV2DeleteOrganizationMockHandler,
  getDeleteV2DeleteOrganizationMockHandler422,
  getDeleteV2RemoveMemberFromOrganizationMockHandler,
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListOrganizationMembersMockHandler401,
  getGetV2ListWorkspacesMockHandler,
  getPatchV2UpdateMemberRoleMockHandler,
  getPatchV2UpdateOrganizationMockHandler,
  getPostV2TransferOrganizationOwnershipMockHandler,
  getPostV2TransferOrganizationOwnershipMockHandler422,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  getDeleteV2RevokeInvitationMockHandler,
  getGetV2ListPendingInvitationsForCurrentUserMockHandler,
  getGetV2ListPendingInvitationsMockHandler,
  getPostV2CreateInvitationMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { http, HttpResponse } from "msw";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  DEFAULT_TEAM,
  ENGINEERING_TEAM,
  MARKETING_TEAM,
  OTHER_ORG,
  OWNER_MEMBER,
  PENDING_INVITATION_FROM_OTHER_ORG,
  PERSONAL_ORG,
  PLAIN_MEMBER,
  TEAM_ORG,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
  storeOrg,
} from "./fixtures";

// Allow per-test override of the search params Next.js exposes to the page so
// the ?tab= deep-link can be exercised.
const mockSearchParams = vi.hoisted(() => ({
  current: new URLSearchParams(),
}));
vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useSearchParams: () => mockSearchParams.current,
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

// An installation without payments has no Billing page and keeps its Spend here.
vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => false,
  useBillingStatus: () => ({ isBillingEnabled: false, isResolved: true }),
}));

const toastSpy = vi.hoisted(() => vi.fn());

const dangerZoneToggle = vi.hoisted(() => ({ showDelete: false }));

vi.mock("../components/DangerZoneSection/helpers", () => ({
  get SHOW_DELETE_ORGANIZATION() {
    return dangerZoneToggle.showDelete;
  },
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return {
    ...actual,
    toast: (...args: Parameters<typeof actual.toast>) => toastSpy(...args),
  };
});

async function goToTab(
  name: "General" | "Members" | "Invitations" | "Teams" | "Spend",
) {
  await userEvent.click(await screen.findByRole("tab", { name }));
}

const ADDRESS = window.location.href;

afterEach(() => {
  // Clicking a tab writes it into the address.
  window.history.replaceState(null, "", ADDRESS);
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("OrganizationSettingsPage", () => {
  beforeEach(() => {
    window.localStorage.clear();
    toastSpy.mockClear();
    dangerZoneToggle.showDelete = false;
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    mockSearchParams.current = new URLSearchParams();
    seedActiveOrg(TEAM_ORG);
  });

  it("returns not found for a direct link when org settings are disabled", () => {
    let requests = 0;
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    server.use(
      getGetV2GetOrganizationDetailsMockHandler(() => {
        requests += 1;
        return TEAM_ORG;
      }),
      getGetV2ListOrganizationMembersMockHandler(() => {
        requests += 1;
        return [OWNER_MEMBER];
      }),
    );

    expect(() => render(<OrganizationSettingsPage />)).toThrow();
    expect(requests).toBe(0);
  });

  it("gives a team org's owner every tab, with profile and danger zone on General", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("org-profile-section")).toBeDefined();
    expect(screen.getByTestId("org-danger-zone")).toBeDefined();

    const tabs = screen.getAllByRole("tab").map((tab) => tab.textContent);
    expect(tabs).toEqual([
      "General",
      "Members",
      "Invitations",
      "Teams",
      "Spend",
    ]);
  });

  it("shows a team org's owner no shared memory settings, which the rollout leaves out", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("org-profile-section")).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Shared memory" })).toBeNull();
    expect(screen.queryByText("Hold new memories for review")).toBeNull();
  });

  it("keeps the members roster on the Members tab, separate from invitations", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    expect(await screen.findByText("2 members")).toBeDefined();
    expect(screen.getAllByTestId("org-member-row")).toHaveLength(2);
    expect(screen.getByText("Bob")).toBeDefined();
    expect(screen.queryByTestId("org-invitations-section")).toBeNull();

    await goToTab("Invitations");
    expect(await screen.findByTestId("org-invitations-section")).toBeDefined();
    expect(screen.getByPlaceholderText("teammate@example.com")).toBeDefined();
  });

  it("hides admin-only sections from a plain member", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    render(<OrganizationSettingsPage />);

    await screen.findByTestId("org-profile-section");
    expect(screen.queryByTestId("org-danger-zone")).toBeNull();
    expect(screen.queryByRole("combobox", { name: "New owner" })).toBeNull();
    expect(screen.queryByText("Save changes")).toBeNull();

    expect(screen.queryByRole("tab", { name: "Invitations" })).toBeNull();
    // Every member sees the organization's teams, and their own spend.
    expect(screen.getByRole("tab", { name: "Teams" })).toBeDefined();
    expect(screen.getByRole("tab", { name: "Spend" })).toBeDefined();

    await goToTab("Members");
    await screen.findByTestId("org-members-section");
    expect(screen.queryByTestId("org-invitations-section")).toBeNull();
    expect(screen.queryByRole("button", { name: /^Remove/ })).toBeNull();
  });

  it("sends an invitation from the invite form", async () => {
    const createSpy = vi.fn();
    mockOrg();
    server.use(
      getPostV2CreateInvitationMockHandler(() => {
        createSpy();
        return {
          id: "inv-1",
          email: "new@acme.test",
          is_admin: false,
          is_billing_manager: false,
          token: "tok-1",
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [],
        };
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    const emailInput = await screen.findByPlaceholderText(
      "teammate@example.com",
    );
    await userEvent.type(emailInput, "new@acme.test");
    await userEvent.click(screen.getByRole("button", { name: "Invite" }));

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("sends the chosen role's flags when the owner invites", async () => {
    let sentBody: Record<string, unknown> | undefined;
    mockOrg();
    server.use(
      getPostV2CreateInvitationMockHandler(async (info) => {
        sentBody = (await info.request.json()) as Record<string, unknown>;
        return {
          id: "inv-role",
          email: "new@acme.test",
          is_admin: true,
          is_billing_manager: false,
          token: "tok-role",
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [],
        };
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    await userEvent.type(
      await screen.findByPlaceholderText("teammate@example.com"),
      "new@acme.test",
    );
    fireEvent.click(screen.getByRole("combobox", { name: "Role" }));
    fireEvent.click(await screen.findByRole("option", { name: "Admin" }));
    await userEvent.click(screen.getByRole("button", { name: "Invite" }));

    await waitFor(() => {
      expect(sentBody).toBeDefined();
    });
    expect(sentBody).toMatchObject({
      email: "new@acme.test",
      is_admin: true,
      is_billing_manager: false,
    });
  });

  it("tells the owner an admin or billing invitation needs a verified address to accept", async () => {
    const hint =
      "They'll need a verified email address to accept. If they can't verify one, invite them as a member and give them the role once they've joined.";
    mockOrg();
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    await screen.findByPlaceholderText("teammate@example.com");
    expect(screen.queryByText(hint)).toBeNull();

    for (const role of ["Admin", "Billing manager", "Admin & billing"]) {
      fireEvent.click(screen.getByRole("combobox", { name: "Role" }));
      fireEvent.click(await screen.findByRole("option", { name: role }));
      expect(await screen.findByText(hint)).toBeDefined();
      // Read out with the select, not only shown beside it.
      expect(
        screen.getByRole("combobox", { name: "Role", description: hint }),
      ).toBeDefined();

      fireEvent.click(screen.getByRole("combobox", { name: "Role" }));
      fireEvent.click(await screen.findByRole("option", { name: "Member" }));
      await waitFor(() => expect(screen.queryByText(hint)).toBeNull());
    }
  });

  it("pre-assigns the selected teams when sending an invitation", async () => {
    let sentTeamIds: string[] | undefined;
    mockOrg();
    server.use(
      getGetV2ListWorkspacesMockHandler([
        DEFAULT_TEAM,
        MARKETING_TEAM,
        ENGINEERING_TEAM,
      ]),
      getPostV2CreateInvitationMockHandler(async (info) => {
        const body = (await info.request.json()) as { team_ids?: string[] };
        sentTeamIds = body.team_ids;
        return {
          id: "inv-2",
          email: "new@acme.test",
          is_admin: false,
          is_billing_manager: false,
          token: "tok-2",
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [MARKETING_TEAM.id, ENGINEERING_TEAM.id],
        };
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    await userEvent.click(
      await screen.findByRole("checkbox", { name: "Marketing" }),
    );
    await userEvent.click(
      screen.getByRole("checkbox", { name: "Engineering" }),
    );
    await userEvent.type(
      screen.getByPlaceholderText("teammate@example.com"),
      "new@acme.test",
    );
    await userEvent.click(screen.getByRole("button", { name: "Invite" }));

    await waitFor(() => {
      expect(sentTeamIds).toBeDefined();
    });
    expect(sentTeamIds).toEqual(
      expect.arrayContaining([MARKETING_TEAM.id, ENGINEERING_TEAM.id]),
    );
    expect(sentTeamIds).toHaveLength(2);
    expect(sentTeamIds).not.toContain(DEFAULT_TEAM.id);
  });

  it("hides the team selector when the org has only the default team", async () => {
    let teamsServed = () => {};
    const teamsAnswered = new Promise<void>((resolve) => {
      teamsServed = resolve;
    });
    mockOrg();
    server.use(
      getGetV2ListWorkspacesMockHandler(() => {
        teamsServed();
        return [DEFAULT_TEAM];
      }),
      // Answer the invitation list only after the team list, so the empty
      // list showing means the team list has already arrived.
      getGetV2ListPendingInvitationsMockHandler(async () => {
        await teamsAnswered;
        return [];
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    await screen.findByText("No pending invitations.");
    // The default team is auto-joined, so with no other teams there is nothing
    // to pre-assign — the selector must not render.
    expect(screen.queryByText("Pre-assign to teams")).toBeNull();
    expect(
      screen.queryByRole("group", { name: "Pre-assign to teams" }),
    ).toBeNull();
  });

  it("spells out assigned team names on a pending invitation", async () => {
    mockOrg({
      orgInvitations: [
        {
          id: "inv-teams",
          email: "new@acme.test",
          is_admin: false,
          is_billing_manager: false,
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [MARKETING_TEAM.id, ENGINEERING_TEAM.id],
        },
      ],
    });
    server.use(
      getGetV2ListWorkspacesMockHandler([
        DEFAULT_TEAM,
        MARKETING_TEAM,
        ENGINEERING_TEAM,
      ]),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    const row = await screen.findByTestId("org-invitation-row");
    expect(await within(row).findByText("Marketing")).toBeDefined();
    expect(within(row).getByText("Engineering")).toBeDefined();
    expect(within(row).queryByText(/\+\d+ teams?/)).toBeNull();
    expect(within(row).getByText(/Expires/).textContent).not.toContain(
      "Marketing",
    );
  });

  it("lets an invitee accept from their list, and takes them into the organization", async () => {
    let acceptedId = "";
    mockOrg({ myInvitations: [PENDING_INVITATION_FROM_OTHER_ORG] });
    server.use(
      http.post(
        "/api/proxy/api/invitations/by-id/:invitationId/accept",
        ({ params }) => {
          acceptedId = String(params.invitationId);
          return HttpResponse.json({
            orgId: OTHER_ORG.id,
            message: "Invitation accepted",
          });
        },
      ),
      http.get("/api/proxy/api/orgs", () =>
        HttpResponse.json([TEAM_ORG, OTHER_ORG]),
      ),
    );
    render(<OrganizationSettingsPage />);

    const section = await screen.findByTestId("my-invitations-section");
    expect(within(section).getByText("Other Corp")).toBeDefined();
    await userEvent.click(
      within(section).getByRole("button", {
        name: "Accept the invitation to Other Corp",
      }),
    );

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(OTHER_ORG.id),
    );
    expect(acceptedId).toBe(PENDING_INVITATION_FROM_OTHER_ORG.id);
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({ title: "You joined Other Corp" }),
    );
  });

  it("lets an invitee decline from their list", async () => {
    let declinedId = "";
    let invitations = [PENDING_INVITATION_FROM_OTHER_ORG];
    mockOrg();
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler(
        () => invitations,
      ),
      http.post(
        "/api/proxy/api/invitations/by-id/:invitationId/decline",
        ({ params }) => {
          declinedId = String(params.invitationId);
          invitations = [];
          return new HttpResponse(null, { status: 204 });
        },
      ),
    );
    render(<OrganizationSettingsPage />);

    const section = await screen.findByTestId("my-invitations-section");
    await userEvent.click(
      within(section).getByRole("button", {
        name: "Decline the invitation to Other Corp",
      }),
    );

    await waitFor(() =>
      expect(screen.queryByTestId("my-invitations-section")).toBeNull(),
    );
    expect(declinedId).toBe(PENDING_INVITATION_FROM_OTHER_ORG.id);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM_ORG.id);
  });

  it("says why an invitation can't be answered from the list", async () => {
    const refusal =
      "Verify your email address to answer invitations here, or open the invitation's link. If it makes you an admin or billing manager and you can't verify your address, ask whoever invited you to invite you as a member and then give you the role.";
    mockOrg({ myInvitations: [PENDING_INVITATION_FROM_OTHER_ORG] });
    server.use(
      http.post("/api/proxy/api/invitations/by-id/:invitationId/accept", () =>
        HttpResponse.json({ detail: refusal }, { status: 403 }),
      ),
    );
    render(<OrganizationSettingsPage />);

    const section = await screen.findByTestId("my-invitations-section");
    await userEvent.click(
      within(section).getByRole("button", {
        name: "Accept the invitation to Other Corp",
      }),
    );

    expect((await within(section).findByRole("alert")).textContent).toBe(
      refusal,
    );
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM_ORG.id);
  });
  it("shows an error when the members query fails", async () => {
    mockOrg();
    server.use(getGetV2ListOrganizationMembersMockHandler401());
    render(<OrganizationSettingsPage />);

    expect(
      await screen.findByText("We couldn't load Acme Inc's settings."),
    ).toBeDefined();
    expect(screen.queryByTestId("org-members-section")).toBeNull();
  });

  it("only shows a loading state on the invitation being revoked", async () => {
    let releaseRevoke = () => {};
    const revokeInFlight = new Promise<void>((resolve) => {
      releaseRevoke = resolve;
    });
    mockOrg({
      orgInvitations: [
        {
          id: "inv-1",
          email: "first@acme.test",
          is_admin: false,
          is_billing_manager: false,
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [],
        },
        {
          id: "inv-2",
          email: "second@acme.test",
          is_admin: false,
          is_billing_manager: false,
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [],
        },
      ],
    });
    server.use(
      getDeleteV2RevokeInvitationMockHandler(async () => {
        await revokeInFlight;
        return undefined;
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Invitations");
    const rows = await screen.findAllByTestId("org-invitation-row");
    expect(rows).toHaveLength(2);

    await userEvent.click(
      within(rows[0]).getByRole("button", { name: "Revoke" }),
    );

    await waitFor(() => {
      const revoking = within(rows[0]).getByRole("button", {
        name: "Revoke",
      }) as HTMLButtonElement;
      expect(revoking.disabled).toBe(true);
    });
    const untouched = within(rows[1]).getByRole("button", {
      name: "Revoke",
    }) as HTMLButtonElement;
    expect(untouched.disabled).toBe(false);

    releaseRevoke();
    await waitFor(() => {
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ variant: "success" }),
      );
    });
  });

  it("removes a member after confirmation", async () => {
    const removeSpy = vi.fn();
    mockOrg();
    server.use(
      getDeleteV2RemoveMemberFromOrganizationMockHandler(() => {
        removeSpy();
        return undefined;
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    await screen.findByText("Bob");
    await userEvent.click(screen.getByRole("button", { name: "Remove Bob" }));
    const dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByText(/^Remove Bob \(bob@acme\.test\) from/),
    ).toBeDefined();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Remove member" }),
    );

    await waitFor(() => {
      expect(removeSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("transfers ownership to a selected member and drops the ex-owner's controls", async () => {
    let sentNewOwnerId: string | undefined;
    let ownershipTransferred = false;
    mockOrg();
    server.use(
      getGetV2ListOrganizationMembersMockHandler(() =>
        ownershipTransferred
          ? [
              { ...OWNER_MEMBER, is_owner: false },
              { ...PLAIN_MEMBER, is_owner: true, is_admin: true },
            ]
          : [OWNER_MEMBER, PLAIN_MEMBER],
      ),
      getPostV2TransferOrganizationOwnershipMockHandler(
        async (info: { request: Request }) => {
          const body = (await info.request.json()) as { new_owner_id?: string };
          sentNewOwnerId = body.new_owner_id;
          ownershipTransferred = true;
        },
      ),
    );
    render(<OrganizationSettingsPage />);

    const dangerZone = await screen.findByTestId("org-danger-zone");
    fireEvent.click(
      within(dangerZone).getByRole("combobox", { name: "New owner" }),
    );
    fireEvent.click(await screen.findByRole("option", { name: "Bob" }));
    await userEvent.click(
      within(dangerZone).getByRole("button", { name: "Transfer" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Transfer ownership" }),
    );

    await waitFor(() => {
      expect(sentNewOwnerId).toBe(PLAIN_MEMBER.user_id);
    });
    // The refetch re-runs role gating: the ex-owner loses the danger zone.
    await waitFor(() => {
      expect(screen.queryByTestId("org-danger-zone")).toBeNull();
    });
  });

  it("tells the owner they stay an admin and that only the new owner can hand it back", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    const dangerZone = await screen.findByTestId("org-danger-zone");
    expect(
      within(dangerZone).getByText(
        "Hand this organization to another member. You stay in it as an " +
          "admin, and only the new owner can hand it back.",
      ),
    ).toBeDefined();
    fireEvent.click(
      within(dangerZone).getByRole("combobox", { name: "New owner" }),
    );
    fireEvent.click(await screen.findByRole("option", { name: "Bob" }));
    await userEvent.click(
      within(dangerZone).getByRole("button", { name: "Transfer" }),
    );

    const dialog = await screen.findByRole("dialog", {
      name: "Transfer ownership of Acme Inc?",
    });
    expect(
      within(dialog).getByText(
        "Bob (bob@acme.test) will become the owner of Acme Inc and gain " +
          "admin access. You will stop being the owner. Only Bob can transfer " +
          "it back.",
      ),
    ).toBeDefined();
  });

  it("keeps transfer ownership in the danger zone and hides deleting the organization", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    const dangerZone = await screen.findByTestId("org-danger-zone");
    expect(
      within(dangerZone).getByRole("combobox", { name: "New owner" }),
    ).toBeDefined();
    expect(
      within(dangerZone).getByRole("button", { name: "Transfer" }),
    ).toBeDefined();
    expect(
      within(dangerZone).queryByRole("button", { name: "Delete organization" }),
    ).toBeNull();
    expect(
      within(dangerZone).queryByText("Delete this organization"),
    ).toBeNull();
  });

  it("deletes the organization and falls back to the personal org", async () => {
    dangerZoneToggle.showDelete = true;
    let deleteRequested = false;
    useOrgTeamStore.setState({
      orgs: [storeOrg(TEAM_ORG), storeOrg(PERSONAL_ORG)],
    });
    mockOrg();
    server.use(
      getDeleteV2DeleteOrganizationMockHandler(() => {
        deleteRequested = true;
      }),
    );
    render(<OrganizationSettingsPage />);

    const dangerZone = await screen.findByTestId("org-danger-zone");
    await userEvent.click(
      within(dangerZone).getByRole("button", { name: "Delete organization" }),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Delete organization" }),
    );

    await waitFor(() => {
      expect(deleteRequested).toBe(true);
    });
    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    });
    expect(useOrgTeamStore.getState().orgs.map((org) => org.id)).not.toContain(
      TEAM_ORG.id,
    );
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({ variant: "success" }),
    );
  });

  it("shows an error toast when deleting the organization fails", async () => {
    dangerZoneToggle.showDelete = true;
    mockOrg();
    server.use(getDeleteV2DeleteOrganizationMockHandler422());
    render(<OrganizationSettingsPage />);

    const dangerZone = await screen.findByTestId("org-danger-zone");
    await userEvent.click(
      within(dangerZone).getByRole("button", { name: "Delete organization" }),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Delete organization" }),
    );

    await waitFor(() => {
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Failed to delete organization",
          variant: "destructive",
        }),
      );
    });
  });

  it("shows an error toast when the ownership transfer fails", async () => {
    mockOrg();
    server.use(getPostV2TransferOrganizationOwnershipMockHandler422());
    render(<OrganizationSettingsPage />);

    const dangerZone = await screen.findByTestId("org-danger-zone");
    fireEvent.click(
      within(dangerZone).getByRole("combobox", { name: "New owner" }),
    );
    fireEvent.click(await screen.findByRole("option", { name: "Bob" }));
    await userEvent.click(
      within(dangerZone).getByRole("button", { name: "Transfer" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Transfer ownership" }),
    );

    await waitFor(() => {
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Failed to transfer ownership",
          variant: "destructive",
        }),
      );
    });
  });

  it("hides the transfer control when the owner is the only member", async () => {
    dangerZoneToggle.showDelete = true;
    mockOrg({ members: [OWNER_MEMBER] });
    render(<OrganizationSettingsPage />);

    await screen.findByTestId("org-danger-zone");
    expect(screen.queryByRole("combobox", { name: "New owner" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Transfer" })).toBeNull();
  });

  it("leaves the danger zone out when the owner is the only member and deleting is hidden", async () => {
    mockOrg({ members: [OWNER_MEMBER] });
    render(<OrganizationSettingsPage />);

    // The Invitations tab needs the caller's role, so the members have loaded.
    await screen.findByRole("tab", { name: "Invitations" });
    expect(screen.queryByTestId("org-danger-zone")).toBeNull();
  });

  it("updates the org profile", async () => {
    const patchSpy = vi.fn();
    mockOrg();
    server.use(
      getPatchV2UpdateOrganizationMockHandler(() => {
        patchSpy();
        return { ...TEAM_ORG, name: "Acme Corp" };
      }),
    );
    render(<OrganizationSettingsPage />);

    const nameInput = await screen.findByLabelText("Name");
    await userEvent.clear(nameInput);
    await userEvent.type(nameInput, "Acme Corp");
    await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => {
      expect(patchSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("shows the owner each member's current role in the dropdown for every flag pair", async () => {
    mockOrg({
      members: [
        OWNER_MEMBER,
        PLAIN_MEMBER,
        BILLING_MEMBER,
        ADMIN_MEMBER,
        ADMIN_BILLING_MEMBER,
      ],
    });
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    await screen.findByText("Bob");

    function roleFor(name: string) {
      return within(
        screen.getByText(name).closest("li") as HTMLElement,
      ).getByRole("combobox");
    }

    expect(roleFor("Bob").textContent?.trim()).toBe("Member");
    expect(roleFor("Billy").textContent?.trim()).toBe("Billing manager");
    expect(roleFor("Adam").textContent?.trim()).toBe("Admin");
    expect(roleFor("Abby").textContent?.trim()).toBe("Admin & billing");
  });

  it("PATCHes both flags (admin false, billing true) when the role becomes billing manager", async () => {
    let sentBody: Record<string, unknown> | undefined;
    mockOrg();
    server.use(
      getPatchV2UpdateMemberRoleMockHandler(async (info) => {
        sentBody = (await info.request.json()) as Record<string, unknown>;
        return { ...PLAIN_MEMBER, is_billing_manager: true };
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    const bobRow = (await screen.findByText("Bob")).closest(
      "li",
    ) as HTMLElement;
    fireEvent.click(
      within(bobRow).getByRole("combobox", { name: "Role for Bob" }),
    );
    fireEvent.click(
      await screen.findByRole("option", { name: "Billing manager" }),
    );

    await waitFor(() => {
      expect(sentBody).toBeDefined();
    });
    // Admin and billing are disjoint: switching to billing manager must clear
    // admin and set billing, sending both flags in one PATCH.
    expect(sentBody).toEqual({ is_admin: false, is_billing_manager: true });
    await waitFor(() => {
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ variant: "success" }),
      );
    });
  });

  it("PATCHes both flags true when the role becomes admin & billing", async () => {
    let sentBody: Record<string, unknown> | undefined;
    mockOrg();
    server.use(
      getPatchV2UpdateMemberRoleMockHandler(async (info) => {
        sentBody = (await info.request.json()) as Record<string, unknown>;
        return { ...PLAIN_MEMBER, is_admin: true, is_billing_manager: true };
      }),
    );
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    const bobRow = (await screen.findByText("Bob")).closest(
      "li",
    ) as HTMLElement;
    fireEvent.click(
      within(bobRow).getByRole("combobox", { name: "Role for Bob" }),
    );
    fireEvent.click(
      await screen.findByRole("option", { name: "Admin & billing" }),
    );

    await waitFor(() => {
      expect(sentBody).toEqual({ is_admin: true, is_billing_manager: true });
    });
  });

  it("shows a static Owner badge and no role dropdown for the org owner", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    const section = await screen.findByTestId("org-members-section");
    const janeRow = (await within(section).findByText(/Jane/)).closest(
      "li",
    ) as HTMLElement;
    expect(within(janeRow).getByText("Owner")).toBeDefined();
    expect(within(janeRow).queryByRole("combobox")).toBeNull();
  });

  it("shows a read-only role badge (not a dropdown) to a plain member", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER, [BILLING_MEMBER]) });
    render(<OrganizationSettingsPage />);

    await goToTab("Members");
    const section = await screen.findByTestId("org-members-section");
    const billyRow = (await within(section).findByText("Billy")).closest(
      "li",
    ) as HTMLElement;
    expect(within(billyRow).getByText("Billing manager")).toBeDefined();
    expect(within(billyRow).queryByRole("combobox")).toBeNull();
  });

  it("defaults to the General tab", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    const generalTab = await screen.findByRole("tab", { name: "General" });
    expect(generalTab.getAttribute("data-state")).toBe("active");
    expect(screen.getByTestId("org-profile-section")).toBeDefined();
    // Inactive tabs' sections stay unmounted until selected.
    expect(screen.queryByTestId("org-members-section")).toBeNull();
    expect(screen.queryByTestId("org-invitations-section")).toBeNull();
    expect(screen.queryByTestId("org-team-spend-section")).toBeNull();
  });

  it("reveals the members roster when the Members tab is selected", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    await screen.findByTestId("org-profile-section");
    await goToTab("Members");

    expect(await screen.findByTestId("org-members-section")).toBeDefined();
    expect(screen.queryByTestId("org-invitations-section")).toBeNull();
  });

  it("reveals the invite form when the Invitations tab is selected", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    await screen.findByTestId("org-profile-section");
    await goToTab("Invitations");

    expect(await screen.findByTestId("org-invitations-section")).toBeDefined();
    expect(screen.getByPlaceholderText("teammate@example.com")).toBeDefined();
    expect(screen.queryByTestId("org-members-section")).toBeNull();
  });

  it("keeps the invitation banner visible from every tab", async () => {
    mockOrg({ myInvitations: [PENDING_INVITATION_FROM_OTHER_ORG] });
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("my-invitations-section")).toBeDefined();
    await goToTab("Members");
    expect(screen.getByTestId("my-invitations-section")).toBeDefined();
    await goToTab("Invitations");
    expect(screen.getByTestId("my-invitations-section")).toBeDefined();
    await goToTab("Spend");
    expect(screen.getByTestId("my-invitations-section")).toBeDefined();
  });

  it("opens the tab a ?tab= deep link names", async () => {
    mockOrg();
    mockSearchParams.current = new URLSearchParams({ tab: "members" });
    render(<OrganizationSettingsPage />);

    const membersTab = await screen.findByRole("tab", { name: "Members" });
    expect(membersTab.getAttribute("data-state")).toBe("active");
    expect(await screen.findByTestId("org-members-section")).toBeDefined();
  });

  it("follows a link to another tab while the page is open", async () => {
    mockOrg();
    mockSearchParams.current = new URLSearchParams({ tab: "teams" });
    const { rerender } = render(<OrganizationSettingsPage />);
    expect(await screen.findByTestId("org-teams-section")).toBeDefined();

    mockSearchParams.current = new URLSearchParams({ tab: "members" });
    rerender(<OrganizationSettingsPage />);
    expect(await screen.findByTestId("org-members-section")).toBeDefined();
    expect(screen.queryByTestId("org-teams-section")).toBeNull();
  });

  it("opens a clicked tab, and still follows a link after it", async () => {
    mockOrg();
    mockSearchParams.current = new URLSearchParams({ tab: "members" });
    const { rerender } = render(<OrganizationSettingsPage />);
    await screen.findByTestId("org-members-section");

    await goToTab("Teams");
    expect(await screen.findByTestId("org-teams-section")).toBeDefined();
    expect(window.location.search).toBe("?tab=teams");

    // The address now names the clicked tab, so the same link is a change.
    mockSearchParams.current = new URLSearchParams(window.location.search);
    rerender(<OrganizationSettingsPage />);
    expect(screen.getByTestId("org-teams-section")).toBeDefined();
    mockSearchParams.current = new URLSearchParams({ tab: "members" });
    rerender(<OrganizationSettingsPage />);
    expect(await screen.findByTestId("org-members-section")).toBeDefined();
  });

  it("opens the Teams tab a ?tab=teams link names", async () => {
    mockOrg();
    mockSearchParams.current = new URLSearchParams({ tab: "teams" });
    render(<OrganizationSettingsPage />);

    const teamsTab = await screen.findByRole("tab", { name: "Teams" });
    expect(teamsTab.getAttribute("data-state")).toBe("active");
    expect(await screen.findByTestId("org-teams-section")).toBeDefined();
  });

  it("ignores an unknown ?tab= value and falls back to the General default", async () => {
    mockOrg();
    mockSearchParams.current = new URLSearchParams({ tab: "bogus" });
    render(<OrganizationSettingsPage />);

    const generalTab = await screen.findByRole("tab", { name: "General" });
    expect(generalTab.getAttribute("data-state")).toBe("active");
  });
});
