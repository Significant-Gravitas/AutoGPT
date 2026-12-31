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
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListOrganizationMembersMockHandler401,
  getPostV2TransferOrganizationOwnershipMockHandler,
  getPostV2TransferOrganizationOwnershipMockHandler422,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";

import OrganizationSettingsPage from "../page";
import {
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

async function goToTab(name: "Members" | "Teams" | "Spend") {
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

  it("opens on Members, with the organization's own things above and below", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("org-members-section")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 1, name: "Acme Inc" }),
    ).toBeDefined();
    expect(screen.queryByText(/^Manage /)).toBeNull();
    expect(screen.queryByLabelText("URL slug")).toBeNull();
    expect(screen.getByTestId("org-danger-zone")).toBeDefined();

    const tabs = screen.getAllByRole("tab").map((tab) => tab.textContent);
    expect(tabs).toEqual(["Members", "Teams", "Spend"]);
    // Inactive tabs' sections stay unmounted until selected.
    expect(screen.queryByTestId("org-teams-section")).toBeNull();
    expect(screen.queryByTestId("org-team-spend-section")).toBeNull();
  });

  it("shows a team org's owner no shared memory settings, which the rollout leaves out", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("org-members-section")).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Shared memory" })).toBeNull();
    expect(screen.queryByText("Hold new memories for review")).toBeNull();
  });

  it("hides admin-only sections from a plain member", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    render(<OrganizationSettingsPage />);

    await screen.findByTestId("org-members-section");
    expect(screen.queryByTestId("org-danger-zone")).toBeNull();
    expect(screen.queryByRole("combobox", { name: "New owner" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Edit" })).toBeNull();

    // Every member sees the organization's teams, and their own spend.
    expect(screen.getByRole("tab", { name: "Teams" })).toBeDefined();
    expect(screen.getByRole("tab", { name: "Spend" })).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Remove/ })).toBeNull();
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

    await screen.findByTestId("org-members-section");
    expect(screen.queryByTestId("org-danger-zone")).toBeNull();
  });

  it("leaves another company's invitation out of this one's page", async () => {
    let asked = 0;
    mockOrg();
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => {
        asked += 1;
        return [PENDING_INVITATION_FROM_OTHER_ORG];
      }),
    );
    render(<OrganizationSettingsPage />);

    await screen.findByText("2 members");
    expect(asked).toBe(0);
    expect(screen.queryByText("Other Corp")).toBeNull();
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

  it.each(["profile", "invitations", "bogus"])(
    "opens Members from ?tab=%s",
    async (tab) => {
      mockOrg();
      mockSearchParams.current = new URLSearchParams({ tab });
      render(<OrganizationSettingsPage />);
      expect(await screen.findByTestId("org-members-section")).toBeDefined();
    },
  );

  it("opens the Teams tab a ?tab=teams link names", async () => {
    mockOrg();
    mockSearchParams.current = new URLSearchParams({ tab: "teams" });
    render(<OrganizationSettingsPage />);

    const teamsTab = await screen.findByRole("tab", { name: "Teams" });
    expect(teamsTab.getAttribute("data-state")).toBe("active");
    expect(await screen.findByTestId("org-teams-section")).toBeDefined();
  });
});
