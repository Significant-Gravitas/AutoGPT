import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListOrganizationMembersMockHandler401,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";

import OrganizationSettingsPage from "../page";
import {
  OWNER_MEMBER,
  PENDING_INVITATION_FROM_OTHER_ORG,
  PLAIN_MEMBER,
  TEAM_ORG,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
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

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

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
    expect(screen.queryByText(/danger zone|delete/i)).toBeNull();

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
