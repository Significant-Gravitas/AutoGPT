import type { AnchorHTMLAttributes, ReactNode } from "react";
import {
  act,
  render,
  screen,
  fireEvent,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

// These cover the hosted billing UI, which self-hosted builds hide.
vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

type MockLinkProps = AnchorHTMLAttributes<HTMLAnchorElement> & {
  children: ReactNode;
  href: string;
};

const { usePathnameMock } = vi.hoisted(() => ({
  usePathnameMock: vi.fn(() => "/settings/billing"),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: usePathnameMock,
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

vi.mock("next/link", () => ({
  __esModule: true,
  default: function MockLink({ children, href, ...props }: MockLinkProps) {
    return (
      <a href={href} {...props}>
        {children}
      </a>
    );
  },
  useLinkStatus: () => ({ pending: false }),
}));

import {
  ADMIN_MEMBER,
  BILLING_MEMBER,
  PERSONAL_ORG,
  PLAIN_MEMBER,
  TEAM_ORG,
  TEAM_PLAN,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
  storeOrg,
} from "../organization/__tests__/fixtures";
import { SettingsMobileNav } from "../components/SettingsMobileNav/SettingsMobileNav";

describe("SettingsMobileNav", () => {
  beforeEach(() => {
    usePathnameMock.mockReturnValue("/settings/billing");
  });

  it("trigger shows the current page label", () => {
    render(<SettingsMobileNav />);

    const trigger = screen.getByRole("button", {
      name: /^Settings navigation, current:/,
    });
    expect(trigger.textContent).toContain("Billing");
  });

  // The organization's page has no item with organizations off, nor while
  // nobody knows whether they are on.
  it.each([
    ["are off", "false"],
    ["aren't known to be on", ""],
  ])(
    "names the section on the organization's page while they %s",
    async (_, flag) => {
      vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", flag);
      onTestFinished(() => void vi.unstubAllEnvs());
      usePathnameMock.mockReturnValue("/settings/organization");
      render(<SettingsMobileNav />);

      const trigger = screen.getByRole("button", {
        name: "Settings navigation",
      });
      expect(trigger.textContent).toBe("Settings");
      fireEvent.click(trigger);
      expect(
        await screen.findByRole("link", { name: "Profile" }),
      ).toBeDefined();
      expect(document.querySelector('[aria-current="page"]')).toBeNull();
    },
  );

  it("opens popover listing all 6 sections on click", async () => {
    render(<SettingsMobileNav />);

    fireEvent.click(
      screen.getByRole("button", { name: /^Settings navigation, current:/ }),
    );

    const labels = [
      "Profile",
      "Account",
      "Billing",
      "Integrations",
      "AutoGPT API Keys",
      "Creator Dashboard",
    ];
    for (const label of labels) {
      expect(
        await screen.findByRole("link", { name: new RegExp(label, "i") }),
      ).toBeDefined();
    }
  });

  it("selecting an item closes the popover", async () => {
    render(<SettingsMobileNav />);

    fireEvent.click(
      screen.getByRole("button", { name: /^Settings navigation, current:/ }),
    );

    const profileLink = await screen.findByRole("link", { name: /profile/i });
    fireEvent.click(profileLink);

    await waitFor(() => {
      expect(
        screen.queryByRole("link", { name: /creator dashboard/i }),
      ).toBeNull();
    });
  });

  describe("in an organization", () => {
    const width = window.innerWidth;

    beforeEach(() => {
      vi.useFakeTimers({
        toFake: ["Date"],
        now: new Date("2026-12-23T15:00:00Z"),
      });
      process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
      window.innerWidth = 390;
      seedActiveOrg(TEAM_ORG);
    });

    afterEach(() => {
      vi.useRealTimers();
      delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
      window.innerWidth = width;
      useOrgTeamStore.setState({ orgs: [], activeOrgID: null });
    });

    const WAITING = {
      id: "inv-1",
      email: "mei@acme.test",
      is_admin: false,
      is_billing_manager: false,
      team_ids: [],
      created_at: new Date("2026-12-21T16:00:00Z"),
      expires_at: new Date("2026-12-28T16:00:00Z"),
    };
    const LAPSED = {
      ...WAITING,
      id: "inv-2",
      expires_at: new Date("2026-12-21T16:00:00Z"),
    };

    async function openList(viewer: OrgMemberResponse, plan = TEAM_PLAN) {
      mockOrg({
        members: membersViewedAs(viewer),
        plan,
        orgInvitations: [WAITING, LAPSED],
      });
      render(<SettingsMobileNav />);
      fireEvent.click(
        screen.getByRole("button", { name: /^Settings navigation, current:/ }),
      );
      return within(await screen.findByRole("group", { name: "Acme Inc" }));
    }

    it.each([
      ["an admin", ADMIN_MEMBER, "Members2, 1 invited", "BillingTeam plan"],
      [
        "a billing manager",
        BILLING_MEMBER,
        "Members2, 1 invited",
        "BillingTeam plan",
      ],
      ["a member", PLAIN_MEMBER, "Members2", "BillingAcme Inc pays"],
    ])("answers %s beside each page", async (_, viewer, members, billing) => {
      const list = await openList(viewer);
      await waitFor(() =>
        expect(
          list.getAllByRole("link").map((link) => link.textContent),
        ).toEqual([members, billing]),
      );
    });

    it.each([
      ["ended" as const, "Plan ended"],
      ["grace" as const, "Plan ended"],
      ["canceled" as const, "Plan canceled"],
      ["none" as const, "No plan"],
    ])("says when the plan is %s", async (state, answer) => {
      const list = await openList(PLAIN_MEMBER, { ...TEAM_PLAN, state });
      expect(await list.findByText(answer)).toBeDefined();
    });

    it.each([
      ["/settings/organization", "Acme Inc / Members"],
      ["/settings/billing", "Acme Inc / Billing"],
      ["/settings/profile", "Profile"],
    ])("names whose page %s is on its button", (pathname, label) => {
      usePathnameMock.mockReturnValue(pathname);
      mockOrg();
      render(<SettingsMobileNav />);
      expect(
        screen.getByRole("button", {
          name: `Settings navigation, current: ${label}`,
        }),
      ).toBeDefined();
    });

    it("names no owner of your own pages in an organization called You", () => {
      usePathnameMock.mockReturnValue("/settings/profile");
      seedActiveOrg({ ...TEAM_ORG, name: "You" });
      mockOrg();
      render(<SettingsMobileNav />);
      expect(
        screen.getByRole("button", {
          name: "Settings navigation, current: Profile",
        }),
      ).toBeDefined();
    });

    it("stops counting an invitation when it runs out", async () => {
      vi.useRealTimers();
      vi.useFakeTimers({
        toFake: ["Date", "setTimeout", "clearTimeout"],
        now: new Date("2026-12-28T15:59:30Z"),
        shouldAdvanceTime: true,
      });
      const list = await openList(ADMIN_MEMBER);
      expect(await list.findByText("2, 1 invited")).toBeDefined();
      act(() => {
        vi.advanceTimersByTime(60_000);
      });
      expect(list.getByText("2")).toBeDefined();
    });

    it("says that the plan has ended when it does", async () => {
      const endsAt = new Date("2026-12-23T15:00:30Z");
      vi.useRealTimers();
      vi.useFakeTimers({
        toFake: [
          "Date",
          "setTimeout",
          "clearTimeout",
          "setInterval",
          "clearInterval",
        ],
        now: new Date("2026-12-23T15:00:00Z"),
        shouldAdvanceTime: true,
      });
      mockOrg({ members: membersViewedAs(ADMIN_MEMBER) });
      server.use(
        getGetV2GetOrganizationPlanMockHandler(() => ({
          ...TEAM_PLAN,
          state: Date.now() < endsAt.getTime() ? "active" : "ended",
          ends_at: endsAt,
        })),
      );
      render(<SettingsMobileNav />);
      fireEvent.click(
        screen.getByRole("button", { name: /^Settings navigation, current:/ }),
      );
      expect(await screen.findByText("Team plan")).toBeDefined();
      await act(() => vi.advanceTimersByTimeAsync(60_000));
      expect(await screen.findByText("Plan ended")).toBeDefined();
    });

    it("answers for somebody else's personal organization too", async () => {
      const theirs = { ...PERSONAL_ORG, id: "org-theirs", name: "Theirs" };
      useOrgTeamStore.setState({
        orgs: [storeOrg(PERSONAL_ORG), storeOrg(theirs)],
        activeOrgID: theirs.id,
        personalOrgID: PERSONAL_ORG.id,
        isLoaded: true,
      });
      mockOrg({ org: theirs });
      render(<SettingsMobileNav />);
      fireEvent.click(
        screen.getByRole("button", { name: /^Settings navigation, current:/ }),
      );
      expect(
        await screen.findByRole("group", { name: "Theirs" }),
      ).toBeDefined();
    });
  });
});
