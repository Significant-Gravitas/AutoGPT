import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_MEMBER,
  BILLING_MEMBER,
  OWNER_MEMBER,
  PLAIN_MEMBER,
  TEAM_ORG,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

const mockSearchParams = vi.hoisted(() => ({
  current: new URLSearchParams(),
}));
const routerReplace = vi.hoisted(() => vi.fn());
const routerPush = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useSearchParams: () => mockSearchParams.current,
    useRouter: () => ({
      push: routerPush,
      replace: routerReplace,
      prefetch: vi.fn(),
      back: vi.fn(),
      forward: vi.fn(),
      refresh: vi.fn(),
    }),
    usePathname: () => "/settings/organization",
    useParams: () => ({}),
  };
});

// An installation without payments has no Billing page, so Spend is its own.
const billing = vi.hoisted(() => ({ isBillingEnabled: false }));
vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => billing.isBillingEnabled,
  useBillingStatus: () => ({ ...billing, isResolved: true }),
}));

const toastSpy = vi.hoisted(() => vi.fn());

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

async function tabNames() {
  await screen.findByTestId("org-members-section");
  return screen.getAllByRole("tab").map((tab) => tab.textContent);
}

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("Organization settings by role", () => {
  beforeEach(() => {
    window.localStorage.clear();
    toastSpy.mockClear();
    routerReplace.mockClear();
    routerPush.mockClear();
    billing.isBillingEnabled = false;
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    mockSearchParams.current = new URLSearchParams();
    seedActiveOrg(TEAM_ORG);
  });

  it.each([
    ["a plain member", PLAIN_MEMBER],
    ["an admin", ADMIN_MEMBER],
    ["a billing manager", BILLING_MEMBER],
  ])("gives %s Members, Teams and Spend", async (_, viewer) => {
    mockOrg({ members: membersViewedAs(viewer) });
    render(<OrganizationSettingsPage />);

    expect(await tabNames()).toEqual(["Members", "Teams", "Spend"]);
  });

  it("leads from its Spend tab to Spend's page", async () => {
    mockOrg({ members: membersViewedAs(BILLING_MEMBER) });
    render(<OrganizationSettingsPage />);

    await userEvent
      .setup()
      .click(await screen.findByRole("tab", { name: "Spend" }));
    expect(routerPush).toHaveBeenCalledWith("/settings/spend");
  });

  it("opens Spend's page from its old address for a plain member", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    mockSearchParams.current = new URLSearchParams({ tab: "billing" });
    render(<OrganizationSettingsPage />);

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/settings/spend"),
    );
  });

  it("has no Spend where Billing holds it, and opens Billing from its old address", async () => {
    billing.isBillingEnabled = true;
    mockOrg({ members: membersViewedAs(OWNER_MEMBER) });
    mockSearchParams.current = new URLSearchParams({ tab: "billing" });
    render(<OrganizationSettingsPage />);

    expect(await tabNames()).toEqual(["Members", "Teams"]);
    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/settings/billing"),
    );
  });
});
