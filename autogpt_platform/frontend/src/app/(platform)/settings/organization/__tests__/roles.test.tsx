import { getPostV2CreateInvitationMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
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
vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useSearchParams: () => mockSearchParams.current,
    useRouter: () => ({
      push: vi.fn(),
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

// An installation without payments has no Billing page and keeps its Spend here.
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

const NO_FREE_SEATS =
  "All 3 seats on this organization's plan are taken by members and pending invitations. Ask AutoGPT to add seats, or revoke a pending invitation.";

async function tabNames() {
  await screen.findByTestId("org-profile-section");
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
    billing.isBillingEnabled = false;
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    mockSearchParams.current = new URLSearchParams();
    seedActiveOrg(TEAM_ORG);
  });

  it("gives a plain member General, Members, Teams and their Spend", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    render(<OrganizationSettingsPage />);

    expect(await tabNames()).toEqual(["General", "Members", "Teams", "Spend"]);
  });

  it("gives an admin Invitations and Spend", async () => {
    mockOrg({ members: membersViewedAs(ADMIN_MEMBER) });
    render(<OrganizationSettingsPage />);

    expect(await tabNames()).toEqual([
      "General",
      "Members",
      "Invitations",
      "Teams",
      "Spend",
    ]);
  });

  it("gives a billing manager Spend but not Invitations", async () => {
    mockOrg({ members: membersViewedAs(BILLING_MEMBER) });
    render(<OrganizationSettingsPage />);

    expect(await tabNames()).toEqual(["General", "Members", "Teams", "Spend"]);
    await userEvent.click(screen.getByRole("tab", { name: "Spend" }));
    expect(await screen.findByTestId("org-team-spend-section")).toBeDefined();
  });

  it("opens Spend from a ?tab=billing link for a plain member", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    mockSearchParams.current = new URLSearchParams({ tab: "billing" });
    render(<OrganizationSettingsPage />);

    const spendTab = await screen.findByRole("tab", { name: "Spend" });
    expect(spendTab.getAttribute("data-state")).toBe("active");
    expect(await screen.findByTestId("org-team-spend-section")).toBeDefined();
  });

  it("has no Spend where Billing holds it, and opens Billing from its old address", async () => {
    billing.isBillingEnabled = true;
    mockOrg({ members: membersViewedAs(OWNER_MEMBER) });
    mockSearchParams.current = new URLSearchParams({ tab: "billing" });
    render(<OrganizationSettingsPage />);

    expect(await tabNames()).toEqual([
      "General",
      "Members",
      "Invitations",
      "Teams",
    ]);
    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/settings/billing"),
    );
  });

  it("falls back to General when a ?tab=invitations link reaches a plain member", async () => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    mockSearchParams.current = new URLSearchParams({ tab: "invitations" });
    render(<OrganizationSettingsPage />);

    const generalTab = await screen.findByRole("tab", { name: "General" });
    expect(generalTab.getAttribute("data-state")).toBe("active");
    expect(screen.queryByTestId("org-invitations-section")).toBeNull();
  });

  it("offers an admin Resend and Revoke only on an invitation without a role", async () => {
    const plain: InvitationResponse = {
      id: "inv-plain",
      email: "plain@acme.test",
      is_admin: false,
      is_billing_manager: false,
      team_ids: [],
      expires_at: new Date("2026-08-01T00:00:00Z"),
      created_at: new Date("2026-07-01T00:00:00Z"),
    };
    const billing: InvitationResponse = {
      ...plain,
      id: "inv-billing",
      email: "billing@acme.test",
      is_billing_manager: true,
    };
    mockOrg({
      members: membersViewedAs(ADMIN_MEMBER),
      orgInvitations: [plain, billing],
    });
    render(<OrganizationSettingsPage />);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Invitations" }),
    );

    const row = async (email: string) =>
      within((await screen.findByText(email)).closest("li") as HTMLElement);
    const plainRow = await row("plain@acme.test");
    expect(plainRow.getByRole("button", { name: "Resend" })).toBeDefined();
    expect(plainRow.getByRole("button", { name: "Revoke" })).toBeDefined();
    const billingRow = await row("billing@acme.test");
    expect(billingRow.getByText("Billing manager")).toBeDefined();
    expect(billingRow.queryByRole("button")).toBeNull();
  });

  it("lets an admin invite plain members only, with no role picker", async () => {
    let sentBody: Record<string, unknown> | undefined;
    mockOrg({ members: membersViewedAs(ADMIN_MEMBER) });
    server.use(
      getPostV2CreateInvitationMockHandler(async (info) => {
        sentBody = (await info.request.json()) as Record<string, unknown>;
        return {
          id: "inv-admin",
          email: "new@acme.test",
          is_admin: false,
          is_billing_manager: false,
          token: "tok-admin",
          expires_at: new Date("2026-08-01T00:00:00Z"),
          created_at: new Date("2026-07-01T00:00:00Z"),
          team_ids: [],
        };
      }),
    );
    render(<OrganizationSettingsPage />);

    await userEvent.click(
      await screen.findByRole("tab", { name: "Invitations" }),
    );
    const section = await screen.findByTestId("org-invitations-section");
    expect(
      within(section).queryByRole("combobox", { name: "Role" }),
    ).toBeNull();

    await userEvent.type(
      within(section).getByPlaceholderText("teammate@example.com"),
      "new@acme.test",
    );
    await userEvent.click(
      within(section).getByRole("button", { name: "Invite" }),
    );

    await waitFor(() => {
      expect(sentBody).toMatchObject({
        email: "new@acme.test",
        is_admin: false,
        is_billing_manager: false,
      });
    });
  });

  it("shows the server's message when no seat is free for an invitation", async () => {
    mockOrg();
    server.use(
      http.post("*/api/orgs/:orgId/invitations", () =>
        HttpResponse.json({ detail: NO_FREE_SEATS }, { status: 409 }),
      ),
    );
    render(<OrganizationSettingsPage />);

    await userEvent.click(
      await screen.findByRole("tab", { name: "Invitations" }),
    );
    const section = await screen.findByTestId("org-invitations-section");
    await userEvent.type(
      within(section).getByPlaceholderText("teammate@example.com"),
      "new@acme.test",
    );
    await userEvent.click(
      within(section).getByRole("button", { name: "Invite" }),
    );

    expect(await within(section).findByRole("alert")).toBeDefined();
    expect(within(section).getByText(NO_FREE_SEATS)).toBeDefined();
    // The refusal stays on the form instead of a toast that disappears.
    expect(toastSpy).not.toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    );
  });
});
