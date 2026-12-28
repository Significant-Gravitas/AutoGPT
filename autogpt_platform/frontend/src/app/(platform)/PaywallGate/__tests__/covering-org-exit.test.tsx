import { getGetV2GetPersonalOrganizationContextResponseMock } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Someone a company's plan covers, with no plan of their own, opens their
// personal organization: "Choose your plan" says the company's plan covers
// their work there and offers to open it (ruling 12-20, item 11). The real
// gate and dialog decide, over the network (MSW), as in the hosted product;
// what happy-dom can't host is stood in for, as in PaywallModal.test.tsx.

const { router } = vi.hoisted(() => ({
  router: {
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  },
}));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/copilot",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));
vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: { ...actual.environment, isLocal: () => false },
  };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    isLoggedIn: true,
    validateSession: vi.fn().mockResolvedValue(true),
  }),
}));
vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
  useOnboarding: () => ({ isOnboardingComplete: true }),
}));
vi.mock("@/app/api/__generated__/endpoints/credits/credits", async (orig) => {
  const actual =
    await orig<
      typeof import("@/app/api/__generated__/endpoints/credits/credits")
    >();
  return {
    ...actual,
    useGetSubscriptionStatus: () => ({
      data: { tier: "NO_TIER", tier_costs: { PRO: 5000 } },
      isLoading: false,
      isFetching: false,
      refetch: vi.fn(),
    }),
  };
});
// Radix portals don't render in happy-dom: the dialog, named by its title.
function MockDialog({
  title,
  children,
  controlled,
}: {
  title: string;
  children: ReactNode;
  controlled?: { isOpen: boolean };
}) {
  if (controlled && !controlled.isOpen) return null;
  return (
    <div role="dialog" aria-label={title}>
      {children}
    </div>
  );
}
function MockDialogPart({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
MockDialog.Content = MockDialogPart;
MockDialog.Footer = MockDialogPart;
vi.mock("@/components/molecules/Dialog/Dialog", () => ({
  Dialog: MockDialog,
}));

import { PaywallGate } from "../PaywallGate";
import { TEAM_PLAN_REFRESH_MS } from "../useWaitingTeamPlan";

const PERSONAL_ORG = {
  id: "personal-org",
  name: "Pat's Org",
  slug: "pat",
  avatarUrl: null,
  isPersonal: true,
  memberCount: 1,
};
const COMPANY_ORG = {
  ...PERSONAL_ORG,
  id: "company-org",
  name: "Acme Inc",
  slug: "acme",
  isPersonal: false,
  memberCount: 12,
};

function covering(
  orgID: string | null,
  teamPlanWaiting: boolean | null = false,
  teamPlanName = "Acme",
) {
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json(
        getGetV2GetPersonalOrganizationContextResponseMock({
          id: PERSONAL_ORG.id,
          is_personal: true,
          covering_org_id: orgID,
          team_plan_waiting: teamPlanWaiting,
          team_plan_organization_name: teamPlanWaiting ? teamPlanName : null,
          team_plan_about: null,
        }),
      ),
    ),
  );
}

beforeEach(() => {
  router.replace.mockClear();
  localStorage.clear();
  useOrgTeamStore.setState({
    activeOrgID: PERSONAL_ORG.id,
    orgs: [PERSONAL_ORG, COMPANY_ORG],
    isLoaded: true,
  });
});
afterEach(() => {
  cleanup();
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: true });
});

describe("Choose your plan, in the personal organization of someone a company's plan covers", () => {
  it("names the company, and its button opens Home in the company's organization with no dialog", async () => {
    covering(COMPANY_ORG.id);
    render(<PaywallGate>protected</PaywallGate>);

    const dialog = await screen.findByRole("dialog", {
      name: "Choose your plan",
    });
    expect(
      await screen.findByText(
        "Acme Inc's plan covers your work there. Your personal organization needs a plan of its own.",
      ),
    ).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Open Acme Inc" }));

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
    await waitFor(() => expect(dialog.isConnected).toBe(false));
    expect(
      screen.queryByRole("dialog", { name: "Choose your plan" }),
    ).toBeNull();
  });

  it("names a company joined since the organizations were listed, once it reads them again", async () => {
    covering(COMPANY_ORG.id);
    // The server lists the company; this page listed the organizations before
    // the person joined it, on another device say.
    server.use(
      http.get("*/api/orgs", () =>
        HttpResponse.json(
          [PERSONAL_ORG, COMPANY_ORG].map((org) => ({
            id: org.id,
            name: org.name,
            slug: org.slug,
            avatar_url: null,
            is_personal: org.isPersonal,
            member_count: org.memberCount,
          })),
        ),
      ),
    );
    useOrgTeamStore.setState({ orgs: [PERSONAL_ORG] });
    render(<PaywallGate>protected</PaywallGate>);

    expect(
      await screen.findByText(
        "Acme Inc's plan covers your work there. Your personal organization needs a plan of its own.",
      ),
    ).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Open Acme Inc" }));

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
  });

  it("opens the organization form, under the plan's name, for a buyer whose team plan waits", async () => {
    covering(null, true);
    render(<PaywallGate>protected</PaywallGate>);

    expect(
      await screen.findByRole("dialog", { name: "Your team plan is ready" }),
    ).toBeDefined();
    const notice = screen.getByText(
      "Create your organization to start using it.",
    );
    // Nothing to buy beside it.
    expect(screen.queryByText("Choose your plan")).toBeNull();
    expect(screen.queryByRole("button", { name: "Start Pro" })).toBeNull();
    expect(
      screen.queryByRole("dialog", { name: "Create organization" }),
    ).toBeNull();
    fireEvent.click(
      within(notice.parentElement!).getByRole("button", {
        name: "Create organization",
      }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Create organization" }),
    );
    const name = dialog.getByLabelText("Name");
    expect(name).toHaveProperty("value", "Acme");
    expect(name).toHaveProperty("readOnly", true);
    expect(dialog.getByLabelText("URL slug")).toHaveProperty("value", "acme");
  });

  it("creates the organization of a plan whose name has no Latin letters", async () => {
    covering(null, true, "東京商事");
    let created: unknown = null;
    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        created = await request.json();
        return HttpResponse.json({
          id: "tokyo-org",
          name: "東京商事",
          slug: "team",
          avatar_url: null,
          description: null,
          is_personal: false,
          member_count: 1,
          created_at: "2026-12-22T10:00:00Z",
        });
      }),
    );
    render(<PaywallGate>protected</PaywallGate>);
    const notice = await screen.findByText(/Create your organization to start/);
    fireEvent.click(
      within(notice.parentElement!).getByRole("button", {
        name: "Create organization",
      }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Create organization" }),
    );
    fireEvent.click(
      dialog.getByRole("button", { name: "Create organization" }),
    );

    await waitFor(() =>
      expect(created).toEqual({
        name: "東京商事",
        slug: expect.stringMatching(/^team-[0-9a-f]{8}$/),
        description: null,
        for_team_plan: true,
      }),
    );
  });

  it("follows the plan while the paywall is open: a new name, a look that fails, then no plan", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      covering(null, true, "Acme");
      render(<PaywallGate>protected</PaywallGate>);
      const notice = await screen.findByText(
        /Create your organization to start/,
      );
      fireEvent.click(
        within(notice.parentElement!).getByRole("button", {
          name: "Create organization",
        }),
      );
      expect(await screen.findByDisplayValue("Acme")).toBeDefined();

      covering(null, true, "Globex");
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      expect(await screen.findByDisplayValue("Globex")).toBeDefined();

      let failed = 0;
      for (const answer of [
        () =>
          HttpResponse.json(
            getGetV2GetPersonalOrganizationContextResponseMock({
              id: PERSONAL_ORG.id,
              is_personal: true,
              covering_org_id: null,
              team_plan_waiting: null,
              team_plan_organization_name: null,
            }),
          ),
        () => HttpResponse.json({ detail: "Away" }, { status: 400 }),
      ]) {
        const before = failed;
        server.use(
          http.get("*/api/orgs/default", () => {
            failed += 1;
            return answer();
          }),
        );
        await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
        await waitFor(() => expect(failed).toBeGreaterThan(before));
        await vi.advanceTimersByTimeAsync(1_000);
        expect(screen.getByDisplayValue("Globex")).toBeDefined();
      }

      covering(null);
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      expect(
        await screen.findByRole("dialog", { name: "Choose your plan" }),
      ).toBeDefined();
      expect(
        screen.queryByText(/Create your organization to start/),
      ).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("says nothing of a company to someone no company's plan covers", async () => {
    covering(null);
    render(<PaywallGate>protected</PaywallGate>);

    expect(
      await screen.findByRole("dialog", { name: "Choose your plan" }),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Start Pro" }),
    ).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByText(/plan covers your work there/)).toBeNull(),
    );
    expect(screen.queryByRole("button", { name: /^Open / })).toBeNull();
    expect(screen.queryByText(/Create your organization/)).toBeNull();
  });
});
