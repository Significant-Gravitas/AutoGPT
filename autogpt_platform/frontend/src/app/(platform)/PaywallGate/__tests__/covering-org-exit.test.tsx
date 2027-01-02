import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetV2GetPersonalOrganizationContextResponseMock } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { INVITATION_PARAM } from "@/components/contextual/InvitationSheet/helpers";
import { InvitationSheet } from "@/components/contextual/InvitationSheet/InvitationSheet";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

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
const page = vi.hoisted(() => ({ path: "/copilot" }));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => page.path,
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
    user: { id: "user-pat", email: "pat@acme.test", user_metadata: {} },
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
  isDismissible = true,
}: {
  title: ReactNode;
  children: ReactNode;
  controlled?: { isOpen: boolean; set: (open: boolean) => void };
  isDismissible?: boolean;
}) {
  if (controlled && !controlled.isOpen) return null;
  return (
    <div role="dialog" aria-labelledby="title" data-dismissible={isDismissible}>
      <h2 id="title">{title}</h2>
      {children}
      <button onClick={() => controlled?.set(false)}>✕</button>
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

const TEAM_PLAN = "Your team plan is ready";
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

let looksAtThePlan = 0;

function covering(
  orgID: string | null,
  teamPlanWaiting: boolean | null = false,
  teamPlanName: string | null = "Acme",
  seats = 15,
) {
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    http.get("*/api/orgs/default", () => {
      looksAtThePlan += 1;
      return HttpResponse.json(
        getGetV2GetPersonalOrganizationContextResponseMock({
          id: PERSONAL_ORG.id,
          is_personal: true,
          covering_org_id: orgID,
          team_plan_waiting: teamPlanWaiting,
          team_plan_organization_name: teamPlanWaiting ? teamPlanName : null,
          team_plan_about: null,
          team_plan_terms: teamPlanWaiting
            ? {
                tier: "BUSINESS",
                seats,
                ends_at: null,
                credits: 0,
                version: seats === 15 ? "as-shown" : `with ${seats} seats`,
              }
            : null,
        }),
      );
    }),
  );
}

beforeEach(() => {
  router.replace.mockClear();
  router.push.mockClear();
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
        "Acme Inc's plan covers your work there. Your personal account needs a plan of its own.",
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
        "Acme Inc's plan covers your work there. Your personal account needs a plan of its own.",
      ),
    ).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Open Acme Inc" }));

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
  });

  it("shows the plan and its organization's form, under the name it was set up for, to a buyer whose team plan waits", async () => {
    covering(null, true);
    render(<PaywallGate>protected</PaywallGate>);

    expect(
      await screen.findByRole("dialog", { name: TEAM_PLAN }),
    ).toBeDefined();
    expect(
      screen.getAllByText("Set up by AutoGPT for pat@acme.test"),
    ).not.toHaveLength(0);
    // Nothing to buy beside it.
    expect(screen.queryByText("Choose your plan")).toBeNull();
    expect(screen.queryByRole("button", { name: "Start Pro" })).toBeNull();
    expect(screen.getByText("Acme")).toBeDefined();
    expect(
      screen.getByText("AutoGPT set this name. You can rename it afterwards."),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Create Acme" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Log out" })).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "See personal plans" }));
    expect(router.replace).toHaveBeenCalledWith("/settings/billing");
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
    fireEvent.click(
      await screen.findByRole("button", { name: "Create 東京商事" }),
    );

    await waitFor(() =>
      expect(created).toEqual({
        name: "東京商事",
        slug: expect.stringMatching(/^team-[0-9a-f]{8}$/),
        description: null,
        for_team_plan: true,
        team_plan_version: "as-shown",
      }),
    );
  });

  it("follows the plan while the paywall is open: a new name, a look that fails, then no plan", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      covering(null, true, "Acme");
      render(<PaywallGate>protected</PaywallGate>);
      expect(
        await screen.findByRole("button", { name: "Create Acme" }),
      ).toBeDefined();

      covering(null, true, "Globex");
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      expect(
        await screen.findByRole("button", { name: "Create Globex" }),
      ).toBeDefined();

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
        expect(
          screen.getByRole("button", { name: "Create Globex" }),
        ).toBeDefined();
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

  describe("with an invitation waiting", () => {
    beforeEach(() => {
      vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
      server.use(
        getGetV2ListPendingInvitationsForCurrentUserMockHandler([
          {
            id: "inv-northwind",
            org_id: "org-northwind",
            org_name: "Northwind",
            org_slug: "northwind",
            is_admin: false,
            is_billing_manager: false,
            expires_at: new Date("2026-12-29T17:00:00Z"),
            created_at: new Date("2026-12-21T12:00:00Z"),
          },
        ]),
      );
    });
    afterEach(() => {
      page.path = "/copilot";
      vi.unstubAllEnvs();
    });

    it.each([
      [true, TEAM_PLAN, "Or start your own"],
      [false, "Choose your plan", "Northwind pays for the work you do there."],
    ])(
      "offers it when a team plan waits: %s, and opens it over Home",
      async (hasTeamPlan, name, words) => {
        covering(null, hasTeamPlan);
        render(<PaywallGate>protected</PaywallGate>);

        expect(await screen.findByText(words)).toBeDefined();
        expect(screen.getByRole("dialog", { name })).toBeDefined();
        fireEvent.click(
          screen.getByRole("button", {
            name: "View the invitation to Northwind",
          }),
        );
        expect(router.push).toHaveBeenCalledWith(
          "/home?invitation=inv-northwind",
        );
      },
    );

    /** Sends Acme, whose answer waits until `finish`. */
    async function startCreating(status: number, detail: string) {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      onTestFinished(() => void vi.useRealTimers());
      let finish = () => {};
      const creating = new Promise<void>((resolve) => {
        finish = resolve;
      });
      onTestFinished(() => finish());
      covering(null, true, "Acme");
      server.use(
        http.post("*/api/orgs", async () => {
          await creating;
          return HttpResponse.json({ detail }, { status });
        }),
      );
      render(<PaywallGate>protected</PaywallGate>);
      fireEvent.click(
        await screen.findByRole("button", { name: "Create Acme" }),
      );
      const view = await screen.findByRole("button", {
        name: "View the invitation to Northwind",
      });
      await waitFor(() => expect(view.hasAttribute("disabled")).toBe(true));
      return { finish, view };
    }

    it("leads to no personal plan while it is being created, though the plan goes meanwhile", async () => {
      const { finish, view } = await startCreating(500, "Down");
      covering(null);
      const looks = looksAtThePlan;
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      await waitFor(() => expect(looksAtThePlan).toBeGreaterThan(looks));
      await vi.advanceTimersByTimeAsync(1_000);

      const paywall = screen.getByRole("dialog", { name: TEAM_PLAN });
      expect(paywall.dataset.dismissible).toBe("false");
      expect(screen.queryByRole("button", { name: "Start Pro" })).toBeNull();
      expect(view.hasAttribute("disabled")).toBe(true);
      const personal = screen.getByRole("button", {
        name: "See personal plans",
      });
      expect(personal.hasAttribute("disabled")).toBe(true);
      fireEvent.click(screen.getByRole("button", { name: "✕" }));
      expect(router.replace).not.toHaveBeenCalled();

      finish();
      await screen.findByRole("dialog", { name: "Choose your plan" });
      expect(screen.getByRole("dialog").dataset.dismissible).toBe("true");
      fireEvent.click(screen.getByRole("button", { name: "✕" }));
      expect(router.replace).toHaveBeenCalledWith("/settings/billing");
    });

    it("offers no invitation while a personal checkout starts", async () => {
      let answer = () => {};
      const answered = new Promise<void>((resolve) => {
        answer = resolve;
      });
      onTestFinished(() => answer());
      covering(null);
      server.use(
        http.post("*/api/credits/subscription", async () => {
          await answered;
          return HttpResponse.json({ detail: "Down" }, { status: 500 });
        }),
      );
      render(<PaywallGate>protected</PaywallGate>);
      const view = await screen.findByRole("button", {
        name: "View the invitation to Northwind",
      });
      fireEvent.click(await screen.findByRole("button", { name: "Start Pro" }));
      await waitFor(() => expect(view.hasAttribute("disabled")).toBe(true));
      fireEvent.click(view);
      expect(router.push).not.toHaveBeenCalled();

      answer();
      await waitFor(() => expect(view.hasAttribute("disabled")).toBe(false));
    });

    it("names the company they have just joined, whose plan covers them", async () => {
      page.path = "/home";
      covering(null);
      server.use(
        http.post("*/api/invitations/by-id/inv-northwind/accept", () => {
          covering(COMPANY_ORG.id);
          return HttpResponse.json({ message: "Invitation accepted" });
        }),
      );
      // As in the app, an answer counts as fresh for a minute.
      const queryClient = new QueryClient({
        defaultOptions: { queries: { staleTime: 60_000, retry: false } },
      });
      const onUrlUpdate = vi.fn();
      render(
        <NuqsTestingAdapter hasMemory onUrlUpdate={onUrlUpdate}>
          <PaywallGate>
            <AddressBar />
            <InvitationSheet />
          </PaywallGate>
        </NuqsTestingAdapter>,
        { queryClient },
      );
      await screen.findByRole("button", { name: "Start Pro" });
      expect(screen.queryByText(/plan covers your work there/)).toBeNull();
      fireEvent.click(screen.getByText("Open"));
      fireEvent.click(
        await screen.findByRole("button", { name: "Join Northwind" }),
      );
      await screen.findByText("You're in Northwind");
      onUrlUpdate.mockClear();
      fireEvent.click(screen.getByRole("button", { name: "✕" }));

      await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
      expect(
        await screen.findByRole("button", { name: "Open Acme Inc" }),
      ).toBeDefined();
    });

    it("opens the organization when it was created after all", async () => {
      covering(null, true, "Acme");
      useOrgTeamStore.setState({ orgs: [PERSONAL_ORG] });
      let isCreated = false;
      server.use(
        http.post("*/api/orgs", () => {
          if (!isCreated) {
            isCreated = true;
            return HttpResponse.error();
          }
          covering(COMPANY_ORG.id);
          return HttpResponse.json({ detail: "Not ready" }, { status: 409 });
        }),
      );
      render(
        <>
          <PaywallGate>protected</PaywallGate>
          <Toaster />
        </>,
      );
      const create = await screen.findByRole("button", { name: "Create Acme" });
      fireEvent.click(create);
      await screen.findByText(
        "We couldn't create it. Check your connection and try again.",
      );
      await waitFor(() => expect(create).toHaveProperty("disabled", false));
      fireEvent.click(create);

      expect(
        await screen.findByText(
          "Your organization was already created, so we opened it.",
        ),
      ).toBeDefined();
      expect(router.replace).toHaveBeenCalledWith("/home");
      expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
      expect(screen.queryByText(/was withdrawn/)).toBeNull();
    });

    it("says why beside the plan that is there by then, when that can't be read again", async () => {
      const { finish } = await startCreating(409, "Your team plan changed.");
      covering(null, true, "Globex");
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS + 1_000);
      covering(null, null);
      finish();

      expect(
        await screen.findByRole("button", { name: "Create Globex" }),
      ).toBeDefined();
      expect(await screen.findByText(/Your team plan changed\./)).toBeDefined();
    });

    it("keeps to the organization that is being created", async () => {
      const { finish, view } = await startCreating(500, "Down");

      covering(null, true, "Globex");
      // It asks a second time only once the first answer is in.
      const asked = looksAtThePlan;
      for (const more of [1, 2]) {
        await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS + 1_000);
        await waitFor(() =>
          expect(looksAtThePlan).toBeGreaterThanOrEqual(asked + more),
        );
      }
      const create = screen.getByRole("button", { name: "Create Acme" });
      expect(create.hasAttribute("disabled")).toBe(true);
      expect(view.hasAttribute("disabled")).toBe(true);

      finish();
      await waitFor(() => expect(view.hasAttribute("disabled")).toBe(false));
      // What was read meanwhile shows now, and why nothing was created.
      const again = await screen.findByRole("button", {
        name: "Create Globex",
      });
      expect(screen.getByText(/^We couldn't create it\./)).toBeDefined();

      // A name AutoGPT set leaves nothing to type: sending again clears it.
      let isSent = false;
      let finishAgain = () => {};
      const creatingAgain = new Promise<void>((resolve) => {
        finishAgain = resolve;
      });
      onTestFinished(() => finishAgain());
      server.use(
        http.post("*/api/orgs", async () => {
          isSent = true;
          await creatingAgain;
          return HttpResponse.json({ detail: "Down" }, { status: 500 });
        }),
      );
      fireEvent.click(again);
      await waitFor(() => expect(isSent).toBe(true));
      expect(screen.queryByText(/^We couldn't create it\./)).toBeNull();
    });

    it("follows the plan on a page that shows no invitation, though the address names one", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      onTestFinished(() => void vi.useRealTimers());
      page.path = "/library";
      covering(null, true, "Acme");
      render(
        <NuqsTestingAdapter searchParams="?invitation=inv-northwind">
          <PaywallGate>protected</PaywallGate>
        </NuqsTestingAdapter>,
      );
      await screen.findByRole("button", { name: "Create Acme" });

      covering(null, true, "Globex");
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      expect(
        await screen.findByRole("button", { name: "Create Globex" }),
      ).toBeDefined();
    });

    it("stays when the address names an invitation that doesn't wait", async () => {
      page.path = "/home";
      covering(null);
      render(
        <NuqsTestingAdapter searchParams="?invitation=inv-of-last-year">
          <PaywallGate>protected</PaywallGate>
        </NuqsTestingAdapter>,
      );
      expect(
        await screen.findByRole("dialog", { name: "Choose your plan" }),
      ).toBeDefined();
    });

    it.each([
      [false, "Choose your plan", "Start Pro"],
      [true, TEAM_PLAN, "Create Acme"],
    ])(
      "stays until it is known whether the address names one that waits, and starts nothing (team plan: %s)",
      async (hasTeamPlan, name, start) => {
        page.path = "/home";
        covering(null, hasTeamPlan);
        let isAsked = false;
        let answer = () => {};
        const answered = new Promise<void>((resolve) => {
          answer = resolve;
        });
        onTestFinished(() => answer());
        server.use(
          getGetV2ListPendingInvitationsForCurrentUserMockHandler(async () => {
            isAsked = true;
            await answered;
            return [];
          }),
        );
        render(
          <NuqsTestingAdapter searchParams="?invitation=made-up">
            <PaywallGate>protected</PaywallGate>
          </NuqsTestingAdapter>,
        );
        await waitFor(() => expect(isAsked).toBe(true));
        const button = await screen.findByRole("button", { name: start });
        const shown = screen.getByRole("dialog", { name });
        expect(button).toHaveProperty("disabled", true);

        answer();
        await waitFor(() =>
          expect(screen.queryByText("Northwind invited you")).toBeNull(),
        );
        expect(screen.getByRole("dialog", { name })).toBe(shown);
        await waitFor(() => expect(button).toHaveProperty("disabled", false));
      },
    );

    it("has what they typed when it is back after an invitation", async () => {
      page.path = "/home";
      covering(null, true, null);
      const onUrlUpdate = vi.fn();
      const queryClient = new QueryClient();
      render(
        <NuqsTestingAdapter hasMemory onUrlUpdate={onUrlUpdate}>
          <PaywallGate>
            <AddressBar />
          </PaywallGate>
        </NuqsTestingAdapter>,
        { queryClient },
      );
      const name = { target: { value: "Acme" } };
      fireEvent.change(await screen.findByLabelText("Organization name"), name);
      fireEvent.change(screen.getByLabelText("About Acme (optional)"), {
        target: { value: "We bake bread." },
      });

      fireEvent.click(screen.getByText("Open"));
      await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      // Read while the paywall was away: it is back with the new plan at once.
      covering(null, true, null, 10);
      await queryClient.refetchQueries({ type: "all" });
      fireEvent.click(screen.getByText("Close"));
      expect(await screen.findByLabelText("Organization name")).toHaveProperty(
        "value",
        "Acme",
      );
      expect(screen.getByLabelText("About Acme (optional)")).toHaveProperty(
        "value",
        "We bake bread.",
      );
      // They typed it for the plan that was there then.
      const seats = await screen.findByText("10, one is yours");
      expect(seats.textContent).toBe("10, one is yours · was 15");
      expect(
        screen.getByText(/^Your team plan changed while this page was open\./),
      ).toBeDefined();
    });

    function AddressBar() {
      const [, setParam] = useQueryState(INVITATION_PARAM);
      return (
        <>
          <button onClick={() => void setParam("inv-northwind")}>Open</button>
          <button onClick={() => void setParam(null)}>Close</button>
        </>
      );
    }

    it.each([
      ["/home", 0],
      ["/library", 1],
    ])(
      "with an invitation open on %s, shows %i paywalls, and one again after it",
      async (path, count) => {
        page.path = path;
        covering(null);
        const onUrlUpdate = vi.fn();
        render(
          <NuqsTestingAdapter hasMemory onUrlUpdate={onUrlUpdate}>
            <PaywallGate>
              <AddressBar />
            </PaywallGate>
          </NuqsTestingAdapter>,
        );
        const paywall = { name: "Choose your plan" };
        expect(await screen.findByRole("dialog", paywall)).toBeDefined();

        fireEvent.click(screen.getByRole("button", { name: "Open" }));
        await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
        await waitFor(() =>
          expect(screen.queryAllByRole("dialog", paywall)).toHaveLength(count),
        );
        fireEvent.click(screen.getByRole("button", { name: "Close" }));
        expect(await screen.findByRole("dialog", paywall)).toBeDefined();
      },
    );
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
