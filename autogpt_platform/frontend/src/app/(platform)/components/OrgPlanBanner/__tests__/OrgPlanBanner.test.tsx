import { getGetV2GetOrganizationPlanStatusMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  ACME,
  PERSONAL,
  PlanStateProbe,
  planStatus,
  READ_ONLY_REASON,
  TODAY,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import {
  normalizeWhitespace,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, test, vi } from "vitest";
import { OrgPlanBanner } from "../OrgPlanBanner";

afterEach(() => {
  vi.useRealTimers();
});

function renderBanner() {
  return render(
    <>
      <OrgPlanBanner />
      <PlanStateProbe />
    </>,
  );
}

async function bannerText() {
  return normalizeWhitespace(await screen.findByTestId("org-plan-banner"));
}

describe("the plan's end, as Acme's people see it", () => {
  test("its owners, admins and billing managers are warned before the end date", async () => {
    workInAcme(planStatus({ state: "ending", can_renew: true }));
    renderBanner();

    expect(await bannerText()).toBe(
      "Acme's plan ends on Jan 15. Contact us to renew.",
    );
    expect(
      screen.getByRole("link", { name: "Contact us" }).getAttribute("href"),
    ).toBe("mailto:sales@agpt.co");
  });

  test("its members are not warned", async () => {
    workInAcme(planStatus({ state: "ending", can_renew: false }));
    renderBanner();

    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ending"),
    );
    expect(screen.queryByTestId("org-plan-banner")).toBeNull();
  });

  test("once it ended, a member is told it's read-only and whom to ask", async () => {
    workInAcme(planStatus({ state: "ended", can_renew: false }));
    renderBanner();

    expect(
      await screen.findByText(`${READ_ONLY_REASON} Ask Dana to renew.`),
    ).toBeDefined();
    expect(screen.queryByRole("link", { name: "Renew" })).toBeNull();
  });

  test("once it ended, an owner or admin gets the same with Renew", async () => {
    workInAcme(planStatus({ state: "ended", can_renew: true }));
    renderBanner();

    expect(await screen.findByText(READ_ONLY_REASON)).toBeDefined();
    expect(screen.queryByText(/Ask Dana/)).toBeNull();
    expect(
      screen.getByRole("link", { name: "Renew" }).getAttribute("href"),
    ).toBe("mailto:sales@agpt.co");
  });

  test("during the grace days everyone is told until when access lasts", async () => {
    workInAcme(
      planStatus({
        state: "grace",
        full_access_until: new Date("2027-01-23T00:00:00Z"),
      }),
    );
    renderBanner();

    expect(await bannerText()).toBe(
      "The plan ended on Jan 15. Full access until Jan 22.",
    );
  });
});

describe("a banner given an organization", () => {
  test("tells of that organization's plan, whichever is open", async () => {
    workInAcme(planStatus({ state: "ended", can_renew: false }), {
      active: PERSONAL,
    });
    render(<OrgPlanBanner organizationId={ACME.id} />);

    expect(
      await screen.findByText(`${READ_ONLY_REASON} Ask Dana to renew.`),
    ).toBeDefined();
  });
});

describe("a banner left open", () => {
  test("moves from the warning to read-only at the end date, without a reload", async () => {
    // The plan ends a minute after the page opened; staff don't renew it.
    const endsSoon = new Date(TODAY.getTime() + 60_000);
    let asked = 0;
    workInAcme(
      () => {
        asked += 1;
        return asked === 1
          ? planStatus({
              state: "ending",
              ends_at: endsSoon,
              full_access_until: endsSoon,
              can_renew: true,
            })
          : planStatus({ state: "ended", can_renew: true });
      },
      { fakeTimers: true },
    );
    renderBanner();

    expect(await bannerText()).toMatch(/^Acme's plan ends on /);
    expect(asked).toBe(1);

    // Past the end date, and the second the app waits after it.
    await vi.advanceTimersByTimeAsync(62_000);

    expect(await screen.findByText(READ_ONLY_REASON)).toBeDefined();
    expect(asked).toBe(2);
  });
});

describe("nothing is asked", () => {
  test.each([
    {
      where: "in a personal organization",
      setUp() {
        useOrgTeamStore.setState({
          activeOrgID: "org-personal",
          orgs: [{ ...ACME, id: "org-personal", isPersonal: true }],
        });
        server.use(getGetPlatformConfigMockHandler({ payment_enabled: true }));
      },
    },
    {
      where: "with payments off",
      setUp() {
        useOrgTeamStore.setState({ activeOrgID: ACME.id, orgs: [ACME] });
        server.use(getGetPlatformConfigMockHandler({ payment_enabled: false }));
      },
    },
  ])("$where", async ({ setUp }) => {
    const asked = vi.fn(() => planStatus({ state: "ended" }));
    setUp();
    server.use(getGetV2GetOrganizationPlanStatusMockHandler(asked));
    renderBanner();

    // "none" only once the payment setting is in and no status is on its
    // way: a status asked for shows "unknown", then the state it gets.
    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("none"),
    );
    expect(asked).not.toHaveBeenCalled();
    expect(screen.queryByTestId("org-plan-banner")).toBeNull();
  });
});
