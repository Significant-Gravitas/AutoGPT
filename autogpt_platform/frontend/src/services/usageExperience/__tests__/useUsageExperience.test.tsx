import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { cleanup, render, screen } from "@/tests/integrations/test-utils";
import { useUsageExperience } from "../useUsageExperience";

const payments = vi.hoisted(() => ({
  current: {
    isPaymentEnabled: true,
    isResolved: true,
    isError: false,
    retry: vi.fn(),
  },
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => payments.current,
}));

const { initialize } = useAuthStore.getState();

afterEach(() => {
  cleanup();
  Object.assign(payments.current, { isPaymentEnabled: true, isResolved: true });
  useAuthStore.setState({ user: null, initialize });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

// Once the usage is in, what the notices read of it.
function Probe() {
  const { usage, experience, isLoading } = useUsageExperience();
  if (!usage) return null;
  return (
    <output>
      {JSON.stringify({ upgradesTo: experience.targetTier, isLoading })}
    </output>
  );
}

function openWith(
  tier: string,
  organizations: { activeOrgID: string | null; isLoaded: boolean },
) {
  useAuthStore.setState({
    user: { id: "user-1", email: "me@acme.test" } as User,
    initialize: async () => {},
  });
  useOrgTeamStore.setState({
    ...organizations,
    orgs: organizations.isLoaded ? [PERSONAL, ACME] : [],
  });
  server.use(
    http.get("*/api/chat/usage", () => HttpResponse.json({ tier })),
    http.get("*/api/credits/subscription", () => HttpResponse.json({ tier })),
  );
  render(<Probe />);
}

async function read() {
  return JSON.parse((await screen.findByRole("status")).textContent ?? "");
}

describe("useUsageExperience", () => {
  it.each([
    [
      "a personal organization",
      { activeOrgID: PERSONAL.id, isLoaded: true },
      "MAX",
    ],
    ["a team organization", { activeOrgID: ACME.id, isLoaded: true }, null],
    [
      "organizations still loading",
      { activeOrgID: null, isLoaded: false },
      null,
    ],
  ])(
    "with %s, offers a personal upgrade only in the person's own",
    async (_where, organizations, upgradesTo) => {
      openWith("PRO", organizations);

      expect(await read()).toEqual({ upgradesTo, isLoading: false });
    },
  );

  it("is still loading in a team with no plan until it knows whether one is needed", async () => {
    Object.assign(payments.current, {
      isPaymentEnabled: false,
      isResolved: false,
    });
    openWith("NO_TIER", { activeOrgID: ACME.id, isLoaded: true });

    expect(await read()).toEqual({ upgradesTo: null, isLoading: true });
  });
});
