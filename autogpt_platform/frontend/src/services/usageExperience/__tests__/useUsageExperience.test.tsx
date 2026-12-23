import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { useUsageExperience } from "../useUsageExperience";

const { initialize } = useAuthStore.getState();

afterEach(() => {
  cleanup();
  useAuthStore.setState({ user: null, initialize });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

// Once the usage is in, what the notices read of it.
function Probe() {
  const { usage, experience, isLoading, isError, retry } = useUsageExperience();
  if (!usage) return null;
  return (
    <>
      <output>
        {JSON.stringify({
          upgradesTo: experience.targetTier,
          isLoading,
          isError,
        })}
      </output>
      <button onClick={() => void retry()}>Retry</button>
    </>
  );
}

function paymentsOn() {
  return HttpResponse.json({ payment_enabled: true });
}

function openWith(
  tier: string,
  organizations: { activeOrgID: string | null; isLoaded: boolean },
  answerPayments: () => Response | Promise<Response> = paymentsOn,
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
    http.get("*/api/platform-config", answerPayments),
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

      expect(await read()).toMatchObject({ upgradesTo, isLoading: false });
    },
  );

  it("doesn't ask for the person's own trial in a team", async () => {
    const asked = vi.fn();
    server.use(
      http.get("*/api/credits/trial", () => {
        asked();
        return HttpResponse.json({});
      }),
    );
    openWith("PRO", { activeOrgID: PERSONAL.id, isLoaded: true });
    await read();
    await waitFor(() => expect(asked).toHaveBeenCalled());
    cleanup();
    asked.mockClear();

    openWith("PRO", { activeOrgID: ACME.id, isLoaded: true });
    await read();

    expect(asked).not.toHaveBeenCalled();
  });

  it("in a team with no plan, is loading until it knows whether one is needed, through a retry too", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let isDown = true;
    openWith("NO_TIER", { activeOrgID: ACME.id, isLoaded: true }, async () => {
      if (isDown) return HttpResponse.json({}, { status: 503 });
      await held;
      return paymentsOn();
    });

    try {
      expect(await read()).toMatchObject({ isLoading: true, isError: false });
      // The setting is asked for three times, a second apart.
      await waitFor(
        async () =>
          expect(await read()).toMatchObject({
            isLoading: false,
            isError: true,
          }),
        { timeout: 10_000 },
      );

      isDown = false;
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));

      await waitFor(async () =>
        expect(await read()).toMatchObject({ isLoading: true, isError: false }),
      );
    } finally {
      release();
    }
    await waitFor(async () =>
      expect(await read()).toMatchObject({ isLoading: false, isError: false }),
    );
  });
});
