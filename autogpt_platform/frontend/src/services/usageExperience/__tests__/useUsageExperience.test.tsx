import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";

import { usePlatformPayment } from "@/hooks/usePlatformPayment";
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

const env = vi.hoisted(() => ({ cloud: false }));
vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: { ...actual.environment, isCloud: () => env.cloud },
  };
});

const { initialize } = useAuthStore.getState();

afterEach(() => {
  cleanup();
  env.cloud = false;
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

// The status, and whether the setting has failed to load (read straight
// from the setting, so a test can wait for the failure itself).
function BillingProbe() {
  const { billingState, retry } = useUsageExperience();
  const { isError } = usePlatformPayment();
  return (
    <>
      <output>{isError ? `${billingState}, unread` : billingState}</output>
      <button onClick={() => void retry()}>Retry</button>
    </>
  );
}

function openBilling(answerPayments: () => Response | Promise<Response>) {
  useAuthStore.setState({
    user: { id: "user-1", email: "me@acme.test" } as User,
    initialize: async () => {},
  });
  server.use(
    http.get("*/api/platform-config", answerPayments),
    http.get("*/api/chat/usage", () => HttpResponse.json({ tier: "PRO" })),
    http.get("*/api/credits/subscription", () =>
      HttpResponse.json({ tier: "PRO" }),
    ),
  );
  render(<BillingProbe />);
}

// The setting is asked for three times, a second apart, before it fails:
// skip the two waits instead of sitting through them.
async function skipSettingRetries(asks: () => number) {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  onTestFinished(() => void vi.useRealTimers());
  for (const ask of [2, 3]) {
    // A retry's wait starts only once the last ask has failed, so keep
    // moving the clock until the next ask goes out.
    await waitFor(
      async () => {
        await vi.advanceTimersByTimeAsync(250);
        expect(asks()).toBe(ask);
      },
      { timeout: 5_000 },
    );
  }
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

  it.each([
    [true, "on"],
    [false, "off"],
  ])(
    "with payments set to %s, says billing is %s",
    async (paymentEnabled, status) => {
      openBilling(() => HttpResponse.json({ payment_enabled: paymentEnabled }));

      await waitFor(() =>
        expect(screen.getByRole("status").textContent).toBe(status),
      );
    },
  );

  it("says billing is unknown, not off, until the setting answers", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    openBilling(async () => {
      await held;
      return HttpResponse.json({ payment_enabled: false });
    });

    try {
      expect((await screen.findByRole("status")).textContent).toBe("unknown");
    } finally {
      release();
    }
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toBe("off"),
    );
  });

  it("says billing is unknown, not off, when the setting can't be read", async () => {
    let asks = 0;
    openBilling(() => {
      asks += 1;
      return HttpResponse.json({}, { status: 503 });
    });

    await skipSettingRetries(() => asks);
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toBe("unknown, unread"),
    );
  });

  it("says billing is unknown, not off, while a failed setting is asked for again", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let asks = 0;
    let isDown = true;
    openBilling(async () => {
      asks += 1;
      if (isDown) return HttpResponse.json({}, { status: 503 });
      await held;
      return HttpResponse.json({ payment_enabled: false });
    });

    try {
      await skipSettingRetries(() => asks);
      await waitFor(() =>
        expect(screen.getByRole("status").textContent).toBe("unknown, unread"),
      );

      isDown = false;
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));
      await waitFor(() => expect(asks).toBe(4));

      expect(screen.getByRole("status").textContent).toBe("unknown");
    } finally {
      release();
    }
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toBe("off"),
    );
  });

  it("on a hosted build, says billing is on before, and without, the setting's answer", async () => {
    env.cloud = true;
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let asks = 0;
    openBilling(async () => {
      asks += 1;
      await held;
      return HttpResponse.json({}, { status: 503 });
    });

    try {
      expect((await screen.findByRole("status")).textContent).toBe("on");
    } finally {
      release();
    }
    await skipSettingRetries(() => asks);
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toBe("on, unread"),
    );
  });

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
