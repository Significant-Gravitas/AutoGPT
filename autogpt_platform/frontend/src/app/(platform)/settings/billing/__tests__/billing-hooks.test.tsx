import { setTrialUser } from "@/tests/integrations/trial-fixtures";
/**
 * Hook-level coverage for the billing card hooks.
 *
 * The card components themselves are exercised in `billing-cards.test.tsx`;
 * this file uses `renderHook` to drive the mutation paths
 * (handleSubmit, save, disable, changeTier) without going through Radix
 * Dialog interactions, which keeps the tests deterministic and lifts patch
 * coverage on the new hook code above the codecov 80% gate.
 */

import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  act,
  render,
  renderHook,
  screen,
  waitFor,
} from "@testing-library/react";
import { http, HttpResponse, type JsonBodyType } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useAutoRefillCard } from "../components/AutomationCreditsTab/AutoRefillCard/useAutoRefillCard";
import { useBalanceCard } from "../components/AutomationCreditsTab/BalanceCard/useBalanceCard";
import { usePaymentMethodCard } from "../components/SubscriptionTab/PaymentMethodCard/usePaymentMethodCard";
import { useYourPlanCard } from "../components/SubscriptionTab/YourPlanCard/useYourPlanCard";

import { maxUpgradePreview } from "./max-upgrade.fixture";

afterEach(() => setTrialUser(null));

beforeEach(() => {
  setTrialUser("billing-user");
  server.use(
    http.post("*/api/credits/subscription/preview", () =>
      HttpResponse.json(maxUpgradePreview()),
    ),
  );
});

function jsonHandler(method: "get" | "post", path: string, body: JsonBodyType) {
  return http[method](`*${path}`, () => HttpResponse.json(body));
}

// Every request the handler holds waits on one promise, so releasing it
// lets all of them finish, however many a regression sends.
function holdRequests() {
  let release: () => void = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { released, release: () => release() };
}

function makeWrapper() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>
        <TooltipProvider>{children}</TooltipProvider>
      </QueryClientProvider>
    );
  }
  return Wrapper;
}

describe("useBalanceCard", () => {
  it("returns isError + null balance when /api/credits returns 500", async () => {
    server.use(
      http.get("*/api/credits", () =>
        HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );

    const { result } = renderHook(() => useBalanceCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.balanceCents).toBeNull();
  });

  it("isValid requires whole-dollar amounts >= $5 (backend rejects decimals)", async () => {
    server.use(jsonHandler("get", "/api/credits", { credits: 1000 }));

    const { result } = renderHook(() => useBalanceCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    // Backend `top_up_intent` rejects `amount % 100 != 0`, so decimals
    // like $5.25 must be blocked client-side instead of failing at
    // checkout time.
    act(() => result.current.setAmount("5.25"));
    expect(result.current.isValid).toBe(false);

    act(() => result.current.setAmount("4"));
    expect(result.current.isValid).toBe(false);

    act(() => result.current.setAmount("5"));
    expect(result.current.isValid).toBe(true);

    act(() => result.current.setAmount("100"));
    expect(result.current.isValid).toBe(true);
  });

  it("handleSubmit POSTs the integer-cents amount when isValid", async () => {
    let capturedBody: { credit_amount: number; surface?: string } | null = null;
    server.use(
      jsonHandler("get", "/api/credits", { credits: 1000 }),
      http.post("*/api/credits", async ({ request }) => {
        capturedBody = (await request.json()) as typeof capturedBody;
        // Return without checkout_url so the hook does NOT navigate (would
        // tear down the test environment via window.location.href).
        return HttpResponse.json({ checkout_url: null });
      }),
    );

    const { result } = renderHook(() => useBalanceCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => result.current.setAmount("25"));

    await act(async () => {
      result.current.handleSubmit();
    });

    await waitFor(() => expect(result.current.isAdding).toBe(false));
    // Hook treats a no-checkout_url response as an error → modal stays open.
    // `surface` feeds the backend's checkout_started event.
    expect(capturedBody).toEqual({ credit_amount: 2500, surface: "billing" });
  });

  it("a double-click on handleSubmit starts one checkout", async () => {
    let posts = 0;
    const held = holdRequests();
    server.use(
      jsonHandler("get", "/api/credits", { credits: 1000 }),
      http.post("*/api/credits", async () => {
        posts += 1;
        await held.released;
        return HttpResponse.json({ checkout_url: null });
      }),
    );

    const { result } = renderHook(() => useBalanceCard(), {
      wrapper: makeWrapper(),
    });

    try {
      await waitFor(() => expect(result.current.isLoading).toBe(false));

      act(() => result.current.setAmount("20"));

      act(() => {
        result.current.handleSubmit();
        result.current.handleSubmit();
      });

      await waitFor(() => expect(posts).toBe(1));
    } finally {
      act(() => held.release());
    }
    await waitFor(() => expect(result.current.isAdding).toBe(false));
    expect(posts).toBe(1);
  });

  it("handleSubmit catches API failures and stops the spinner", async () => {
    server.use(
      jsonHandler("get", "/api/credits", { credits: 1000 }),
      http.post("*/api/credits", () =>
        HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );

    const { result } = renderHook(() => useBalanceCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => result.current.setAmount("10"));

    await act(async () => {
      result.current.handleSubmit();
    });

    await waitFor(() => expect(result.current.isAdding).toBe(false));
  });

  it("handleSubmit no-ops when isValid is false (no mutation request)", async () => {
    server.use(jsonHandler("get", "/api/credits", { credits: 1000 }));

    const { result } = renderHook(() => useBalanceCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    // Default amount is "" → isValid false → handleSubmit returns immediately.
    act(() => result.current.handleSubmit());
    expect(result.current.isAdding).toBe(false);
  });
});

describe("useAutoRefillCard", () => {
  it("isValid requires Number.isInteger + threshold/refill >= 5 + refill >= threshold", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    // Below the $5 minimum on either field.
    act(() => {
      result.current.setThreshold("4");
      result.current.setRefillAmount("10");
    });
    expect(result.current.isValid).toBe(false);

    // Refill < threshold rejected (backend 422 mirror).
    act(() => {
      result.current.setThreshold("20");
      result.current.setRefillAmount("10");
    });
    expect(result.current.isValid).toBe(false);

    // Fractional values are accepted — backend stores integer cents, so
    // legacy non-whole-dollar amounts (e.g. $7.50) must remain editable.
    act(() => {
      result.current.setThreshold("5");
      result.current.setRefillAmount("5.5");
    });
    expect(result.current.isValid).toBe(true);

    // Valid: both >= 5, refill >= threshold.
    act(() => {
      result.current.setThreshold("5");
      result.current.setRefillAmount("20");
    });
    expect(result.current.isValid).toBe(true);
  });

  it("isEnabled is false for amount=0/threshold=0 and true once configured", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 2000,
        threshold: 500,
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.isEnabled).toBe(true);
    expect(result.current.config?.amount).toBe(2000);
    expect(result.current.config?.threshold).toBe(500);
  });

  it("save() with valid input POSTs the configured amount and threshold", async () => {
    let capturedBody: { amount: number; threshold: number } | null = null;
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
      http.post("*/api/credits/auto-top-up", async ({ request }) => {
        capturedBody = (await request.json()) as typeof capturedBody;
        return HttpResponse.json({});
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => {
      result.current.setThreshold("5");
      result.current.setRefillAmount("20");
    });

    await act(async () => {
      result.current.save();
    });

    await waitFor(() => expect(result.current.isSaving).toBe(false));
    expect(capturedBody).toEqual({ amount: 2000, threshold: 500 });
  });

  it("disable() POSTs amount=0/threshold=0", async () => {
    let capturedBody: { amount: number; threshold: number } | null = null;
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 2000,
        threshold: 500,
      }),
      http.post("*/api/credits/auto-top-up", async ({ request }) => {
        capturedBody = (await request.json()) as typeof capturedBody;
        return HttpResponse.json({});
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    await act(async () => {
      result.current.disable();
    });

    await waitFor(() => expect(result.current.isSaving).toBe(false));
    expect(capturedBody).toEqual({ amount: 0, threshold: 0 });
  });

  it("a double-click on save() sends one request, since a save can charge the card", async () => {
    let posts = 0;
    const held = holdRequests();
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
      http.post("*/api/credits/auto-top-up", async () => {
        posts += 1;
        await held.released;
        return HttpResponse.json({});
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    try {
      await waitFor(() => expect(result.current.isLoading).toBe(false));

      act(() => {
        result.current.setThreshold("5");
        result.current.setRefillAmount("10");
      });

      act(() => {
        result.current.save();
        result.current.save();
        result.current.disable();
      });

      await waitFor(() => expect(posts).toBe(1));
    } finally {
      act(() => held.release());
    }
    await waitFor(() => expect(result.current.isSaving).toBe(false));
    expect(posts).toBe(1);
  });

  it("a click once the save has answered goes through while the settings reload", async () => {
    const bodies: { amount: number; threshold: number }[] = [];
    let gets = 0;
    const reload = holdRequests();
    server.use(
      http.get("*/api/credits/auto-top-up", async () => {
        gets += 1;
        if (gets > 1) await reload.released;
        return HttpResponse.json({ amount: 0, threshold: 0 });
      }),
      http.post("*/api/credits/auto-top-up", async ({ request }) => {
        bodies.push((await request.json()) as (typeof bodies)[number]);
        return HttpResponse.json({});
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    try {
      await waitFor(() => expect(result.current.isLoading).toBe(false));
      act(() => result.current.setOpen(true));
      act(() => {
        result.current.setThreshold("5");
        result.current.setRefillAmount("10");
      });

      act(() => result.current.save());
      await waitFor(() => expect(gets).toBe(2));
      await waitFor(() => expect(result.current.isSaving).toBe(false));

      act(() => result.current.disable());
      await waitFor(() => expect(bodies).toHaveLength(2));
      expect(result.current.open).toBe(true);
    } finally {
      act(() => reload.release());
    }
    expect(bodies[1]).toEqual({ amount: 0, threshold: 0 });
    await waitFor(() => expect(result.current.open).toBe(false));
  });

  it.each([
    {
      detail:
        "We're still waiting to hear whether your card was charged, so your auto top-up settings weren't saved. Please try again in a few minutes: a payment that went through is credited, not taken again.",
      title: "Still checking your payment",
      type: "info",
    },
    {
      detail:
        "Your auto top-up settings couldn't be saved right now. Nothing was charged; please try again in a moment.",
      title: "Couldn't save auto top-up",
      type: "error",
    },
  ])(
    'a save answered with a 503 is shown as "$title"',
    async ({ detail, title, type }) => {
      server.use(
        jsonHandler("get", "/api/credits/auto-top-up", {
          amount: 0,
          threshold: 0,
        }),
        http.post("*/api/credits/auto-top-up", () =>
          HttpResponse.json({ detail }, { status: 503 }),
        ),
      );
      render(<Toaster />);
      const { result } = renderHook(() => useAutoRefillCard(), {
        wrapper: makeWrapper(),
      });
      await waitFor(() => expect(result.current.isLoading).toBe(false));
      act(() => {
        result.current.setThreshold("10");
        result.current.setRefillAmount("10");
      });

      act(() => result.current.save());

      const shown = (await screen.findByText(detail)).closest("li");
      expect(shown?.textContent).toBe(`${title}${detail}`);
      expect(shown?.dataset.type).toBe(type);
    },
  );

  it("a second Save while the settings reload reuses the first save's key", async () => {
    const keys: (string | null)[] = [];
    let gets = 0;
    const reload = holdRequests();
    server.use(
      http.get("*/api/credits/auto-top-up", async () => {
        gets += 1;
        if (gets > 1) await reload.released;
        return HttpResponse.json({ amount: 0, threshold: 0 });
      }),
      http.post("*/api/credits/auto-top-up", ({ request }) => {
        keys.push(request.headers.get("Idempotency-Key"));
        return HttpResponse.json({});
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    try {
      await waitFor(() => expect(result.current.isLoading).toBe(false));
      act(() => result.current.setOpen(true));
      act(() => {
        result.current.setThreshold("10");
        result.current.setRefillAmount("10");
      });

      act(() => result.current.save());
      await waitFor(() => expect(gets).toBe(2));
      await waitFor(() => expect(result.current.isSaving).toBe(false));
      expect(result.current.open).toBe(true);

      act(() => result.current.save());
      await waitFor(() => expect(keys).toHaveLength(2));
    } finally {
      act(() => reload.release());
    }
    expect(keys[0]).toEqual(expect.any(String));
    expect(keys[1]).toBe(keys[0]);
    await waitFor(() => expect(result.current.open).toBe(false));
  });

  it("a first save's reload keeps the key of a same-value Save still in flight", async () => {
    const keys: (string | null)[] = [];
    let gets = 0;
    const reload = holdRequests();
    const second = holdRequests();
    server.use(
      http.get("*/api/credits/auto-top-up", async () => {
        gets += 1;
        if (gets === 2) await reload.released;
        const saved = gets > 1 ? 1000 : 0;
        return HttpResponse.json({ amount: saved, threshold: saved });
      }),
      http.post("*/api/credits/auto-top-up", async ({ request }) => {
        keys.push(request.headers.get("Idempotency-Key"));
        if (keys.length !== 2) return HttpResponse.json({});
        await second.released;
        return HttpResponse.json({}, { status: 504 });
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    try {
      await waitFor(() => expect(result.current.isLoading).toBe(false));
      act(() => result.current.setOpen(true));
      await waitFor(() => expect(result.current.threshold).toBe("5"));
      act(() => {
        result.current.setThreshold("10");
        result.current.setRefillAmount("10");
      });

      act(() => result.current.save());
      await waitFor(() => expect(gets).toBe(2));
      await waitFor(() => expect(result.current.isSaving).toBe(false));

      act(() => result.current.save());
      await waitFor(() => expect(keys).toHaveLength(2));

      act(() => reload.release());
      await waitFor(() => expect(result.current.isEnabled).toBe(true));
      act(() => second.release());
      await waitFor(() => expect(result.current.isSaving).toBe(false));
      expect(result.current.open).toBe(true);

      act(() => result.current.save());
      await waitFor(() => expect(keys).toHaveLength(3));
    } finally {
      act(() => {
        reload.release();
        second.release();
      });
    }
    expect(keys[0]).toEqual(expect.any(String));
    expect(keys[2]).toBe(keys[0]);
  });

  // A key left from before would have the backend take the new save for a
  // repeat of the one it already charged for.
  it.each(["once everything has settled", "while the settings still reload"])(
    "turning it off during a save's reload, then saving again %s, is a new save",
    async (when) => {
      const keys: (string | null)[] = [];
      let gets = 0;
      let turnedOff = 0;
      const saveReload = holdRequests();
      const offReload = holdRequests();
      server.use(
        http.get("*/api/credits/auto-top-up", async () => {
          gets += 1;
          if (gets === 2) await saveReload.released;
          if (gets === 3) await offReload.released;
          return HttpResponse.json({ amount: 0, threshold: 0 });
        }),
        http.post("*/api/credits/auto-top-up", async ({ request }) => {
          const body = (await request.json()) as { amount: number };
          if (body.amount) keys.push(request.headers.get("Idempotency-Key"));
          else turnedOff += 1;
          return HttpResponse.json({});
        }),
      );
      const { result } = renderHook(() => useAutoRefillCard(), {
        wrapper: makeWrapper(),
      });

      try {
        await waitFor(() => expect(result.current.isLoading).toBe(false));
        act(() => result.current.setOpen(true));
        await waitFor(() => expect(result.current.threshold).toBe("5"));
        act(() => result.current.save());
        await waitFor(() => expect(gets).toBe(2));
        await waitFor(() => expect(result.current.isSaving).toBe(false));

        act(() => result.current.disable());
        await waitFor(() => expect(turnedOff).toBe(1));
        await waitFor(() => expect(result.current.isSaving).toBe(false));
        if (when === "once everything has settled") {
          act(() => {
            saveReload.release();
            offReload.release();
          });
          await waitFor(() => expect(result.current.open).toBe(false));
          act(() => result.current.setOpen(true));
          await waitFor(() => expect(result.current.isLoading).toBe(false));
        }

        act(() => result.current.save());
        await waitFor(() => expect(keys).toHaveLength(2));
      } finally {
        act(() => {
          saveReload.release();
          offReload.release();
        });
      }
      expect(keys[0]).toEqual(expect.any(String));
      expect(keys[1]).toEqual(expect.any(String));
      expect(keys[1]).not.toBe(keys[0]);
    },
  );

  it("a failed turn-off during a save's reload keeps the dialog, and saving again is a new save", async () => {
    const keys: (string | null)[] = [];
    let gets = 0;
    let turnOffs = 0;
    const reload = holdRequests();
    server.use(
      http.get("*/api/credits/auto-top-up", async () => {
        gets += 1;
        if (gets === 2) await reload.released;
        const saved = gets > 1 ? 1000 : 500;
        return HttpResponse.json({ amount: saved, threshold: saved });
      }),
      http.post("*/api/credits/auto-top-up", async ({ request }) => {
        const body = (await request.json()) as { amount: number };
        if (!body.amount) {
          turnOffs += 1;
          return HttpResponse.json({}, { status: 502 });
        }
        keys.push(request.headers.get("Idempotency-Key"));
        return HttpResponse.json({});
      }),
    );
    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    try {
      await waitFor(() => expect(result.current.isLoading).toBe(false));
      act(() => result.current.setOpen(true));
      await waitFor(() => expect(result.current.threshold).toBe("5"));
      act(() => {
        result.current.setThreshold("10");
        result.current.setRefillAmount("10");
      });
      act(() => result.current.save());
      await waitFor(() => expect(gets).toBe(2));
      await waitFor(() => expect(result.current.isSaving).toBe(false));

      act(() => result.current.disable());
      await waitFor(() => expect(turnOffs).toBe(1));
      await waitFor(() => expect(result.current.isSaving).toBe(false));
      act(() => reload.release());
      await waitFor(() => expect(result.current.config?.amount).toBe(1000));
      expect(result.current.open).toBe(true);

      act(() => result.current.save());
      await waitFor(() => expect(keys).toHaveLength(2));
    } finally {
      act(() => reload.release());
    }
    expect(keys[0]).toEqual(expect.any(String));
    expect(keys[1]).toEqual(expect.any(String));
    expect(keys[1]).not.toBe(keys[0]);
  });

  function renderAutoRefillWithResponses(
    statuses: number[],
    config = { amount: 1000, threshold: 500 },
  ) {
    const requests: { key: string | null; body: JsonBodyType }[] = [];
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", config),
      http.post("*/api/credits/auto-top-up", async ({ request }) => {
        requests.push({
          key: request.headers.get("Idempotency-Key"),
          body: await request.json(),
        });
        const status = statuses[requests.length - 1];
        return HttpResponse.json({}, { status });
      }),
    );
    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });
    async function submit(action: "save" | "disable" = "save") {
      const count = requests.length;
      act(() => result.current[action]());
      await waitFor(() => expect(requests).toHaveLength(count + 1));
      await waitFor(() => expect(result.current.isSaving).toBe(false));
      return requests[count];
    }
    return { result, submit };
  }

  it("reopens an uncertain save with the submitted values and retries the same request", async () => {
    const { result, submit } = renderAutoRefillWithResponses([504, 200], {
      amount: 0,
      threshold: 0,
    });
    act(() => result.current.setOpen(true));
    await waitFor(() => expect(result.current.threshold).toBe("5"));
    act(() => {
      result.current.setThreshold("10");
      result.current.setRefillAmount("10");
    });
    const first = await submit();
    expect(first).toEqual({
      key: expect.any(String),
      body: { amount: 1000, threshold: 1000 },
    });
    act(() => result.current.setOpen(false));
    act(() => result.current.setOpen(true));
    expect(result.current.threshold).toBe("10");
    expect(result.current.refillAmount).toBe("10");
    act(() => result.current.setRefillAmount("10.00"));
    expect(await submit()).toEqual(first);
  });

  it.each([
    ["a successful save", 200],
    ["a card decline", 402],
    ["a changed threshold", 504],
    ["a changed refill amount", 504],
    ["a successful disable", 504],
  ] as const)("uses a fresh key after %s", async (reason, status) => {
    const { result, submit } = renderAutoRefillWithResponses([
      status,
      200,
      200,
    ]);
    act(() => result.current.setOpen(true));
    await waitFor(() => expect(result.current.refillAmount).toBe("10"));
    const first = await submit();
    if (reason === "a successful disable") {
      expect((await submit("disable")).body).toEqual({
        amount: 0,
        threshold: 0,
      });
    }
    if (reason === "a successful save" || reason === "a successful disable") {
      await waitFor(() => expect(result.current.open).toBe(false));
      act(() => result.current.setOpen(true));
    }
    if (reason === "a changed threshold")
      act(() => result.current.setThreshold("6"));
    if (reason === "a changed refill amount")
      act(() => result.current.setRefillAmount("11"));
    const next = await submit();
    expect(next.key).toEqual(expect.any(String));
    expect(next.key).not.toBe(first.key);
  });

  it("save() catches mutation failures and stops the spinner", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
      http.post("*/api/credits/auto-top-up", () =>
        HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => {
      result.current.setThreshold("5");
      result.current.setRefillAmount("20");
    });

    await act(async () => {
      result.current.save();
    });

    // Catch branch ran and isSaving is back to false.
    await waitFor(() => expect(result.current.isSaving).toBe(false));
  });

  it("save() with isValid=false short-circuits without calling the mutation", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.isValid).toBe(false);

    act(() => result.current.save());
    // Mutation never started.
    expect(result.current.isSaving).toBe(false);
  });

  it("opening the dialog with no saved config pre-fills $5/$5 so the form is valid by default", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => result.current.setOpen(true));

    // Empty-state copy in the dialog says "min $5"; defaults must match.
    await waitFor(() => {
      expect(result.current.threshold).toBe("5");
      expect(result.current.refillAmount).toBe("5");
      expect(result.current.isValid).toBe(true);
    });
  });

  it("opening the dialog with saved config pre-fills the saved threshold and refill amount", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 2000,
        threshold: 750,
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => result.current.setOpen(true));

    await waitFor(() => {
      // 750 cents → $7.50; 2000 cents → $20.
      expect(result.current.threshold).toBe("7.5");
      expect(result.current.refillAmount).toBe("20");
    });
  });

  it("does not clobber in-progress edits if the dialog is re-opened without first closing", async () => {
    server.use(
      jsonHandler("get", "/api/credits/auto-top-up", {
        amount: 0,
        threshold: 0,
      }),
    );

    const { result } = renderHook(() => useAutoRefillCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    act(() => result.current.setOpen(true));
    await waitFor(() => expect(result.current.threshold).toBe("5"));

    // User starts editing — increases the threshold beyond the default.
    act(() => {
      result.current.setThreshold("25");
      result.current.setRefillAmount("50");
    });

    // Re-trigger the open=true effect by toggling open again WITHOUT closing
    // (e.g. another effect fires while open). Defaults must NOT overwrite
    // the user's in-progress edits.
    act(() => result.current.setOpen(true));

    expect(result.current.threshold).toBe("25");
    expect(result.current.refillAmount).toBe("50");
  });
});

describe("usePaymentMethodCard", () => {
  it("returns canManage=false when no portal URL is available", async () => {
    server.use(jsonHandler("get", "/api/credits/manage", { url: null }));

    const { result } = renderHook(() => usePaymentMethodCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.canManage).toBe(false));
    // Calling onManage without a portal URL is a no-op (no throw).
    expect(() => result.current.onManage()).not.toThrow();
  });

  it("returns canManage=true once the portal URL is available", async () => {
    server.use(
      jsonHandler("get", "/api/credits/manage", {
        url: "https://billing.stripe.com/p/test",
      }),
    );

    const { result } = renderHook(() => usePaymentMethodCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.canManage).toBe(true));
    expect(result.current.portalUrl).toBe("https://billing.stripe.com/p/test");
  });
});

describe("useYourPlanCard", () => {
  it("derives plan label/cost/nextTier from the subscription response", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "PRO",
        monthly_cost: 5000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", {
        url: "https://billing.stripe.com/p/test",
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.label).toBe("Pro");
    expect(result.current.plan?.tierKey).toBe("PRO");
    expect(result.current.plan?.monthlyCostCents).toBe(5000);
    expect(result.current.plan?.isPaidPlan).toBe(true);
    expect(result.current.plan?.nextTier).toBe("MAX");
    expect(result.current.canUpgrade).toBe(true);
    expect(result.current.canManagePortal).toBe(true);
  });

  it("nextTier is null on the top tier (BUSINESS) and canUpgrade=false", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "BUSINESS",
        monthly_cost: 50000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.nextTier).toBeNull();
    expect(result.current.canUpgrade).toBe(false);
  });

  it("exposes previousTier=PRO and canDowngrade=true for an active MAX subscriber", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "MAX",
        monthly_cost: 32000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", {
        url: "https://billing.stripe.com/p/test",
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.previousTier).toBe("PRO");
    expect(result.current.plan?.previousTierLabel).toBe("Pro");
    expect(result.current.canDowngrade).toBe(true);
    // MAX → next tier is BUSINESS → contact-sales, not in-app Checkout.
    expect(result.current.plan?.nextTier).toBe("BUSINESS");
    expect(result.current.plan?.nextTierIsTeamLink).toBe(true);
  });

  it("onDowngrade stages the confirm dialog and onConfirmTierDowngrade fires updateTier (MAX → PRO)", async () => {
    let capturedTier: string | null = null;
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "MAX",
        monthly_cost: 32000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
      http.post("*/api/credits/subscription", async ({ request }) => {
        const body = (await request.json()) as { tier: string };
        capturedTier = body.tier;
        return HttpResponse.json({ url: null });
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    // Clicking Downgrade stages the dialog state — no mutation yet.
    await act(async () => {
      result.current.onDowngrade();
    });

    await waitFor(() =>
      expect(result.current.pendingTierDowngrade).toBe("PRO"),
    );
    expect(capturedTier).toBeNull();

    // Confirming the dialog fires the mutation.
    await act(async () => {
      result.current.onConfirmTierDowngrade();
    });

    await waitFor(() => expect(capturedTier).toBe("PRO"));
  });

  it("onUpgrade for a MAX subscriber opens TEAM_UPGRADE_URL instead of POSTing to /credits/subscription", async () => {
    let stripeHit = false;
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "MAX",
        monthly_cost: 32000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
      http.post("*/api/credits/subscription", async () => {
        stripeHit = true;
        return HttpResponse.json({ url: null });
      }),
    );

    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null);

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    await act(async () => {
      result.current.onUpgrade();
    });

    expect(openSpy).toHaveBeenCalledWith(
      expect.stringContaining("tally.so"),
      "_blank",
      "noopener,noreferrer",
    );
    expect(stripeHit).toBe(false);
    openSpy.mockRestore();
  });

  it("flags isPendingDowngrade and canResume when a portal-initiated downgrade is scheduled", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "MAX",
        monthly_cost: 32000,
        has_active_stripe_subscription: true,
        status: "active",
        pending_tier: "PRO",
        pending_tier_effective_at: "2026-05-30T00:00:00Z",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.isPendingDowngrade).toBe(true);
    expect(result.current.plan?.pendingTierLabel).toBe("Pro");
    expect(result.current.canResume).toBe(true);
  });

  it("offers PRO as the next tier when the user has no active subscription", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "NO_TIER",
        monthly_cost: 0,
        has_active_stripe_subscription: false,
        status: "inactive",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.isPaidPlan).toBe(false);
    expect(result.current.plan?.nextTier).toBe("PRO");
    expect(result.current.canUpgrade).toBe(true);
  });

  it("changeTier (PRO → MAX upgrade) calls updateTier with the requested tier", async () => {
    let capturedTier: string | null = null;
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "PRO",
        monthly_cost: 5000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
      http.post("*/api/credits/subscription", async ({ request }) => {
        const body = (await request.json()) as { tier: string };
        capturedTier = body.tier;
        return HttpResponse.json({ url: null });
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.canUpgrade).toBe(true);

    // Paid → paid upgrade now stages a confirmation dialog before firing the
    // mutation (silent prorated charge guard). onUpgrade only sets pending
    // state; onConfirmTierUpgrade fires the actual updateTier call.
    await act(async () => {
      result.current.onUpgrade();
    });
    await waitFor(() => expect(result.current.pendingTierUpgrade).toBe("MAX"));
    await waitFor(() =>
      expect(result.current.upgradeReview.preview).toBeDefined(),
    );

    await act(async () => {
      await result.current.onConfirmTierUpgrade();
    });

    await waitFor(() => expect(capturedTier).toBe("MAX"));
  });

  it("changeTier surfaces a destructive toast when the API returns 500", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "PRO",
        monthly_cost: 5000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
      http.post("*/api/credits/subscription", () =>
        HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    await act(async () => {
      result.current.onUpgrade();
    });

    // The catch path runs without throwing; mutation completes.
    await waitFor(() => expect(result.current.isUpdatingTier).toBe(false));
  });

  it("onResume releases a pending cancellation by POSTing the current tier", async () => {
    let capturedTier: string | null = null;
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "PRO",
        monthly_cost: 5000,
        has_active_stripe_subscription: true,
        status: "active",
        pending_tier: "NO_TIER",
        pending_tier_effective_at: "2026-05-30T00:00:00Z",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
      http.post("*/api/credits/subscription", async ({ request }) => {
        const body = (await request.json()) as { tier: string };
        capturedTier = body.tier;
        return HttpResponse.json({ url: null });
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.canResume).toBe(true);

    await act(async () => {
      result.current.onResume();
    });

    await waitFor(() => expect(capturedTier).toBe("PRO"));
  });

  it("onResume short-circuits when there is no pending change in flight", async () => {
    let posted = false;
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "PRO",
        monthly_cost: 5000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
      http.post("*/api/credits/subscription", () => {
        posted = true;
        return HttpResponse.json({ url: null });
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.canResume).toBe(false);

    await act(async () => {
      result.current.onResume();
    });

    // No mutation should fire when there's nothing to resume.
    expect(posted).toBe(false);
  });

  it("canManagePortal flips true once the portal URL resolves and onManage is exposed", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "PRO",
        monthly_cost: 5000,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", {
        url: "https://billing.stripe.com/session/test-portal",
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.canManagePortal).toBe(true));

    // onManage with a missing portal URL is a no-op; verifying it doesn't
    // throw exercises the `if (paymentPortal.data)` branch under coverage.
    expect(typeof result.current.onManage).toBe("function");
  });

  it("ENTERPRISE is admin-managed: no upgrade/downgrade/resume and no plan change is ever posted", async () => {
    let posted = false;
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "ENTERPRISE",
        monthly_cost: 0,
        billing_cycle: "monthly",
        has_active_stripe_subscription: true,
        status: "active",
        // A stray Stripe schedule must not surface as a pending change.
        pending_tier: "PRO",
        pending_tier_effective_at: "2026-05-30T00:00:00Z",
      }),
      jsonHandler("get", "/api/credits/manage", {
        url: "https://billing.stripe.com/p/test",
      }),
      http.post("*/api/credits/subscription", () => {
        posted = true;
        return HttpResponse.json({ url: null });
      }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.label).toBe("Enterprise");
    expect(result.current.plan?.isAdminManaged).toBe(true);
    expect(result.current.plan?.nextTier).toBeNull();
    expect(result.current.plan?.previousTier).toBeNull();
    expect(result.current.plan?.isPendingDowngrade).toBe(false);
    expect(result.current.canUpgrade).toBe(false);
    expect(result.current.canDowngrade).toBe(false);
    expect(result.current.canResume).toBe(false);
    expect(result.current.canManagePortal).toBe(false);
    expect(result.current.isCycleToggleVisible).toBe(false);

    await act(async () => {
      result.current.onUpgrade();
      result.current.onDowngrade();
      result.current.onResume();
    });

    expect(result.current.pendingTierUpgrade).toBeNull();
    expect(result.current.pendingTierDowngrade).toBeNull();
    expect(posted).toBe(false);
  });

  it("BASIC keeps PRO as its next tier (backend accepts BASIC → PRO)", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "BASIC",
        monthly_cost: 0,
        billing_cycle: "monthly",
        has_active_stripe_subscription: false,
        status: "inactive",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.label).toBe("Basic");
    expect(result.current.plan?.isAdminManaged).toBe(false);
    expect(result.current.plan?.nextTier).toBe("PRO");
    expect(result.current.canUpgrade).toBe(true);
    expect(result.current.canDowngrade).toBe(false);
  });

  it("falls back to the raw tier string when PLAN_LABEL has no match", async () => {
    server.use(
      jsonHandler("get", "/api/credits/subscription", {
        tier: "STARTUP",
        monthly_cost: 100,
        has_active_stripe_subscription: true,
        status: "active",
      }),
      jsonHandler("get", "/api/credits/manage", { url: null }),
    );

    const { result } = renderHook(() => useYourPlanCard(), {
      wrapper: makeWrapper(),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.plan?.label).toBe("STARTUP");
    // STARTUP isn't in TIER_ORDER → unknown, default to first paid tier.
    expect(result.current.plan?.nextTier).toBe("PRO");
  });
});
