import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV1GetCreditHistoryMockHandler,
  getGetV1GetUserCreditsMockHandler,
} from "@/app/api/__generated__/endpoints/credits/credits.msw";
import type { AutoTopUpConfig } from "@/app/api/__generated__/models/autoTopUpConfig";
import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { openPersonalOrg } from "@/tests/integrations/trial-fixtures";

import SettingsBillingPage from "../page";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => new URLSearchParams({ tab: "automation-credits" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/settings/billing",
  useParams: () => ({}),
}));

beforeEach(() => {
  openPersonalOrg();
});

afterEach(() => {
  resetClientRequestFailureLog();
});

// The platform's side, $20 in debt, so one $5 refill leaves the balance under
// the threshold: a save charges the card unless its key already paid. The
// settings read after the first save is slow, and the second request never
// gets through.
function mockWalletInDebt() {
  const paidKeys = new Set<string | null>();
  const saves: { key: string | null }[] = [];
  const slowReload = Promise.withResolvers<void>();
  let settings: AutoTopUpConfig = { amount: 0, threshold: 0 };
  let settingsReads = 0;
  server.use(
    getGetV1GetUserCreditsMockHandler(() => ({
      credits: -2000 + 500 * paidKeys.size,
    })),
    getGetV1GetCreditHistoryMockHandler({
      transactions: [],
      next_transaction_time: null,
      next_cursor: null,
    }),
    http.get("*/api/credits/auto-top-up", async () => {
      settingsReads += 1;
      if (settingsReads === 2) await slowReload.promise;
      return HttpResponse.json(settings);
    }),
    http.post("*/api/credits/auto-top-up", async ({ request }) => {
      const key = request.headers.get("Idempotency-Key");
      saves.push({ key });
      if (saves.length === 2)
        return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
      paidKeys.add(key);
      settings = (await request.json()) as AutoTopUpConfig;
      return HttpResponse.json("Auto top-up settings updated");
    }),
  );
  return {
    saves,
    charges: () => paidKeys.size,
    settingsReads: () => settingsReads,
    answerSlowReload: () => act(async () => slowReload.resolve()),
  };
}

function saveButton() {
  return screen.findByRole("button", {
    name: /^(Enable Auto-Refill|Save changes)$/,
  });
}

async function pressSave() {
  const save = await saveButton();
  await waitFor(() => expect(save).toHaveProperty("disabled", false));
  await userEvent.click(save);
}

async function saveOnceWithASlowReload() {
  const wallet = mockWalletInDebt();
  const queryClient = new QueryClient({
    defaultOptions: { queries: { staleTime: 60_000, retry: false } },
  });
  render(
    <>
      <SettingsBillingPage />
      <Toaster />
    </>,
    { queryClient },
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Set up auto-refill" }),
  );
  await pressSave();
  await waitFor(() => expect(wallet.settingsReads()).toBe(2));
  return wallet;
}

async function letTheReloadFinish(wallet: ReturnType<typeof mockWalletInDebt>) {
  await wallet.answerSlowReload();
  expect(
    await screen.findByText("Refills $5 when balance drops below $5."),
  ).toBeDefined();
}

describe("when a request fails while the save before it still reloads the settings", () => {
  it("a second save keeps the dialog and its key, so the retry doesn't charge again", async () => {
    const wallet = await saveOnceWithASlowReload();

    await pressSave();
    expect(await screen.findByText("Couldn't save auto top-up")).toBeDefined();
    await letTheReloadFinish(wallet);

    expect(screen.getByRole("dialog", { name: "Auto-refill" })).toBeDefined();
    await pressSave();
    await waitFor(() => expect(wallet.saves).toHaveLength(3));
    expect(wallet.saves[0].key).toEqual(expect.any(String));
    expect(wallet.saves[2].key).toBe(wallet.saves[0].key);
    expect(wallet.charges()).toBe(1);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });
});
