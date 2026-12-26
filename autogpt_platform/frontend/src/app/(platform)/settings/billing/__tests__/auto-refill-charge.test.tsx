import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV1GetCreditHistoryMockHandler,
  getGetV1GetUserCreditsMockHandler,
  getPostV1RequestCreditTopUpMockHandler,
} from "@/app/api/__generated__/endpoints/credits/credits.msw";
import type { AutoTopUpConfig } from "@/app/api/__generated__/models/autoTopUpConfig";
import type { CreditTransactionItem } from "@/app/api/__generated__/models/creditTransactionItem";
import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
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

const grant: CreditTransactionItem = {
  id: "grant-1",
  transaction_key: "grant-1",
  transaction_type: "GRANT",
  transaction_time: new Date("2026-11-20T09:00:00Z"),
  amount: 300,
  user_id: "buyer",
};

const charge: CreditTransactionItem = {
  id: "top-up-1",
  transaction_key: "pi_test_auto_refill",
  transaction_type: "TOP_UP",
  transaction_time: new Date("2026-11-22T15:00:00Z"),
  amount: 500,
  user_id: "buyer",
};

beforeEach(() => {
  openPersonalOrg();
});

afterEach(() => {
  resetClientRequestFailureLog();
});

// The platform's side: $3.00 in the wallet, and a save with a threshold above
// the balance charges the card and credits it, before it answers.
function mockWallet({ savingFails = false } = {}) {
  const wallet = {
    settings: { amount: 0, threshold: 0 } as AutoTopUpConfig,
    transactions: [grant],
  };
  function balance() {
    return wallet.transactions.reduce((sum, row) => sum + (row.amount ?? 0), 0);
  }
  server.use(
    getGetV1GetUserCreditsMockHandler(() => ({ credits: balance() })),
    getGetV1GetCreditHistoryMockHandler(() => ({
      transactions: [...wallet.transactions],
      next_transaction_time: null,
      next_cursor: null,
    })),
    http.get("*/api/credits/auto-top-up", () =>
      HttpResponse.json(wallet.settings),
    ),
    http.post("*/api/credits/auto-top-up", async ({ request }) => {
      const settings = (await request.json()) as AutoTopUpConfig;
      if (balance() < settings.threshold)
        wallet.transactions = [charge, ...wallet.transactions];
      if (savingFails)
        return HttpResponse.json({ detail: "Not saved" }, { status: 500 });
      wallet.settings = settings;
      return HttpResponse.json("Auto top-up settings updated");
    }),
  );
}

// The app keeps query data fresh for a minute (lib/react-query/queryClient.ts),
// so only the page itself reads the balance or history again.
function openAutomationCredits() {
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
}

async function findBalance(amount: string) {
  const addCredits = await screen.findByRole("button", { name: "Add credits" });
  const card = addCredits.closest("section");
  if (!card) throw new Error("Add credits is outside the balance card");
  return within(card).findByText(amount);
}

function findHistoryRow(activity: string) {
  return screen.findByRole("button", {
    name: new RegExp(`^Open details for ${activity},`),
  });
}

describe("Automation Credits", () => {
  it("shows the new balance and the charge after an auto-refill save charged the card", async () => {
    mockWallet();
    openAutomationCredits();
    expect(await findBalance("$3.00")).toBeDefined();
    expect(await findHistoryRow("Credits granted")).toBeDefined();
    expect(
      screen.queryByRole("button", {
        name: /^Open details for Credits added,/,
      }),
    ).toBeNull();

    await userEvent.click(
      await screen.findByRole("button", { name: "Set up auto-refill" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Enable Auto-Refill" }),
    );

    expect(await screen.findByRole("button", { name: "Edit" })).toBeDefined();
    expect(await findBalance("$8.00")).toBeDefined();
    expect(await findHistoryRow("Credits added")).toBeDefined();
  });

  it("shows a charge even when the settings then couldn't be saved", async () => {
    mockWallet({ savingFails: true });
    openAutomationCredits();
    expect(await findBalance("$3.00")).toBeDefined();
    expect(await findHistoryRow("Credits granted")).toBeDefined();

    await userEvent.click(
      await screen.findByRole("button", { name: "Set up auto-refill" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Enable Auto-Refill" }),
    );
    expect(await screen.findByText("Couldn't save auto top-up")).toBeDefined();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));

    expect(await findBalance("$8.00")).toBeDefined();
    expect(await findHistoryRow("Credits added")).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Set up auto-refill" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Edit" })).toBeNull();
  });

  it("says in plain words that a checkout didn't start", async () => {
    mockWallet();
    server.use(getPostV1RequestCreditTopUpMockHandler({ checkout_url: null }));
    openAutomationCredits();
    await findBalance("$3.00");

    await userEvent.click(screen.getByRole("button", { name: "Add credits" }));
    await userEvent.type(await screen.findByLabelText(/^Amount \(USD/), "10");
    await userEvent.click(
      await screen.findByRole("button", { name: "Continue to checkout" }),
    );

    const title = "Couldn't start checkout";
    const toast = (await screen.findByText(title)).closest("li");
    expect(toast?.textContent).toBe(
      `${title}Checkout didn't start. Please try again later.`,
    );
  });
});
