import { expect, type Page } from "@playwright/test";

interface CreditTransaction {
  transaction_key: string;
  transaction_type: string;
  amount: number;
  usage_execution_id: string | null;
}

export interface CreditSnapshot {
  balance: number;
  transactionKeys: Set<string>;
}

export async function getCreditBalance(page: Page) {
  const response = await page.request.get("/api/proxy/api/credits");
  expect(response.ok(), `GET credits: ${response.status()}`).toBe(true);
  const body = (await response.json()) as { credits: number };
  return body.credits;
}

export async function getCreditTransactions(page: Page) {
  const response = await page.request.get(
    "/api/proxy/api/credits/transactions",
    { params: { transaction_count_limit: 100 } },
  );
  expect(response.ok(), `GET credit transactions: ${response.status()}`).toBe(
    true,
  );
  const body = (await response.json()) as {
    transactions: CreditTransaction[];
  };
  return body.transactions;
}

export async function snapshotCredits(page: Page): Promise<CreditSnapshot> {
  const [balance, transactions] = await Promise.all([
    getCreditBalance(page),
    getCreditTransactions(page),
  ]);
  return {
    balance,
    transactionKeys: new Set(transactions.map((t) => t.transaction_key)),
  };
}

/**
 * What changed in the ledger since `before`: the new balance, every new
 * transaction, and how much of it was charged to `executionID`.
 */
export async function creditsSince(
  page: Page,
  before: CreditSnapshot,
  executionID: string,
) {
  const [balance, transactions] = await Promise.all([
    getCreditBalance(page),
    getCreditTransactions(page),
  ]);
  const added = transactions.filter(
    (t) => !before.transactionKeys.has(t.transaction_key),
  );
  const chargedToRun = added
    .filter((t) => t.usage_execution_id === executionID)
    .reduce((sum, t) => sum - t.amount, 0);
  const netChange = added.reduce((sum, t) => sum + t.amount, 0);
  return { balance, added, chargedToRun, netChange };
}

/**
 * Whether a local stack bills credits: its backend's ENABLE_CREDIT, read as
 * the backend reads it. The API doesn't report it: `GET /api/credits` answers
 * `{ credits }` with credits on or off, and the platform config reports only
 * ENABLE_PLATFORM_PAYMENT. A local stack's backend takes the setting from
 * backend/.env, which the Playwright config loads too, so `env` has it.
 */
export function creditsAreOn(
  env: Record<string, string | undefined> = process.env,
) {
  return /^(1|t|true|y|yes|on)$/i.test(env.ENABLE_CREDIT ?? "");
}

/**
 * Takes a user's balance to nothing, as an admin can
 * (`POST /api/credits/admin/add_credits` with a negative amount). It stays
 * there, so give it only a user the test made.
 */
export async function emptyTheBalance(
  admin: Page,
  owner: Page,
  ownerID: string,
) {
  const balance = await getCreditBalance(owner);
  if (balance > 0) {
    const response = await admin.request.post(
      "/api/proxy/api/credits/admin/add_credits",
      {
        data: {
          user_id: ownerID,
          amount: -balance,
          comments: "The schedules journey: an owner out of credits",
        },
      },
    );
    expect(
      response.ok(),
      `taking the owner's credits: ${response.status()}`,
    ).toBe(true);
  }
  expect(await getCreditBalance(owner), "the owner's balance").toBe(0);
}
