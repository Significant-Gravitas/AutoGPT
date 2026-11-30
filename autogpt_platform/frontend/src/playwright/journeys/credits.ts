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
 * Whether the stack bills credits (ENABLE_CREDIT). A user who finished
 * onboarding has its onboarding grant by then; with credits off
 * (DisabledUserCredit) every balance reads 100 and no transaction is listed.
 */
export async function creditsAreOn(page: Page) {
  return (await getCreditTransactions(page)).length > 0;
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
