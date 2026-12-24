import type { Page } from "@playwright/test";
import { CopilotPage } from "../pages/copilot.page";
import { expect, test } from "./fixtures";

const SUBSCRIPTION_PATH = "/api/proxy/api/credits/subscription";
const USAGE_PATH = "/api/proxy/api/chat/usage";

test.use({
  // The backend's own paywall answers this send: a NO_TIER account with
  // `ENABLE_PLATFORM_PAYMENT` on gets a 402 from session creation.
  expectedResponses: [
    { status: 402, url: "/api/proxy/api/chat/sessions", method: "POST" },
  ],
});

test("a send after the plan lapses offers one way to upgrade and keeps the message", async ({
  page,
  journeyUser: _journeyUser,
}) => {
  test.skip(
    Boolean(process.env.PLAYWRIGHT_JOURNEY_EMAIL),
    "cancels the user's plan, so it never runs as a real account",
  );
  expect(
    await currentTier(page),
    "the journey user starts on a plan (PLAYWRIGHT_JOURNEY_TIER, e.g. PRO)",
  ).not.toBe("NO_TIER");

  const copilot = new CopilotPage(page);
  // Sending before the AI connections load is refused client-side ("AI
  // connections are still loading"), which is not what this journey is about.
  const connectionsLoaded = page.waitForResponse(
    (response) =>
      response.url().includes("/api/chat/transports") && response.ok(),
  );
  // The chat's own read names its organization; one sent before the workspace
  // opened names none, and the page drops it.
  const usageLoaded = page.waitForResponse(
    (response) =>
      response.url().endsWith(USAGE_PATH) &&
      response.ok() &&
      Boolean(response.request().headers()["x-org-id"]),
  );
  await copilot.open();
  await connectionsLoaded;
  await usageLoaded;
  const composer = page.locator("#chat-input-empty");
  await expect(composer).toBeEditable();

  const toasts = page.locator("[data-sonner-toast]");

  // The plan ends while the page is open: a cancelled plan or a lapsed trial
  // drops the account to NO_TIER. The page would learn it from its next usage
  // read and pause sending, so that read waits until Billing is open.
  const releaseUsageReads = await holdUsageReads(page);
  try {
    await cancelPlan(page);

    const message = `paywall journey ${Date.now()}`;
    await composer.fill(message);
    await composer.press("Enter");

    const upgrade = toasts.getByRole("link", { name: "See plans" });
    await expect(upgrade).toBeVisible();
    await expect(
      toasts,
      "a paywalled send must show one message, not a stack of contradictory ones",
    ).toHaveCount(1);
    await expect(page.getByText("Please try again")).toHaveCount(0);
    await expect(
      composer,
      "the unsent message stays in the composer",
    ).toHaveValue(message);

    await upgrade.click();
    await expect(page).toHaveURL(/\/settings\/billing/);
  } finally {
    releaseUsageReads();
  }
  await expect(page.getByRole("heading", { name: "Billing" })).toBeVisible();
  await expect(toasts).toHaveCount(0);
});

async function holdUsageReads(page: Page) {
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(`**${USAGE_PATH}`, async (route) => {
    await released;
    await route.continue();
  });
  return release;
}

async function currentTier(page: Page) {
  const status = await page.request.get(SUBSCRIPTION_PATH);
  expect(status.ok(), `reading the plan failed: ${status.status()}`).toBe(true);
  return (await status.json()).tier as string;
}

// A plan granted without Stripe (no customer) is downgraded in the database at
// once, the same state a lapsed trial or an ended subscription leaves.
async function cancelPlan(page: Page) {
  const cancel = await page.request.post(SUBSCRIPTION_PATH, {
    data: { tier: "NO_TIER" },
  });
  expect(
    cancel.ok(),
    `cancelling the plan failed: ${cancel.status()} ${await cancel.text()}`,
  ).toBe(true);
  expect(await currentTier(page)).toBe("NO_TIER");
}
