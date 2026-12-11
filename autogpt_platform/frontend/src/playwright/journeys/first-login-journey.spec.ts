import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { type JourneyUser, signUpBeforeAccountSetup } from "./journey-user";
import { openWith } from "./organization-menu";

test.describe("first login journey", () => {
  // The user's first page asks for their marketplace profile straight away,
  // and nothing promises that account setup, which creates it, has run by
  // then. The guard fails the journey on any failed request, so a 404 for
  // the profile fails it even when a retry later fills the menu in.
  test("a brand-new user's first page names them in the account menu without a failed request, and the next page works too", async ({
    page,
  }) => {
    const user = await signUpBeforeAccountSetup(page);
    await answerTheProfileReadFirst(page);

    await page.goto("/");
    await expect(page).toHaveURL(/\/home/);
    await expect(
      page.getByRole("textbox", { name: "Chat message input" }),
    ).toBeVisible();
    await expectAccountMenuToName(page, user);

    await page.getByRole("link", { name: "Marketplace" }).click();
    await expect(page).toHaveURL(/\/marketplace/);
    await expect(page.getByTestId("store-search-input")).toBeVisible();
    await expectAccountMenuToName(page, user);
  });
});

// The page's other API calls can run account setup on the way in (an
// org-scoped route sets up an account that has no org yet), so holding them
// until the profile read is answered makes that read land before setup every
// time, not only when it happens to win the race.
async function answerTheProfileReadFirst(page: Page) {
  const profileAnswered = page
    .waitForResponse((response) => isProfileRead(new URL(response.url())))
    .catch(() => undefined);
  await page.route(
    (url) =>
      url.pathname.startsWith("/api/") &&
      !url.pathname.startsWith("/api/auth/") &&
      !isProfileRead(url) &&
      !isWorkspaceStartup(url),
    async (route) => {
      await profileAnswered;
      // Not continue(): that skips the shared fixture's /api/changelog route.
      await route.fallback();
    },
  );
}

function isProfileRead(url: URL) {
  return url.pathname === "/api/proxy/api/store/profile";
}

// The flags and the workspace: the organization (the personal one, or the
// list when organizations are on), then its teams. The page no longer waits
// for them, so holding them would not stall the profile read either; they
// create at most the personal organization, never the profile, so they need
// not wait for it.
function isWorkspaceStartup(url: URL) {
  return (
    url.pathname === "/api/proxy/api/feature-flags" ||
    url.pathname === "/api/proxy/api/orgs/default" ||
    url.pathname === "/api/proxy/api/orgs" ||
    /^\/api\/proxy\/api\/orgs\/[^/]+\/workspaces$/.test(url.pathname)
  );
}

// Until the profile loads, the menu shows placeholders instead of who you are.
async function expectAccountMenuToName(page: Page, user: JourneyUser) {
  const trigger = page.getByTestId("profile-popout-menu-trigger");
  const menu = page.getByTestId("account-menu-popover");
  // A click before hydration does nothing; click until the menu says it's open.
  await openWith(trigger, menu);
  const profileName = user.email.split("@")[0];
  await expect(menu.getByText(profileName, { exact: true })).toBeVisible();
  await expect(menu.getByText(user.email, { exact: true })).toBeVisible();
  // The trigger, not Escape: in CI, Escape sometimes left the menu open.
  await trigger.click();
  await expect(menu).toBeHidden();
}
