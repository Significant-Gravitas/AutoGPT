import { expect, test } from "./coverage-fixture";
import { getSeededTestUser } from "./credentials/accounts";
import { BuildPage } from "./pages/build.page";
import { LoginPage } from "./pages/login.page";
import { advanceToRoleStep, skipOnboardingIfPresent } from "./utils/onboarding";
import { signupTestUser } from "./utils/signup";

const PHONE = { width: 390, height: 844 };
const ROLE_LABELS = [
  "Founder / CEO",
  "Operations",
  "Sales / BD",
  "Marketing",
  "Product / PM",
  "Engineering",
  "HR / People",
  "Other",
];

test("auth happy path: user can sign up with a fresh account", async ({
  page,
}) => {
  test.setTimeout(60000);

  await signupTestUser(page, undefined, undefined, false);
  await expect(page).toHaveURL(/\/onboarding/);
  await advanceToRoleStep(page);
  await expect(page.getByText("What best describes you")).toBeVisible();
});

test("auth happy path: user can sign up, enter the app, and log out", async ({
  page,
}) => {
  test.setTimeout(90000);

  await signupTestUser(page, undefined, undefined, false);
  await expect(page).toHaveURL(/\/onboarding/);
  await advanceToRoleStep(page);
  await expect(page.getByText("What best describes you")).toBeVisible();

  await skipOnboardingIfPresent(page, "/marketplace");
  await expect(page).toHaveURL(/\/marketplace/);
  await expect(page.getByTestId("profile-popout-menu-trigger")).toBeVisible();

  await page.getByTestId("profile-popout-menu-trigger").click();
  await page.getByRole("button", { name: "Log out" }).click();

  await expect(page).toHaveURL(/\/login/);

  await page.goto("/library");
  await expect(page).toHaveURL(/\/login\?next=%2Flibrary/);
});

test("auth happy path: on a phone, every onboarding role is on screen", async ({
  page,
}) => {
  test.setTimeout(60000);
  await page.setViewportSize(PHONE);

  await signupTestUser(page, undefined, undefined, false);
  await expect(page).toHaveURL(/\/onboarding/);
  await advanceToRoleStep(page);

  for (const label of ROLE_LABELS) {
    const box = await page
      .getByRole("button", { name: label, exact: true })
      .boundingBox();
    expect(box, `${label} is not rendered`).not.toBeNull();
    expect(box!.x, `${label} starts off-screen`).toBeGreaterThanOrEqual(0);
    expect(box!.x + box!.width, `${label} ends off-screen`).toBeLessThanOrEqual(
      PHONE.width,
    );
  }
  const pageWidth = await page.evaluate(
    () => document.documentElement.scrollWidth,
  );
  expect(pageWidth).toBeLessThanOrEqual(PHONE.width);
});

test("auth happy path: seeded user can log in", async ({ page }) => {
  test.setTimeout(60000);

  const testUser = getSeededTestUser("smokeAuth");
  const loginPage = new LoginPage(page);

  await page.goto("/login");
  await loginPage.login(testUser.email, testUser.password);

  await expect(page).toHaveURL(/\/marketplace/);
  await expect(page.getByTestId("profile-popout-menu-trigger")).toBeVisible();
});

test("auth happy path: seeded user can log out and protected routes redirect to login", async ({
  page,
}) => {
  test.setTimeout(60000);

  const testUser = getSeededTestUser("primary");
  const loginPage = new LoginPage(page);

  await page.goto("/login");
  await loginPage.login(testUser.email, testUser.password);

  await expect(page).toHaveURL(/\/marketplace/);
  await page.getByTestId("profile-popout-menu-trigger").click();
  await page.getByRole("button", { name: "Log out" }).click();

  await expect(page).toHaveURL(/\/login/, { timeout: 15000 });

  // /profile redirects to /settings/profile in next.config.mjs, before auth runs.
  await page.goto("/profile");
  await expect(page).toHaveURL(/\/login\?next=%2Fsettings%2Fprofile/);
});

test("auth happy path: multi-tab logout clears shared builder sessions", async ({
  context,
}) => {
  // Two pages + builder load + logout sequence justifies a higher timeout
  test.setTimeout(90000);

  const consoleErrors: string[] = [];

  const page1 = await context.newPage();
  const page2 = await context.newPage();
  const buildPage = new BuildPage(page1);

  const recordWebSocketErrors =
    (label: string) => (msg: { type: () => string; text: () => string }) => {
      if (msg.type() === "error" && msg.text().includes("WebSocket")) {
        consoleErrors.push(`${label}: ${msg.text()}`);
      }
    };

  page1.on("console", recordWebSocketErrors("page1"));
  page2.on("console", recordWebSocketErrors("page2"));

  await signupTestUser(page1, undefined, undefined, false);
  await expect(page1).toHaveURL(/\/onboarding/);
  await skipOnboardingIfPresent(page1, "/build");

  await page1.goto("/build");
  await expect(page1).toHaveURL(/\/build/);
  await buildPage.closeTutorial();
  await expect(page1.getByTestId("profile-popout-menu-trigger")).toBeVisible();

  await page2.goto("/build");
  await expect(page2).toHaveURL(/\/build/);
  await expect(page2.getByTestId("profile-popout-menu-trigger")).toBeVisible();

  await page1.getByTestId("profile-popout-menu-trigger").click();
  await page1.getByRole("button", { name: "Log out" }).click();
  await expect(page1).toHaveURL(/\/login/, { timeout: 15000 });

  await page2.reload();
  await expect(page2).toHaveURL(/\/login\?next=%2Fbuild/);
  await expect(page2.getByTestId("profile-popout-menu-trigger")).toBeHidden();

  expect(consoleErrors).toHaveLength(0);

  // Prove the auth token is actually gone, not just the UI hidden. Sign-out
  // may overwrite the session cookie with an empty value + past expiry
  // rather than deleting it. An assertion that is silently skipped when the
  // cookie is missing under the expected name would hide a real regression,
  // so we assert on every better-auth.session_token cookie explicitly
  // (including the `__Secure-` prefixed variant).
  const cookiesAfterLogout = await context.cookies();
  const authCookies = cookiesAfterLogout.filter((c) =>
    c.name.includes("better-auth.session_token"),
  );
  for (const cookie of authCookies) {
    expect(
      cookie.value,
      `auth session cookie ${cookie.name} must be empty after logout`,
    ).toBe("");
  }

  await page1.close();
  await page2.close();
});
