import type { BrowserContext, Page, Request } from "@playwright/test";
import { expect, test } from "../coverage-fixture";
import { skipOnboardingIfPresent } from "../utils/onboarding";
import { getSelectors } from "../utils/selectors";
import { signupTestUser } from "../utils/signup";

// Journey: a signed-in user stays signed in through the network trouble a
// real laptop sees (waking up offline, a server hiccup, a deploy landing while
// the tab is open), can still log out of a tab left open across that deploy,
// and is still signed out when the auth backend says the session is gone.
// Sentry: BUILDER-3J3, BUILDER-3QH (forced logouts), BUILDER-7MC/5BH/59A
// (false onboarding error toast) and BUILDER-9E1 (session checks that get no
// answer).

const ONBOARDING_ERROR = "Failed to initialize onboarding";

// The session check on refocus: a POST to /api/auth/session/validate. The same
// check sent as a server action (a `next-action` header and the current path
// as its only argument) is matched too, so a check moved onto Next's action
// queue is still held below and fails the hold test.
function isSessionCheck(request: Request) {
  if (request.method() !== "POST") return false;
  if (new URL(request.url()).pathname === "/api/auth/session/validate")
    return true;
  return (
    Boolean(request.headers()["next-action"]) &&
    (request.postData() ?? "").startsWith('["/')
  );
}

// From now on the server takes the next session check and never answers it.
// `held` resolves with that request once it has gone out, and fails if none
// does within 20 s; `dispose` stops that wait when the caller gives up first.
async function holdNextSessionCheck(page: Page) {
  const held = Promise.withResolvers<Request>();
  // Handled here too, so a hold its caller abandoned never rejects unwatched.
  void held.promise.catch(() => undefined);
  const noCheck = setTimeout(
    () => held.reject(new Error("No session check went out to hold")),
    20_000,
  );
  let holding = false;
  await page.route("**/*", (route) => {
    if (holding || !isSessionCheck(route.request())) return route.fallback();
    holding = true;
    clearTimeout(noCheck);
    held.resolve(route.request());
  });
  return { held: held.promise, dispose: () => clearTimeout(noCheck) };
}

function journeyEmail(baseURL: string | undefined) {
  const unique = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  // Previews only accept password sign-ups from the previews domain.
  const domain = baseURL?.includes(".vercel.app")
    ? "previews.agpt.co"
    : "example.com";
  return `session-journey-${unique}@${domain}`;
}

async function signUpIntoLibrary(page: Page, baseURL: string | undefined) {
  await signupTestUser(page, journeyEmail(baseURL), undefined, false);
  await skipOnboardingIfPresent(page, "/library");
  await expect(page).toHaveURL(/\/library/);
  await expect(page.getByTestId("profile-popout-menu-trigger")).toBeVisible();
}

// The tab coming back into view is what revalidates the session. Fire it
// until the app has actually made the attempt we are interfering with (the
// store throttles revalidation to once every 2 s).
async function refocusUntil(page: Page, attempted: () => boolean) {
  await expect(async () => {
    await page.evaluate(() =>
      document.dispatchEvent(new Event("visibilitychange")),
    );
    expect(attempted()).toBe(true);
  }).toPass({ intervals: [250, 500, 1000, 2000], timeout: 15_000 });
}

// Every trip to the login page, including one the login page bounces straight
// back from because the cookie is still good: that bounce is the forced logout
// users see, and it throws away whatever they had open.
function recordLoginVisits(page: Page) {
  const visits: string[] = [];
  page.on("framenavigated", (frame) => {
    if (
      frame === page.mainFrame() &&
      new URL(frame.url()).pathname === "/login"
    )
      visits.push(frame.url());
  });
  return visits;
}

// The account menu only renders for a signed-in user, so its trigger is the
// app's own statement of who is logged in.
async function expectStillSignedIn(page: Page, loginVisits: string[]) {
  await expect(page).toHaveURL(/\/library/);
  await expect(page.getByTestId("profile-popout-menu-trigger")).toBeVisible();
  expect(loginVisits, "the user was sent to the login page").toEqual([]);
}

async function nextSuccessfulSessionCheck(page: Page) {
  await page.waitForResponse(
    (response) => isSessionCheck(response.request()) && response.ok(),
    { timeout: 20_000 },
  );
}

function recordOnboardingErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error" && message.text().includes(ONBOARDING_ERROR))
      errors.push(message.text());
  });
  return errors;
}

// From now on the server runs a newer build. Every server action this page
// knows is gone, and is answered the way Next answers an action ID it doesn't
// have, until a page load brings in the new build.
async function landDeploy(page: Page) {
  const deploy = { pageLoads: 0, refusedActions: 0, sessionChecks: 0 };
  await page.route("**/*", (route) => {
    const request = route.request();
    if (request.isNavigationRequest() && request.frame() === page.mainFrame())
      deploy.pageLoads += 1;
    if (isSessionCheck(request)) deploy.sessionChecks += 1;
    if (deploy.pageLoads === 0 && request.headers()["next-action"]) {
      deploy.refusedActions += 1;
      return route.fulfill({
        status: 404,
        headers: { "x-nextjs-action-not-found": "1" },
        contentType: "text/plain",
        body: "Server action not found.",
      });
    }
    return route.fallback();
  });
  return deploy;
}

async function openSecondTab(context: BrowserContext) {
  const tab = await context.newPage();
  await tab.goto("/library");
  await expect(tab.getByTestId("profile-popout-menu-trigger")).toBeVisible();
  return tab;
}

test("session resilience journey: network trouble never signs the user out", async ({
  page,
  baseURL,
}) => {
  test.setTimeout(120_000);
  const onboardingErrors = recordOnboardingErrors(page);

  await test.step("a dropped onboarding request is retried without an error toast", async () => {
    await signupTestUser(page, journeyEmail(baseURL), undefined, false);
    await expect(page).toHaveURL(/\/onboarding/);

    let dropped = 0;
    await page.route("**/api/proxy/api/onboarding/completed*", (route) => {
      if (dropped > 0) return route.fallback();
      dropped += 1;
      return route.abort("failed");
    });
    await page.reload();
    await expect.poll(() => dropped, { timeout: 15_000 }).toBe(1);

    // Registered only now, so the first page load's answer can't satisfy it.
    const retried = page.waitForResponse(
      (response) =>
        response.url().includes("/api/onboarding/completed") && response.ok(),
      { timeout: 15_000 },
    );
    // Soft, so a regression here still lets the session steps report too.
    expect
      .soft(
        await retried.catch(() => null),
        "the dropped onboarding request should be retried",
      )
      .not.toBeNull();
    await expect.soft(page.getByText(ONBOARDING_ERROR)).toHaveCount(0);
    expect.soft(onboardingErrors).toEqual([]);
    await page.unrouteAll({ behavior: "ignoreErrors" });

    await skipOnboardingIfPresent(page, "/library");
    await expect(page.getByTestId("profile-popout-menu-trigger")).toBeVisible();
  });

  const loginVisits = recordLoginVisits(page);

  await test.step("a session check lost to a dropped connection keeps the session and recovers when the network returns", async () => {
    // A laptop waking before its network is back: the check on refocus
    // dies with "Failed to fetch" / "Load failed" (BUILDER-3J3).
    let dropped = 0;
    await page.route("**/*", (route) => {
      if (!isSessionCheck(route.request())) return route.fallback();
      dropped += 1;
      return route.abort("internetdisconnected");
    });

    await refocusUntil(page, () => dropped > 0);
    const recovered = nextSuccessfulSessionCheck(page);
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expectStillSignedIn(page, loginVisits);
    await recovered;
  });

  await test.step("a 503 from the server keeps the session and is retried", async () => {
    let unavailable = 0;
    await page.route("**/*", (route) => {
      if (!isSessionCheck(route.request())) return route.fallback();
      unavailable += 1;
      return route.fulfill({
        status: 503,
        contentType: "text/plain",
        body: "Service Unavailable",
      });
    });

    await refocusUntil(page, () => unavailable > 0);
    const recovered = nextSuccessfulSessionCheck(page);
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await expectStillSignedIn(page, loginVisits);
    await recovered;
  });

  const deploy = await landDeploy(page);

  await test.step("a deploy landing while the tab is open neither reloads it nor signs the user out", async () => {
    // The session checks aren't server actions, so the new build answers
    // them as the old one did, and none of them reloads the tab.
    const answered = nextSuccessfulSessionCheck(page);
    await refocusUntil(page, () => deploy.sessionChecks > 0);
    await answered;

    await expectStillSignedIn(page, loginVisits);
    expect(deploy.pageLoads, "a session check reloaded the tab").toBe(0);
  });

  await test.step("Log out in that tab reloads it once onto the new build, which signs the user out", async () => {
    const refusedBefore = deploy.refusedActions;
    await page.getByTestId("profile-popout-menu-trigger").click();
    await page.getByRole("button", { name: "Log out" }).click();

    await expect(page).toHaveURL(/\/login/, { timeout: 20_000 });
    await expect(page.getByTestId("profile-popout-menu-trigger")).toBeHidden();
    // The old page's sign-out was refused, and one reload fixed it.
    expect(deploy.refusedActions).toBeGreaterThan(refusedBefore);
    expect(deploy.pageLoads).toBe(1);
    await page.unrouteAll({ behavior: "ignoreErrors" });

    // The server ended the session, so the app no longer lets this browser in.
    await page.goto("/library");
    await expect(page).toHaveURL(/\/login\?next=%2Flibrary/);
  });
});

test("session resilience journey: a session the auth backend rejects still signs the user out", async ({
  page,
  context,
  baseURL,
}) => {
  test.setTimeout(60_000);
  await signUpIntoLibrary(page, baseURL);

  // End the session on the server while this browser keeps its cookie, as a
  // sign-out on another device would: sign out through the auth API, then put
  // the session cookie back. The signed session cache stays gone, so the next
  // check asks the database, as it would once the cache expires.
  const sessionCookies = (await context.cookies()).filter(
    (cookie) => !/session_data/.test(cookie.name),
  );
  const signedOut = await page.evaluate(async () => {
    const response = await fetch("/api/auth/sign-out", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    return response.ok;
  });
  expect(signedOut).toBe(true);
  await context.addCookies(sessionCookies);

  await refocusUntil(page, () => /\/login/.test(page.url()));
  await expect(page).toHaveURL(/\/login\?next=%2Flibrary/);
});

test("session resilience journey: signing out in one tab signs out the others, even when the server is slow", async ({
  page,
  context,
  baseURL,
}) => {
  test.setTimeout(60_000);
  await signUpIntoLibrary(page, baseURL);
  const otherTab = await openSecondTab(context);

  // A slow sign-out: if the other tab is told before the server has expired
  // the cookies, its reload still sees the session and lands back in the app.
  await page.route("**/logout", async (route) => {
    if (
      route.request().method() !== "POST" ||
      !route.request().headers()["next-action"]
    )
      return route.fallback();
    await new Promise((resolve) => setTimeout(resolve, 3_000));
    return route.continue();
  });

  // The navbar's and the hosted plan picker's "Log out" both route here.
  await page.goto("/logout");
  await expect(page).toHaveURL(/\/login/, { timeout: 20_000 });

  await expect(otherTab).toHaveURL(/\/login\?next=%2Flibrary/, {
    timeout: 20_000,
  });
  await expect(
    otherTab.getByTestId("profile-popout-menu-trigger"),
  ).toBeHidden();
});

// A session check the server takes and never answers must hold up nothing:
// not the tab's other server actions, the sign-up included, and not the next
// check (BUILDER-9E1). That's why the checks aren't server actions, which Next
// runs one at a time.
test("session resilience journey: a session check the server never answers holds up nothing else", async ({
  page,
  baseURL,
}) => {
  test.setTimeout(120_000);
  const { getButton, getField } = getSelectors(page);

  await test.step("signing up goes through while the page's first check waits", async () => {
    const hold = await holdNextSessionCheck(page);
    try {
      await page.goto("/signup");
      await hold.held;
      await expect(getButton("Sign up")).toBeEnabled({ timeout: 15_000 });
      const email = journeyEmail(baseURL);
      await getField("Email").fill(email);
      await expect(getField("Email")).toHaveValue(email);
      await page.locator("#password").fill(`Journey-${Date.now()}-pass`);
      await getButton("Sign up").click();

      // The sign-up is a server action, and nothing holds it up.
      await expect(page).toHaveURL(/\/onboarding/, { timeout: 20_000 });
    } finally {
      hold.dispose();
    }
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await skipOnboardingIfPresent(page, "/library");
    await expect(page.getByTestId("profile-popout-menu-trigger")).toBeVisible();
  });

  await test.step("a check that gets no answer is cancelled, and the next one reaches the server", async () => {
    const loginVisits = recordLoginVisits(page);
    const hold = await holdNextSessionCheck(page);
    let heldCheck: Request | null = null;
    try {
      void hold.held.then(
        (request) => {
          heldCheck = request;
        },
        () => undefined,
      );
      await refocusUntil(page, () => heldCheck !== null);

      // Cancelled at its deadline; the retry after it is a request of its own.
      const answered = nextSuccessfulSessionCheck(page);
      const cancelled = await page.waitForEvent("requestfailed", {
        predicate: (request) => request === heldCheck,
        timeout: 30_000,
      });
      expect(cancelled.failure()?.errorText).toBeTruthy();
      await answered;
    } finally {
      hold.dispose();
    }
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await expectStillSignedIn(page, loginVisits);
  });
});
