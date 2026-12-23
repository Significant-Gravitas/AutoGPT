import type { Browser, Page } from "@playwright/test";
import { markChangelogSeen } from "../utils/changelog";
import { markTopUpPromptSeen } from "../utils/top-up-prompt";
import {
  adminGrantUnavailable,
  grantAdminRole,
  revokeAdminRole,
} from "./admin-role";
import { captureAnalytics, type CapturedEvent } from "./analytics-capture";
import {
  answerBanner,
  expectAnsweredOutsideRegions,
  expectBannerAsking,
  openCookieSettings,
  installCookiebot,
  type Answer,
} from "./cookiebot-stub";
import {
  CAPTURED_EMAIL_DOMAIN,
  emailLink,
  requireCapturedEmail,
  waitForEmails,
} from "./fake-postmark";
import {
  expectLastMarketingConsent,
  requireFakePostHog,
  waitForEvents,
} from "./fake-posthog";
import {
  asAnotherPerson,
  expect,
  serveHostedFlags,
  test as journeyTest,
  type Person,
} from "./fixtures";
import { watchForUnexpectedErrors } from "./guard";
import {
  authHeaders,
  newJourneyUser,
  signIn,
  signUp,
  type JourneyUser,
} from "./journey-user";
import { JOURNEY_USER_AGENT } from "./user-agent";

// SECRT-4256. PostHog forwards signup_completed, trial_started and
// trial_converted to Meta Ads only for a person whose `marketing_consent` is
// true, so each account's Cookiebot answer is kept on its person, by the
// backend (backend/data/cookie_consent.py). The spec:
//
//   After each entry in consent state s, the last `marketing_consent` PostHog
//   received for that user equals s's marketing answer (none while it is
//   pending), and the browser sent PostHog nothing unless s allows
//   statistics.
//
// Cookiebot is cookiebot-stub.ts, a stand-in for uc.js with its contract,
// switched on for these contexts only by a Playwright build's cookie; the
// backend's PostHog is the fake in the scripted model (fake-posthog.ts), and
// the browser's is captured by analytics-capture.ts, following Cookiebot.
//
// The stack has no OAuth provider. Better Auth's provider callback signs the
// person in and redirects to /auth/callback?provider=…, which sets the
// account up and reads the answer; the OAuth rows enter there with a fresh
// session that has no account yet, as Google's callback leaves one.

interface ConsentState {
  name: string;
  /** How the visitor answers the banner; null: they never do. */
  answer: Answer | null;
  /** Outside every region Cookiebot asks in: "-1", never asked. */
  outsideRegions?: boolean;
  /** The `marketing_consent` PostHog must hold; undefined: none. */
  marketing: boolean | undefined;
  statistics: boolean;
}

const NONE: Answer = {
  preferences: false,
  statistics: false,
  marketing: false,
};
const ALL: Answer = { preferences: true, statistics: true, marketing: true };

const STATES: ConsentState[] = [
  { name: "no cookie", answer: null, marketing: undefined, statistics: false },
  { name: "declined all", answer: NONE, marketing: false, statistics: false },
  {
    name: "statistics only",
    answer: { ...NONE, statistics: true },
    marketing: false,
    statistics: true,
  },
  {
    name: "marketing only",
    answer: { ...NONE, marketing: true },
    marketing: true,
    statistics: false,
  },
  {
    name: "everything allowed",
    answer: ALL,
    marketing: true,
    statistics: true,
  },
  {
    name: "-1, outside every region",
    answer: null,
    outsideRegions: true,
    marketing: true,
    statistics: true,
  },
];

function state(name: string): ConsentState {
  const found = STATES.find((candidate) => candidate.name === name);
  if (!found) throw new Error(`no consent state ${name}`);
  return found;
}

// Every ordered change between the four answers a person can give, split in
// two walks from no answer so each stays short: 12 changes in all.
const WALKS = [
  [
    "declined all",
    "statistics only",
    "marketing only",
    "everything allowed",
    "declined all",
    "marketing only",
    "statistics only",
  ],
  [
    "statistics only",
    "everything allowed",
    "marketing only",
    "declined all",
    "everything allowed",
    "statistics only",
    "declined all",
  ],
];

const VERIFY_SUBJECT = "Verify your AutoGPT Platform email";
const VERIFY_LINK = /\/api\/auth\/verify-email\?/;

const test = journeyTest.extend<{ admin: Person }>({
  admin: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, who: "the admin" },
      async (person) => {
        try {
          await grantAdminRole(person.page, person.user);
          await provide(person);
        } finally {
          await revokeAdminRole(person.user);
        }
      },
    );
  },
});

test.beforeEach(async ({ context }) => {
  await requireFakePostHog();
  // The app caps sign-ups per client address; each test claims its own.
  await context.setExtraHTTPHeaders(authHeaders());
});

test.describe("marketing consent on the PostHog person", () => {
  for (const s of STATES) {
    test(`signing up with the form, ${s.name}`, async ({ page, baseURL }) => {
      const analytics = await captureAnalytics(page.context(), {
        consent: "cookiebot",
      });
      await arriveIn(page, baseURL, s, "/signup");

      const user = newJourneyUser();
      await page.getByLabel("Email").fill(user.email);
      await page.getByLabel("Password", { exact: true }).fill(user.password);
      await page.getByRole("button", { name: "Sign up" }).click();
      await expect(page).toHaveURL(/\/(onboarding|home|copilot)/);

      const userID = await signedInUserID(page);
      await expectSignupCarries(userID, s);
      await expectTheSpec(page, userID, s, analytics.events);
    });

    test(`signing up through the email link, ${s.name}`, async ({
      page,
      baseURL,
    }) => {
      await requireCapturedEmail();
      const analytics = await captureAnalytics(page.context(), {
        consent: "cookiebot",
      });
      await arriveIn(page, baseURL, s, "/signup");

      const user = newJourneyUser(CAPTURED_EMAIL_DOMAIN);
      const userID = await signUpOnly(page, user);
      const asked = await page.request.post(
        "/api/auth/send-verification-email",
        {
          headers: authHeaders(),
          data: {
            email: user.email,
            callbackURL: "/auth/callback?method=email",
          },
        },
      );
      expect(asked.ok(), `asking for the link: ${asked.status()}`).toBe(true);
      const [email] = await waitForEmails(user.email, 1, {
        matching: (sent) => sent.subject === VERIFY_SUBJECT,
      });
      await page.goto(emailLink(email, VERIFY_LINK));
      await expect(page).toHaveURL(/\/(onboarding|home|copilot)/);

      await expectSignupCarries(userID, s);
      await expectTheSpec(page, userID, s, analytics.events);
    });

    test(`landing from an OAuth sign-up, ${s.name}`, async ({
      page,
      baseURL,
    }) => {
      const analytics = await captureAnalytics(page.context(), {
        consent: "cookiebot",
      });
      await arriveIn(page, baseURL, s, "/signup");

      const userID = await signUpOnly(page, newJourneyUser());
      await page.goto("/auth/callback?provider=google");
      await expect(page).toHaveURL(/\/(onboarding|home|copilot)/);

      await expectSignupCarries(userID, s);
      await expectTheSpec(page, userID, s, analytics.events);
    });

    test(`signing in with the form, ${s.name}`, async ({ page, baseURL }) => {
      // An account set up before this browser answered holds no answer.
      const user = newJourneyUser();
      const userID = await signUpOnly(page, user);
      const setUp = await page.request.post("/api/proxy/api/auth/user");
      expect(setUp.ok(), `account setup: ${setUp.status()}`).toBe(true);
      await page.context().clearCookies();

      const analytics = await captureAnalytics(page.context(), {
        consent: "cookiebot",
      });
      await arriveIn(page, baseURL, s, "/login");
      await page.getByLabel("Email", { exact: true }).fill(user.email);
      await page.getByLabel("Password", { exact: true }).fill(user.password);
      await page.getByRole("button", { name: "Log in" }).click();
      await expect(page).toHaveURL(/\/(onboarding|home|copilot)/);

      await expectTheSpec(page, userID, s, analytics.events);
    });
  }

  WALKS.forEach((walk, index) => {
    test(`every change of answer while signed in, withdrawals with analytics off included (${index + 1} of ${WALKS.length})`, async ({
      page,
      baseURL,
      journeyUser,
    }) => {
      // Seven changes, each with a page load and a round trip through the
      // fake PostHog: about 95 s on CI (walk 1 timed out at 90 s on its last
      // change). The named wait that stalls should fail, not this timeout.
      test.setTimeout(180_000);
      const userID = journeyUser.id!;
      const analytics = await captureAnalytics(page.context(), {
        consent: "cookiebot",
      });
      await installCookiebot(page.context(), baseURL!);
      await page.goto("/settings/account");
      await expectBannerAsking(page);
      await expectTheSpec(page, userID, state("no cookie"), analytics.events);

      for (const name of walk) {
        const next = state(name);
        await openCookieSettings(page);
        const answeredAt = await answerBanner(page, next.answer!);
        // A page load under the new answer, for the browser to send PostHog
        // or hold back: a change that keeps statistics allowed sends nothing
        // new by itself.
        await page.goto("/settings/account");
        await expectTheSpec(page, userID, next, () =>
          analytics
            .events()
            .filter((event) => capturedAfter(event, answeredAt)),
        );
      }
    });
  });

  test("Cookiebot asking again over an accept records false", async ({
    page,
    baseURL,
    journeyUser,
  }) => {
    const userID = journeyUser.id!;
    const cookiebot = await installCookiebot(page.context(), baseURL!);
    await openCookieSettings(page);
    await answerBanner(page, ALL);
    await expectLastMarketingConsent(page, userID, true);

    // A new banner version: the accept stays stored, unanswered, until the
    // person answers again.
    cookiebot.askAgain();
    await page.reload();
    await expectBannerAsking(page);
    await expectLastMarketingConsent(page, userID, false);
  });

  test("an accept given earlier in another browser doesn't undo a newer decline", async ({
    browser,
    page,
    baseURL,
    flagOverrides,
    journeyUser,
  }) => {
    const userID = journeyUser.id!;
    await installCookiebot(page.context(), baseURL!);
    await openCookieSettings(page);
    await answerBanner(page, ALL);
    await expectLastMarketingConsent(page, userID, true);

    await inAnotherBrowser(
      browser,
      { baseURL: baseURL!, flagOverrides, user: journeyUser },
      async (other) => {
        await installCookiebot(other.context(), baseURL!);
        await openCookieSettings(other);
        await answerBanner(other, NONE);
        await expectLastMarketingConsent(other, userID, false);
      },
    );

    // This browser still holds the older accept, and reports it again.
    const reported = page.waitForResponse(
      (response) =>
        response.url().endsWith("/api/auth/user/cookie-consent") &&
        response.request().method() === "POST",
    );
    await page.reload();
    expect((await reported).status()).toBe(204);
    await expectLastMarketingConsent(page, userID, false);
  });

  test.describe("acting as the user", () => {
    const noAdmin = adminGrantUnavailable();
    test.skip(Boolean(noAdmin), noAdmin);

    test("while an admin acts as the user, nothing is recorded for them", async ({
      page,
      baseURL,
      journeyUser,
      admin,
    }) => {
      const userID = journeyUser.id!;
      await installCookiebot(admin.page.context(), baseURL!);
      await admin.page.goto(`/admin/users?user=${userID}`);
      await admin.page.getByRole("button", { name: "Impersonate" }).click();
      // The page says it is impersonating, and then reloads: a step taken
      // before the reload is over is cut off by it.
      const reloaded = admin.page.waitForEvent("load");
      await admin.page
        .getByRole("dialog")
        .getByRole("button", { name: "Impersonate" })
        .click();
      await reloaded;
      await expect(
        admin.page.getByRole("button", { name: "Stop impersonating" }),
      ).toBeVisible();

      // The admin's browser answers while acting as the user...
      await openCookieSettings(admin.page);
      await answerBanner(admin.page, ALL);
      // ...and a report it sends as the user is refused.
      const sent = await admin.page.request.post(
        "/api/proxy/api/auth/user/cookie-consent",
        {
          headers: { "X-Act-As-User-Id": userID },
          data: { marketing: true, answered_at: new Date().toISOString() },
        },
      );
      expect(sent.status()).toBe(204);

      await expectLastMarketingConsent(page, userID, undefined);
    });
  });

  test("without a Cookiebot domain group nothing is recorded", async ({
    page,
    baseURL,
  }) => {
    // A self-hosted install has no banner. A CookieConsent cookie left on the
    // host by something else still records nothing.
    await page.context().addCookies([
      {
        name: "CookieConsent",
        value: encodeURIComponent(
          `{stamp:'x',necessary:true,preferences:true,statistics:true,marketing:true,method:'explicit',ver:1,utc:${Date.now()},region:'de'}`,
        ),
        url: baseURL!,
      },
    ]);
    await page.goto("/signup");
    const user = newJourneyUser();
    await page.getByLabel("Email").fill(user.email);
    await page.getByLabel("Password", { exact: true }).fill(user.password);
    await page.getByRole("button", { name: "Sign up" }).click();
    await expect(page).toHaveURL(/\/(onboarding|home|copilot)/);

    const userID = await signedInUserID(page);
    await expectSignupCarries(userID, state("no cookie"));
    await expectLastMarketingConsent(page, userID, undefined);
  });

  test("the journeys' forced analytics capture doesn't change what is reported", async ({
    page,
    baseURL,
    journeyUser,
  }) => {
    // How other journeys run: analytics forced on, advertising off. The
    // answer reported is still the visitor's to Cookiebot.
    await captureAnalytics(page.context());
    await installCookiebot(page.context(), baseURL!);
    await openCookieSettings(page);
    await answerBanner(page, { ...NONE, marketing: true });
    await expectLastMarketingConsent(page, journeyUser.id!, true);
  });
});

/**
 * Opens `path` in state `s`: answers the banner, leaves it asking, or waits
 * for Cookiebot's `-1`, so an entry that follows reads the answer.
 */
async function arriveIn(
  page: Page,
  baseURL: string | undefined,
  s: ConsentState,
  path: string,
) {
  await installCookiebot(page.context(), baseURL!, {
    outsideRegions: s.outsideRegions,
  });
  await page.goto(path);
  if (s.answer) await answerBanner(page, s.answer);
  else if (s.outsideRegions) await expectAnsweredOutsideRegions(page);
  else await expectBannerAsking(page);
}

/** The spec's sentence, for one user after one entry in state `s`. */
async function expectTheSpec(
  page: Page,
  userID: string,
  s: ConsentState,
  sentSince: () => CapturedEvent[],
) {
  await expectLastMarketingConsent(page, userID, s.marketing);
  if (s.statistics) {
    // The capture works, so its silence in the other states means something.
    await expect
      .poll(() => sentSince().length, {
        message: "what the browser sent PostHog with statistics allowed",
      })
      .toBeGreaterThan(0);
  } else {
    expect(
      sentSince().map((event) => event.event),
      `what the browser sent PostHog in "${s.name}"`,
    ).toEqual([]);
  }
}

/** `signup_completed` itself carries the answer, as a `$set`. */
async function expectSignupCarries(userID: string, s: ConsentState) {
  const [signup] = await waitForEvents(userID, "signup_completed");
  const set = signup.properties.$set as Record<string, unknown> | undefined;
  expect(set?.marketing_consent, "signup_completed's marketing_consent").toBe(
    s.marketing,
  );
}

function capturedAfter(event: CapturedEvent, moment: number) {
  return event.timestamp !== undefined && Date.parse(event.timestamp) > moment;
}

async function signUpOnly(page: Page, user: JourneyUser) {
  const { id } = await signUp(page, user);
  if (!id) throw new Error(`no user id for ${user.email}`);
  return id;
}

async function signedInUserID(page: Page) {
  const response = await page.request.get("/api/auth/get-session");
  expect(response.ok(), `reading the session: ${response.status()}`).toBe(true);
  const session = (await response.json()) as { user?: { id?: string } } | null;
  const id = session?.user?.id;
  if (!id) throw new Error("no signed-in user");
  return id;
}

/** The same person signed in from a browser of their own, closed afterwards. */
async function inAnotherBrowser(
  browser: Browser,
  options: {
    baseURL: string;
    flagOverrides: Record<string, unknown>;
    user: JourneyUser;
  },
  body: (page: Page) => Promise<void>,
) {
  const context = await browser.newContext({
    baseURL: options.baseURL,
    bypassCSP: true,
    userAgent: JOURNEY_USER_AGENT,
    extraHTTPHeaders: authHeaders(),
  });
  const guard = watchForUnexpectedErrors(context, [], test.info().annotations);
  try {
    await markChangelogSeen(context);
    await markTopUpPromptSeen(context);
    await serveHostedFlags(context, options.flagOverrides);
    const page = await context.newPage();
    await signIn(page, options.user);
    await body(page);
    expect(await guard.collect(), "the other browser's errors").toEqual([]);
  } finally {
    await context.close();
  }
}
