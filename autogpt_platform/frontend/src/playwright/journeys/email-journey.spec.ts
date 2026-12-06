import { randomBytes } from "crypto";
import type {
  APIRequest,
  BrowserContext,
  Locator,
  Page,
} from "@playwright/test";
import {
  adminGrantUnavailable,
  grantAdminRole,
  revokeAdminRole,
} from "./admin-role";
import {
  CAPTURED_EMAIL_DOMAIN,
  type CapturedEmail,
  capturedEmails,
  emailLink,
  QUEUED_EMAIL_TIMEOUT_MS,
  requireCapturedEmail,
  waitForEmails,
} from "./fake-postmark";
import {
  asAnotherPerson,
  expect,
  test as journeyTest,
  type Person,
} from "./fixtures";
import { authHeaders, provisionNewJourneyUser } from "./journey-user";
import {
  ADD_34,
  approveDirectly,
  createAgent,
  newListing,
  readProfile,
  submitDirectly,
} from "./marketplace";

// The email the platform sends lands in the stack's fake Postmark, where these
// read it (fake-postmark.ts). The subjects are backend/notifications/auth.py's
// and the verdict template's.
const RESET_SUBJECT = "Reset your AutoGPT Platform password";
const VERIFY_SUBJECT = "Verify your AutoGPT Platform email";
// Better Auth's links: /api/auth/reset-password/<token>?callbackURL=… and
// /api/auth/verify-email?token=…
const RESET_LINK = /\/api\/auth\/reset-password\/[^/?]+\?/;
const VERIFY_LINK = /\/api\/auth\/verify-email\?/;
const LISTING_LINK = /\/marketplace\/agent\//;

type StorageState = Awaited<ReturnType<BrowserContext["storageState"]>>;

const test = journeyTest.extend<{ admin: Person; otherCreator: Person }>({
  // A platform admin, who reviews Marketplace submissions, in a browser of
  // their own.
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
  // Another creator, whose email the journey reads too.
  otherCreator: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asAnotherPerson(
      browser,
      {
        baseURL,
        flagOverrides,
        who: "the other creator",
        emailDomain: CAPTURED_EMAIL_DOMAIN,
      },
      provide,
    );
  },
});

test.describe("email journey", () => {
  test.beforeEach(async () => {
    await requireCapturedEmail();
  });

  test("a password reset emails one link to the address; it sets a new password, the old one and old sessions stop working, and the link works once", async ({
    page,
    baseURL,
    playwright,
  }) => {
    const user = await provisionNewJourneyUser(page, {
      emailDomain: CAPTURED_EMAIL_DOMAIN,
    });
    const before = await page.context().storageState();
    expect(
      await sessionEmail(playwright.request, baseURL, before),
      "the session the user signed up with, before the reset",
    ).toBe(user.email);
    // Someone who forgot their password isn't signed in.
    await page.context().clearCookies();

    await askForAReset(page, user.email);
    const [email] = await waitForEmails(user.email, 1);
    expect(email, "the reset email").toMatchObject({
      subject: RESET_SUBJECT,
      to: [user.email],
      cc: [],
      bcc: [],
      tag: "auth",
      // Its link holds a token, so Postmark must never track or rewrite it.
      track_opens: false,
      track_links: "None",
    });
    const link = emailLink(email, RESET_LINK);

    const newPassword = `Journey-new-${randomBytes(12).toString("hex")}`;
    await setPasswordThroughLink(page, link, newPassword);
    await logInThroughTheForm(page, user.email, newPassword);
    expect(
      await isEmailVerified(page),
      "the address, once the link mailed to it has set the password",
    ).toBe(true);
    expect(
      await signInStatus(page, user.email, user.password),
      "signing in with the old password",
    ).toBe(401);
    expect(
      await sessionEmail(playwright.request, baseURL, before),
      "the session from before the reset",
    ).toBeNull();

    await page.goto(link);
    await expect(
      page.getByRole("heading", {
        name: "Your reset password link has expired or has already been used",
      }),
    ).toBeVisible();
    await expect(page.getByLabel("Confirm Password")).toHaveCount(0);
    expect(
      await setPasswordWithToken(page, link),
      "setting a password with the used link's token",
    ).toEqual({ status: 400, code: "INVALID_TOKEN" });

    expect(
      (await capturedEmails(user.email)).map(subjectOf),
      "everything emailed to the address",
    ).toEqual([RESET_SUBJECT]);
  });

  test.describe("a notification email", () => {
    const noAdmin = adminGrantUnavailable();
    test.skip(Boolean(noAdmin), noAdmin);
    // Settings → Account's email card waits on this flag (PostHog on hosted).
    test.use({ flagOverrides: { "settings-notifications": true } });

    test("a Marketplace review emails its creator once, linking to the listing, and no more once Marketplace reviews is off in Settings → Account", async ({
      page,
      admin,
      otherCreator,
    }) => {
      // Two queued emails, each allowed QUEUED_EMAIL_TIMEOUT_MS, on top of
      // three listings and two addresses verified by email.
      test.setTimeout(180_000);
      const creator = await provisionNewJourneyUser(page, {
        emailDomain: CAPTURED_EMAIL_DOMAIN,
      });
      // Product email goes only to an address its owner has verified.
      await verifyAddress(page, creator.email);

      const first = await submitListing(page);
      await approveDirectly(admin.page, first.submission);
      const [verdict] = await waitForEmails(creator.email, 1, {
        matching: isVerdict,
        timeout: QUEUED_EMAIL_TIMEOUT_MS,
      });
      expect(verdict, "the review's email").toMatchObject({
        subject: `${first.listing.title} is live in the AutoGPT Marketplace`,
        to: [creator.email],
        cc: [],
        bcc: [],
      });
      expect(
        verdict.headers["List-Unsubscribe-Post"],
        "a product email unsubscribes in one click",
      ).toBe("List-Unsubscribe=One-Click");

      await turnOffMarketplaceReviews(page);
      const second = await submitListing(page);
      await approveDirectly(admin.page, second.submission);

      // Meanwhile, the first email's link opens the listing.
      const { username } = await readProfile(page);
      const link = emailLink(verdict, LISTING_LINK);
      expect(new URL(link).pathname, "the email's link to the listing").toBe(
        `/marketplace/agent/${username}/${first.listing.slug}`,
      );
      await page.goto(link);
      await expect(page.getByTestId("agent-title")).toHaveText(
        first.listing.title,
      );

      // Nothing shows that a skipped email's handler has finished, and the
      // queue's handlers run concurrently, so no later email strictly
      // follows it. Another creator's review, approved after all of that,
      // reaching its inbox is the closest sign: a broken switch shows unless
      // that one handler is held up for longer than this whole round trip.
      await verifyAddress(otherCreator.page, otherCreator.user.email);
      const third = await submitListing(otherCreator.page);
      await approveDirectly(admin.page, third.submission);
      await waitForEmails(otherCreator.user.email, 1, {
        matching: isVerdict,
        timeout: QUEUED_EMAIL_TIMEOUT_MS,
      });

      expect(
        (await capturedEmails(creator.email)).filter(isVerdict).map(subjectOf),
        "the reviews emailed to the creator",
      ).toEqual([verdict.subject]);
    });
  });
});

async function askForAReset(page: Page, email: string) {
  await page.goto("/login");
  // Before /login hydrates this is a plain link, which loads the reset page
  // afresh; either way, its form is waited on below.
  await page.getByRole("link", { name: "Forgot password?" }).click();
  await expect(page).toHaveURL(/\/reset-password$/);
  const send = page.getByRole("button", { name: "Send reset email" });
  await waitForHydratedForm(send);
  await page.getByLabel("Email", { exact: true }).fill(email);
  await send.click();
  await expect(
    page.locator("[data-sonner-toast]").filter({ hasText: "Check your email" }),
  ).toBeVisible();
}

async function setPasswordThroughLink(
  page: Page,
  link: string,
  password: string,
) {
  await page.goto(link);
  await expect(page).toHaveURL(/\/reset-password\?token=/);
  const update = page.getByRole("button", { name: "Update password" });
  await waitForHydratedForm(update);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByLabel("Confirm Password", { exact: true }).fill(password);
  await update.click();
  await expect(page).toHaveURL(/\/login$/);
}

/**
 * Waits until React has hydrated the form `submit` sends. /reset-password's
 * buttons are already enabled in the server's HTML, so a fill before
 * hydration is lost and a click submits the form natively: a GET that drops
 * the page's `?token=`. React puts a `__reactProps$…` key on each element it
 * hydrates, and nothing the page renders says so sooner.
 */
async function waitForHydratedForm(submit: Locator) {
  await expect(submit).toBeVisible();
  await expect
    .poll(() => formHydration(submit), {
      message: "the form should be hydrated before it is used",
    })
    .toBe("hydrated");
}

// A status rather than a throw: expect.poll stops at the first throw.
async function formHydration(submit: Locator) {
  try {
    return await submit.evaluate(
      (button) => {
        const { form } = button as HTMLButtonElement;
        if (!form) return "no form";
        const hydrated = Object.keys(form).some((key) =>
          key.startsWith("__reactProps$"),
        );
        return hydrated ? "hydrated" : "not hydrated";
      },
      undefined,
      { timeout: 2_000 },
    );
  } catch (error) {
    return `unreadable: ${error instanceof Error ? error.message.split("\n")[0] : String(error)}`;
  }
}

async function logInThroughTheForm(
  page: Page,
  email: string,
  password: string,
) {
  // The form is in the server HTML; Log in is enabled once it's hydrated.
  const logIn = page.getByRole("button", { name: "Log in", exact: true });
  await expect(logIn).toBeEnabled();
  await page.getByLabel("Email", { exact: true }).fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await logIn.click();
  await expect(page).toHaveURL(/\/home$/);
}

async function signInStatus(page: Page, email: string, password: string) {
  const response = await page.request.post("/api/auth/sign-in/email", {
    headers: authHeaders(),
    data: { email, password },
  });
  return response.status();
}

async function setPasswordWithToken(page: Page, link: string) {
  const token = new URL(link).pathname.split("/").pop();
  const response = await page.request.post("/api/auth/reset-password", {
    headers: authHeaders(),
    data: { token, newPassword: `Journey-${randomBytes(12).toString("hex")}` },
  });
  const body = (await response.json().catch(() => null)) as {
    code?: string;
  } | null;
  return { status: response.status(), code: body?.code };
}

// Who the session in `state` belongs to, read past the session cookie cache,
// which can answer for a session the database no longer has.
async function sessionEmail(
  api: APIRequest,
  baseURL: string | undefined,
  state: StorageState,
) {
  const request = await api.newContext({ baseURL, storageState: state });
  try {
    const response = await request.get("/api/auth/get-session", {
      params: { disableCookieCache: "true" },
    });
    expect(response.ok(), `reading a session: ${response.status()}`).toBe(true);
    const session = (await response.json()) as {
      user?: { email?: string };
    } | null;
    return session?.user?.email ?? null;
  } finally {
    await request.dispose();
  }
}

// Asks for the verification email a signed-in user can, and opens its link.
async function verifyAddress(page: Page, email: string) {
  const response = await page.request.post(
    "/api/auth/send-verification-email",
    { headers: authHeaders(), data: { email, callbackURL: "/home" } },
  );
  expect(
    response.ok(),
    `asking for a verification email: ${response.status()}`,
  ).toBe(true);
  const [message] = await waitForEmails(email, 1, {
    matching: (sent) => sent.subject === VERIFY_SUBJECT,
  });
  await page.goto(emailLink(message, VERIFY_LINK));
  await expect(page).toHaveURL(/\/home$/);
  expect(
    await isEmailVerified(page),
    "the address once its verification link is opened",
  ).toBe(true);
}

// Read past the session cookie cache, which keeps the user as they signed in.
async function isEmailVerified(page: Page) {
  const response = await page.request.get("/api/auth/get-session", {
    params: { disableCookieCache: "true" },
  });
  expect(response.ok(), `reading the session: ${response.status()}`).toBe(true);
  const session = (await response.json()) as {
    user?: { emailVerified?: boolean };
  } | null;
  return session?.user?.emailVerified;
}

async function submitListing(page: Page) {
  const agent = await createAgent(page, ADD_34);
  const listing = newListing();
  return { listing, submission: await submitDirectly(page, agent, listing) };
}

async function turnOffMarketplaceReviews(page: Page) {
  await page.goto("/settings/account");
  const reviews = page.getByRole("switch", { name: "Marketplace reviews" });
  await expect(reviews).toBeChecked();
  await reviews.click();
  await expect(reviews).not.toBeChecked();
  const saved = page.waitForResponse(
    (response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname ===
        "/api/proxy/api/internal/auth/user/preferences",
  );
  await page.getByRole("button", { name: "Save changes" }).click();
  expect((await saved).ok(), "saving the preference").toBe(true);
  await page.reload();
  await expect(reviews, "the preference after a reload").not.toBeChecked();
}

function isVerdict(email: CapturedEmail) {
  return email.tag === "verdict";
}

function subjectOf(email: CapturedEmail) {
  return email.subject;
}
