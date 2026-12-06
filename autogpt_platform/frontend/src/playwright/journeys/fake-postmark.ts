import { expect, type Page, test } from "@playwright/test";
import { authHeaders, isLocalStack } from "./journey-user";

/**
 * The journeys stack's Postmark is a fake in the scripted_model service
 * (autogpt_platform/scripted_model/README.md, "Fake Postmark"). Every email
 * the platform sends lands in its inbox: notifications, and Better Auth's
 * reset and verification emails, which the frontend hands to the backend's
 * mailer. These read that inbox.
 */
const FAKE_POSTMARK_URL =
  process.env.PLAYWRIGHT_FAKE_POSTMARK_URL ?? "http://localhost:4010";

/**
 * The domain for users whose email a journey reads. It deliberately ignores
 * PLAYWRIGHT_JOURNEY_EMAIL_DOMAIN, which wins for every other journey user:
 * that variable may name any domain, and the backend never mails
 * @previews.agpt.co (`_suppress_preview_email`), the journey users' default
 * against a deployed app.
 */
export const CAPTURED_EMAIL_DOMAIN = "example.com";

// The default deadline for an email to arrive. Auth email, such as a reset
// link, is sent while the request that asked for it is answered.
const EMAIL_TIMEOUT_MS = 15_000;
/**
 * The deadline for a notification email, such as a Marketplace review's. It
 * waits in RabbitMQ for the notification service, which a slow runner can hold
 * up past the default.
 */
export const QUEUED_EMAIL_TIMEOUT_MS = 45_000;
// One read of the fake's inbox, which answers from memory at once; a fake
// that took the connection and never answered would otherwise wait out the test.
const FAKE_READ_TIMEOUT_MS = 5_000;

export interface CapturedEmail {
  id: string;
  submitted_at: string;
  stream: string;
  from: string;
  to: string[];
  cc: string[];
  bcc: string[];
  reply_to: string | null;
  subject: string;
  /** What it is: the notification type (`verdict`), `auth` or `owner_email`. */
  tag: string | null;
  html_body: string | null;
  text_body: string | null;
  headers: Record<string, string>;
  /** Postmark's `TrackOpens` and `TrackLinks` the platform sent. */
  track_opens: boolean | null;
  track_links: string | null;
}

/**
 * Skips the journey against a deployed app, whose email is real. On a local
 * stack, fails unless the fake Postmark is up.
 */
export async function requireCapturedEmail() {
  test.skip(
    !isLocalStack(),
    "the fake Postmark runs only in a local stack with docker-compose.journeys.yml",
  );
  const up = await fetch(inboxURL("nobody@example.com"), {
    signal: AbortSignal.timeout(FAKE_READ_TIMEOUT_MS),
  })
    .then((response) => response.ok)
    .catch(() => false);
  if (!up) {
    throw new Error(
      `the fake Postmark isn't answering at ${FAKE_POSTMARK_URL}. Start the ` +
        "stack with docker-compose.journeys.yml (see " +
        "src/playwright/journeys/README.md).",
    );
  }
}

/** Every email sent to `address` (To, Cc or Bcc), oldest first. */
export async function capturedEmails(
  address: string,
): Promise<CapturedEmail[]> {
  const response = await fetch(inboxURL(address), {
    signal: AbortSignal.timeout(FAKE_READ_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(
      `reading the fake Postmark's inbox for ${address}: HTTP ${response.status}`,
    );
  }
  return ((await response.json()) as { messages: CapturedEmail[] }).messages;
}

/** Forgets every email sent to `address`, e.g. before a step that sends more. */
export async function forgetCapturedEmails(address: string) {
  const response = await fetch(inboxURL(address), {
    method: "DELETE",
    signal: AbortSignal.timeout(FAKE_READ_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(
      `clearing the fake Postmark's inbox for ${address}: HTTP ${response.status}`,
    );
  }
}

interface WaitOptions {
  /** Count only the emails this picks out, e.g. by subject. */
  matching?: (email: CapturedEmail) => boolean;
  timeout?: number;
}

/**
 * Waits until `count` emails have been sent to `address`, counting only those
 * `matching` picks out, and returns them, oldest first. Fails when the
 * deadline passes first, or when more than `count` have arrived: an email
 * sent twice is a bug. One that arrives later still can be; check the inbox
 * again once the journey's steps are done.
 */
export async function waitForEmails(
  address: string,
  count: number,
  { matching = () => true, timeout = EMAIL_TIMEOUT_MS }: WaitOptions = {},
) {
  let emails: CapturedEmail[] = [];
  await expect
    .poll(
      async () => {
        emails = (await capturedEmails(address)).filter(matching);
        return emails.length;
      },
      { message: `emails sent to ${address}`, timeout },
    )
    .toBeGreaterThanOrEqual(count);
  expect(
    emails.map((email) => email.subject),
    `the emails sent to ${address}`,
  ).toHaveLength(count);
  return emails;
}

/**
 * The one link in `email` that `pattern` matches. It must be in the plain-text
 * part, and the HTML part must link to it and nowhere else matching, so the
 * button and the link a reader copies go to the same place.
 */
export function emailLink(email: CapturedEmail, pattern: RegExp) {
  const matches = (url: string) => url.match(pattern) !== null;
  const inText = distinct(email.text_body?.match(URL_IN_TEXT) ?? []).filter(
    matches,
  );
  const inHTML = distinct(
    Array.from(email.html_body?.matchAll(HREF) ?? [], ([, href]) =>
      unescapeHTML(href),
    ),
  ).filter(matches);
  expect(
    inText,
    `links matching ${pattern} in the text of "${email.subject}"`,
  ).toHaveLength(1);
  expect(
    inHTML,
    `links matching ${pattern} in the HTML of "${email.subject}"`,
  ).toEqual(inText);
  return inText[0];
}

const URL_IN_TEXT = /https?:\/\/[^\s<>"')\]]+/g;
const HREF = /href="([^"]+)"/g;

function inboxURL(address: string) {
  return `${FAKE_POSTMARK_URL}/__postmark__/messages?${new URLSearchParams({ to: address })}`;
}

function distinct(values: string[]) {
  return [...new Set(values)];
}

// The templates escape an href's & and quotes; nothing else reaches a URL.
function unescapeHTML(value: string) {
  return value
    .replace(/&#(\d+);/g, (_, code: string) =>
      String.fromCharCode(Number(code)),
    )
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, "&");
}

// Better Auth's verification email (backend/notifications/auth.py) and its
// link: /api/auth/verify-email?token=…
const VERIFY_SUBJECT = "Verify your AutoGPT Platform email";
const VERIFY_LINK = /\/api\/auth\/verify-email\?/;

/**
 * Verifies the signed-in user's address the way a person does: asks for the
 * verification email, then opens its link. Product email goes only to a
 * verified address.
 */
export async function verifyAddress(page: Page, email: string) {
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

/** Whether the signed-in user's address is verified, read past the session
 *  cookie cache, which keeps the user as they signed in. */
export async function isEmailVerified(page: Page) {
  const response = await page.request.get("/api/auth/get-session", {
    params: { disableCookieCache: "true" },
  });
  expect(response.ok(), `reading the session: ${response.status()}`).toBe(true);
  const session = (await response.json()) as {
    user?: { emailVerified?: boolean };
  } | null;
  return session?.user?.emailVerified;
}
