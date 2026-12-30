import { expect, test, type Page } from "@playwright/test";
import { isLocalStack } from "./journey-user";

/**
 * The journeys stack's PostHog is a fake in the scripted_model service
 * (autogpt_platform/scripted_model/README.md, "Fake PostHog"). Every event the
 * backend sends lands in its inbox, in the order received; these read it. It
 * also answers the backend's flag reads with the flags a journey set for the
 * account (`setAccountFlags`). The browser's PostHog never goes there
 * (analytics-capture.ts reads that).
 */
const FAKE_POSTHOG_URL =
  process.env.PLAYWRIGHT_FAKE_POSTHOG_URL ?? "http://localhost:4010";
// One read of the fake's inbox, which answers from memory at once.
const FAKE_READ_TIMEOUT_MS = 5_000;
// The backend's PostHog client sends what it queued within a second.
const RECEIVED_TIMEOUT_MS = 20_000;

export interface ReceivedEvent {
  event: string;
  distinct_id: string;
  properties: Record<string, unknown>;
  received_at: string;
}

/**
 * Skips the journey against a deployed app, whose PostHog is real. On a local
 * stack, fails unless the fake PostHog is up.
 */
export async function requireFakePostHog() {
  test.skip(
    !isLocalStack(),
    "the fake PostHog runs only in a local stack with docker-compose.journeys.yml",
  );
  const up = await fetch(inboxURL("nobody"), {
    signal: AbortSignal.timeout(FAKE_READ_TIMEOUT_MS),
  })
    .then((response) => response.ok)
    .catch(() => false);
  if (!up) {
    throw new Error(
      `the fake PostHog isn't answering at ${FAKE_POSTHOG_URL}. Start the ` +
        "stack with docker-compose.journeys.yml (see " +
        "src/playwright/journeys/README.md).",
    );
  }
}

/**
 * Sets the flags the fake PostHog serves the backend for this account alone,
 * replacing any set before: `true` or `false`, a variant key, or a JSON
 * payload. Every other account reads every flag as with PostHog off.
 */
export async function setAccountFlags(
  distinctID: string,
  flags: Record<string, unknown>,
) {
  const response = await fetch(flagsURL(distinctID), {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(flags),
    signal: AbortSignal.timeout(FAKE_READ_TIMEOUT_MS),
  }).catch((error: unknown) => {
    throw new Error(
      `the fake PostHog isn't answering at ${FAKE_POSTHOG_URL} (${String(error)}). ` +
        "Start the stack with docker-compose.journeys.yml.",
    );
  });
  if (!response.ok) {
    throw new Error(
      `setting the fake PostHog's flags for ${distinctID}: HTTP ` +
        `${response.status} ${await response.text()}`,
    );
  }
}

/** Every event the backend sent for the person, in the order received. */
export async function receivedEvents(
  distinctID: string,
): Promise<ReceivedEvent[]> {
  const response = await fetch(inboxURL(distinctID), {
    signal: AbortSignal.timeout(FAKE_READ_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(
      `reading the fake PostHog's events for ${distinctID}: HTTP ${response.status}`,
    );
  }
  return ((await response.json()) as { events: ReceivedEvent[] }).events;
}

/** A person property each event set, in order: what `$set` gave it. */
export function propertySet(
  events: ReceivedEvent[],
  property: string,
): unknown[] {
  return events.flatMap(({ properties }) => {
    const set = properties.$set;
    if (typeof set !== "object" || set === null || !(property in set)) {
      return [];
    }
    return [(set as Record<string, unknown>)[property]];
  });
}

/** The last `marketing_consent` PostHog received for the person, if any. */
export async function lastMarketingConsent(userID: string) {
  return propertySet(await receivedEvents(userID), "marketing_consent").at(-1);
}

/** Waits for `count` of the person's events named `event`, and returns them. */
export async function waitForEvents(
  userID: string,
  event: string,
  count = 1,
): Promise<ReceivedEvent[]> {
  let matching: ReceivedEvent[] = [];
  await expect
    .poll(
      async () => {
        matching = (await receivedEvents(userID)).filter(
          (received) => received.event === event,
        );
        return matching.length;
      },
      {
        message: `${event} events for ${userID}`,
        timeout: RECEIVED_TIMEOUT_MS,
      },
    )
    .toBeGreaterThanOrEqual(count);
  return matching;
}

/**
 * Waits until everything the backend sent for the person before now has
 * arrived. Asking for the account again (`POST /api/auth/user`, as a sign-in
 * does) sends the person's tier, after their stored marketing_consent if they
 * have one, behind anything the backend queued earlier, on the same client
 * and in order, so once that `$set` is in, so is the rest. Not while `page`
 * acts as someone else: neither is sent then.
 */
export async function untilReceived(page: Page, userID: string) {
  const tiersBefore = propertySet(
    await receivedEvents(userID),
    "subscription_tier",
  ).length;
  const response = await page.request.post("/api/proxy/api/auth/user");
  expect(
    response.ok(),
    `asking for the account again: ${response.status()}`,
  ).toBe(true);
  await expect
    .poll(
      async () =>
        propertySet(await receivedEvents(userID), "subscription_tier").length,
      {
        message: `the tier sent after the person's earlier events`,
        timeout: RECEIVED_TIMEOUT_MS,
      },
    )
    .toBeGreaterThan(tiersBefore);
}

// How long an absence has to hold, read again and again, before it counts.
const ABSENCE_HOLDS_MS = 2_000;
const ABSENCE_READ_EVERY_MS = 250;

/**
 * Waits until the last `marketing_consent` PostHog received for the person is
 * `expected`, `undefined` meaning none. Checked once everything sent so far
 * has arrived, so an absence is not just an answer still on its way, and an
 * absence again on every read for ABSENCE_HOLDS_MS after that.
 */
export async function expectLastMarketingConsent(
  page: Page,
  userID: string,
  expected: boolean | undefined,
) {
  const message = `the last marketing_consent PostHog received for ${userID}`;
  if (expected !== undefined) {
    await expect
      .poll(() => lastMarketingConsent(userID), {
        message,
        timeout: RECEIVED_TIMEOUT_MS,
      })
      .toBe(expected);
  }
  await untilReceived(page, userID);
  const holdsUntil =
    Date.now() + (expected === undefined ? ABSENCE_HOLDS_MS : 0);
  for (;;) {
    expect(await lastMarketingConsent(userID), message).toBe(expected);
    if (Date.now() >= holdsUntil) return;
    await new Promise((resolve) => setTimeout(resolve, ABSENCE_READ_EVERY_MS));
  }
}

function flagsURL(distinctID: string) {
  return `${FAKE_POSTHOG_URL}/__posthog__/flags?${new URLSearchParams({ distinct_id: distinctID })}`;
}

function inboxURL(distinctID: string) {
  return `${FAKE_POSTHOG_URL}/__posthog__/events?${new URLSearchParams({ distinct_id: distinctID })}`;
}
