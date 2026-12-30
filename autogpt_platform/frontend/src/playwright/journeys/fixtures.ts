import type { Browser, BrowserContext, Page } from "@playwright/test";
import { PW_FLAG_OVERRIDES_STORAGE_KEY } from "../../services/feature-flags/pw-flag-overrides";
import { expect, test as base } from "../coverage-fixture";
import { markChangelogSeen } from "../utils/changelog";
import { markTopUpPromptSeen } from "../utils/top-up-prompt";
import { type ExpectedResponse, watchForUnexpectedErrors } from "./guard";
import hostedFlags from "./hosted-flags.json";
import {
  type JourneyUser,
  provisionJourneyUser,
  provisionNewJourneyUser,
} from "./journey-user";
import { JOURNEY_USER_AGENT } from "./user-agent";

interface JourneyOptions {
  /** API responses of 400 or more this journey provokes on purpose. */
  expectedResponses: ExpectedResponse[];
  /** Flag values to change from the hosted defaults; the rest are kept. */
  flagOverrides: Record<string, unknown>;
  /**
   * Whether `journeyUser` gets PLAYWRIGHT_JOURNEY_TIER's plan (true). A
   * journey about buying a plan sets it false, so its user starts on the tier
   * a new hosted user really has.
   */
  grantJourneyTier: boolean;
  /**
   * Flags `journeyUser`'s account alone has on, through the journeys stack's
   * per-account switch (`turnOnForAccount` in `expert-tasks.ts`). Set the
   * same flags in `flagOverrides` for the page.
   */
  accountFlags: string[];
}

interface JourneyFixtures {
  journeyGuard: void;
  /** A fresh, signed-in user who has finished onboarding. */
  journeyUser: JourneyUser;
}

export const test = base.extend<JourneyOptions & JourneyFixtures>({
  expectedResponses: [[], { option: true }],
  flagOverrides: [{}, { option: true }],
  grantJourneyTier: [true, { option: true }],
  accountFlags: [[], { option: true }],

  journeyGuard: [
    async ({ context, expectedResponses, flagOverrides }, use, testInfo) => {
      await serveHostedFlags(context, flagOverrides);
      const guard = watchForUnexpectedErrors(
        context,
        expectedResponses,
        testInfo.annotations,
      );

      await use();

      const problems = await guard.collect();
      expect(
        problems,
        `the journey hit ${problems.length} unexpected error(s). Declare ` +
          "deliberate ones with test.use({ expectedResponses }):\n\n" +
          problems.join("\n\n"),
      ).toEqual([]);
    },
    { auto: true },
  ],

  journeyUser: async ({ page, grantJourneyTier, accountFlags }, provide) => {
    await provide(
      await provisionJourneyUser(page, {
        grantTier: grantJourneyTier,
        accountFlags,
      }),
    );
  },
});

/**
 * Serves the hosted flag values, with `overrides`, to every page `context`
 * opens. A journey's own context gets them already; give them to any other
 * context it makes, such as a second user's.
 */
export async function serveHostedFlags(
  context: BrowserContext,
  overrides: Record<string, unknown>,
) {
  await context.addInitScript(
    ({ key, value }) => {
      try {
        window.localStorage.setItem(key, value);
      } catch {
        // Opaque origins (about:blank, data:) have no storage.
      }
    },
    {
      key: PW_FLAG_OVERRIDES_STORAGE_KEY,
      value: JSON.stringify(servedFlags(overrides)),
    },
  );
}

/** The flags serveHostedFlags gives a context: the hosted ones, with
 *  `overrides`. */
export function servedFlags(overrides: Record<string, unknown>) {
  return { ...hostedFlags, ...overrides };
}

export interface Person {
  page: Page;
  user: JourneyUser;
}

interface AnotherBrowserOptions {
  baseURL: string | undefined;
  flagOverrides: Record<string, unknown>;
  /** Who they are, in the guard's report: "the admin". */
  who: string;
  /** API responses of 400 or more their browser gets on purpose. */
  expectedResponses?: ExpectedResponse[];
  /** Headers every request from their browser carries: `authHeaders()` for
   * someone who signs up through the app's own form. */
  extraHTTPHeaders?: Record<string, string>;
}

/**
 * Hands `body` another person: a brand-new user, signed in, in a browser
 * context of their own that gets what the journey's context gets (see
 * `inAnotherBrowser`). Call it from a `test.extend` fixture, so the context
 * is closed after the test.
 */
export async function asAnotherPerson(
  browser: Browser,
  options: AnotherBrowserOptions & {
    /** The domain their address is at (`ProvisionOptions.emailDomain`). */
    emailDomain?: string;
  },
  body: (person: Person) => Promise<void>,
) {
  await inAnotherBrowser(browser, options, async (page) => {
    const user = await provisionNewJourneyUser(page, {
      emailDomain: options.emailDomain,
    });
    await body({ page, user });
  });
}

/**
 * Hands `body` a page in a browser context of its own, signed out, that gets
 * what the journey's context gets. That is its user agent and flags, the
 * changelog and the day's out-of-credits prompt marked seen, and a guard
 * whose findings fail the journey, naming `who`, and whose known bugs are
 * noted on the test, as the journey's own guard notes them. The context is
 * closed when `body` is done.
 */
export async function inAnotherBrowser(
  browser: Browser,
  options: AnotherBrowserOptions,
  body: (page: Page) => Promise<void>,
) {
  const { who } = options;
  const context = await browser.newContext({
    baseURL: options.baseURL,
    bypassCSP: true,
    userAgent: JOURNEY_USER_AGENT,
    extraHTTPHeaders: options.extraHTTPHeaders,
  });
  const guard = watchForUnexpectedErrors(
    context,
    options.expectedResponses ?? [],
    test.info().annotations,
  );
  let failure: unknown;
  try {
    await markChangelogSeen(context);
    await markTopUpPromptSeen(context);
    await serveHostedFlags(context, options.flagOverrides);
    await body(await context.newPage());
  } catch (error) {
    failure = error;
  }
  let problems: string[];
  try {
    problems = await guard.collect();
  } finally {
    await context.close();
  }
  if (failure) {
    // What the guard saw often explains why the setup failed.
    if (failure instanceof Error && problems.length > 0) {
      failure.message +=
        `\n\n${who} also hit ${problems.length} unexpected error(s):\n\n` +
        problems.join("\n\n");
    }
    throw failure;
  }
  expect(
    problems,
    `${who} hit ${problems.length} unexpected error(s):\n\n` +
      problems.join("\n\n"),
  ).toEqual([]);
}

export { expect };
