import type { Browser, BrowserContext, Page } from "@playwright/test";
import { randomBytes } from "crypto";
import {
  adminGrantUnavailable,
  grantAdminRole,
  revokeAdminRole,
} from "./admin-role";
import {
  captureAnalytics,
  type CapturedEvent,
  type SentToAnalytics,
} from "./analytics-capture";
import { expect, test as journeyTest } from "./fixtures";
import {
  checkFormsOn,
  contextWithoutJavaScript,
  type FormCheck,
  type PageCheck,
} from "./forms-before-hydration";
import { type JourneyUser, provisionNewJourneyUser } from "./journey-user";
import { sampleMarketplace, submitAListing } from "./route-samples";
import {
  accessOf,
  isDynamic,
  listAppRoutes,
  ROUTE_RULES,
  type Who,
} from "./route-table";

// What people type, and the secret a one-time link brings, stay out of URLs
// and out of analytics:
// - before a page's JavaScript has run, a form in its server HTML can only be
//   sent by the browser itself: a GET, unless the form says POST, which puts
//   every field in the URL. So every page in src/app (route-table.ts) is
//   opened with JavaScript off, as the person it's for, and each form is sent
//   as a person could send it and as a script could (a password manager's
//   auto-submit), with a value of its own in each field
//   (forms-before-hydration.ts). None of those values may reach a URL;
// - a reset link's token, and the password typed on its page, reach none of
//   the requests analytics sends (analytics-capture.ts), its person
//   properties and flag requests included.

type StorageState = Awaited<ReturnType<BrowserContext["storageState"]>>;

const ROUTES = listAppRoutes();
// Pages rendered in the browser: their server HTML is the same whatever the
// id, so any id shows it.
const BROWSER_RENDERED = new Set([
  "/link/[token]",
  "/org/invite/[token]",
  "/share/[token]",
  "/share/chat/[token]",
  "/library/agents/[id]",
  "/experts/[expertId]",
]);
const ANY_ID = "url-privacy-journey";
// Each crawl may take 7 s a page: about five times what a page took in the
// slowest CI run so far (1.4 s), so its limit grows with the routes.
const PAGE_BUDGET_MS = 7_000;
// A reset link, as analytics should get it.
const MASKED_RESET_LINK = "/reset-password?token=[REDACTED]";

/**
 * Fields a page keeps in its own URL once it is ready, so a GET before then
 * puts nothing there that the page wouldn't. Each says why; analytics masks
 * an address or a secret in them all the same (lib/url-secrets.ts).
 */
const IN_URL_BY_DESIGN = [
  {
    page: "/admin/users",
    name: "user",
    why: "the user lookup keeps who was looked up in its URL (useAdminUserLookup), so a lookup can be linked to",
  },
];

interface Fixtures {
  /** Signs a new user in as a platform admin, once; the role is taken back
   *  when the test ends. */
  asAdmin: () => Promise<{ page: Page; storageState: StorageState }>;
}

const test = journeyTest.extend<Fixtures>({
  asAdmin: async ({ page }, provide) => {
    let admin: JourneyUser | undefined;
    let signedIn:
      | Promise<{ page: Page; storageState: StorageState }>
      | undefined;
    async function signInAnAdmin() {
      admin = await provisionNewJourneyUser(page);
      await grantAdminRole(page, admin);
      return { page, storageState: await page.context().storageState() };
    }
    try {
      await provide(() => (signedIn ??= signInAnAdmin()));
    } finally {
      // A test that timed out mid-grant leaves the grant running: the role
      // is taken back once it is done.
      await signedIn?.catch(() => undefined);
      if (admin) await revokeAdminRole(admin);
    }
  },
});

test.describe("url privacy journey", () => {
  test.describe.configure({ timeout: 120_000 });

  test("no form sends what a signed-out visitor types in a URL before its page is ready", async ({
    browser,
    baseURL,
    page,
  }) => {
    const reset = resetLink();
    const pages = [
      ...pagesFor("visitor"),
      ...(await marketplaceSamples(page)),
      reset,
    ];
    allowForPages(pages);
    const checks = await checkPages(browser, baseURL, undefined, pages);
    expectAFormOn(checks, reset);
    await expectNothingTypedInURLs(checks);
  });

  test("no form sends what a signed-in user types in a URL before its page is ready", async ({
    browser,
    baseURL,
    page,
    journeyUser: _user,
  }) => {
    const storageState = await page.context().storageState();
    const reset = resetLink();
    const pages = [
      ...pagesFor("user"),
      ...(await marketplaceSamples(page)),
      reset,
    ];
    allowForPages(pages);
    const checks = await checkPages(
      browser,
      baseURL,
      storageState,
      signOutLast(pages),
    );
    expectAFormOn(checks, reset);
    await expectNothingTypedInURLs(checks);
  });

  test("no form sends what an admin types in a URL before its page is ready", async ({
    browser,
    baseURL,
    asAdmin,
  }) => {
    const noAdmin = adminGrantUnavailable();
    test.skip(Boolean(noAdmin), noAdmin);
    const admin = await asAdmin();
    const listing = await submitAListing(admin.page);
    const pages = [
      ...pagesFor("admin"),
      `/admin/marketplace/preview/${listing.versionID}`,
    ];
    allowForPages(pages);
    await expectNothingTypedInURLs(
      await checkPages(browser, baseURL, admin.storageState, pages),
    );
  });

  test("a reset link's token, and the password typed on its page, never reach analytics", async ({
    page,
    context,
    // Signed in, so analytics also gets the person's sign-in and flags.
    journeyUser: _resetter,
  }) => {
    const analytics = await captureAnalytics(context);
    const token = `token${randomBytes(12).toString("hex")}`;
    const typed = `Typed-${randomBytes(8).toString("hex")}-1`;

    await page.goto(`/reset-password?token=${token}`);
    const update = page.getByRole("button", {
      name: "Update password",
      exact: true,
    });
    await expect(update).toBeEnabled();
    await page.getByLabel("Password", { exact: true }).fill(typed);
    await page.getByLabel("Confirm Password", { exact: true }).fill(typed);
    await update.click();
    // The server refuses the made-up token.
    await expect(
      page.getByText("Invalid token", { exact: true }),
    ).toBeVisible();
    // posthog-js sends in batches, and one still queued when a page is left
    // can be lost, so the page is left only once its own have arrived.
    await expect
      .poll(() => whatTheResetPageSent(analytics.events(), analytics.sent()), {
        message:
          "analytics should get the page view, and the person's first page as their sign-in and flag request send it, all with the link masked",
        timeout: 45_000,
      })
      .toEqual({
        pageView: true,
        signIn: expect.stringMatching(endsWith(MASKED_RESET_LINK)),
        flags: expect.stringMatching(endsWith(MASKED_RESET_LINK)),
      });
    await page.goto("/marketplace");
    await expect
      .poll(() => pageViews(analytics.events()), {
        message: "analytics should get the next page's view",
        timeout: 45_000,
      })
      .toContainEqual(expect.stringMatching(endsWith("/marketplace")));
    expect(
      analytics
        .sent()
        .filter(({ body }) => body.includes(token) || body.includes(typed))
        .map(({ path, body }) => `${path}: ${body.slice(0, 300)}`),
      "requests to analytics that carried the token or the password",
    ).toEqual([]);
  });
});

/** The static pages for `who`, as a person opens them, then the dynamic
 *  pages rendered in the browser, at any id. */
function pagesFor(who: Who) {
  const forWho = ROUTES.filter((route) => isFor(route, who));
  return [
    ...forWho
      .filter((route) => !isDynamic(route))
      .map((route) => ROUTE_RULES[route]?.visit ?? route),
    ...forWho
      .filter((route) => BROWSER_RENDERED.has(route))
      .map((route) => route.replace(/\[[^\]]+\]/g, ANY_ID)),
  ];
}

function isFor(route: string, who: Who) {
  const access = accessOf(route);
  if (who === "visitor") return access === "public";
  if (who === "user") return access !== "admin";
  return access === "admin";
}

// Room for every page a crawl opens, and never less than the describe's.
function allowForPages(pages: string[]) {
  test.setTimeout(Math.max(120_000, pages.length * PAGE_BUDGET_MS));
}

// The page a reset email links to, with a token of its shape.
function resetLink() {
  return `/reset-password?token=${randomBytes(18).toString("base64url")}`;
}

// The Marketplace's pages render on the server, so they need real listings.
async function marketplaceSamples(page: Page) {
  const { agent, creator, expert, skill } = await sampleMarketplace(page);
  const samples = [agent, creator, expert, skill];
  for (const route of ROUTES.filter((route) =>
    route.startsWith("/marketplace/"),
  )) {
    if (isDynamic(route) && !samples.some((sample) => sample?.route === route))
      note("unsampled route", `${route}: nothing to fill it in with here`);
  }
  return samples.flatMap((sample) => (sample ? [sample.path] : []));
}

// /logout ends the session the others are opened with.
function signOutLast(pages: string[]) {
  const ends = (path: string) => ROUTE_RULES[path]?.ownSession;
  return [...pages.filter((path) => !ends(path)), ...pages.filter(ends)];
}

async function checkPages(
  browser: Browser,
  baseURL: string | undefined,
  storageState: StorageState | undefined,
  pages: string[],
) {
  const context = await contextWithoutJavaScript(
    browser,
    baseURL,
    storageState,
  );
  const seen = new Set<string>();
  const checks: PageCheck[] = [];
  try {
    for (const path of pages)
      checks.push(await checkFormsOn(context, path, seen));
  } finally {
    await context.close();
  }
  return checks;
}

async function expectNothingTypedInURLs(checks: PageCheck[]) {
  await test.info().attach("forms.json", {
    body: JSON.stringify(checks, null, 2),
    contentType: "application/json",
  });
  const forms = checks.flatMap((check) => check.forms);
  for (const form of forms) {
    note(
      "form",
      `${form.path}, sent by ${form.sentBy}: ${form.outcome}${form.sentTo ? ` to ${form.sentTo}` : ""} (${form.fields.join(", ")})`,
    );
  }
  const problems = [
    ...checks
      .filter((check) => !answeredAsExpected(check))
      .map(
        (check) =>
          `${check.path}: the server answered ${check.status ?? "nothing"}`,
      ),
    ...forms
      .filter((form) => form.outcome === "refused")
      .map(
        (form) =>
          `${form.path}: refused the journey's values, so where a person's go is unknown (${form.refusal})`,
      ),
    ...forms.flatMap((form) =>
      form.leaked
        .filter((leak) => !isInURLByDesign(form, leak))
        .map(
          ({ field, url }) =>
            `${form.path}: sent by ${form.sentBy}, what was typed into ${field} is in the URL ${url}`,
        ),
    ),
  ];
  expect(
    forms.length,
    "the server HTML of the pages opened had no form at all",
  ).toBeGreaterThan(0);
  expect(
    problems,
    `${problems.length} form problem(s) on ${checks.length} pages`,
  ).toEqual([]);
}

// Every page the journey opens answers it, but for a 404 from one a stack may
// leave out by design: a page only a hosted stack, or only a local one,
// serves (route-table.ts).
function answeredAsExpected({ path, status }: PageCheck) {
  if (status !== null && status < 400) return true;
  const rule = Object.entries(ROUTE_RULES).find(
    ([route, { visit }]) => (visit ?? route) === path,
  )?.[1];
  return status === 404 && Boolean(rule?.hostedOnly || rule?.localOnly);
}

// The page whose form a crawl is there to check, such as a reset link's.
function expectAFormOn(checks: PageCheck[], path: string) {
  expect(
    checks.find((check) => check.path === path)?.forms ?? [],
    `${path} had no form to send`,
  ).not.toEqual([]);
}

function isInURLByDesign(form: FormCheck, leak: FormCheck["leaked"][number]) {
  const page = new URL(form.landedOn, "http://page").pathname;
  const entry = IN_URL_BY_DESIGN.find(
    (known) => known.page === page && known.name === leak.name,
  );
  if (entry)
    note("in its URL by design", `${page} ${leak.field}: ${entry.why}`);
  return Boolean(entry);
}

function pageViews(events: CapturedEvent[]) {
  return events
    .filter((event) => event.event === "$pageview")
    .map((event) => event.properties.$current_url);
}

// The reset page's view, and the person's first page as their sign-in and
// their flag request send it.
function whatTheResetPageSent(
  events: CapturedEvent[],
  sent: SentToAnalytics[],
) {
  const pageView = pageViews(events).some((url) =>
    endsWith(MASKED_RESET_LINK).test(String(url)),
  );
  const signIn = events.find((event) => event.event === "$identify");
  const flags = sent
    .filter(({ path }) => path.startsWith("/flags"))
    .map(({ body }) => initialURLIn(body))
    .findLast(Boolean);
  return { pageView, signIn: signIn?.$set_once?.$initial_current_url, flags };
}

// A poll stops at the first throw, so a body that isn't JSON reads as none.
function initialURLIn(body: string): unknown {
  try {
    const parsed = JSON.parse(body) as {
      person_properties?: { $initial_current_url?: unknown };
    };
    return parsed.person_properties?.$initial_current_url;
  } catch {
    return undefined;
  }
}

function endsWith(text: string) {
  return new RegExp(`${text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`);
}

function note(type: string, description: string) {
  test.info().annotations.push({ type, description });
}
