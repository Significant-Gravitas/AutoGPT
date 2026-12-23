import type {
  Browser,
  BrowserContext,
  Locator,
  Page,
  Request,
  Route,
} from "@playwright/test";
import { markChangelogSeen } from "../utils/changelog";
import { servedFlags, serveHostedFlags, test } from "./fixtures";
import {
  BODY_READ_TIMEOUT_MS,
  type ExpectedResponse,
  watchPageForUnexpectedErrors,
} from "./guard";
import { sortVisitProblems } from "./intermittent-bugs";
import { authHeaders, type JourneyUser } from "./journey-user";
import {
  markPhoneFindings,
  PHONE_READ_OPTIONS,
  PHONE_VIEWPORT,
  phoneLayoutProblems,
  readPhoneLayout,
} from "./phone-layout";
import {
  existsInPublic,
  inAPublicFolder,
  missingPublicImage,
} from "./public-images";
import {
  APP_TITLE,
  PAGE_TITLES,
  ROUTE_RULES,
  showsNotFound,
  type Who,
} from "./route-table";
import {
  hasSettledOn,
  readTabTitle,
  recordTitlesSet,
  type TabTitle,
  tabTitleProblems,
} from "./tab-title";
import { JOURNEY_USER_AGENT } from "./user-agent";

// The route crawl's visits. Each page opens in a tab of its own, watched by
// the journey guard on that tab alone, so everything wrong is put down to the
// page that did it; the crawl reports every page's problems rather than
// stopping at the first. A session's tabs share one browser context, so a
// test opens two or three contexts rather than one per page.

type StorageState = Awaited<ReturnType<BrowserContext["storageState"]>>;

export interface Session {
  who: Who;
  /** The signed-in browser's cookies; a visitor has none. */
  storageState?: StorageState;
  /** Signs in again for a page that ends the session it is opened with. */
  user?: JourneyUser;
}

/** A dynamic route filled in with data the journey has. */
export interface Sample {
  path: string;
  shows?: string;
  expectedResponses?: ExpectedResponse[];
  /** The browser's clock runs this far ahead of the server's. */
  clockAheadMs?: number;
  /** The tab's title, exact, where the route's PAGE_TITLES entry is a
   *  pattern. */
  title?: string;
}

export interface Visit {
  route: string;
  path: string;
  session: Session;
  landsOn: string;
  shows?: string;
  /** What its tab says once it has loaded (route-table.ts's PAGE_TITLES). */
  title: string | RegExp;
  showsErrorCard: boolean;
  /** It must show the not-found page: set when the visit starts, from the
   *  flags its browser is served (route-table.ts's onlyWithFlag). */
  showsNotFound?: boolean;
  expectedResponses: ExpectedResponse[];
  ownSession: boolean;
  clockAheadMs?: number;
  /** How long it may take to land, and its checks in all. */
  landingTimeoutMs: number;
  visitTimeoutMs: number;
}

export interface VisitResult {
  visit: Visit;
  problems: string[];
  ms: number;
  /** How long its phone check took, of `ms`; null when it had none. */
  phoneMs: number | null;
  /** How long its title check took, of `ms`; null when it had none. */
  titleMs: number | null;
  /** False for a page the crawl ran out of time for: it has no problems
   *  and took no time, as it was never opened. */
  reached: boolean;
}

export interface CrawlEnv {
  browser: Browser;
  baseURL: string | undefined;
  flagOverrides: Record<string, unknown>;
  /** When the test started, or a little before: its timeout runs from then. */
  startedAt: number;
}

// Pages loaded at once. The journeys run four workers on a 4-vCPU runner
// beside the whole stack, so a crawl keeps to two.
const TABS = 2;
// What a visit's checks may take in all, and its landing, unless its route
// sets its own (route-table.ts).
const VISIT_TIMEOUT_MS = 30_000;
const GUARD_COLLECT_MS = 10_000;
// One batch of the guard's body reads past its deadline: the guard checks
// the deadline only between batches, and a batch's reads run together, each
// giving up after BODY_READ_TIMEOUT_MS. Twice that leaves room for
// describing what they read.
const GUARD_BATCH_OVERRUN_MS = 2 * BODY_READ_TIMEOUT_MS;
// The longest a visit runs once it has started: its checks, signing in again
// included; its guard, which can run one batch over its deadline; and
// opening and closing its tab.
function visitMaxMs(visit: Visit) {
  return (
    visit.visitTimeoutMs + GUARD_COLLECT_MS + GUARD_BATCH_OVERRUN_MS + 5_000
  );
}
// What the test does after its last visit: closing the crawl's browser
// contexts and attaching its report. Fixtures tear down on a timeout of
// their own.
const REPORT_MS = 5_000;
const GOTO_TIMEOUT_MS = 30_000;
const LANDING_TIMEOUT_MS = 20_000;
const LOAD_TIMEOUT_MS = 15_000;
const IDLE_TIMEOUT_MS = 3_000;
// A page's own requests have settled once none has been open for this long.
const API_QUIET_MS = 750;
const API_SETTLE_TIMEOUT_MS = 10_000;
const STALLED_REQUEST_MS = 15_000;
const CONTENT_TIMEOUT_MS = 15_000;
const SHOWS_TIMEOUT_MS = 10_000;
// How long the title check waits for React to put the tab's title in place,
// ending a second before its visit's deadline. React does it at its lowest
// priority: in a second or two after the checks before it on most pages, but
// later on a busy one, which is then noted, not failed, when its title is
// right and it set none itself (tab-title.ts).
const TITLE_TIMEOUT_MS = 5_000;
const TITLE_DEADLINE_MARGIN_MS = 1_000;
const POLL_MS = 150;
// The phone check settles the page again, its API wait capped shorter, then
// reads its layout once what the resize set moving has stopped and, when
// that's wrong, takes a screenshot. Its waits end by its visit's deadline,
// keeping PHONE_READ_RESERVE_MS back for the read and the screenshot, so a
// slow page never times out on it; a visit with less than PHONE_CHECK_MIN_MS
// of its time left skips it, with a note.
const PHONE_API_SETTLE_TIMEOUT_MS = 4_000;
const PHONE_CHECK_MIN_MS = 5_000;
const PHONE_READ_RESERVE_MS = 3_000;
const SCREENSHOT_TIMEOUT_MS = 2_000;
// The phone check stops this long before its visit's deadline, so a runner
// that pauses in it notes the page unchecked instead of failing a visit
// whose other checks passed.
const PHONE_STOP_EARLY_MS = 1_000;
// The most problems a failure lists for one page.
const PROBLEMS_SHOWN = 10;

export function planVisit(
  route: string,
  session: Session,
  sample?: Sample,
): Visit {
  const rule = ROUTE_RULES[route];
  const path = sample?.path ?? rule?.visit ?? route;
  const signedIn = session.who !== "visitor";
  const landsOn =
    (signedIn ? rule?.signedInLandsOn : undefined) ??
    rule?.landsOn ??
    pathnameOf(path);
  return {
    route,
    path,
    session,
    landsOn,
    shows: sample?.shows ?? rule?.shows,
    // A sample's path fills in its route; any other visit is checked
    // against the page it lands on.
    title: sample?.title ?? PAGE_TITLES[sample ? route : landsOn] ?? APP_TITLE,
    showsErrorCard: rule?.showsErrorCard ?? false,
    expectedResponses: [
      ...(rule?.expectedResponses ?? []),
      ...(sample?.expectedResponses ?? []),
    ],
    ownSession: rule?.ownSession ?? false,
    clockAheadMs: sample?.clockAheadMs,
    landingTimeoutMs: rule?.landingTimeoutMs ?? LANDING_TIMEOUT_MS,
    visitTimeoutMs: rule?.visitTimeoutMs ?? VISIT_TIMEOUT_MS,
  };
}

/**
 * Visits every page, a few at a time, and returns what each one got wrong.
 * It starts no visit too late for the visit, and the test's report, to end
 * inside the test's timeout: a page it runs out of time for comes back
 * unreached.
 */
export async function crawl(
  env: CrawlEnv,
  visits: Visit[],
): Promise<VisitResult[]> {
  const contexts = new Map<Session, Promise<BrowserContext>>();
  function sharedContext(session: Session) {
    const context = contexts.get(session) ?? openContext(env, session);
    contexts.set(session, context);
    return context;
  }
  const timeout = test.info().timeout;
  const results: VisitResult[] = new Array(visits.length);
  let next = 0;
  async function tab() {
    while (next < visits.length) {
      const index = next++;
      const visit = visits[index];
      results[index] =
        Date.now() < visitCutoff(env.startedAt, timeout, visit)
          ? await visitOnce(env, visit, sharedContext)
          : {
              visit,
              problems: [],
              ms: 0,
              phoneMs: null,
              titleMs: null,
              reached: false,
            };
    }
  }
  try {
    await Promise.all(Array.from({ length: TABS }, tab));
  } finally {
    await Promise.allSettled(
      [...contexts.values()].map(async (context) => (await context).close()),
    );
  }
  return results;
}

// The last moment a visit may start, for a test that started at `startedAt`
// and times out after `timeout` (0: never).
function visitCutoff(startedAt: number, timeout: number, visit: Visit) {
  return timeout > 0
    ? startedAt + timeout - visitMaxMs(visit) - REPORT_MS
    : Infinity;
}

/** Each page that didn't load cleanly, with what went wrong on it: its
 *  first problems, as the phone check can find dozens, and how many more
 *  the test's pages.json lists. */
export function describeFailures(results: VisitResult[]) {
  return results
    .filter((result) => result.problems.length > 0)
    .map(({ visit, problems }) => {
      const lines = problems
        .slice(0, PROBLEMS_SHOWN)
        .map((problem) => `  - ${indent(problem)}`);
      if (problems.length > PROBLEMS_SHOWN) {
        lines.push(
          `  - and ${problems.length - PROBLEMS_SHOWN} more, in the test's pages.json`,
        );
      }
      return `${visit.path} (${visit.session.who}):\n${lines.join("\n")}`;
    });
}

/** Each visit's page, whom it was for, whether the crawl reached it, how
 *  long it, its title check and its phone check took and what it got
 *  wrong. */
export function summarize(results: VisitResult[]) {
  return results.map(({ visit, problems, ms, phoneMs, titleMs, reached }) => ({
    route: visit.route,
    path: visit.path,
    who: visit.session.who,
    reached,
    ms,
    titleMs,
    phoneMs,
    problems,
  }));
}

async function visitOnce(
  env: CrawlEnv,
  visit: Visit,
  sharedContext: (session: Session) => Promise<BrowserContext>,
): Promise<VisitResult> {
  const started = Date.now();
  // A page that ends its session, or runs on a clock of its own, gets a
  // context to itself.
  const ownContext = visit.ownSession || Boolean(visit.clockAheadMs);
  const checks: string[] = [];
  let phoneMs: number | null = null;
  let titleMs: number | null = null;
  let context: BrowserContext | undefined;
  let page: Page | undefined;
  let guard: ReturnType<typeof watchPageForUnexpectedErrors> | undefined;
  try {
    context = ownContext
      ? await openContext(env, visit.session, visit.clockAheadMs)
      : await sharedContext(visit.session);
    page = await context.newPage();
    guard = watchPageForUnexpectedErrors(
      page,
      visit.expectedResponses,
      test.info().annotations,
    );
    const checked = await checkWithinTimeout(page, {
      ...visit,
      showsNotFound: showsNotFound(visit.route, servedFlags(env.flagOverrides)),
    });
    checks.push(...checked.problems);
    phoneMs = checked.phoneMs;
    titleMs = checked.titleMs;
  } catch (error) {
    checks.push(`the visit broke off: ${firstLine(error)}`);
  }
  // Where the checks ended up: a tab closed when they ran out of time still
  // has its URL.
  const checkedOn = page?.url();
  const collected = guard ? await guard.collect(GUARD_COLLECT_MS) : [];
  await (ownContext ? context?.close() : page?.close());
  // Intermittent bugs are noted against the page each problem happened on.
  const { problems, notes } = sortVisitProblems({
    checkedOn,
    checks,
    collected,
  });
  test.info().annotations.push(...notes);
  return {
    visit,
    problems,
    ms: Date.now() - started,
    phoneMs,
    titleMs,
    reached: true,
  };
}

/** What the phone check found, and how long it took: null when it had
 *  none. */
interface AtPhoneWidth {
  problems: string[];
  phoneMs: number | null;
}

/** What a visit's checks found, and how long its phone and title checks
 *  took: null for one it had none of. */
interface Checked extends AtPhoneWidth {
  titleMs: number | null;
}

// The checks, after signing in again for a page that ends its session, are
// stopped by closing the page once they run past their visit's time, and
// waited for, so none outlives its visit.
async function checkWithinTimeout(page: Page, visit: Visit): Promise<Checked> {
  const checks = signInAndCheck(page, visit, Date.now() + visit.visitTimeoutMs);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timedOut = new Promise<"timed out">((resolve) => {
    timer = setTimeout(() => resolve("timed out"), visit.visitTimeoutMs);
  });
  const outcome = await Promise.race([checks, timedOut]).finally(() =>
    clearTimeout(timer),
  );
  if (outcome !== "timed out") return outcome;
  await page.close();
  await checks.catch(() => {});
  return {
    problems: [`its checks took over ${visit.visitTimeoutMs / 1000} s`],
    phoneMs: null,
    titleMs: null,
  };
}

async function signInAndCheck(page: Page, visit: Visit, deadline: number) {
  if (visit.ownSession) await signInAgain(page, visit);
  return checkPage(page, visit, deadline);
}

async function openContext(
  env: CrawlEnv,
  session: Session,
  clockAheadMs?: number,
) {
  const context = await env.browser.newContext({
    baseURL: env.baseURL,
    bypassCSP: true,
    userAgent: JOURNEY_USER_AGENT,
    storageState: session.storageState ?? { cookies: [], origins: [] },
  });
  try {
    await context.addInitScript(recordTitlesSet);
    await markChangelogSeen(context);
    await serveHostedFlags(context, env.flagOverrides);
    await context.route(/[?&]_rsc=/, answerPrefetchesEmpty);
    await context.route(/\/_next\/image\?/, answerMissingImages);
    if (clockAheadMs) {
      await context.clock.install({ time: Date.now() + clockAheadMs });
    }
    return context;
  } catch (error) {
    await context.close();
    throw error;
  }
}

// What "loads cleanly" means, in order: the document answers, the page ends
// up where it should, its requests settle, its content shows, none of the
// app's error UI does, and its tab has its title. A page that does all that
// is then checked at phone width. The guard adds what the browser saw.
async function checkPage(
  page: Page,
  visit: Visit,
  deadline: number,
): Promise<Checked> {
  const problems: string[] = [];
  let titleMs: number | null = null;
  const failedDocuments = recordFailedDocuments(page);
  const failedImages = recordFailedImages(page);
  const requests = trackAPIRequests(page);

  await page.goto(visit.path, {
    waitUntil: "domcontentloaded",
    timeout: GOTO_TIMEOUT_MS,
  });
  // Only the URL: an image that never loads would hold back "load".
  const landed = await page
    .waitForURL((url) => url.pathname === visit.landsOn, {
      timeout: visit.landingTimeoutMs,
      waitUntil: "commit",
    })
    .then(
      () => true,
      () => false,
    );
  if (!landed) {
    problems.push(
      `it should end up on ${visit.landsOn}, but it is on ${pathnameOf(page.url())}`,
    );
  }
  await settle(page, requests);

  const content = await waitForContent(page);
  if (content !== "ready")
    problems.push(`its content never showed: ${content}`);
  if (visit.shows && !(await isShown(page.getByText(visit.shows)))) {
    problems.push(`it doesn't show "${visit.shows}"`);
  }
  problems.push(...(await errorUIProblems(page, visit)));
  if (landed) {
    const started = Date.now();
    problems.push(...(await titleProblems(page, visit, deadline)));
    titleMs = Date.now() - started;
  }

  if (landed && pathnameOf(page.url()) !== visit.landsOn) {
    problems.push(
      `it reached ${visit.landsOn}, then moved on to ${pathnameOf(page.url())}`,
    );
  }
  problems.push(...failedDocuments, ...failedImages);
  for (const image of missingImages.get(page) ?? []) {
    problems.push(`it asks for the image ${image}, which public/ doesn't have`);
  }
  for (const request of requests.stalled()) {
    problems.push(
      `its request ${request} was still open after ${STALLED_REQUEST_MS / 1000} s`,
    );
  }
  if (problems.length > 0) return { problems, phoneMs: null, titleMs };
  const atPhoneWidth = await checkAtPhoneWidthInTime(
    page,
    visit,
    requests,
    deadline,
  );
  return { ...atPhoneWidth, titleMs };
}

// The title in the page's tab, read once React has put it in place: Next's
// metadata, or the page's own <title>, has applied by then (tab-title.ts).
async function titleProblems(page: Page, visit: Visit, deadline: number) {
  const giveUpAt = Math.min(
    Date.now() + TITLE_TIMEOUT_MS,
    deadline - TITLE_DEADLINE_MARGIN_MS,
  );
  const started = Date.now();
  let tab = await tabTitleOf(page);
  while (
    !(typeof tab !== "string" && hasSettledOn(tab, visit.title)) &&
    Date.now() < giveUpAt &&
    !page.isClosed()
  ) {
    await delay(POLL_MS);
    tab = await tabTitleOf(page);
  }
  if (typeof tab === "string") return [tab];
  const problems = tabTitleProblems(tab, visit.title, visit.landsOn);
  if (problems.length === 0 && !tab.placed) {
    test.info().annotations.push({
      type: "tab title not put in place",
      description: `${visit.path} (${visit.session.who}): after ${((Date.now() - started) / 1000).toFixed(1)} s React still hadn't put its tab's title in place; the server's, which it keeps, was right`,
    });
  }
  return problems;
}

async function tabTitleOf(page: Page): Promise<TabTitle | string> {
  try {
    return await page.evaluate(readTabTitle);
  } catch (error) {
    // Mid-navigation the page has no document to read.
    return `its tab's title couldn't be read (${firstLine(error)})`;
  }
}

// The phone check, stopped PHONE_STOP_EARLY_MS before its visit's deadline.
// One stopped that way is noted, and the visit stands on its other checks.
async function checkAtPhoneWidthInTime(
  page: Page,
  visit: Visit,
  requests: ReturnType<typeof trackAPIRequests>,
  deadline: number,
): Promise<AtPhoneWidth> {
  const check = checkAtPhoneWidth(page, visit, requests, deadline);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const overran = new Promise<"overran">((resolve) => {
    timer = setTimeout(
      () => resolve("overran"),
      Math.max(0, deadline - PHONE_STOP_EARLY_MS - Date.now()),
    );
  });
  const outcome = await Promise.race([check, overran]).finally(() =>
    clearTimeout(timer),
  );
  if (outcome !== "overran") return outcome;
  // It ends when its visit closes the tab.
  check.catch(() => {});
  noteUnchecked(visit, "its phone check ran past its time");
  return { problems: [], phoneMs: null };
}

function noteUnchecked(visit: Visit, why: string) {
  test.info().annotations.push({
    type: "unchecked at phone width",
    description: `${visit.path} (${visit.session.who}): ${why}`,
  });
}

// The same tab, turned phone-sized and settled again, should fit the screen
// and show each of its controls whole (phone-layout.ts).
async function checkAtPhoneWidth(
  page: Page,
  visit: Visit,
  requests: ReturnType<typeof trackAPIRequests>,
  deadline: number,
): Promise<AtPhoneWidth> {
  if (visit.landsOn !== pathnameOf(visit.path)) {
    noteUnchecked(
      visit,
      `it lands on ${visit.landsOn} by design, which a visit of its own checks`,
    );
    return { problems: [], phoneMs: null };
  }
  const started = Date.now();
  if (deadline - started < PHONE_CHECK_MIN_MS) {
    noteUnchecked(visit, "its other checks left too little of its time");
    return { problems: [], phoneMs: null };
  }
  await page.setViewportSize(PHONE_VIEWPORT);
  const giveUpAt = deadline - PHONE_READ_RESERVE_MS;
  await settle(page, requests, {
    quietFrom: started,
    apiTimeout: PHONE_API_SETTLE_TIMEOUT_MS,
    giveUpAt,
  });
  // The read waits for what the resize set moving to come to rest, by the
  // time the waits above end too.
  const settleTimeout = Math.max(
    0,
    Math.min(PHONE_READ_OPTIONS.settleTimeout, giveUpAt - Date.now()),
  );
  const problems = await page
    .evaluate(readPhoneLayout, { ...PHONE_READ_OPTIONS, settleTimeout })
    .then(
      (layout) => phoneLayoutProblems(layout),
      (error) => [
        `at ${PHONE_VIEWPORT.width} px wide it couldn't be read (${firstLine(error)})`,
      ],
    );
  if (pathnameOf(page.url()) !== visit.landsOn) {
    problems.push(
      `at ${PHONE_VIEWPORT.width} px wide it moved on to ${pathnameOf(page.url())}`,
    );
  }
  if (problems.length > 0) await attachPhoneScreenshot(page, visit, deadline);
  return { problems, phoneMs: Date.now() - started };
}

// What the phone check found, outlined, for whoever reads the failure. A
// pinned page fails it on every run, so its screenshot, admin pages'
// included, is in every run's report: against a deployed stack, that report
// keeps what the page showed.
async function attachPhoneScreenshot(
  page: Page,
  visit: Visit,
  deadline: number,
) {
  const timeout = Math.min(SCREENSHOT_TIMEOUT_MS, deadline - Date.now() - 500);
  if (timeout < 500) return;
  try {
    await page.evaluate(markPhoneFindings, PHONE_READ_OPTIONS);
    const body = await page.screenshot({ timeout });
    await test
      .info()
      .attach(
        `${visit.path} (${visit.session.who}) at ${PHONE_VIEWPORT.width} px`,
        { body, contentType: "image/png" },
      );
  } catch {
    // A screenshot only illustrates the problems, which are reported anyway.
  }
}

// The server's HTML shows a page's content before React has hydrated it, and
// what breaks in hydration (a mismatch, an error thrown while rendering) only
// shows after. So the checks wait for the page's scripts to have run ("load",
// which async chunks hold back), its API calls to go quiet, and the browser
// to be idle. That usually means React's render work is done, but it's a
// heuristic, not a hydration signal. No wait fails a visit: each is capped,
// and the checks after them report what's wrong. A page settling again, after
// its tab was resized, waits for quiet from `quietFrom` on, as the resize may
// start requests of its own, and stops waiting at `giveUpAt`.
async function settle(
  page: Page,
  requests: ReturnType<typeof trackAPIRequests>,
  {
    quietFrom = 0,
    apiTimeout = API_SETTLE_TIMEOUT_MS,
    giveUpAt = Infinity,
  } = {},
) {
  // Playwright reads a timeout of 0 as none.
  const upTo = (ms: number) => Math.max(1, Math.min(ms, giveUpAt - Date.now()));
  await page
    .waitForLoadState("load", { timeout: upTo(LOAD_TIMEOUT_MS) })
    .catch(() => {});
  await requests.settle(quietFrom, upTo(apiTimeout));
  await page
    .evaluate(
      (timeout) =>
        new Promise<void>((resolve) =>
          requestIdleCallback(() => resolve(), { timeout }),
        ),
      upTo(IDLE_TIMEOUT_MS),
    )
    .catch(() => {});
}

// Next prefetches the pages a page links to, rendering each on the server.
// The crawl opens every page itself, so it answers prefetches with nothing,
// which Next takes as "load that page in full if it's opened". That spares
// the stack a dozen renders per visit; admin-navigation-journey.spec.ts sends
// the admin pages' prefetches through. Aborting them instead would have Next
// log a console.error for each.
async function answerPrefetchesEmpty(route: Route) {
  if (route.request().headers()["next-router-prefetch"]) {
    await route.fulfill({ status: 204 });
  } else {
    await route.fallback();
  }
}

// Images each page asked for that public/ doesn't have.
const missingImages = new WeakMap<Page, Set<string>>();

// Next's image optimizer logs an error for an image public/ doesn't have,
// and the leg's check of the server log then fails without naming a page.
// The crawl answers those requests itself, with a 404, and reports each on
// the page that asked.
async function answerMissingImages(route: Route) {
  const image = missingPublicImage(route.request().url());
  if (!image) return route.fallback();
  const page = pageOf(route.request());
  if (page) {
    missingImages.set(page, (missingImages.get(page) ?? new Set()).add(image));
  }
  await route.fulfill({ status: 404 });
}

function pageOf(request: Request) {
  try {
    return request.frame().page();
  } catch {
    // A service worker's request has no frame.
    return undefined;
  }
}

async function signInAgain(page: Page, visit: Visit) {
  const user = visit.session.user;
  if (!user) {
    throw new Error(`${visit.route} needs a session of its own: no user given`);
  }
  // Closing the page doesn't end a request of its context, so it ends by
  // itself within the time its visit has.
  const response = await page.request.post("/api/auth/sign-in/email", {
    headers: authHeaders(),
    data: { email: user.email, password: user.password },
    timeout: visit.visitTimeoutMs,
  });
  if (!response.ok()) {
    throw new Error(`signing in again failed: ${response.status()}`);
  }
}

// A page or redirect the server answered with an error, such as notFound()'s
// 404. Each is reported once the visit's checks are done.
function recordFailedDocuments(page: Page) {
  const failed: string[] = [];
  page.on("response", (response) => {
    const request = response.request();
    if (!request.isNavigationRequest() || response.status() < 400) return;
    if (!isMainFrame(page, request)) return;
    failed.push(
      `the server answered ${response.status()} for ${pathnameOf(response.url())}`,
    );
  });
  return failed;
}

// An image public/ has that the optimizer still refused, e.g. at a width it
// doesn't allow. The browser only logs it, which the guard leaves out.
function recordFailedImages(page: Page) {
  const failed: string[] = [];
  page.on("response", (response) => {
    if (response.status() < 400) return;
    const { pathname, searchParams } = new URL(response.url());
    const image = searchParams.get("url");
    if (pathname !== "/_next/image" || !image) return;
    if (!inAPublicFolder(image) || !existsInPublic(image)) return;
    failed.push(
      `the image optimizer answered ${response.status()} for ${image}`,
    );
  });
  return failed;
}

function isMainFrame(page: Page, request: Request) {
  try {
    return request.frame() === page.mainFrame();
  } catch {
    // A service worker's request has no frame.
    return false;
  }
}

// The page's own API calls, so the checks run once its data has arrived (or
// failed). Streams stay open by design and are left out.
function trackAPIRequests(page: Page) {
  // Each open request, and when it started.
  const open = new Map<Request, number>();
  let lastChange = Date.now();
  function isTracked(request: Request) {
    const { pathname } = new URL(request.url());
    return pathname.startsWith("/api/") && !/\/stream\/?$/.test(pathname);
  }
  function close(request: Request) {
    if (open.delete(request)) lastChange = Date.now();
  }
  page.on("request", (request) => {
    if (!isTracked(request)) return;
    open.set(request, Date.now());
    lastChange = Date.now();
  });
  page.on("requestfinished", close);
  page.on("requestfailed", close);
  return {
    // Not a check: a page that polls may never go quiet. It only times them.
    async settle(quietFrom: number, timeout: number) {
      const giveUpAt = Date.now() + timeout;
      while (Date.now() < giveUpAt && !page.isClosed()) {
        const quietFor = Date.now() - Math.max(lastChange, quietFrom);
        if (open.size === 0 && quietFor >= API_QUIET_MS) return;
        await delay(POLL_MS);
      }
    },
    /** The requests open longer than STALLED_REQUEST_MS: whatever waits on
     *  them never got its data, though the page may look loaded. */
    stalled() {
      const now = Date.now();
      return [...open]
        .filter(([, since]) => now - since > STALLED_REQUEST_MS)
        .map(([request]) => `${request.method()} ${pathnameOf(request.url())}`);
    },
  };
}

async function waitForContent(page: Page) {
  const giveUpAt = Date.now() + CONTENT_TIMEOUT_MS;
  let state = await contentState(page);
  while (state !== "ready" && Date.now() < giveUpAt && !page.isClosed()) {
    await delay(POLL_MS);
    state = await contentState(page);
  }
  return state;
}

async function contentState(page: Page) {
  try {
    return await page.evaluate(readContentState);
  } catch (error) {
    // Mid-navigation the page has no document to read.
    return `the page couldn't be read (${firstLine(error)})`;
  }
}

// Runs in the page, so it uses nothing from this file. "ready" once the page
// shows text of its own, outside the sidebars and navigation, that isn't a
// loading message, and no full-page spinner covers it.
function readContentState() {
  const notContent =
    'aside, nav, [data-slot="sidebar"], [data-sidebar="sidebar"], ' +
    "[data-sonner-toaster], script, style, noscript, template";
  const visible = {
    checkOpacity: true,
    checkVisibilityCSS: true,
  };
  const cover = document.querySelector('[data-slot="loading-spinner-cover"]');
  if (cover && cover.checkVisibility(visible)) return "a full-page spinner";
  const texts: string[] = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = node.textContent?.trim();
    const parent = node.parentElement;
    if (!text || !parent || parent.closest(notContent)) continue;
    if (parent.checkVisibility(visible)) texts.push(text);
  }
  const content = texts.join(" ");
  if (!content) return "no text outside the navigation";
  if (/^loading\W*$/i.test(content)) return `only "${content}"`;
  return "ready";
}

const ERROR_CARD = '[data-slot="error-card"]';

interface ErrorPage {
  what: string;
  find: (page: Page) => Locator;
}

const NOT_FOUND_PAGE: ErrorPage = {
  what: "the not-found page",
  find: (page) => page.getByText("This page could not be found."),
};

// The app's error UI: the error card (the error boundaries, global-error and
// the platform's error.tsx all show it, as do pages whose data failed), the
// root error.tsx, Next's not-found page and its last-resort exception page.
const ERROR_PAGES: ErrorPage[] = [
  {
    what: "the error page",
    find: (page) => page.getByText("Oops, something went wrong!"),
  },
  NOT_FOUND_PAGE,
  {
    what: "Next.js's exception page",
    find: (page) =>
      page.getByText(/Application error: a (client|server)-side exception/),
  },
];

async function errorUIProblems(page: Page, visit: Visit) {
  const problems: string[] = [];
  const card = page.locator(ERROR_CARD);
  if (visit.showsErrorCard) {
    if (!(await isShown(card))) problems.push("it doesn't show its error card");
  } else if (await isVisibleNow(card)) {
    problems.push(
      `it shows the error card: ${await textOf(visibleOnly(card))}`,
    );
  }
  for (const errorPage of ERROR_PAGES) {
    const { what, find } = errorPage;
    if (errorPage === NOT_FOUND_PAGE && visit.showsNotFound) {
      if (!(await isShown(find(page))))
        problems.push(`it doesn't show ${what}`);
    } else if (await isVisibleNow(find(page))) {
      problems.push(`it shows ${what}`);
    }
  }
  return problems;
}

// A copy of the text kept hidden (a phone layout's, say) doesn't count.
function visibleOnly(locator: Locator) {
  return locator.filter({ visible: true }).first();
}

function isShown(locator: Locator) {
  return visibleOnly(locator)
    .waitFor({ state: "visible", timeout: SHOWS_TIMEOUT_MS })
    .then(
      () => true,
      () => false,
    );
}

function isVisibleNow(locator: Locator) {
  return visibleOnly(locator).isVisible();
}

async function textOf(locator: Locator) {
  const text = await locator.innerText().catch(() => "");
  return JSON.stringify(text.replace(/\s+/g, " ").trim().slice(0, 300));
}

function pathnameOf(url: string) {
  return new URL(url, "http://localhost").pathname;
}

function firstLine(error: unknown) {
  const message = error instanceof Error ? error.message : String(error);
  return message.split("\n")[0];
}

function indent(text: string) {
  return text.replace(/\n/g, "\n    ");
}

function delay(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
