import fs from "fs";
import path from "path";
import type { ExpectedResponse } from "./guard";
import { PHONE_VIEWPORT } from "./phone-layout";

// Which pages the route crawl visits, as whom, and what each one must show.
// The pages come from src/app at test time (listAppRoutes), so a page added
// later is crawled without an entry here: as a page for a signed-in user,
// or for an admin under /admin. A page needs an entry only when that default
// doesn't fit it, and every entry says why.

export type Access = "public" | "signed-in" | "admin";

/** Whom a page is opened as: signed out, a signed-in user, or an admin. */
export type Who = "visitor" | "user" | "admin";

/**
 * An open bug a page fails on, for one of the people it's crawled as. That
 * visit is left out of its group and crawled in a test of its own per bug,
 * pinned to it (its visit is in the spec's REPRODUCTIONS when a plain one
 * doesn't show the bug every time). The page's other visits stay in their
 * groups: a bug that shows for them too gets a pin for each.
 */
export interface KnownBug {
  route: string;
  issue: number;
  /** Whom the bug shows for. */
  who: Who;
  /** What goes wrong, for the pin. */
  what: string;
  /** The problems the bug causes, as the crawl words them. Any other
   *  problem on the page still fails the test. */
  problem: RegExp;
  /** Other pages can show it too, depending on the data they list. Their
   *  groups don't fail on it: this bug's own test pins it. */
  showsElsewhere?: boolean;
  /** It shows at phone width, so only a visit that ran the crawl's phone
   *  check could see it: a try whose other checks left that check no time
   *  doesn't count. */
  atPhoneWidth?: boolean;
}

export interface RouteRule {
  /** Why the page needs an entry. */
  reason: string;
  /** "public": for anyone, so it is crawled signed out and signed in. */
  access?: Access;
  /** What to open, when the bare route isn't what a person opens. */
  visit?: string;
  /** Where the visit ends up, when the page sends the person on by design. */
  landsOn?: string;
  /** Where a signed-in visit to a public page ends up. */
  signedInLandsOn?: string;
  /** Text the page shows once it has loaded. */
  shows?: string;
  /** Showing the error card is the page's job. */
  showsErrorCard?: boolean;
  /**
   * The page is only for people with this flag on: anyone else gets the
   * not-found page. A visit expects that page while the flags its browser is
   * served (fixtures.ts) leave the flag off.
   */
  onlyWithFlag?: string;
  /** API responses of 400 or more the page gets by design. */
  expectedResponses?: ExpectedResponse[];
  /** It ends the session it is opened with, so it gets one of its own. */
  ownSession?: boolean;
  /** Only a local stack serves it; anywhere else it is a 404. */
  localOnly?: boolean;
  /**
   * Only a stack that takes payments serves it: a hosted one, or a
   * self-hosted one whose operator turned payments on. On any other
   * self-hosted stack it is a 404.
   */
  hostedOnly?: boolean;
  /**
   * A page slow by design gets this long to land, and its visit this long
   * in all, its phone check included, in place of the crawl's defaults (20 s
   * and 30 s). The reason says why it needs them.
   */
  landingTimeoutMs?: number;
  visitTimeoutMs?: number;
}

// A bug no visit shows every time can't be pinned here: it goes in
// INTERMITTENT_BUGS (intermittent-bugs.ts), with the pages it has been seen
// on, where it is noted rather than failed on.

// A problem as the crawl's phone check words it (phone-layout.ts), `rest`
// following its "at <width> px wide ".
function phoneProblem(rest: RegExp) {
  return new RegExp(`^at ${PHONE_VIEWPORT.width} px wide ${rest.source}`);
}

// What a settings or admin page shows at phone width when it is wider than
// the screen: its shell's ScrollArea clips sideways, and Radix's table
// wrapper inside it lets the content grow wider than the screen, so the
// viewport cuts off the controls on its right, and a person can't scroll to
// them. Each pin names the controls its page loses that way, so a control
// cut off any other way, or a new one, still fails.
function cutOffByTheShell(controls: RegExp) {
  return phoneProblem(
    new RegExp(
      `its (${controls.source}) is cut off on the right, by div\\[data-slot="scroll-area-viewport"\\]: `,
    ),
  );
}

// Issues for the layout bugs the phone check found. Each pattern names its
// bug's boxes and controls by their text, a test id or a data-slot rather
// than their classes, so a restyle doesn't break it: `\S*` stands for any
// selector.
const SETTINGS_CUT_OFF = 17501;
const ADMIN_CUT_OFF = 17502;
const HOME_COMPOSER_WIDE = 17517;

// The admin pages' filters, and their tables' row actions in every state a
// row can be in, with the pager. Which ones a page loses depends on its data:
// Platform Costs' filter row wraps to the content's width, so with no cost
// data yet its Path select is cut off too.
const ADMIN_SHELL_CONTROLS: Record<string, RegExp> = {
  "/admin/diagnostics":
    /button\S* "Refresh"|button\[data-slot="button"\]|button\[data-slot="tabs-trigger"\] "[^"]+ \(\d+\)"/,
  "/admin/marketplace":
    /input\S* "Search agents by[^"]*"|button\S* "(Search|All|Preview|Download|Approve|Reject|Revoke|Previous|Next)"|a\S* "Preview"/,
  "/admin/platform-costs":
    /(input|select)#[\w-]+-(date|filter)( "[^"]*")?|button\S* "(Apply|Clear)"|input\S* "Rate for [^"]+"/,
  "/admin/spending":
    /input\S* "Search users by[^"]*"|button\S* "(Export CSV|Copilot Usage CSV|All|Rate Limits|Add Dollars|Previous|Next)"|button\[data-slot="button"\]/,
};

export const KNOWN_BUGS: KnownBug[] = [
  {
    route: "/settings/account",
    issue: SETTINGS_CUT_OFF,
    who: "user",
    what: "on a phone, Account is wider than the screen and its right edge is cut off",
    problem: cutOffByTheShell(
      /button\S* "Edit email"|a\S* "Reset password"|button#timezone "Timezone"|button\[data-slot="switch"\]|button\S* "(Save changes|Discard)"/,
    ),
    atPhoneWidth: true,
  },
  {
    route: "/settings/integrations",
    issue: SETTINGS_CUT_OFF,
    who: "user",
    what: "on a phone, Integrations is wider than the screen and its right edge is cut off",
    // The list's rows are named by the integrations catalog, so their class
    // (ProviderRow's) is what marks them.
    problem: cutOffByTheShell(
      /button\S* "Microsoft 365 Copilot"|input\S* "Search integrations"|button\.group\.flex\.min-h-20 "[^"]+"|button\S* "Show more services"/,
    ),
    atPhoneWidth: true,
  },
  ...Object.entries(ADMIN_SHELL_CONTROLS).map(
    ([route, controls]): KnownBug => ({
      route,
      issue: ADMIN_CUT_OFF,
      who: "admin",
      what: "on a phone, the admin page's filters and tables run off the screen",
      problem: cutOffByTheShell(controls),
      atPhoneWidth: true,
    }),
  ),
  {
    route: "/home",
    issue: HOME_COMPOSER_WIDE,
    who: "user",
    what: "on a phone, the composer runs past Home's chat pane and its left edge is cut off",
    // The pane is the box Otto's greeting ("Hey, <name>…") is in.
    problem: phoneProblem(
      /its (textarea\S* "Chat message input"|button\S* "Add files and more") is cut off on the left, by div\S* "Hey, [^"]*": it spans /,
    ),
    atPhoneWidth: true,
  },
];

/** Whether the page has a known bug pinned for `who`: that visit is crawled
 *  in the bug's own test instead of its group. */
export function hasKnownBug(route: string, who: Who) {
  return KNOWN_BUGS.some((bug) => bug.route === route && bug.who === who);
}

const MISSING_OAUTH_PARAMETERS = {
  showsErrorCard: true,
  shows: "Missing required parameters",
} as const;

export const ROUTE_RULES: Record<string, RouteRule> = {
  "/": {
    reason: "sends a signed-in user on to Home",
    landsOn: "/home",
  },
  "/account-closed": {
    reason:
      "is for a closed account; an open one goes back to the app, which opens Home. It probes the account for 6 s or more, reloads at /, which sends it on to /home: 34 s in all on a busy runner, past the 20 s every page gets to land",
    landsOn: "/home",
    landingTimeoutMs: 40_000,
    visitTimeoutMs: 50_000,
  },
  "/copilot/styleguide": {
    reason:
      "a developer page, linked from nowhere, that renders every copilot tool sample: on a busy runner its checks run past the 30 s a visit gets",
    visitTimeoutMs: 50_000,
  },
  "/logout": {
    reason: "signs the user out, then opens the login page",
    landsOn: "/login",
    ownSession: true,
    // Requests the app's providers had in flight lose the race with the
    // sign-out and answer 401; the user never sees them.
    expectedResponses: [{ status: 401, url: /\/api\/proxy\/api\// }],
  },
  "/onboarding": {
    reason: "sends a user who finished onboarding on to Home",
    landsOn: "/home",
  },
  "/copilot": {
    reason: "AutoPilot moved to Home: an old link goes there, query and all",
    landsOn: "/home",
  },
  "/link/slack/installed": {
    reason:
      "hands a new Slack install to the Slack app, then goes back to bot settings",
    landsOn: "/settings/bots",
  },
  "/settings": {
    reason: "opens the first settings page",
    landsOn: "/settings/profile",
  },
  "/profile/api-keys": {
    reason: "an old link: the page moved to Settings",
    landsOn: "/settings/api-keys",
  },
  "/profile/credits": {
    reason: "an old link: the page moved to Settings, to Billing",
    landsOn: "/settings/billing",
    hostedOnly: true,
  },
  "/settings/billing": {
    reason:
      "Billing: a self-hosted stack without payments answers it with the not-found page (useBillingStatus)",
    hostedOnly: true,
  },
  "/settings/organization": {
    reason:
      "Organizations: only a person with them on has the page, and anyone else gets the not-found page. The crawl's people have them off: hosted-flags.json leaves SHOW_ORG_SETTINGS out, because CI also hands that file to the backend as FORCE_FLAG_ overrides, and one for this flag would switch every admin's grant off",
    onlyWithFlag: "SHOW_ORG_SETTINGS",
  },
  "/teams": {
    reason:
      "All teams: only a person with organizations on, in a company organization, has the page (useTeamPagesGate), and anyone else gets the not-found page. The crawl's people have organizations off, as at Organization settings. With them on, a personal account still gets the not-found page, so a crawl serving them on would need a company's member",
    onlyWithFlag: "SHOW_ORG_SETTINGS",
  },
  "/teams/[teamId]": {
    reason:
      "a team's place: as with All teams, only a person with organizations on, in a company organization, has it (useTeamPagesGate), and anyone else, the crawl's people included, gets the not-found page",
    onlyWithFlag: "SHOW_ORG_SETTINGS",
  },
  "/profile/dashboard": {
    reason: "an old link: the page moved to Settings",
    landsOn: "/settings/creator-dashboard",
  },
  "/auth/authorize": {
    reason:
      "an OAuth app's consent page: opened without the app's request, it says what's missing",
    ...MISSING_OAUTH_PARAMETERS,
  },
  "/auth/integrations/setup-wizard": {
    reason:
      "an OAuth app's integrations setup: opened without the app's request, it says what's missing",
    ...MISSING_OAUTH_PARAMETERS,
  },
  "/admin": {
    reason: "the admin index has no page of its own and opens Users",
    landsOn: "/admin/users",
  },
  "/admin/settings": {
    reason: "the empty settings stub redirects to Users",
    landsOn: "/admin/users",
  },
  "/admin/dashboard": {
    reason: "the empty dashboard stub redirects to Users",
    landsOn: "/admin/users",
  },
  "/admin/impersonation": {
    reason: "opens Users, where an admin starts impersonating",
    landsOn: "/admin/users",
  },
  "/admin/rate-limits": {
    reason: "rate limits moved into Users",
    landsOn: "/admin/users",
  },
  "/admin/test-data": {
    reason: "the backend's test-data routes exist only on a local stack",
    localOnly: true,
  },
  "/dev/brain-dump-debug": {
    reason:
      "a developer page: a 404 in production, a page for a signed-in user on this stack",
  },

  // For anyone, signed in or not.
  "/login": {
    reason: "the sign-in form; a signed-in user goes on to Home",
    access: "public",
    signedInLandsOn: "/home",
  },
  "/signup": {
    reason: "the sign-up form; a signed-in user goes on to Home",
    access: "public",
    signedInLandsOn: "/home",
  },
  "/reset-password": {
    reason: "asks for the email to send a reset link to",
    access: "public",
  },
  "/microsoft-setup": {
    reason: "setup notes for a Microsoft admin, who may have no account",
    access: "public",
    shows: "Set up Microsoft 365 for your organization",
  },
  "/marketplace": {
    reason: "the Marketplace is open to all",
    access: "public",
  },
  "/marketplace/search": {
    reason: "the Marketplace is open to all",
    access: "public",
  },
  "/marketplace/skills": {
    reason: "the Marketplace is open to all",
    access: "public",
  },
  "/tour": { reason: "the product tour, for prospects", access: "public" },
  "/tour/chat": { reason: "the product tour, for prospects", access: "public" },
  "/health": {
    reason: "the frontend's health check",
    access: "public",
    shows: "Yay im healthy",
  },
  "/unauthorized": {
    reason: "says the visitor may not see a page",
    access: "public",
    shows: "Unauthorized Access",
  },
  "/error": {
    reason: "the app's error page: the error card is what it shows",
    access: "public",
    showsErrorCard: true,
    shows: "An unexpected error occurred",
  },
  "/auth/auth-code-error": {
    reason:
      "shows the error a failed sign-in puts in its URL's hash; with none it waits for one",
    access: "public",
    visit:
      "/auth/auth-code-error#error=server_error&error_code=bad_oauth_callback&error_description=The+sign-in+could+not+be+finished",
    showsErrorCard: true,
    shows: "Error code: bad_oauth_callback",
  },
};

/** What a page's tab says when the page doesn't name itself. */
export const APP_TITLE = "AutoGPT Platform";

/**
 * What the tab says once a page that names itself has loaded; every other
 * page's says APP_TITLE. A visit that sends the person on is checked
 * against the page it lands on. A dynamic route's title names what the page
 * shows, so it is a pattern here, which the route's sample can make exact.
 */
export const PAGE_TITLES: Record<string, string | RegExp> = {
  "/artifacts": "Files – AutoGPT Platform",
  "/desktop-screen-off": "Desktop view ended – AutoGPT Platform",
  "/library": "Library – AutoGPT Platform",
  "/library/agents/[id]": /^.+ - Library - AutoGPT Platform$/,
  "/library/followups": "Scheduled – AutoGPT Platform",
  "/library/skills": "Skills – AutoGPT Platform",
  "/marketplace": "Marketplace - AutoGPT Platform",
  "/marketplace/agent/[creator]/[slug]": /^.+ - AutoGPT Marketplace$/,
  "/marketplace/creator/[creator]": /^.+ - AutoGPT Store$/,
  "/marketplace/experts/[expertId]":
    /^.+, .+ · AI Expert - AutoGPT Marketplace$/,
  "/marketplace/skills": "Skills - AutoGPT Marketplace",
  "/marketplace/skills/[slug]": /^.+ - AutoGPT Marketplace$/,
  // Its title shows until it sends the person on to Settings, where its
  // visit is checked; the app's tab-title test holds its layout to it.
  "/profile/dashboard": "Creator Dashboard – AutoGPT Platform",
  "/profile/oauth-apps": "OAuth Apps - AutoGPT Platform",
  "/profile/settings": "Settings – AutoGPT Platform",
  "/settings/account": "Account – AutoGPT Platform",
  "/settings/billing": "Billing – AutoGPT Platform",
  "/settings/creator-dashboard": "Creator dashboard – AutoGPT Platform",
  "/settings/memory": "Memory – AutoGPT Platform",
  "/share/[token]": "Shared Workflow Run - AutoGPT",
  "/share/chat/[token]": "Shared Chat - AutoGPT",
  "/tour": "Watch AutoGPT build a working agent in 60 seconds",
  "/tour/chat": "Watch AutoGPT build a working agent in 60 seconds",
};

/** The route crawl's test that samples a page with a dynamic segment. */
export type Sampler = "marketplace" | "own data" | "shared" | "admin";

export interface DynamicRoute {
  /** The test that samples it. It fails unless it crawls the page or says
   *  why it can't, so an entry here always ends up crawled or noted. */
  sampledIn: Sampler;
  /** What the page is opened with. */
  sample: string;
}

/** How the crawl samples each page with a dynamic segment, and in which test. */
export const DYNAMIC_ROUTES: Record<string, DynamicRoute> = {
  "/marketplace/agent/[creator]/[slug]": {
    sampledIn: "marketplace",
    sample: "an approved listing on the stack (CI loads the official ones)",
  },
  "/marketplace/creator/[creator]": {
    sampledIn: "marketplace",
    sample: "the creator of that listing",
  },
  "/marketplace/experts/[expertId]": {
    sampledIn: "marketplace",
    sample: "an expert on the published roster",
  },
  "/marketplace/skills/[slug]": {
    sampledIn: "marketplace",
    sample: "a skill in the Marketplace",
  },
  "/library/agents/[id]": {
    sampledIn: "own data",
    sample: "a workflow the journey makes",
  },
  "/team/[expertId]": {
    sampledIn: "own data",
    sample: "an expert the journey hires",
  },
  "/link/[token]": {
    sampledIn: "own data",
    sample:
      "an unknown setup link, which shows the page's own failure state: only a chat bot makes real ones",
  },
  "/org/invite/[token]": {
    sampledIn: "own data",
    sample:
      "an unknown invitation link, which shows the page's own not-found state: a real one needs a team organization, which the stack's organizations-off flags can't make",
  },
  "/teams/[teamId]": {
    sampledIn: "own data",
    sample:
      "an unknown team, which shows what the crawl's people get at any team's place, the not-found page: a real one needs a team organization, which the stack's organizations-off flags can't make",
  },
  "/share/[token]": { sampledIn: "shared", sample: "a run the journey shares" },
  "/share/chat/[token]": {
    sampledIn: "shared",
    sample: "a chat the journey shares",
  },
  "/admin/marketplace/preview/[id]": {
    sampledIn: "admin",
    sample: "a listing the journey submits",
  },
};

/**
 * The routes `table` gives `sampler` that a test of it has no sample for
 * (`missing`), and the ones it samples that `table` gives another test or
 * none (`misplaced`). `sampled` counts a route it says it can't sample.
 */
export function samplingGaps(
  sampler: Sampler,
  sampled: string[],
  table: Record<string, DynamicRoute> = DYNAMIC_ROUTES,
) {
  return {
    missing: Object.keys(table).filter(
      (route) => table[route].sampledIn === sampler && !sampled.includes(route),
    ),
    misplaced: sampled.filter((route) => table[route]?.sampledIn !== sampler),
  };
}

const APP_DIR = path.resolve(__dirname, "../../app");
const PAGE_FILE = /^page\.(tsx|ts|jsx|js|mdx)$/;

/**
 * Every page in src/app, as the path Next.js serves it at: route groups
 * dropped, dynamic segments as written ("/library/agents/[id]").
 */
export function listAppRoutes(appDir = APP_DIR): string[] {
  const routes: string[] = [];
  collectPages(appDir, [], routes);
  // A slot's page and its parent's are served at one URL.
  return [...new Set(routes)].sort();
}

function collectPages(dir: string, segments: string[], routes: string[]) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isFile() && PAGE_FILE.test(entry.name)) {
      routes.push(`/${segments.join("/")}`);
    } else if (entry.isDirectory() && servesPages(entry.name)) {
      collectPages(
        path.join(dir, entry.name),
        addsSegment(entry.name) ? [...segments, entry.name] : segments,
        routes,
      );
    }
  }
}

// A private folder (_lib) or an intercepting route ((.)photo) serves no URL
// of its own.
function servesPages(folder: string) {
  return !folder.startsWith("_") && !/^\(\.{1,3}\)/.test(folder);
}

// A route group ((platform)) or a parallel route's slot (@modal) adds no
// segment to the URL.
function addsSegment(folder: string) {
  return !/^\(.+\)$/.test(folder) && !folder.startsWith("@");
}

export function isDynamic(route: string) {
  return route.includes("[");
}

/** Whether a visit to `route`, in a browser served `flags`, must find the
 *  not-found page: the page is only for people with a flag those leave off. */
export function showsNotFound(route: string, flags: Record<string, unknown>) {
  const flag = ROUTE_RULES[route]?.onlyWithFlag;
  return flag !== undefined && flags[flag] !== true;
}

export function accessOf(route: string): Access {
  const rule = ROUTE_RULES[route];
  if (rule?.access) return rule.access;
  return route === "/admin" || route.startsWith("/admin/")
    ? "admin"
    : "signed-in";
}
