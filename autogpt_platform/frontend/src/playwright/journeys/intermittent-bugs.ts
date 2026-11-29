// Open bugs that show now and then, on pages that are otherwise fine. The
// journey guard (guard.ts) notes an error that matches one instead of failing
// on it, in every journey and in the route crawl, and the crawl does the same
// for a problem its own checks find (sortVisitProblems). Each is matched
// against the page it happened on. The note is a "known bug seen" annotation
// naming the issue and the page's path, one per report of the error (guard.ts
// says what that counts), so the report still shows each one.
//
// An entry belongs here only when all three hold:
// - its issue is open;
// - it shows now and then, on runs where nothing else changed;
// - no test can pin it with pinKnownFailure() (known-failure.ts): no visit
//   shows it every time, and CI accepts a pinned test only if it fails every
//   run.
// A bug that shows every time is pinned instead. Noise that is no bug at all
// is the guard's KNOWN_BENIGN. When the fix lands, drop the entry.
//
// An entry lists only the pages it has been seen on, each with where it was
// seen, so the same error anywhere else still fails: that is how a new bug
// with the same message gets caught. When it shows on another page, add that
// page with its evidence; never widen `pages` to every page.

export interface IntermittentBug {
  issue: number;
  what: string;
  /** The pages it has been seen on, matched against a page's path without
   *  its query or hash, and anchored at both ends. The error on any other
   *  page, or on one the guard can't name, still fails. */
  pages: RegExp;
  /** Matches the problem as the guard or the crawl words it, such as
   *  "pageerror on <url>: <message>". Any other problem still fails. */
  problem: RegExp;
}

export const INTERMITTENT_BUGS: IntermittentBug[] = [
  {
    issue: 16925,
    what: "a page throws React error #418 (HTML) while it hydrates, now and then",
    // Where it has been seen, each written up in #16925:
    // - /home, a new account's first load (job 134776091017);
    // - /tour, signed in, in the route crawl (run 45175675061);
    // - /, on a full load from /account-closed, in the route crawl (run
    //   45193348985);
    // - /build, a member opening a shared workflow from its link
    //   (/build?flowID=…): #17546's run 46242563089 and #17545's job
    //   141294035299;
    // - /share/<token>, a signed-out visitor opening a shared run, in the
    //   run-sharing journey (#16180's run 46268055549), and
    //   /share/chat/<token>, a shared chat, in the route crawl (run
    //   46212654849);
    // - /login, a signed-out visitor, in the route crawl (#17555's job
    //   141388807685).
    pages:
      /^(\/|\/home|\/tour|\/build|\/login|\/share\/[^/]+|\/share\/chat\/[^/]+)$/,
    // A prefix of React's message: a production build adds a second, empty
    // argument ("418?args[]=HTML&args[]= for the full message").
    problem:
      /Minified React error #418; visit https:\/\/react\.dev\/errors\/418\?args\[\]=HTML/,
  },
];

/** The type of the annotation a test notes a known bug it saw with. */
export const KNOWN_BUG_SEEN = "known bug seen";

/**
 * The note for `problem`, which happened on `page` (a URL, or a path such as
 * the crawl's "/build?flowID=…"), if it is an intermittent bug's on a page
 * that bug has been seen on. The note names `what` went wrong and the page's
 * path alone, so the notes for one page read alike, whatever its query.
 */
export function noteIntermittentBug(
  problem: string,
  page: string,
  what = problem,
) {
  const path = pathOf(page);
  if (path === null) return undefined;
  const bug = INTERMITTENT_BUGS.find(
    (known) => known.pages.test(path) && known.problem.test(problem),
  );
  return bug && knownBugSeen(bug.issue, path, what);
}

/** The note for issue `issue`'s bug, seen on `where` as `what`. */
export function knownBugSeen(issue: number, where: string, what: string) {
  return {
    type: KNOWN_BUG_SEEN,
    description: `#${issue} on ${where}: ${what}`,
  };
}

/** What one route crawl visit found. */
export interface VisitFindings {
  /** The page its checks ran on: its tab's URL once they were done, or
   *  undefined when it got no tab. Not the path it opened, nor the one it
   *  was to land on: a redirect, or a landing that failed, leaves those. */
  checkedOn: string | undefined;
  /** The problems its own checks found. */
  checks: string[];
  /** What its guard collected. */
  collected: string[];
}

/**
 * The problems a route crawl visit fails on, and the notes for the rest.
 * Each problem is matched against the page it happened on:
 * - one its checks found, against the page they ran on;
 * - one its guard collected is kept as it is. The guard already noted each
 *   intermittent bug among its errors against the page that error came
 *   from, which after a redirect needn't be where the checks ended up.
 */
export function sortVisitProblems({
  checkedOn,
  checks,
  collected,
}: VisitFindings) {
  const notes: ReturnType<typeof knownBugSeen>[] = [];
  const kept = checks.filter((problem) => {
    const note = checkedOn ? noteIntermittentBug(problem, checkedOn) : null;
    if (note) notes.push(note);
    return !note;
  });
  return { problems: [...kept, ...collected], notes };
}

// The path of a page of the app, without its query or hash. Null for what
// isn't one, so it can't pass for /: an empty string, or the browser's own
// error page (chrome-error://chromewebdata/, whose path is /).
function pathOf(page: string) {
  if (!page) return null;
  try {
    const url = new URL(page, "http://localhost");
    return url.protocol === "http:" || url.protocol === "https:"
      ? url.pathname
      : null;
  } catch {
    return null;
  }
}
