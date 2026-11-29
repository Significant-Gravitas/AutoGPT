// Open bugs that show now and then, on pages that are otherwise fine. The
// journey guard (guard.ts) notes an error that matches one instead of failing
// on it, in every journey and in the route crawl, and the crawl does the same
// for a problem its own checks find. The note is a "known bug seen"
// annotation naming the issue, so the report still shows each one.
//
// An entry belongs here only when all three hold:
// - its issue is open;
// - it shows now and then, on runs where nothing else changed;
// - no test can pin it with pinKnownFailure() (known-failure.ts): no visit
//   shows it every time, and CI accepts a pinned test only if it fails every
//   run.
// A bug that shows every time is pinned instead. Noise that is no bug at all
// is the guard's KNOWN_BENIGN. When the fix lands, drop the entry.

export interface IntermittentBug {
  issue: number;
  what: string;
  /** Matches the problem as the guard or the crawl words it, such as
   *  "pageerror on <url>: <message>". Any other problem still fails. */
  problem: RegExp;
}

export const INTERMITTENT_BUGS: IntermittentBug[] = [
  {
    issue: 16925,
    what: "a page throws React error #418 (HTML) while it hydrates, now and then",
    // A prefix of React's message: a production build adds a second, empty
    // argument ("418?args[]=HTML&args[]= for the full message").
    problem:
      /Minified React error #418; visit https:\/\/react\.dev\/errors\/418\?args\[\]=HTML/,
  },
];

/** The type of the annotation a test notes a known bug it saw with. */
export const KNOWN_BUG_SEEN = "known bug seen";

/** The intermittent bug `problem` comes from, if any. */
export function intermittentBugIn(problem: string) {
  return INTERMITTENT_BUGS.find((bug) => bug.problem.test(problem));
}

/** The note for issue `issue`'s bug, seen on `where` as `what`. */
export function knownBugSeen(issue: number, where: string, what: string) {
  return {
    type: KNOWN_BUG_SEEN,
    description: `#${issue} on ${where}: ${what}`,
  };
}
