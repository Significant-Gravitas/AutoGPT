import { afterEach, beforeEach } from "vitest";
import { INTERMITTENT_BUGS, type IntermittentBug } from "../intermittent-bugs";

// The entry #16925 had while it was open, kept so the tests can note an
// intermittent bug whatever the real list holds. Its error is React's
// hydration mismatch, as a production build throws it.
export const EXAMPLE_BUG: IntermittentBug = {
  issue: 16925,
  what: "a page throws React error #418 (HTML) while it hydrates, now and then",
  pages: /^(\/|\/home|\/tour|\/build)$/,
  problem:
    /Minified React error #418; visit https:\/\/react\.dev\/errors\/418\?args\[\]=HTML/,
};

/** Lists `EXAMPLE_BUG` among the intermittent bugs during each test. */
export function listExampleBug() {
  beforeEach(() => {
    INTERMITTENT_BUGS.push(EXAMPLE_BUG);
  });
  afterEach(() => {
    const listed = INTERMITTENT_BUGS.indexOf(EXAMPLE_BUG);
    if (listed >= 0) INTERMITTENT_BUGS.splice(listed, 1);
  });
}
