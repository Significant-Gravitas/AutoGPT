import { describe, expect, it } from "vitest";
import { INTERMITTENT_BUGS, intermittentBugIn } from "../intermittent-bugs";
import { listAppRoutes } from "../route-table";

// #16925's error, as the guard words it.
const HYDRATION_HTML =
  "pageerror on http://localhost:3000/build?flowID=0f3b: Minified React error #418; visit https://react.dev/errors/418?args[]=HTML&args[]= for the full message";

describe("the intermittent bugs", () => {
  it("know a page by the crawl's path for it, query and all", () => {
    expect(intermittentBugIn(HYDRATION_HTML, "/build?flowID=0f3b")?.issue).toBe(
      16925,
    );
    expect(intermittentBugIn(HYDRATION_HTML, "/builder")).toBeUndefined();
    // No page isn't the root page.
    expect(intermittentBugIn(HYDRATION_HTML, "")).toBeUndefined();
  });

  it("each list pages of the app, matched whole", () => {
    const routes = listAppRoutes();
    for (const bug of INTERMITTENT_BUGS) {
      // A global or sticky pattern remembers where it last matched.
      expect(bug.pages.flags + bug.problem.flags).not.toMatch(/[gy]/);
      const pages = routes.filter((route) => bug.pages.test(route));
      expect(pages, `#${bug.issue} lists no page of the app`).not.toEqual([]);
      const around = pages.flatMap((page) => [
        `${page}x`,
        `${page}/x`,
        `/x${page}`,
      ]);
      expect(
        around.filter((path) => bug.pages.test(path)),
        `#${bug.issue} matches paths that merely contain a page it lists`,
      ).toEqual([]);
    }
  });
});
