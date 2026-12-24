import { describe, expect, it } from "vitest";
import {
  INTERMITTENT_BUGS,
  noteIntermittentBug,
  sortVisitProblems,
} from "../intermittent-bugs";
import { listAppRoutes } from "../route-table";
import { listExampleBug } from "./example-intermittent-bug";

listExampleBug();

// The example bug's error, as React throws it.
const HYDRATION_HTML =
  "Minified React error #418; visit https://react.dev/errors/418?args[]=HTML&args[]= for the full message";

function seen(path: string, what = HYDRATION_HTML) {
  return { type: "known bug seen", description: `#16925 on ${path}: ${what}` };
}

describe("the intermittent bugs", () => {
  it("know a page by the crawl's path for it, query and all", () => {
    expect(noteIntermittentBug(HYDRATION_HTML, "/build?flowID=0f3b")).toEqual(
      seen("/build"),
    );
    expect(noteIntermittentBug(HYDRATION_HTML, "/builder")).toBeUndefined();
    // No page isn't the root page.
    expect(noteIntermittentBug(HYDRATION_HTML, "")).toBeUndefined();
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

describe("a route crawl visit's problems", () => {
  // The error as the guard collects it from the page at `url`.
  function collectedOn(url: string) {
    return `pageerror on ${url}: ${HYDRATION_HTML}`;
  }

  it("note a problem its checks found on a page the bug has been seen on, and keep one found on any other", () => {
    const other = "its content never showed: an empty page";
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/home",
        checks: [HYDRATION_HTML, other],
        collected: [],
      }),
    ).toEqual({ problems: [other], notes: [seen("/home")] });
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/library",
        checks: [HYDRATION_HTML],
        collected: [],
      }),
    ).toEqual({ problems: [HYDRATION_HTML], notes: [] });
  });

  it("go by the page its checks ran on: a visit to / that ends up on /library still fails on #418 there", () => {
    // Sent on there by a redirect, or left there by a landing that failed.
    const collected = [collectedOn("http://localhost:3000/library")];
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/library",
        checks: [HYDRATION_HTML],
        collected,
      }),
    ).toEqual({ problems: [HYDRATION_HTML, ...collected], notes: [] });
  });

  it("keep what the guard collected as it is, even where the checks ran on a page the bug has been seen on", () => {
    // /account-closed sends an open account on to /home. The guard decided
    // this error against /account-closed, where it happened.
    const collected = [collectedOn("http://localhost:3000/account-closed")];
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/home",
        checks: [],
        collected,
      }),
    ).toEqual({ problems: collected, notes: [] });
  });

  it("note nothing for a visit that got no tab", () => {
    expect(
      sortVisitProblems({
        checkedOn: undefined,
        checks: [HYDRATION_HTML],
        collected: [],
      }),
    ).toEqual({ problems: [HYDRATION_HTML], notes: [] });
  });
});
