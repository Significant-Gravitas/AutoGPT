import {
  expect,
  type Page,
  type Request,
  type Response,
} from "@playwright/test";
import { idsInList } from "./library-list";
import type { Workflow } from "./library-organization";
import type { Org } from "./organizations";

// What the Library and the builder read, seen from outside the page.

/** The Library page's read of its list of workflows. */
export function isLibraryListRead(request: Request) {
  return (
    request.method() === "GET" &&
    new URL(request.url()).pathname === "/api/proxy/api/library/agents"
  );
}

// How long a page may take from its load until its list has answered. Only a
// bound: the wait ends with the answer, which took 16 s on a slow CI runner.
const LISTED_WITHIN_MS = 60_000;

/**
 * Loads the Library with `load` and waits for the answer to its list of
 * workflows, in `org` where one is named. The page asks for the list only once
 * it has hydrated and its organization has opened, so how long the page has
 * been there says nothing about the list: start checking its cards from here.
 */
export async function loadWithList(
  page: Page,
  load: () => Promise<unknown>,
  org?: Org,
) {
  const [answer] = await Promise.all([
    page.waitForResponse((response) => isCardsListRead(response, org), {
      timeout: LISTED_WITHIN_MS,
    }),
    load(),
  ]);
  expect(
    answer.status(),
    `the Library's list${org ? ` in ${org.name}` : ""} should answer`,
  ).toBe(200);
}

// The list the cards come from: the page's count of its workflows reads the
// same address, unsorted.
function isCardsListRead(response: Response, org?: Org) {
  const request = response.request();
  return (
    isLibraryListRead(request) &&
    new URL(request.url()).searchParams.has("sort_by") &&
    (!org || request.headers()["x-org-id"] === org.id)
  );
}

/** The builder's read of the workflow it opens. */
export function isWorkflowRead(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname ===
      `/api/proxy/api/graphs/${workflow.graphID}`;
}

/** The workflow page's read of its Library entry. */
export function isLibraryEntryRead(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname ===
      `/api/proxy/api/library/agents/${workflow.libraryAgentID}`;
}

/** Waits for the Library to show its list: a workflow's card, or the empty
 * Library. Until then it shows a spinner, and a check that a workflow is
 * missing would pass whatever the list holds. */
export async function waitForLibraryList(page: Page) {
  await expect(
    page
      .getByTestId("library-agent-card")
      .first()
      .or(page.getByText("Your library is empty", { exact: true })),
    "the Library should show its list",
  ).toBeVisible();
}

/** What a read of the Library's list came to. */
export type ListRead =
  | { kind: "entries"; ids: string[] }
  | { kind: "cancelled" }
  | { kind: "failed"; reason: string };

// Longer than any read of the list takes, even on a slow runner.
const READ_ENDS_WITHIN_MS = 30_000;

/**
 * Records every read of the Library's list the page makes from now on, and
 * what each came to: the entries it answered with, a cancellation, or a
 * failure. The app cancels a read when it resets its cache again, as a
 * switch of organization does twice, and the browser reports that as
 * `net::ERR_ABORTED`, before or after the answer has started.
 */
export function recordListReads(page: Page) {
  const reads: Promise<ListRead>[] = [];
  page.on("request", (request) => {
    if (isLibraryListRead(request)) reads.push(outcomeOf(page, request));
  });
  return {
    /** How many reads the page has made so far. */
    count: () => reads.length,
    /** What the reads from the `from`th on came to, once each has ended. */
    settled: (from = 0) => Promise.all(reads.slice(from)),
  };
}

/**
 * The entries of every list read that answered in full, `when` naming the
 * reads in the messages. Fails, before any check of what the lists hold, on
 * a read that failed or answered with something that isn't a list, and on
 * no list at all; leaves out only the reads the app cancelled.
 */
export function completedLists(reads: ListRead[], when: string) {
  const failures = reads.flatMap((read) =>
    read.kind === "failed" ? [read.reason] : [],
  );
  expect(
    failures,
    `every read of the Library's list ${when} should be cancelled or answer a list`,
  ).toEqual([]);
  const lists = reads.flatMap((read) =>
    read.kind === "entries" ? [read.ids] : [],
  );
  expect(
    lists.length,
    `the Library should get at least one whole list ${when}`,
  ).toBeGreaterThan(0);
  return lists;
}

async function outcomeOf(page: Page, request: Request): Promise<ListRead> {
  const ended = await endOf(page, request);
  if (ended === "open") {
    return {
      kind: "failed",
      reason: `still open after ${READ_ENDS_WITHIN_MS} ms`,
    };
  }
  if (ended === "failed") {
    const reason = request.failure()?.errorText ?? "failed";
    return reason.includes("ERR_ABORTED")
      ? { kind: "cancelled" }
      : { kind: "failed", reason };
  }
  const response = await request.response();
  if (!response) return { kind: "failed", reason: "finished with no answer" };
  try {
    const ids = idsInList(await response.json());
    if (ids === null) {
      return {
        kind: "failed",
        reason: `${response.status()} answer that isn't a list of workflows with ids`,
      };
    }
    return { kind: "entries", ids };
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return {
      kind: "failed",
      reason: `${response.status()} answer that isn't a list: ${reason.split("\n")[0]}`,
    };
  }
}

// How the request ended: its answer arrived in full, it failed (a
// cancellation included), or it was still open when the bound ran out or
// the page closed.
function endOf(page: Page, request: Request) {
  return new Promise<"finished" | "failed" | "open">((resolve) => {
    const timer = setTimeout(() => done("open"), READ_ENDS_WITHIN_MS);
    function onFinished(ended: Request) {
      if (ended === request) done("finished");
    }
    function onFailed(ended: Request) {
      if (ended === request) done("failed");
    }
    function onClose() {
      done("open");
    }
    function done(how: "finished" | "failed" | "open") {
      clearTimeout(timer);
      page.off("requestfinished", onFinished);
      page.off("requestfailed", onFailed);
      page.off("close", onClose);
      resolve(how);
    }
    page.on("requestfinished", onFinished);
    page.on("requestfailed", onFailed);
    page.once("close", onClose);
  });
}
