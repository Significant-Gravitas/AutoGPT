import type {
  BrowserContext,
  Page,
  Response,
  TestInfo,
} from "@playwright/test";
import { describe, expect, it } from "vitest";
import {
  watchForUnexpectedErrors,
  watchPageForUnexpectedErrors,
} from "../guard";

const activationURL =
  "http://localhost:3000/api/proxy/api/credits/pro-activation/current";

type Notes = TestInfo["annotations"];
type Handler = (payload: never) => void;

async function collect(
  status: number,
  url: string,
  method: string,
  body: unknown,
) {
  let listener: ((response: Response) => void) | undefined;
  const context = {
    on(event: string, handler: (response: Response) => void) {
      if (event === "response") listener = handler;
    },
  } as unknown as BrowserContext;
  const guard = watchForUnexpectedErrors(context, [], []);
  listener?.({
    url: () => url,
    status: () => status,
    request: () => ({ method: () => method }),
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response);
  return guard.collect();
}

describe("journey activation lookup contract", () => {
  it("accepts the exact absence response from the optional current lookup", async () => {
    expect(
      await collect(404, activationURL, "GET", {
        detail: "No activation is available",
      }),
    ).toEqual([]);
  });

  it.each([
    [500, activationURL, "GET", { detail: "No activation is available" }],
    [404, activationURL, "POST", { detail: "No activation is available" }],
    [
      404,
      `${activationURL}/other`,
      "GET",
      { detail: "No activation is available" },
    ],
    [404, activationURL, "GET", { detail: "User not found" }],
    [
      404,
      activationURL,
      "GET",
      { detail: "No activation is available", error: "unexpected" },
    ],
    [404, activationURL, "GET", "invalid body"],
  ] as const)(
    "keeps unexpected response %s %s %s visible",
    async (status, url, method, body) => {
      const errors = await collect(status, url, method, body);
      expect(errors).toHaveLength(1);
      expect(errors[0]).toContain(`${status} ${method} ${url}`);
    },
  );
});

describe("a response the journey fakes itself", () => {
  const schedulesURL = "http://localhost:3000/api/proxy/api/schedules";
  const injected = { name: "x-journey-injected", value: "scheduler-outage" };

  async function collectFaked(headers: Record<string, string>) {
    let listener: ((response: Response) => void) | undefined;
    const context = {
      on(event: string, handler: (response: Response) => void) {
        if (event === "response") listener = handler;
      },
    } as unknown as BrowserContext;
    const guard = watchForUnexpectedErrors(
      context,
      [{ status: 503, method: "GET", url: "/api/schedules", header: injected }],
      [],
    );
    listener?.({
      url: () => schedulesURL,
      status: () => 503,
      headers: () => headers,
      request: () => ({ method: () => "GET" }),
      json: async () => ({}),
      text: async () => "{}",
    } as unknown as Response);
    return guard.collect();
  }

  it("is exempt when it carries the journey's header", async () => {
    expect(
      await collectFaked({
        [injected.name]: injected.value,
        "retry-after": "15",
      }),
    ).toEqual([]);
  });

  it("keeps a real failure on the same URL visible", async () => {
    const errors = await collectFaked({ "retry-after": "15" });
    expect(errors).toHaveLength(1);
    expect(errors[0]).toContain(`503 GET ${schedulesURL}`);
  });
});

function fakePage(url = "http://localhost:3000/library") {
  const handlers = new Map<string, Handler>();
  const page = {
    on(event: string, handler: Handler) {
      handlers.set(event, handler);
    },
    url: () => url,
  } as unknown as Page;
  function emit(event: string, payload: unknown) {
    handlers.get(event)?.(payload as never);
  }
  return { page, emit };
}

/** A tab in a fake context: all the guard reads of a page is its URL. */
interface Tab {
  url: () => string;
}

function tab(url: string): Tab {
  return { url: () => url };
}

function fakeContext() {
  const handlers = new Map<string, Handler>();
  const context = {
    on(event: string, handler: Handler) {
      handlers.set(event, handler);
    },
  } as unknown as BrowserContext;
  function emit(event: string, payload: unknown) {
    handlers.get(event)?.(payload as never);
  }
  // The page an error came from, as the context reports it: a tab, a tab of
  // its own at a URL, or none for an error it can't put down to a page.
  function pageAt(from: Tab | string | undefined) {
    const page = typeof from === "string" ? tab(from) : from;
    return () => page ?? null;
  }
  function pageError(from: Tab | string | undefined, message: string) {
    emit("weberror", { error: () => new Error(message), page: pageAt(from) });
  }
  function consoleError(from: Tab | string | undefined, text: string) {
    emit("console", {
      type: () => "error",
      text: () => text,
      location: () => ({ url: "app.js", lineNumber: 7 }),
      page: pageAt(from),
    });
  }
  return { context, pageError, consoleError };
}

describe("the guard on one page", () => {
  it("collects the page's failed API call, console.error and page error", async () => {
    const { page, emit } = fakePage();
    const guard = watchPageForUnexpectedErrors(page, [], []);
    emit("response", {
      url: () => "http://localhost:3000/api/proxy/api/library/agents",
      status: () => 500,
      headers: () => ({}),
      request: () => ({ method: () => "GET" }),
      text: async () => "boom",
    });
    emit("console", {
      type: () => "error",
      text: () => "Something broke",
      location: () => ({ url: "app.js", lineNumber: 3 }),
    });
    emit("pageerror", new Error("Minified React error #418"));

    const problems = await guard.collect();

    expect(problems).toHaveLength(3);
    expect(problems[0]).toContain(
      "500 GET http://localhost:3000/api/proxy/api/library/agents",
    );
    expect(problems[1]).toContain("console.error at app.js:3: Something broke");
    expect(problems[2]).toContain(
      "pageerror on http://localhost:3000/library: Minified React error #418",
    );
  });

  it("collects an error that arrives while it is collecting an earlier one", async () => {
    const { page, emit } = fakePage();
    const guard = watchPageForUnexpectedErrors(page, [], []);
    emit("pageerror", new Error("Minified React error #418"));

    // collect() is waiting on the first error when the second comes in.
    const collecting = guard.collect(10_000);
    emit("pageerror", new Error("Minified React error #423"));

    expect(await collecting).toEqual([
      expect.stringContaining(
        "pageerror on http://localhost:3000/library: Minified React error #418",
      ),
      expect.stringContaining(
        "pageerror on http://localhost:3000/library: Minified React error #423",
      ),
    ]);
  });

  it("stops collecting at its deadline, and says what it left", async () => {
    const { page, emit } = fakePage();
    const guard = watchPageForUnexpectedErrors(page, [], []);
    emit("pageerror", new Error("Minified React error #418"));

    expect(await guard.collect(0)).toEqual([
      "1 more error(s) arrived after the guard stopped collecting",
    ]);
  });

  it("leaves out what it would leave out for a whole context", async () => {
    const { page, emit } = fakePage();
    const notes: Notes = [];
    const guard = watchPageForUnexpectedErrors(
      page,
      [{ status: 404, url: "/api/platform-linking/tokens/" }],
      notes,
    );
    emit("response", {
      url: () =>
        "http://localhost:3000/api/proxy/api/platform-linking/tokens/x/info",
      status: () => 404,
      headers: () => ({}),
      request: () => ({ method: () => "GET" }),
      text: async () => "{}",
    });
    emit("console", {
      type: () => "error",
      text: () => "Failed to load resource: the server responded with 404",
      location: () => ({ url: "", lineNumber: 0 }),
    });

    expect(await guard.collect()).toEqual([]);
    // Noise and expected responses aren't bugs: nothing is noted for them.
    expect(notes).toEqual([]);
  });
});

describe("an open intermittent bug's error", () => {
  // React's hydration mismatch (#16925), as a production build throws it: the
  // second argument is always there, and empty.
  function hydrationError(args: string) {
    return (
      `Minified React error #418; visit https://react.dev/errors/418?${args} ` +
      "for the full message or use the non-minified dev environment for full errors and additional helpful warnings."
    );
  }
  const HYDRATION_HTML = hydrationError("args[]=HTML&args[]=");
  const APP = "http://localhost:3000";
  const SHARED_WORKFLOW = `${APP}/build?flowID=0f3b`;
  const SHARE_TOKEN = "8563a595-6bdc-489b-8b71-be1d2baccf9b";

  function watching() {
    const { context, pageError, consoleError } = fakeContext();
    const notes: Notes = [];
    const guard = watchForUnexpectedErrors(context, [], notes);
    return { guard, notes, pageError, consoleError };
  }

  // The error on `url`, reported both ways from one tab: as a page error and
  // as a console.error.
  async function seenOn(url: string | undefined) {
    const { guard, notes, pageError, consoleError } = watching();
    const page = url === undefined ? undefined : tab(url);
    pageError(page, HYDRATION_HTML);
    consoleError(page, HYDRATION_HTML);
    return { problems: await guard.collect(), notes };
  }

  function seen(path: string, message = HYDRATION_HTML) {
    return {
      type: "known bug seen",
      description: `#16925 on ${path}: ${message}`,
    };
  }

  it.each([
    [`${APP}/`, "/"],
    [`${APP}/home`, "/home"],
    [`${APP}/tour`, "/tour"],
    [`${APP}/build`, "/build"],
    [`${APP}/login`, "/login"],
    [`${APP}/share/${SHARE_TOKEN}`, `/share/${SHARE_TOKEN}`],
    [`${APP}/share/chat/${SHARE_TOKEN}`, `/share/chat/${SHARE_TOKEN}`],
    // A query string or a hash leaves the page what it is.
    [SHARED_WORKFLOW, "/build"],
    [`${APP}/home?tab=recent#top`, "/home"],
    [`${APP}/login?next=/build`, "/login"],
  ])(
    "is noted on %s, a page it has been seen on, by its path %s, once per report",
    async (url, path) => {
      const { problems, notes } = await seenOn(url);

      expect(problems).toEqual([]);
      expect(notes).toEqual([seen(path), seen(path)]);
    },
  );

  it("notes reports, not occurrences: one error a tab reports both ways is two notes", async () => {
    const { guard, notes, pageError, consoleError } = watching();
    const page = tab(SHARED_WORKFLOW);
    // Chromium logs a thrown error with its name and stack.
    const logged = `Error: ${HYDRATION_HTML}\n    at hydrateRoot (app.js:1:1)`;
    pageError(page, HYDRATION_HTML);
    consoleError(page, logged);

    expect(await guard.collect()).toEqual([]);
    expect(notes).toEqual([seen("/build"), seen("/build", logged)]);
  });

  it("notes each of two tabs on one URL that hit it", async () => {
    const { guard, notes, pageError } = watching();
    pageError(tab(SHARED_WORKFLOW), HYDRATION_HTML);
    pageError(tab(SHARED_WORKFLOW), HYDRATION_HTML);

    expect(await guard.collect()).toEqual([]);
    expect(notes).toEqual([seen("/build"), seen("/build")]);
  });

  it("notes each of two tabs on one URL, one reporting it as a page error and the other as a console.error", async () => {
    const { guard, notes, pageError, consoleError } = watching();
    pageError(tab(SHARED_WORKFLOW), HYDRATION_HTML);
    consoleError(tab(SHARED_WORKFLOW), HYDRATION_HTML);

    expect(await guard.collect()).toEqual([]);
    expect(notes).toEqual([seen("/build"), seen("/build")]);
  });

  it.each([
    // Longer than a listed page, or under one.
    `${APP}/builder`,
    `${APP}/tour/chat`,
    `${APP}/share/${SHARE_TOKEN}/x`,
    // The share folder itself, which is no viewer.
    `${APP}/share`,
    // Any other page, even one whose query names a listed page.
    `${APP}/library`,
    `${APP}/marketplace?next=/build`,
  ])("still fails on %s, where it hasn't been seen", async (url) => {
    const { problems, notes } = await seenOn(url);

    expect(problems).toEqual([
      expect.stringContaining(`pageerror on ${url}: ${HYDRATION_HTML}`),
      `console.error at app.js:7: ${HYDRATION_HTML}`,
    ]);
    expect(notes).toEqual([]);
  });

  it.each([
    ["no page at all", undefined],
    // Its path is /, but it isn't a page of the app.
    ["the browser's own error page", "chrome-error://chromewebdata/"],
  ])("still fails on a page the guard can't name: %s", async (_, url) => {
    const { problems, notes } = await seenOn(url);

    expect(problems).toEqual([
      expect.stringContaining(
        `pageerror on ${url ?? "unknown page"}: ${HYDRATION_HTML}`,
      ),
      `console.error at app.js:7: ${HYDRATION_HTML}`,
    ]);
    expect(notes).toEqual([]);
  });

  it.each([
    ["with React's empty second argument", HYDRATION_HTML],
    ["with no second argument", hydrationError("args[]=HTML")],
  ])(
    "is noted as #16925 on its page, not collected, as a page error %s",
    async (_, message) => {
      const { context, pageError } = fakeContext();
      const notes: Notes = [];
      const guard = watchForUnexpectedErrors(context, [], notes);
      pageError(SHARED_WORKFLOW, message);

      expect(await guard.collect()).toEqual([]);
      expect(notes).toEqual([seen("/build", message)]);
    },
  );

  it("is noted as a console.error too", async () => {
    const { guard, notes, consoleError } = watching();
    consoleError(SHARED_WORKFLOW, HYDRATION_HTML);

    expect(await guard.collect()).toEqual([]);
    expect(notes).toEqual([seen("/build")]);
  });

  it("is noted on the one page the crawl's guard watches", async () => {
    const { page, emit } = fakePage("http://localhost:3000/home");
    const notes: Notes = [];
    const guard = watchPageForUnexpectedErrors(page, [], notes);
    emit("pageerror", new Error(HYDRATION_HTML));

    expect(await guard.collect()).toEqual([]);
    expect(notes).toEqual([seen("/home")]);
  });

  it.each([
    ["#418 for a text mismatch", hydrationError("args[]=text&args[]=")],
    ["#418 without its arguments", "Minified React error #418"],
    [
      "another React error with the same arguments",
      "Minified React error #423; visit https://react.dev/errors/423?args[]=HTML&args[]= for the full message",
    ],
    [
      "any other page error",
      "TypeError: Cannot read properties of undefined (reading 'nodes')",
    ],
  ])("doesn't cover %s, which still fails", async (_, message) => {
    const { context, pageError, consoleError } = fakeContext();
    const notes: Notes = [];
    const guard = watchForUnexpectedErrors(context, [], notes);
    pageError(SHARED_WORKFLOW, message);
    consoleError(SHARED_WORKFLOW, message);

    expect(await guard.collect()).toEqual([
      expect.stringContaining(`pageerror on ${SHARED_WORKFLOW}: ${message}`),
      `console.error at app.js:7: ${message}`,
    ]);
    expect(notes).toEqual([]);
  });

  it("hides no other error that comes with it", async () => {
    const { guard, notes, pageError } = watching();
    pageError(SHARED_WORKFLOW, HYDRATION_HTML);
    pageError(SHARED_WORKFLOW, "TypeError: nodes is undefined");

    expect(await guard.collect()).toEqual([
      expect.stringContaining(
        `pageerror on ${SHARED_WORKFLOW}: TypeError: nodes is undefined`,
      ),
    ]);
    expect(notes).toEqual([seen("/build")]);
  });
});
