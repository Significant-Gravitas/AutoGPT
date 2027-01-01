import type { TeamExpertRun } from "@/app/api/__generated__/models/teamExpertRun";
import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { getWeekStart } from "@/services/experts/reader-dates";
import TeamExpertPage from "../page";
import { EXPERT_URL, MEMBER, serveExpert, serveTeam } from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const RESULT = "Two posts went up.\n\n1. One has **no title**.";

// A Wednesday at noon, where the reader is too. The clock stands still on it.
const NOW = new Date("2026-12-30T12:00:00Z");

function run(id: string, over: Partial<TeamExpertRun> = {}): TeamExpertRun {
  const started = NOW;
  return {
    id,
    routine_id: "posts",
    title: "Posts check",
    status: "succeeded",
    started: true,
    reason: null,
    started_at: started,
    ended_at: new Date(started.getTime() + 3 * 60_000),
    responsible_user_id: "nadia",
    result: RESULT,
    result_message_id: "m3",
    session_id: `chat-${id}`,
    ...over,
  };
}

const MISSED = run("missed", {
  started_at: NOW,
  ended_at: NOW,
  status: "failed",
  started: false,
  session_id: null,
  result: null,
  result_message_id: null,
  reason: "The daily limit was used up.",
});

function message(sequence: number, over: object) {
  return {
    id: `m${sequence}`,
    role: "assistant",
    content: null,
    name: null,
    tool_call_id: null,
    tool_calls: null,
    function_call: null,
    sequence,
    created_at: "2026-12-29T09:00:00Z",
    ...over,
  };
}

const MESSAGES = [
  message(0, { role: "user", content: "Read every post since the last run." }),
  message(1, {
    tool_calls: [
      {
        id: "call-1",
        type: "function",
        function: { name: "web_search", arguments: '{"query":"acme posts"}' },
      },
    ],
  }),
  message(2, { role: "tool", tool_call_id: "call-1", content: "{}" }),
  message(3, { content: RESULT }),
];

// As the server does with a word where it wants an id or a number.
function refuse() {
  return HttpResponse.json({ detail: "Not an id" }, { status: 422 });
}

const LONG = `${"Two posts went up. ".repeat(150)}One has no title.`;

function fail() {
  return HttpResponse.json({ detail: "Down" }, { status: 500 });
}

function serveRun(
  find: (id: unknown) => TeamExpertRun | undefined,
  isDown = false,
) {
  return http.get(`${EXPERT_URL}/runs/:id`, ({ params }) => {
    // The count has an address of its own.
    if (params.id === "count") return;
    askedByID.push(String(params.id));
    if (isDown) return fail();
    const found = find(params.id);
    return found
      ? HttpResponse.json(found)
      : HttpResponse.json({ detail: "No such run" }, { status: 404 });
  });
}

function serveMessages(messages: object[]) {
  server.use(
    http.get(`${EXPERT_URL}/runs/:session/messages`, () =>
      HttpResponse.json({ messages, has_more: false, oldest_sequence: 0 }),
    ),
  );
}

/** As the server does with entries it can't read: none, and older ones. */
function serveUnreadable() {
  server.use(
    http.get(`${EXPERT_URL}/runs`, ({ request }) => {
      const isOlder = new URL(request.url).searchParams.has("before");
      return HttpResponse.json({
        runs: isOlder ? [run("old", { title: "Old check" })] : [],
        has_more: !isOlder,
        next_before: isOlder ? null : "page-2",
      });
    }),
  );
}

let hasEarlier: boolean;
let runs: TeamExpertRun[];
let asked: URLSearchParams[];
let askedByID: string[];
const COMPUTER = window.innerWidth;

function setScreenWidth(width: number) {
  window.innerWidth = width;
  window.dispatchEvent(new Event("resize"));
}

function pageAt(search: string) {
  return (
    <NuqsTestingAdapter searchParams={search} hasMemory>
      <TeamExpertPage />
    </NuqsTestingAdapter>
  );
}

function renderPage(search = "?tab=runs") {
  return render(pageAt(search));
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  setScreenWidth(1440);
  openCompany();
  serveExpert(MEMBER);
  serveTeam();
  runs = [];
  hasEarlier = false;
  asked = [];
  askedByID = [];
  server.use(
    serveRun((id) => runs.find((one) => one.id === id)),
    http.get(`${EXPERT_URL}/routines`, () =>
      HttpResponse.json({
        routines: [{ id: "posts", title: "Posts check", enabled: true }],
        permissions: MEMBER,
      }),
    ),
    http.get(`${EXPERT_URL}/runs`, ({ request }) => {
      const params = new URL(request.url).searchParams;
      if ([...params.values()].includes("null")) return refuse();
      asked.push(params);
      const isOlder = params.get("before") === "page-2";
      const of = params.get("routine_id");
      const listed = runs.filter(({ routine_id }) => !of || routine_id === of);
      return HttpResponse.json({
        runs: isOlder ? [run("old", { title: "Old check" })] : listed,
        has_more: runs.length > 2 && !isOlder,
        next_before: runs.length > 2 && !isOlder ? "page-2" : null,
      });
    }),
    http.get(`${EXPERT_URL}/runs/:session/messages`, ({ request }) => {
      const params = new URL(request.url).searchParams;
      if ([...params.values()].includes("null")) return refuse();
      const isEarlier = params.get("before_sequence") === "1";
      const isLong = hasEarlier && !isEarlier;
      return HttpResponse.json({
        messages: isLong
          ? MESSAGES.slice(1)
          : isEarlier
            ? MESSAGES.slice(0, 1)
            : MESSAGES,
        has_more: isLong,
        oldest_sequence: isLong ? 1 : 0,
      });
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
  leaveCompany();
  setScreenWidth(COMPUTER);
});

describe("The Runs tab of a team's expert", () => {
  it("lists the runs, with the newest one open beside them", async () => {
    runs = [MISSED, run("a"), run("b", { status: "running", ended_at: null })];
    renderPage();

    const tab = await screen.findByRole("region", { name: "Runs" });
    const rows = await within(tab).findAllByRole("listitem");
    expect(rows[0].textContent).toMatch(
      /^Posts checkToday, .*Didn't run\. The daily limit was used up\.$/,
    );
    expect(rows[1].textContent).toMatch(
      /Two posts went up\. One has no title\.$/,
    );
    expect(rows[2].textContent).toMatch(/Running now$/);
    // One that didn't run opens nothing.
    expect(within(rows[0]).queryByRole("button")).toBeNull();
    expect(
      within(rows[1]).getByRole("button").getAttribute("aria-current"),
    ).toBe("true");

    const open = within(tab).getByRole("article", { name: "Posts check" });
    expect(within(open).getByText("Done")).toBeDefined();
    expect(within(open).getByText(/· took 3 min$/)).toBeDefined();
    expect(
      await within(open).findByText("Ran on Nadia Rahman's usage."),
    ).toBeDefined();
    expect(
      within(open).getByText(
        "Everyone in Design can read this run. Nobody can answer it or open its files.",
      ),
    ).toBeDefined();
  });

  it("shows the result once, and what was done one line each", async () => {
    runs = [run("a")];
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    expect(
      await within(open).findByRole("heading", { name: "Result" }),
    ).toBeDefined();
    expect(within(open).getAllByText(/Two posts went up/)).toHaveLength(1);
    const steps = within(open)
      .getByRole("heading", { name: "What Maria did" })
      .closest("section");
    if (!steps) throw new Error("There are no steps");
    const [first, search, ...rest] = within(steps).getAllByRole("listitem");
    expect(first.textContent).toBe("Started from the routine's instructions");
    expect(search.textContent).toContain("acme posts");
    expect(rest).toHaveLength(0);

    await userEvent.click(within(first).getByRole("button"));
    expect(
      within(first).getByText("Read every post since the last run."),
    ).toBeDefined();
  });

  it.each([
    ["its result", RESULT, RESULT],
    // The list has the beginning only.
    ["a long result", LONG, LONG.slice(0, 2_000)],
  ])(
    "shows %s, not what a workflow wrote after it",
    async (_, whole, result) => {
      runs = [run("a", { result })];
      serveMessages([
        ...MESSAGES.slice(0, 3),
        message(3, { content: whole }),
        message(4, { content: "Links is done: 3 links are broken." }),
      ]);
      renderPage();
      const open = await screen.findByRole("article", { name: "Posts check" });
      const heading = await within(open).findByRole("heading", {
        name: "Result",
      });
      const shown = heading.closest("section")?.textContent ?? "";
      expect(shown).toContain("One has no title.");
      expect(shown).not.toContain("Links is done");
      const steps = within(open)
        .getByRole("heading", { name: "What Maria did" })
        .closest("section");
      expect(steps?.textContent).toContain("Links is done");
      expect(steps?.textContent).not.toContain("Two posts went up");
    },
  );

  it("shows the recorded beginning while the result itself isn't loaded", async () => {
    runs = [run("a")];
    serveMessages([message(4, { content: "Links is done." })]);
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    const heading = await within(open).findByRole("heading", {
      name: "Result",
    });
    expect(heading.closest("section")?.textContent).toMatch(
      /^ResultTwo posts went up/,
    );
  });

  it("says when the earlier steps can't be loaded, and keeps the rest", async () => {
    hasEarlier = true;
    runs = [run("a")];
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    const earlier = await within(open).findByRole("button", {
      name: "Show earlier steps",
    });
    server.use(http.get(`${EXPERT_URL}/runs/:session/messages`, fail));
    await userEvent.click(earlier);
    const alert = await within(open).findByRole("alert");
    expect(alert.textContent).toContain("Couldn't load earlier steps.");
    expect(within(open).getByText(/acme posts/)).toBeDefined();
    expect(
      within(open).queryByRole("button", { name: "Show earlier steps" }),
    ).toBeNull();

    serveMessages(MESSAGES.slice(0, 1));
    await userEvent.click(within(alert).getByRole("button"));
    expect(await within(open).findByText(/^Started from/)).toBeDefined();
    expect(within(open).queryByRole("alert")).toBeNull();
  });

  it("shows a long run's end, and its earlier steps when asked", async () => {
    hasEarlier = true;
    runs = [run("a")];
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    const earlier = await within(open).findByRole("button", {
      name: "Show earlier steps",
    });
    expect(within(open).queryByText(/^Started from/)).toBeNull();
    await userEvent.click(earlier);
    expect(await within(open).findByText(/^Started from/)).toBeDefined();
    expect(
      within(open).queryByRole("button", { name: "Show earlier steps" }),
    ).toBeNull();
  });

  it("asks for older runs", async () => {
    runs = [run("a"), run("b"), run("c")];
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Show older runs" }),
    );
    expect(await screen.findByText("Old check")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Show older runs" }),
    ).toBeNull();
  });

  it("says when older runs can't be loaded, and keeps the others", async () => {
    runs = [run("a"), run("b"), run("c")];
    renderPage();
    const older = await screen.findByRole("button", {
      name: "Show older runs",
    });
    server.use(http.get(`${EXPERT_URL}/runs`, fail, { once: true }));
    await userEvent.click(older);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Couldn't load older runs.");
    const tab = screen.getByRole("region", { name: "Runs" });
    expect(
      within(tab).getAllByRole("button", { name: /^Posts check/ }),
    ).toHaveLength(3);

    await userEvent.click(within(alert).getByRole("button"));
    expect(await screen.findByText("Old check")).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("finds the older runs behind a page with none that can be read", async () => {
    const said = new Set<string>();
    const observer = new MutationObserver(() => {
      if (screen.queryByText("No runs yet")) said.add("No runs yet");
    });
    observer.observe(document.body, { childList: true, subtree: true });
    onTestFinished(() => observer.disconnect());
    serveUnreadable();
    renderPage();
    expect(
      await screen.findByRole("article", { name: "Old check" }),
    ).toBeDefined();
    expect([...said]).toEqual([]);
  });

  it("doesn't say on the Overview that there are none then", async () => {
    serveUnreadable();
    renderPage("");
    const latest = await screen.findByRole("region", { name: "Latest runs" });
    expect(
      await within(latest).findByText("Couldn't load Maria's runs."),
    ).toBeDefined();
    expect(within(latest).queryByText("No runs yet")).toBeNull();
  });

  it("opens no other run for one of the latest without a chat", async () => {
    runs = [run("a"), { ...MISSED, title: "Links check" }];
    renderPage("");
    const latest = await screen.findByRole("region", { name: "Latest runs" });
    await userEvent.click(
      await within(latest).findByRole("button", { name: /^Links check/ }),
    );
    expect(
      await screen.findByRole("heading", { name: "Links check" }),
    ).toBeDefined();
    expect(screen.queryByRole("article")).toBeNull();
  });

  describe("with a link to one run", () => {
    /** As the server pages them: `count` runs, the first the newest. */
    function serveMany(count: number, isRunDown = false) {
      const all = Array.from({ length: count }, (_, i) =>
        run(`r${i + 1}`, { title: `Check ${i + 1}` }),
      );
      server.use(
        http.get(`${EXPERT_URL}/runs`, ({ request }) => {
          const params = new URL(request.url).searchParams;
          asked.push(params);
          const start =
            all.findIndex(({ id }) => id === params.get("before")) + 1;
          const end = start + Number(params.get("limit"));
          return HttpResponse.json({
            runs: all.slice(start, end),
            has_more: end < count,
            next_before: end < count ? all[end - 1].id : null,
          });
        }),
        serveRun((id) => all.find((one) => one.id === id), isRunDown),
      );
    }

    it.each([
      ["on a computer", 1440],
      ["on a phone", 390],
    ])("opens one beyond the first page, %s", async (_, width) => {
      setScreenWidth(width);
      serveMany(50);
      const opened = new Set<string | null>();
      const observer = new MutationObserver(() => {
        for (const open of screen.queryAllByRole("article")) {
          opened.add(open.getAttribute("aria-label"));
        }
      });
      observer.observe(document.body, { childList: true, subtree: true });
      onTestFinished(() => observer.disconnect());
      renderPage("?tab=runs&run=r45");
      expect(
        await screen.findByRole("article", { name: "Check 45" }),
      ).toBeDefined();
      // Not the newest on the way either, and no older runs are loaded for it.
      expect([...opened]).toEqual(["Check 45"]);
      expect(askedByID).toEqual(["r45"]);
      expect(asked).toHaveLength(1);
    });

    it.each([
      ["on a computer", 1440],
      ["on a phone", 390],
    ])("says that it is gone, and opens no other, %s", async (_, width) => {
      setScreenWidth(width);
      serveMany(30);
      renderPage("?tab=runs&run=never");
      expect(
        await screen.findByText("This run isn't here any more."),
      ).toBeDefined();
      // Above or beside the list, which stays.
      expect(screen.getByText("Check 1")).toBeDefined();
      expect(screen.queryByRole("article")).toBeNull();
    });

    it("says when it couldn't be read, and reads it again", async () => {
      serveMany(50, true);
      renderPage("?tab=runs&run=r45");
      expect(await screen.findByText("Couldn't load this run.")).toBeDefined();
      expect(screen.getByText("Check 1")).toBeDefined();
      serveMany(50);
      await userEvent.click(screen.getByRole("button", { name: "Try again" }));
      expect(
        await screen.findByRole("article", { name: "Check 45" }),
      ).toBeDefined();
    });

    it("asks for nothing by an address that names no run", async () => {
      serveMany(3);
      renderPage(`?tab=runs&run=${encodeURIComponent("../../maria")}`);
      expect(
        await screen.findByText("This run isn't here any more."),
      ).toBeDefined();
      expect(askedByID).toEqual([]);
    });

    it("says why one that didn't run can't be opened", async () => {
      runs = [run("a"), { ...MISSED, title: "Links check" }];
      renderPage("?tab=runs&run=missed");
      const title = await screen.findByRole("heading", { name: "Links check" });
      expect(title.parentElement?.textContent).toMatch(
        /^Links checkToday, .*Didn't run\. The daily limit was used up\.$/,
      );
      expect(screen.queryByText("Failed")).toBeNull();
      expect(screen.queryByRole("article")).toBeNull();
    });
  });

  it("offers the earlier steps also when the latest messages hold none", async () => {
    runs = [run("a")];
    server.use(
      http.get(`${EXPERT_URL}/runs/:session/messages`, ({ request }) => {
        const params = new URL(request.url).searchParams;
        const isEarlier = params.has("before_sequence");
        return HttpResponse.json({
          messages: isEarlier ? MESSAGES.slice(0, 3) : MESSAGES.slice(3),
          has_more: !isEarlier,
          oldest_sequence: isEarlier ? 0 : 3,
        });
      }),
    );
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    await userEvent.click(
      await within(open).findByRole("button", { name: "Show earlier steps" }),
    );
    expect(await within(open).findByText(/acme posts/)).toBeDefined();
  });

  it("says in words that one of the latest is running", async () => {
    runs = [run("a", { status: "running", ended_at: null })];
    renderPage("");
    const latest = await screen.findByRole("region", { name: "Latest runs" });
    expect(
      await within(latest).findByRole("button", {
        name: /^Posts check is running now/,
      }),
    ).toBeDefined();
  });

  it("tells one that never started from one whose chat was deleted", async () => {
    const reason = "It ran out of time.";
    const gone = { status: "failed", session_id: null } as const;
    runs = [run("a", { ...gone, reason }), MISSED, run("b", gone)];
    renderPage("");
    const latest = await screen.findByRole("region", { name: "Latest runs" });
    const [failed, missed, unknown] =
      await within(latest).findAllByRole("button");
    expect(failed.textContent).toMatch(/^Posts check · failed/);
    expect(missed.textContent).toMatch(/^Posts check · didn't run/);
    expect(unknown.textContent).toMatch(/^Posts check · no record/);
    await userEvent.click(failed);
    const title = await screen.findByRole("heading", { name: "Posts check" });
    expect(title.parentElement?.textContent).toContain(
      "Failed. It ran out of time.",
    );
  });

  it("doesn't say why where the server doesn't", async () => {
    runs = [
      run("a", { session_id: null, result: null }),
      run("b", { session_id: null, result: null, status: "failed" }),
    ];
    renderPage();
    const tab = await screen.findByRole("region", { name: "Runs" });
    const rows = await within(tab).findAllByRole("listitem");
    expect(rows[0].textContent).toMatch(/Its record was deleted\.$/);
    expect(rows[1].textContent).toMatch(/No record of this run\.$/);
    expect(within(tab).queryByRole("button")).toBeNull();
    expect(within(tab).queryByRole("article")).toBeNull();
  });

  it("shows only the runs of one routine, then all", async () => {
    runs = [run("a"), run("b", { routine_id: "links", title: "Links check" })];
    renderPage("?tab=runs&routine=posts");
    expect(await screen.findByText("Only “Posts check”")).toBeDefined();
    expect(asked.some((params) => params.get("routine_id") === "posts")).toBe(
      true,
    );
    expect(
      await screen.findByRole("button", { name: /^Posts check/ }),
    ).toBeDefined();
    expect(screen.queryByText("Links check")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Show all" }));
    expect(await screen.findByText("Links check")).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByText("Only “Posts check”")).toBeNull(),
    );
  });

  it("puts a run in the list's place on a phone, and leads back", async () => {
    setScreenWidth(390);
    runs = [run("a")];
    renderPage();
    const tab = await screen.findByRole("region", { name: "Runs" });
    const row = await within(tab).findByRole("listitem");
    expect(within(tab).queryByRole("article")).toBeNull();

    const moved: Element[] = [];
    let wasDrawn = false;
    HTMLElement.prototype.scrollIntoView = function (this: Element) {
      moved.push(this);
      wasDrawn = within(tab).queryByRole("article") !== null;
    };
    onTestFinished(() => {
      Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
    });
    await userEvent.click(within(row).getByRole("button"));
    expect(
      await within(tab).findByRole("article", { name: "Posts check" }),
    ).toBeDefined();
    // The row of tabs goes to the top, so the run doesn't start low.
    await waitFor(() => expect(moved).toEqual([screen.getByRole("tablist")]));
    // Before that the page is too short to scroll that far.
    expect(wasDrawn).toBe(true);
    await userEvent.click(
      within(tab).getByRole("button", { name: "All runs" }),
    );
    expect(await within(tab).findByRole("listitem")).toBeDefined();
    expect(within(tab).queryByRole("article")).toBeNull();
  });

  it.each([
    ["moves to the row of tabs for a run opened on the Overview", "", 1],
    ["stays at the top of the page for a link", "?tab=runs&run=a", 0],
  ])("%s, on a phone", async (_, search, times) => {
    setScreenWidth(390);
    runs = [run("a")];
    const moved: Element[] = [];
    HTMLElement.prototype.scrollIntoView = function (this: Element) {
      moved.push(this);
    };
    onTestFinished(() => {
      Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
    });
    renderPage(search);
    if (!search) {
      const latest = await screen.findByRole("region", { name: "Latest runs" });
      await userEvent.click(await within(latest).findByRole("button"));
    }
    await screen.findByRole("article", { name: "Posts check" });
    await waitFor(() =>
      expect(moved).toEqual(
        Array.from({ length: times }, () => screen.getByRole("tablist")),
      ),
    );
  });

  it("stays at the top on a way back to a run that was opened here before", async () => {
    setScreenWidth(390);
    runs = [run("a")];
    const moved: Element[] = [];
    HTMLElement.prototype.scrollIntoView = function (this: Element) {
      moved.push(this);
    };
    onTestFinished(() => {
      Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
    });
    const { rerender } = renderPage("");
    const latest = await screen.findByRole("region", { name: "Latest runs" });
    await userEvent.click(await within(latest).findByRole("button"));
    await waitFor(() => expect(moved).toHaveLength(1));

    rerender(pageAt("?tab=limits"));
    await waitFor(() => expect(screen.queryByRole("article")).toBeNull());
    rerender(pageAt("?tab=runs&run=a"));
    const open = await screen.findByRole("article", { name: "Posts check" });
    // Drawn whole, so whatever follows its opening has happened.
    await within(open).findByRole("heading", { name: "Result" });
    expect(moved).toHaveLength(1);
  });

  it("says when an open run can't be read, and reads it again", async () => {
    runs = [run("a")];
    server.use(http.get(`${EXPERT_URL}/runs/:session/messages`, fail));
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    const alert = await within(open).findByRole("alert");
    expect(alert.textContent).toContain("Couldn't load this run.");
    expect(within(open).queryByRole("heading", { name: "Result" })).toBeNull();

    serveMessages(MESSAGES);
    await userEvent.click(within(alert).getByRole("button"));
    expect(
      await within(open).findByRole("heading", { name: "Result" }),
    ).toBeDefined();
    expect(within(open).queryByRole("alert")).toBeNull();
  });

  it.each([
    ["code alone", '```json\n{"broken_links": 3}\n```', '{"broken_links": 3}'],
    ["a page's code", "```html\n<b>Hi</b>\n```", "<b>Hi</b>"],
    ["code after words", "**Found:**\n```\na_b_c\n```", "Found: a_b_c"],
    ["code that was cut off", "```\nnpm run build", "npm run build"],
    ["a fence on one line", "```npm test```", "```npm test```"],
  ])("keeps %s on the line, for a result and a step", async (_, text, line) => {
    runs = [run("a", { result: text }), run("b", { result: RESULT })];
    serveMessages([
      message(1, { content: text }),
      message(2, { content: RESULT }),
    ]);
    renderPage("?tab=runs&run=b");
    const open = await screen.findByRole("article", { name: "Posts check" });
    expect(await within(open).findByTitle(line)).toBeDefined();
    const tab = screen.getByRole("region", { name: "Runs" });
    const row = within(tab).getAllByRole("button", { name: /^Posts check/ })[0];
    expect(row.textContent?.endsWith(line)).toBe(true);
  });

  it("has words for a run that found nothing, and for one that was over at once", async () => {
    runs = [
      run("a", { result: null, ended_at: new Date(NOW.getTime() + 8_000) }),
    ];
    renderPage();
    const tab = await screen.findByRole("region", { name: "Runs" });
    const [row] = await within(tab).findAllByRole("listitem");
    expect(row.textContent).toMatch(/Done\.$/);
    expect(
      await within(tab).findByText(/· took under a minute$/),
    ).toBeDefined();
  });

  it("says why a run failed", async () => {
    runs = [run("a", { status: "failed", reason: "It ran out of time." })];
    renderPage();
    const open = await screen.findByRole("article", { name: "Posts check" });
    expect(within(open).getByText("Failed")).toBeDefined();
    expect(within(open).getByText("It ran out of time.")).toBeDefined();
    expect(within(open).queryByRole("heading", { name: "Result" })).toBeNull();
  });

  it("explains an empty tab", async () => {
    renderPage();
    expect(await screen.findByText("No runs yet")).toBeDefined();
    expect(
      screen.getByText("When a routine has run, what Maria found shows here."),
    ).toBeDefined();
  });

  it("counts this week's runs on the Overview, and opens the latest", async () => {
    runs = [run("a"), MISSED];
    const since: string[] = [];
    server.use(
      // Never the browser's, which is UTC here.
      getGetV1GetUserTimezoneMockHandler({ timezone: "Asia/Kolkata" }),
      http.get(`${EXPERT_URL}/runs/count`, ({ request }) => {
        since.push(new URL(request.url).searchParams.get("since") ?? "");
        return HttpResponse.json({ runs: 73, did_not_run: 1 });
      }),
    );
    renderPage("");
    const tile = await screen.findByRole("button", {
      name: /^Runs this week\s*73/,
    });
    expect(tile.textContent).toBe("Runs this week731 didn't run");
    // Since Monday began where Lee is, and never in the browser's zone.
    expect(new Set(since)).toEqual(
      new Set([getWeekStart({ timeZone: "Asia/Kolkata" }).toISOString()]),
    );
    const latest = screen.getByRole("region", { name: "Latest runs" });
    const rows = await within(latest).findAllByRole("button");
    expect(rows[1].textContent).toMatch(/^Posts check · didn't runToday, /);

    await userEvent.click(rows[0]);
    expect(
      await screen.findByRole("article", { name: "Posts check" }),
    ).toBeDefined();
  });

  it.each([
    [{ runs: 0, did_not_run: 0 }, "Runs this week0None yet"],
    [{ runs: 4, did_not_run: 0 }, "Runs this week4All ran"],
    [null, "Runs this week—Couldn't load"],
  ])("says of a week with %o: %s", async (count, words) => {
    server.use(
      http.get(`${EXPERT_URL}/runs/count`, () =>
        count
          ? HttpResponse.json(count)
          : HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    renderPage("");
    const tile = await screen.findByRole("button", {
      name: /^Runs this week/,
    });
    await waitFor(() => expect(tile.textContent).toBe(words));
  });
});
