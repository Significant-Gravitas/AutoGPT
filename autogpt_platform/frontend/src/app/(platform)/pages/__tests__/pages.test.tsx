import {
  getGetV1GetSpecificGraphMockHandler,
  getGetV1GetSpecificGraphMockHandler422,
  getGetV1GetSpecificGraphResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetPageQueryKey } from "@/app/api/__generated__/endpoints/pages/pages";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { ResolvedPage } from "@/app/api/__generated__/models/resolvedPage";
import { server } from "@/mocks/mock-server";
import {
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { COPILOT_PROMPT_KEYS } from "@/services/copilot/prompt-handoff";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import PageViewPage from "../[id]/page";
import { useFollowedRunStore } from "../components/Page/store";
import PagesListPage from "../page";

const router = vi.hoisted(() => ({ push: vi.fn() }));
const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "page-1" }),
  usePathname: () => "/pages/page-1",
  useRouter: () => ({ push: router.push, replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "pages",
  useFlagStatus: (flag: string) => ({
    enabled: flag === "pages",
    ready: true,
    answered: true,
  }),
}));

beforeEach(() => {
  router.push.mockClear();
  toast.mockClear();
  useFollowedRunStore.setState({ runs: {} });
});

afterEach(() => {
  vi.useRealTimers();
});

const EXPERT = { expert_id: "nadia", expert_name: "Nadia" };

function page(overrides: Partial<ResolvedPage> = {}): ResolvedPage {
  return {
    id: "page-1",
    title: "Competitors",
    revision: 2,
    pinned_library_agent_id: null,
    chat_session_id: "chat-1",
    has_previous: true,
    sections: [
      {
        kind: "expert_status",
        index: 0,
        ...EXPERT,
        status: "working",
        detail: "Running Competitor watch",
        spend_cents: 120,
      },
      {
        kind: "expert_learned",
        index: 1,
        ...EXPERT,
        facts: [{ fact: "Acme cut its prices by 10%.", created_at: null }],
      },
      {
        kind: "waiting",
        index: 2,
        scope_name: null,
        reviews: [
          {
            node_exec_id: "node-exec-1",
            user_id: "user-1",
            graph_exec_id: "exec-1",
            graph_id: "graph-1",
            graph_version: 1,
            payload: { amount: 2400 },
            instructions: "Approve this invoice",
            editable: false,
            status: "WAITING",
            created_at: new Date("2026-11-21T12:00:00Z"),
          },
        ],
      },
    ],
    ...overrides,
  };
}

test("the list says how to get a first page, and asking opens a chat to fill in", async () => {
  server.use(
    http.get("/api/proxy/api/pages", () => HttpResponse.json({ pages: [] })),
  );

  render(<PagesListPage />);

  expect(await screen.findByText("No pages yet")).toBeDefined();
  await userEvent.click(
    screen.getByRole("button", { name: "Ask Otto for a page" }),
  );
  expect(router.push).toHaveBeenCalledWith("/copilot");
  expect(sessionStorage.getItem(COPILOT_PROMPT_KEYS.prompt)).toBe(
    "Make me a page that ",
  );
});

test("the list links each page and says what it draws on", async () => {
  server.use(
    http.get("/api/proxy/api/pages", () =>
      HttpResponse.json({
        pages: [
          {
            id: "page-1",
            title: "Competitors",
            revision: 2,
            workflow_count: 2,
            expert_count: 1,
            pinned_library_agent_id: "lib-1",
            updated_at: "2026-11-21T12:00:00Z",
          },
        ],
      }),
    ),
  );

  render(<PagesListPage />);

  const link = await screen.findByRole("link", { name: /Competitors/ });
  expect(link.getAttribute("href")).toBe("/pages/page-1");
  expect(link.textContent).toContain("2 workflows · 1 expert · pinned");
});

test("a page shows what its expert is doing, what it learned and what waits", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => HttpResponse.json(page())),
  );

  render(<PageViewPage />);

  expect(await screen.findByText("Running Competitor watch")).toBeDefined();
  expect(screen.getByText("$1.20 this week")).toBeDefined();
  expect(screen.getByText("Acme cut its prices by 10%.")).toBeDefined();
  expect(
    (await screen.findAllByText("Approve this invoice")).length,
  ).toBeGreaterThan(0);
  expect(screen.getByRole("button", { name: "Approve" })).toBeDefined();
});

test("a page re-reads itself every 2 s while a run on it is going, then every 30 s", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  let reads = 0;
  const done = page({
    sections: [
      {
        kind: "expert_status",
        index: 0,
        ...EXPERT,
        status: "ready",
        detail: "Ready for the next task",
        spend_cents: 120,
      },
    ],
  });
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => {
      reads += 1;
      return HttpResponse.json(reads < 3 ? page({ running: true }) : done);
    }),
  );

  render(<PageViewPage />);
  expect(await screen.findByText("Running Competitor watch")).toBeDefined();
  await vi.advanceTimersByTimeAsync(2_000);
  await vi.advanceTimersByTimeAsync(2_000);

  expect(await screen.findByText("Ready for the next task")).toBeDefined();
  const settled = reads;
  await vi.advanceTimersByTimeAsync(6_000);
  expect(reads).toBe(settled);
  await vi.advanceTimersByTimeAsync(30_000);
  await waitFor(() => expect(reads).toBe(settled + 1));
});

test("a page re-reads itself when the window comes back into view", async () => {
  let reads = 0;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => {
      reads += 1;
      return HttpResponse.json(page());
    }),
  );

  // The app's staleTime: data this fresh is not re-read on focus by default.
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  render(<PageViewPage />, { queryClient });
  expect(await screen.findByText("Running Competitor watch")).toBeDefined();
  const before = reads;
  window.dispatchEvent(new Event("visibilitychange"));

  await waitFor(() => expect(reads).toBe(before + 1));
});

test("renaming and undoing a change reach their routes", async () => {
  const edits: unknown[] = [];
  const restored = vi.fn();
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => HttpResponse.json(page())),
    http.patch("/api/proxy/api/pages/:pageID", async ({ request }) => {
      edits.push(await request.json());
      return HttpResponse.json(page());
    }),
    http.post("/api/proxy/api/pages/:pageID/restore", () => {
      restored();
      return HttpResponse.json(page());
    }),
  );

  render(<PageViewPage />);

  await userEvent.click(
    await screen.findByRole("button", { name: "Page actions" }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Rename" }),
  );
  const title = await screen.findByLabelText("Title");
  await userEvent.clear(title);
  await userEvent.type(title, "Rivals{Enter}");
  await waitFor(() => expect(edits).toEqual([{ title: "Rivals" }]));

  await userEvent.click(screen.getByRole("button", { name: "Page actions" }));
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Undo last change" }),
  );
  await waitFor(() => expect(restored).toHaveBeenCalledTimes(1));
});

test("changing a section with Otto names the page by title and links it", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => HttpResponse.json(page())),
  );

  render(<PageViewPage />);

  const [change] = await screen.findAllByRole("button", {
    name: /with Otto$/,
  });
  await userEvent.click(change);

  expect(router.push).toHaveBeenCalledWith("/copilot?sessionId=chat-1");
  const prompt = sessionStorage.getItem(COPILOT_PROMPT_KEYS.prompt);
  expect(prompt).toMatch(/^On my page "Competitors", change /);
  expect(prompt).not.toContain("page-1");
  expect(sessionStorage.getItem(COPILOT_PROMPT_KEYS.reference)).toBe(
    "[Competitors](/pages/page-1)",
  );
});

test("a page deleted elsewhere reads as unavailable at its next read", async () => {
  let deleted = false;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      deleted
        ? HttpResponse.json({ detail: "Not found" }, { status: 404 })
        : HttpResponse.json(page()),
    ),
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  render(<PageViewPage />, { queryClient });
  expect(await screen.findByText("Running Competitor watch")).toBeDefined();

  deleted = true;
  window.dispatchEvent(new Event("visibilitychange"));

  expect(await screen.findByText(/This page isn.t available/)).toBeDefined();
  expect(screen.queryByText("Running Competitor watch")).toBeNull();
});

test("another account's page reads as unavailable", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json({ detail: "Not found" }, { status: 404 }),
    ),
  );

  render(<PageViewPage />);

  expect(await screen.findByText(/This page isn.t available/)).toBeDefined();
  expect(screen.queryByTestId("page")).toBeNull();
});

const WORKFLOW = {
  library_agent_id: "lib-1",
  workflow_name: "Competitor watch",
};

function historyRows() {
  return screen
    .getAllByRole("row")
    .slice(1)
    .map((row) => within(row).getAllByRole("cell")[1].textContent);
}

test("run history sorts by a column, and a saved template starts a run the page follows", async () => {
  const executed: string[] = [];
  const sent: string[][] = [];
  // Seven workflows' runs, a swap's leftover among them: a read sends the newest six.
  const followed = [1, 2, 3, 4, 5, 6, 7].map((n) => `lib-${n}`);
  useFollowedRunStore.setState({
    runs: {
      "page-1": Object.fromEntries(followed.map((id) => [id, `old-${id}`])),
    },
  });
  server.use(
    http.get("/api/proxy/api/pages/:pageID", ({ request }) => {
      const runIDs = new URL(request.url).searchParams.getAll("run_id");
      sent.push(runIDs);
      // The read that follows the new run fails; the page stays as it was.
      if (runIDs.includes("run-9")) return SERVER_ERROR();
      return HttpResponse.json(
        page({
          sections: [
            {
              kind: "run_history",
              index: 0,
              ...WORKFLOW,
              columns: ["Rival", "Price"],
              rows: [
                {
                  run_id: "run-1",
                  status: "COMPLETED",
                  started_at: new Date("2026-11-02T09:00:00Z"),
                  cells: ["Acme", "$1,200"],
                },
                {
                  run_id: "run-2",
                  status: "COMPLETED",
                  started_at: new Date("2026-11-03T09:00:00Z"),
                  cells: ["Brightline", "$900"],
                },
                {
                  run_id: "run-3",
                  status: "QUEUED",
                  started_at: null,
                  cells: ["Oko", null],
                },
              ],
            },
            {
              kind: "quick_runs",
              index: 1,
              ...WORKFLOW,
              templates: [{ id: "preset-1", name: "Weekly sweep" }],
            },
          ],
        }),
      );
    }),
    http.post(
      "/api/proxy/api/library/presets/:presetID/execute",
      ({ params }) => {
        executed.push(String(params.presetID));
        return HttpResponse.json({ id: "run-9" });
      },
    ),
  );
  const queryClient = new QueryClient();

  render(<PageViewPage />, { queryClient });

  expect(await screen.findByText("Acme")).toBeDefined();
  expect(historyRows()).toEqual(["Brightline", "Acme", "Oko"]);
  await userEvent.click(screen.getByRole("button", { name: "Price" }));
  expect(historyRows()).toEqual(["Oko", "Brightline", "Acme"]);
  await userEvent.click(screen.getByRole("button", { name: "Price ↑" }));
  expect(historyRows()).toEqual(["Acme", "Brightline", "Oko"]);
  const queued = screen.getAllByRole("row")[3];
  expect(within(queued).getAllByText("Queued")).toHaveLength(2);
  expect(within(queued).getByText("–")).toBeDefined();

  await userEvent.click(screen.getByRole("button", { name: "Weekly sweep" }));
  await waitFor(() => expect(executed).toEqual(["preset-1"]));
  await waitFor(() =>
    expect(sent.at(-1)).toEqual([
      ...followed.slice(2).map((id) => `old-${id}`),
      "run-9",
    ]),
  );
  await waitFor(() =>
    expect(
      queryClient
        .getQueryCache()
        .findAll({ queryKey: getGetPageQueryKey("page-1") })
        .some((query) => query.state.status === "error"),
    ).toBe(true),
  );
  expect(screen.getByText("Acme")).toBeDefined();
});

test("a run that won't start says so, and empty sections say what they wait for", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json(
        page({
          sections: [
            {
              kind: "run_history",
              index: 0,
              ...WORKFLOW,
              columns: [],
              rows: [],
            },
            {
              kind: "quick_runs",
              index: 1,
              ...WORKFLOW,
              templates: [{ id: "preset-1", name: "Weekly sweep" }],
            },
            { kind: "quick_runs", index: 2, ...WORKFLOW, templates: [] },
          ],
        }),
      ),
    ),
    http.post("/api/proxy/api/library/presets/:presetID/execute", () =>
      HttpResponse.json({ detail: "No credits" }, { status: 402 }),
    ),
  );

  render(<PageViewPage />);

  expect(await screen.findByText("No runs yet.")).toBeDefined();
  expect(
    screen.getByText("No saved templates for this workflow yet."),
  ).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Weekly sweep" }));
  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Couldn't start the run",
      variant: "destructive",
    }),
  );
  expect(useFollowedRunStore.getState().runs["page-1"]).toBeUndefined();
});

const SERVER_ERROR = () =>
  HttpResponse.json({ detail: "Database unavailable" }, { status: 500 });

test("a list that can't be read says so, not that there are no pages", async () => {
  server.use(http.get("/api/proxy/api/pages", SERVER_ERROR));

  render(<PagesListPage />);

  expect(await screen.findByText(/retrieving your pages/)).toBeDefined();
  expect(screen.queryByText("No pages yet")).toBeNull();
});

test("a page that fails to load offers a retry instead of calling it deleted", async () => {
  let fail = true;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      fail ? SERVER_ERROR() : HttpResponse.json(page()),
    ),
  );

  render(<PageViewPage />);

  expect(await screen.findByText(/retrieving this page/)).toBeDefined();
  expect(screen.queryByText(/This page isn.t available/)).toBeNull();
  fail = false;
  await userEvent.click(screen.getByRole("button", { name: /Try Again/ }));
  expect(await screen.findByText("Running Competitor watch")).toBeDefined();
});

test("a deleted page is gone from the list it returns to", async () => {
  const listed = {
    id: "page-1",
    title: "Competitors",
    revision: 2,
    workflow_count: 0,
    expert_count: 1,
    updated_at: "2026-11-21T12:00:00Z",
  };
  let deleted = false;
  server.use(
    http.get("/api/proxy/api/pages", () =>
      HttpResponse.json({ pages: deleted ? [] : [listed] }),
    ),
    http.get("/api/proxy/api/pages/:pageID", () => HttpResponse.json(page())),
    http.delete("/api/proxy/api/pages/:pageID", () => {
      deleted = true;
      return new HttpResponse(null, { status: 204 });
    }),
  );
  // The app's staleTime: a list read a moment ago is not read again by itself.
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  const list = render(<PagesListPage />, { queryClient });
  expect(
    await screen.findByRole("link", { name: /Competitors/ }),
  ).toBeDefined();
  list.unmount();

  const view = render(<PageViewPage />, { queryClient });
  await userEvent.click(
    await screen.findByRole("button", { name: "Page actions" }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Delete page" }),
  );
  await waitFor(() => expect(router.push).toHaveBeenCalledWith("/pages"));
  view.unmount();

  render(<PagesListPage />, { queryClient });
  expect(await screen.findByText("No pages yet")).toBeDefined();
});

test("a form whose workflow can't be read says so and offers a retry", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json(
        page({
          sections: [
            {
              kind: "run_form",
              index: 0,
              ...WORKFLOW,
              fields: [],
              button_label: "Check rivals",
            },
          ],
        }),
      ),
    ),
    http.get("/api/proxy/api/library/agents/:libraryAgentID", SERVER_ERROR),
  );

  render(<PageViewPage />);

  expect(await screen.findByText(/retrieving this workflow/)).toBeDefined();
  expect(screen.getByRole("button", { name: /Try Again/ })).toBeDefined();
  expect(screen.queryByRole("button", { name: "Check rivals" })).toBeNull();
});

test("a column mixing numbers and text sorts one way, whatever order the runs came in", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json(
        page({
          sections: [
            {
              kind: "run_history",
              index: 0,
              ...WORKFLOW,
              columns: ["Score"],
              rows: ["2", "1a", "10"].map((score, i) => ({
                run_id: `run-${i}`,
                status: "COMPLETED" as const,
                started_at: new Date(`2026-11-0${i + 1}T09:00:00Z`),
                cells: [score],
              })),
            },
          ],
        }),
      ),
    ),
  );

  render(<PageViewPage />);

  expect(await screen.findByText("1a")).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Score" }));
  expect(historyRows()).toEqual(["2", "10", "1a"]);
});

test("an edit to a waiting approval survives another one arriving", async () => {
  let reads = 0;
  function approval(id: string, to: string): PendingHumanReviewModel {
    return {
      node_exec_id: id,
      node_id: "node-1",
      user_id: "user-1",
      graph_exec_id: `exec-${id}`,
      graph_id: "graph-1",
      graph_version: 1,
      payload: { to },
      editable: true,
      status: "WAITING",
      created_at: new Date("2026-11-21T12:00:00Z"),
    };
  }
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => {
      reads += 1;
      const reviews = [approval("a", "first@example.com")];
      if (reads > 1) reviews.push(approval("b", "second@example.com"));
      const sections: ResolvedPage["sections"] = [
        { kind: "waiting", index: 0, scope_name: null, reviews },
      ];
      return HttpResponse.json(page({ sections }));
    }),
  );

  render(<PageViewPage />);
  const draft = await screen.findByDisplayValue(/first@example.com/);
  fireEvent.change(draft, {
    target: { value: '{"to": "edited@example.com"}' },
  });
  window.dispatchEvent(new Event("visibilitychange"));

  expect(await screen.findByDisplayValue(/second@example.com/)).toBeDefined();
  expect(screen.getByDisplayValue(/edited@example.com/)).toBeDefined();
});

function agentWithTopic(id: string, topic: string) {
  return getGetV2GetLibraryAgentResponseMock({
    id,
    graph_id: `graph-${id}`,
    graph_version: 1,
    name: id,
    input_schema: {
      type: "object",
      properties: { topic: { type: "string", title: "Topic", default: topic } },
      required: [],
    },
    credentials_input_schema: { type: "object", properties: {}, required: [] },
    has_external_trigger: false,
    trigger_setup_info: null,
    has_human_in_the_loop: false,
    recommended_schedule_cron: null,
  });
}

function topicForm(index: number, libraryAgentID: string, topic: string) {
  return {
    kind: "run_form" as const,
    index,
    library_agent_id: libraryAgentID,
    workflow_name: libraryAgentID,
    fields: [
      {
        input: "topic",
        label: "Topic",
        default: topic,
        input_schema: { type: "string" },
      },
    ],
    button_label: `Run ${libraryAgentID}`,
  };
}

function topics() {
  return screen
    .getAllByTestId("page-input-topic")
    .map((input) => (input as HTMLInputElement).value);
}

test("a form that moves to another workflow's place starts from that workflow's values", async () => {
  const agents: Record<string, ReturnType<typeof agentWithTopic>> = {
    "lib-a": agentWithTopic("lib-a", "old"),
    "lib-b": agentWithTopic("lib-b", "new"),
  };
  let swapped = false;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json(
        page({
          sections: swapped
            ? [topicForm(0, "lib-b", "new"), topicForm(1, "lib-a", "old")]
            : [topicForm(0, "lib-a", "old"), topicForm(1, "lib-b", "new")],
        }),
      ),
    ),
    http.get("/api/proxy/api/library/agents/:libraryAgentID", ({ params }) =>
      HttpResponse.json(agents[String(params.libraryAgentID)]),
    ),
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  render(<PageViewPage />, { queryClient });
  expect(
    await screen.findByRole("button", { name: "Run lib-b" }),
  ).toBeDefined();
  await waitFor(() => expect(topics()).toEqual(["old", "new"]));

  swapped = true;
  window.dispatchEvent(new Event("visibilitychange"));
  await waitFor(() =>
    expect(
      screen
        .getAllByRole("button", { name: /^Run lib-/ })
        .map((button) => button.textContent),
    ).toEqual(["Run lib-b", "Run lib-a"]),
  );

  expect(topics()).toEqual(["new", "old"]);
});

const FIRECRAWL = "firecrawl_api_key_credentials";
const FIRECRAWL_PICKER = "Select Firecrawl credential";
const PLATFORM_FIRECRAWL_KEY = {
  id: "firecrawl-default",
  provider: "firecrawl",
  type: "api_key" as const,
  title: "Firecrawl API Key",
  is_system: true,
};
const USER_FIRECRAWL_KEY = {
  id: "user-firecrawl-key",
  provider: "firecrawl",
  type: "api_key" as const,
  title: "My Firecrawl key",
  is_system: false,
};

function firecrawlProviders(): CredentialsProvidersContextType {
  return {
    firecrawl: {
      provider: "firecrawl",
      providerName: "Firecrawl",
      savedCredentials: [PLATFORM_FIRECRAWL_KEY, USER_FIRECRAWL_KEY],
      isSystemProvider: true,
      oAuthCallback: vi.fn(),
      mcpOAuthCallback: vi.fn(),
      mcpStoreToken: vi.fn(),
      createAPIKeyCredentials: vi.fn(),
      createUserPasswordCredentials: vi.fn(),
      createHostScopedCredentials: vi.fn(),
      deleteCredentials: vi.fn(),
    },
  };
}

function scrapeAgent(required: string[] = []) {
  return getGetV2GetLibraryAgentResponseMock({
    id: "lib-1",
    graph_id: "graph-1",
    graph_version: 1,
    name: "Scrape",
    can_access_graph: true,
    input_schema: { type: "object", properties: {}, required: [] },
    credentials_input_schema: {
      type: "object",
      properties: {
        [FIRECRAWL]: {
          credentials_provider: ["firecrawl"],
          credentials_types: ["api_key"],
          title: "Credentials",
          type: "object",
          properties: {
            id: { title: "Id", type: "string" },
            provider: { const: "firecrawl", type: "string" },
            type: { const: "api_key", type: "string" },
          },
          required: ["id", "provider", "type"],
        },
      },
      required,
    },
    has_external_trigger: false,
    trigger_setup_info: null,
    has_human_in_the_loop: false,
    recommended_schedule_cron: null,
  });
}

const SCRAPE_FORM = page({
  sections: [{ ...topicForm(0, "lib-1", "x"), fields: [] }],
});

test("a page's run form waits for the steps' saved keys and starts on the user's", async () => {
  let release = () => {};
  const graphReady = new Promise<void>((resolve) => (release = resolve));
  const { id, title } = USER_FIRECRAWL_KEY;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json(SCRAPE_FORM),
    ),
    // A required key, which the form would otherwise start on the platform's.
    http.get("/api/proxy/api/library/agents/:libraryAgentID", () =>
      HttpResponse.json(scrapeAgent([FIRECRAWL])),
    ),
    // The step's own key arrives after the form shows.
    getGetV1GetSpecificGraphMockHandler(async () => {
      await graphReady;
      return getGetV1GetSpecificGraphResponseMock({
        id: "graph-1",
        version: 1,
        links: [],
        sub_graphs: [],
        nodes: [
          {
            id: "scrape-step",
            block_id: "firecrawl-scrape",
            graph_id: "graph-1",
            graph_version: 1,
            input_default: {
              credentials: {
                id,
                provider: "firecrawl",
                type: "api_key",
                title,
              },
            },
            metadata: {},
            input_links: [],
            output_links: [],
          },
        ],
      });
    }),
  );
  // The saved keys load after the form mounts, as they do in the app.
  const view = render(
    <CredentialsProvidersContext.Provider value={null}>
      <PageViewPage />
    </CredentialsProvidersContext.Provider>,
  );
  expect(
    await screen.findByRole("button", { name: "Run lib-1" }),
  ).toBeDefined();
  view.rerender(
    <CredentialsProvidersContext.Provider value={firecrawlProviders()}>
      <PageViewPage />
    </CredentialsProvidersContext.Provider>,
  );
  release();

  const picker = (await screen.findByRole("combobox", {
    name: FIRECRAWL_PICKER,
  })) as HTMLSelectElement;
  await waitFor(() => expect(picker.value).toBe(id));
});

test("an optional credential cleared on a page's form stays cleared when the keys change", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json(SCRAPE_FORM),
    ),
    http.get("/api/proxy/api/library/agents/:libraryAgentID", () =>
      HttpResponse.json(scrapeAgent()),
    ),
    // The steps' saved keys can't be read, so the form never settles on them.
    getGetV1GetSpecificGraphMockHandler422(),
  );
  const view = render(
    <CredentialsProvidersContext.Provider value={firecrawlProviders()}>
      <PageViewPage />
    </CredentialsProvidersContext.Provider>,
  );
  await userEvent.click(
    await screen.findByRole("button", { name: /^System credentials/ }),
  );
  const picker = (await screen.findByRole("combobox", {
    name: FIRECRAWL_PICKER,
  })) as HTMLSelectElement;
  await waitFor(() => expect(picker.value).toBe(PLATFORM_FIRECRAWL_KEY.id));
  await userEvent.selectOptions(picker, "__none__");

  // A key added elsewhere hands the form a new set of keys.
  view.rerender(
    <CredentialsProvidersContext.Provider value={firecrawlProviders()}>
      <PageViewPage />
    </CredentialsProvidersContext.Provider>,
  );

  expect(
    (
      screen.getByRole("combobox", {
        name: FIRECRAWL_PICKER,
      }) as HTMLSelectElement
    ).value,
  ).toBe("__none__");
});
