import {
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler422,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { LibraryAgentResponse } from "@/app/api/__generated__/models/libraryAgentResponse";
import { server } from "@/mocks/mock-server";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type MockInstance,
} from "vitest";
import { OpenWorkflowMenu } from "../OpenWorkflowMenu";
import { SEARCH_DELAY_MS } from "../useOpenWorkflowMenu";

const push = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/build",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

// The client calls fetch as soon as a query starts, so this records each
// request at the moment it is made, with no timer in between.
let fetchSpy: MockInstance<typeof fetch>;

beforeEach(() => {
  push.mockReset();
  fetchSpy = vi.spyOn(globalThis, "fetch");
});

afterEach(() => {
  fetchSpy.mockRestore();
  vi.useRealTimers();
});

function workflow(
  key: string,
  name: string,
  overrides: Partial<LibraryAgent> = {},
): LibraryAgent {
  return {
    ...getGetV2ListLibraryAgentsResponseMock().agents[0],
    id: `library-${key}`,
    graph_id: `graph-${key}`,
    name,
    can_access_graph: true,
    updated_at: new Date("2026-01-02T00:00:00Z"),
    ...overrides,
  };
}

function listOf(
  agents: LibraryAgent[],
  { page = 1, total = agents.length } = {},
): LibraryAgentResponse {
  return {
    agents,
    pagination: {
      current_page: page,
      page_size: 20,
      total_items: total,
      total_pages: Math.ceil(total / 20),
    },
  };
}

function serveLibrary(
  answer: (query: URLSearchParams) => LibraryAgentResponse,
) {
  server.use(
    getGetV2ListLibraryAgentsMockHandler(({ request }) =>
      answer(new URL(request.url).searchParams),
    ),
  );
}

// Answers each search with only the workflows whose names match it.
function serveWorkflows(agents: LibraryAgent[]) {
  serveLibrary((query) => {
    const term = query.get("search_term")?.toLowerCase();
    return listOf(
      term
        ? agents.filter((agent) => agent.name.toLowerCase().includes(term))
        : agents,
    );
  });
}

function libraryRequests() {
  return fetchSpy.mock.calls
    .map(
      ([input]) =>
        new URL(
          input instanceof Request ? input.url : input,
          "http://localhost",
        ),
    )
    .filter((url) => url.pathname.endsWith("/api/internal/library/agents"))
    .map((url) => url.searchParams);
}

function searchTerms() {
  return libraryRequests().map((query) => query.get("search_term"));
}

async function openMenu(user = userEvent.setup()) {
  render(<OpenWorkflowMenu />);
  await user.click(screen.getByRole("button", { name: "Open workflow" }));
  return user;
}

// Typing never waits on a timer, so the search's own delay is the only one,
// and the test moves the clock past it.
function userWithFakeTimers() {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  return userEvent.setup({
    advanceTimers: vi.advanceTimersByTime,
    delay: null,
  });
}

function findRow(name: string) {
  return screen.findByRole("button", { name: new RegExp(`^${name}`) });
}

describe("OpenWorkflowMenu", () => {
  it("loads no workflows until it is opened", async () => {
    serveWorkflows([workflow("weekly", "Weekly report")]);
    const user = userEvent.setup();
    render(<OpenWorkflowMenu />);
    expect(libraryRequests()).toHaveLength(0);

    await user.click(screen.getByRole("button", { name: "Open workflow" }));

    expect(await findRow("Weekly report")).toBeDefined();
    expect(libraryRequests()).toHaveLength(1);
  });

  it("lists the workflows the user can edit, most recently edited first", async () => {
    serveWorkflows([
      workflow("weekly", "Weekly report"),
      workflow("digest", "Marketplace digest", { can_access_graph: false }),
      workflow("lead", "Lead sync"),
    ]);
    await openMenu();

    const popover = await screen.findByRole("dialog", {
      name: "Open workflow",
    });
    await within(popover).findByRole("button", { name: /^Weekly report/ });
    expect(
      within(popover)
        .getAllByRole("button")
        .map((row) => row.textContent),
    ).toEqual([
      expect.stringMatching(/^Weekly report/),
      expect.stringMatching(/^Lead sync/),
    ]);
    const [query] = libraryRequests();
    expect(query.get("sort_by")).toBe("updatedAt");
    expect(query.get("is_hidden")).toBe("false");
    expect(query.has("search_term")).toBe(false);
  });

  it("keeps loading pages until it finds a workflow the user can edit", async () => {
    const added = Array.from({ length: 20 }, (_, index) =>
      workflow(`listing-${index}`, `Added workflow ${index}`, {
        can_access_graph: false,
      }),
    );
    serveLibrary((query) =>
      query.get("page") === "2"
        ? listOf([workflow("weekly", "Weekly report")], { page: 2, total: 21 })
        : listOf(added, { total: 21 }),
    );
    await openMenu();

    expect(await findRow("Weekly report")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: /^Added workflow/ }),
    ).toBeNull();
    expect(screen.queryByText("You have no saved workflows yet.")).toBeNull();
    expect(libraryRequests().map((query) => query.get("page"))).toEqual([
      "1",
      "2",
    ]);
  });

  it("opens the chosen workflow in the builder", async () => {
    serveWorkflows([
      workflow("weekly", "Weekly report"),
      workflow("lead", "Lead sync"),
    ]);
    const user = await openMenu();
    const popover = await screen.findByRole("dialog", {
      name: "Open workflow",
    });

    await user.click(
      await within(popover).findByRole("button", { name: /^Lead sync/ }),
    );

    expect(push).toHaveBeenCalledWith("/build?flowID=graph-lead");
    await waitFor(() => expect(popover.isConnected).toBe(false));
  });

  it("searches by name once typing pauses, not on every keystroke", async () => {
    serveWorkflows([
      workflow("weekly", "Weekly report"),
      workflow("lead", "Lead sync"),
    ]);
    await openMenu(userWithFakeTimers());
    await findRow("Weekly report");
    const search = screen.getByRole("textbox", {
      name: "Search your workflows",
    });

    // Each keystroke, and the check after them, in one synchronous run: no
    // timer can fire between them, so however slow the runner, the search
    // can't go out early or for part of the term.
    for (const typed of ["l", "le", "lea", "lead"]) {
      fireEvent.change(search, { target: { value: typed } });
    }
    expect(searchTerms()).toEqual([null]);

    await act(() => vi.advanceTimersByTimeAsync(SEARCH_DELAY_MS));

    expect(await findRow("Lead sync")).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Weekly report/ })).toBeNull();
    expect(searchTerms()).toEqual([null, "lead"]);
  });

  it("says when nothing matches the search", async () => {
    serveWorkflows([workflow("weekly", "Weekly report")]);
    const user = await openMenu(userWithFakeTimers());
    await findRow("Weekly report");

    await user.type(
      screen.getByRole("textbox", { name: "Search your workflows" }),
      "invoice",
    );
    await act(() => vi.advanceTimersByTimeAsync(SEARCH_DELAY_MS));

    expect(
      await screen.findByText("No workflows match that search."),
    ).toBeDefined();
  });

  it("says when the user has no workflows of their own yet", async () => {
    serveWorkflows([
      workflow("digest", "Marketplace digest", { can_access_graph: false }),
    ]);
    await openMenu();

    expect(
      await screen.findByText("You have no saved workflows yet."),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: /^Marketplace digest/ }),
    ).toBeNull();
  });

  it("loads the list again when the user retries after a failure", async () => {
    server.use(getGetV2ListLibraryAgentsMockHandler422());
    const user = await openMenu();
    expect(
      await screen.findByText("Your workflows could not be loaded."),
    ).toBeDefined();

    serveWorkflows([workflow("weekly", "Weekly report")]);
    await user.click(screen.getByRole("button", { name: "Try again" }));

    expect(await findRow("Weekly report")).toBeDefined();
  });
});
