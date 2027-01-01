import { tabTitle } from "@/tests/integrations/tab-title";
import {
  getGetV1ListGraphExecutionsMockHandler,
  getGetV1ListGraphExecutionsResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentMockHandler422,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, expect, test, vi } from "vitest";
import { SpokenTitle } from "@/app/(platform)/components/SpokenTitle/SpokenTitle";
import AgentLibraryLoading from "../loading";
import AgentLibraryPage, { metadata } from "../page";

// The tab is named after the workflow. Next gives this route no title of its
// own: on a full load, one streamed in after the page would replace the
// workflow's (#17588).

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "library-agent" }),
  usePathname: () => "/library/agents/library-agent",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "u@example.com" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));

afterEach(() => {
  resetClientRequestFailureLog();
});

const LIBRARY_TITLE = "Library – AutoGPT Platform";
const WORKFLOW_TITLE = "Morning digest - Library - AutoGPT Platform";

function serveWorkflow() {
  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: "graph-1",
        graph_version: 1,
        name: "Morning digest",
        input_schema: { type: "object", properties: {} },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        trigger_setup_info: null,
      }),
    ),
  );
}

function serveNoTasks() {
  server.use(
    getGetV1ListGraphExecutionsMockHandler({
      ...getGetV1ListGraphExecutionsResponseMock(),
      executions: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 20,
      },
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListPresetsMockHandler({
      presets: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 100,
      },
    }),
  );
}

function renderPage() {
  render(
    <NuqsTestingAdapter hasMemory>
      <AgentLibraryPage />
    </NuqsTestingAdapter>,
  );
}

function spokenTitles() {
  return screen
    .queryAllByRole("status")
    .filter((status) => status.className === "sr-only")
    .map((status) => status.textContent);
}

test("the tab is named after the workflow once it has loaded", async () => {
  serveWorkflow();
  serveNoTasks();

  renderPage();

  expect(tabTitle()).toBe(LIBRARY_TITLE);
  await waitFor(() => expect(tabTitle()).toBe(WORKFLOW_TITLE));
  // What the analytics and ads tags read.
  expect(document.title).toBe("Workflow – AutoGPT Platform");
  // Next's announcer reads that too, so the page says its name itself.
  await waitFor(() => expect(spokenTitles()).toEqual([WORKFLOW_TITLE]));
});

// A screen reader says nothing for a status that comes with its text.
test("the status that says the title is there before its text", async () => {
  render(<SpokenTitle title={WORKFLOW_TITLE} />);

  expect(spokenTitles()).toEqual([""]);
  await waitFor(() => expect(spokenTitles()).toEqual([WORKFLOW_TITLE]));
});

test("the tab keeps the Library's title when the workflow can't be loaded", async () => {
  server.use(getGetV2GetLibraryAgentMockHandler422());
  serveNoTasks();

  renderPage();

  expect(await screen.findByText("Something went wrong")).toBeDefined();
  expect(tabTitle()).toBe(LIBRARY_TITLE);
});

test("the tab has a title while the page loads too", async () => {
  serveWorkflow();

  render(<AgentLibraryLoading />);

  expect(tabTitle()).toBe(LIBRARY_TITLE);
  await waitFor(() => expect(tabTitle()).toBe(WORKFLOW_TITLE));
  // The page says it, once.
  expect(spokenTitles()).toEqual([]);
});

test("Next gives the route no title that could replace the workflow's", () => {
  expect(metadata.title).toBeNull();
});
