import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  getGetV1GetExecutionDetailsResponseMock,
  getGetV1ListGraphExecutionsResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { NewAgentLibraryView } from "../components/NewAgentLibraryView/NewAgentLibraryView";

// While the plan has stopped, the page of a workflow says so once: in the view
// of what is selected, or else by the button that is off.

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

const LINE = /^(Acme's plan ended|Paused because Acme's plan ended)/;
const RUN = {
  ...getGetV1ListGraphExecutionsResponseMock().executions[0],
  id: "run-1",
  graph_id: "graph-1",
  graph_version: 1,
  status: AgentExecutionStatus.COMPLETED,
  is_dry_run: false,
  stats: null,
};
const TRIGGER = {
  id: "trigger-1",
  user_id: "user-1",
  graph_id: "graph-1",
  graph_version: 1,
  name: "New mail",
  description: "",
  inputs: {},
  credentials: {},
  is_active: true,
  webhook_id: "webhook-1",
  webhook: null,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
};
const TEMPLATE = { ...TRIGGER, id: "template-1", webhook_id: null };
const SCHEDULE = {
  id: "schedule-1",
  name: "Every Monday",
  user_id: "user-1",
  graph_id: "graph-1",
  graph_version: 1,
  cron: "0 9 * * 1",
  timezone: "UTC",
  next_run_time: "2027-01-11T09:00:00Z",
  input_data: {},
  input_credentials: {},
};

const RUN_URL = "*/api/graphs/graph-1/executions/run-1";
const SCHEDULES_URL = "*/api/graphs/graph-1/schedules";
const PRESETS_URL = "*/api/library/presets";
// The page asks again, seconds apart, after a 500; a 400 has failed at once.
const fails = (status: number) => () =>
  HttpResponse.json({ detail: "no" }, { status });
let letGo = () => {};
const holds = () =>
  new Promise<Response>((resolve) => {
    letGo = () => resolve(fails(400)());
  });

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  openCompany();
  servePlan("ended");
  const pagination = { total_pages: 1, current_page: 1, page_size: 100 };
  server.use(
    getGetV2ListOrganizationMembersMockHandler([]),
    http.get("*/api/library/agents/library-agent", () =>
      HttpResponse.json(
        getGetV2GetLibraryAgentResponseMock({
          id: "library-agent",
          graph_id: "graph-1",
          graph_version: 1,
          organization_id: "org-acme",
          team_id: null,
          trigger_setup_info: null,
          marketplace_listing: null,
        }),
      ),
    ),
    http.get("*/api/library/agents/library-agent/triggers", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/graphs/graph-1/executions", () =>
      HttpResponse.json({
        executions: [RUN],
        pagination: { ...pagination, total_items: 1 },
      }),
    ),
    http.get(RUN_URL, () =>
      HttpResponse.json({
        ...getGetV1GetExecutionDetailsResponseMock(),
        ...RUN,
        organization_id: "org-acme",
        inputs: {},
        outputs: {},
        node_executions: [],
      }),
    ),
    http.get(SCHEDULES_URL, () => HttpResponse.json([SCHEDULE])),
    http.get(PRESETS_URL, () =>
      HttpResponse.json({
        presets: [TRIGGER, TEMPLATE],
        pagination: { ...pagination, total_items: 2 },
      }),
    ),
    http.get(`${PRESETS_URL}/trigger-1`, () => HttpResponse.json(TRIGGER)),
    http.get(`${PRESETS_URL}/template-1`, () => HttpResponse.json(TEMPLATE)),
  );
});

afterEach(() => {
  letGo();
  vi.useRealTimers();
  leaveCompany();
});

function open(tab: string, item?: string) {
  const search = `activeTab=${tab}${item ? `&activeItem=${item}` : ""}`;
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <NuqsTestingAdapter searchParams={`?${search}`} hasMemory>
      <NewAgentLibraryView />
    </NuqsTestingAdapter>,
    { queryClient },
  );
  return queryClient;
}

/** Where the line stands, once the page has it a single time. */
function placeOfLine() {
  const line = screen.getByText(LINE);
  const button = screen.getByRole("button", { name: "New workflow task" });
  expect(button).toHaveProperty("disabled", true);
  const column = button.closest(
    '[data-testid="read-only-reason"]',
  )!.parentElement!;
  return column.contains(line) ? "by the button" : "in the view";
}

/** Past the second the page waits for a view that has none. */
async function passTheWait() {
  await act(() => vi.advanceTimersByTimeAsync(2_000));
}

test.each([
  ["a task", "runs", "run-1"],
  ["a schedule", "scheduled", "schedule-1"],
  ["a template", "templates", "template-1"],
  ["a trigger", "triggers", "trigger-1"],
])("%s that is shown has the line itself", async (_, tab, item) => {
  open(tab, item);
  await waitFor(() => expect(placeOfLine()).toBe("in the view"));
  await passTheWait();
  expect(placeOfLine()).toBe("in the view");
});

test.each([
  ["a task that fails to load", "runs", "run-1", RUN_URL, fails(400)],
  ["a task that is gone", "runs", "run-1", RUN_URL, fails(404)],
  [
    "schedules that fail to load",
    "scheduled",
    "schedule-1",
    SCHEDULES_URL,
    fails(400),
  ],
  [
    "a trigger still listed, and gone",
    "triggers",
    "trigger-1",
    `${PRESETS_URL}/trigger-1`,
    fails(404),
  ],
  [
    "a trigger that fails to load",
    "triggers",
    "trigger-1",
    `${PRESETS_URL}/trigger-1`,
    fails(400),
  ],
  [
    "triggers that fail to load",
    "triggers",
    "trigger-1",
    PRESETS_URL,
    fails(400),
  ],
])(
  "the line stands by the button for %s",
  async (_, tab, item, url, answer) => {
    const asked = vi.fn(answer);
    server.use(http.get(url, asked));
    const queryClient = open(tab, item);
    await waitFor(() => {
      expect(asked).toHaveBeenCalled();
      expect(queryClient.isFetching()).toBe(0);
    });
    await passTheWait();
    await waitFor(() => expect(placeOfLine()).toBe("by the button"));
  },
);

test("the line stands by the button while a task loads and loads", async () => {
  const asked = vi.fn(holds);
  server.use(http.get(RUN_URL, asked));
  open("runs", "run-1");
  await waitFor(() => expect(asked).toHaveBeenCalled());
  await passTheWait();
  await waitFor(() => expect(placeOfLine()).toBe("by the button"));
});

test("one line stays in the view when a form with a line of its own closes", async () => {
  servePlan("active");
  const key = { id: "key-1", provider: "exa", type: "api_key", title: "Exa" };
  server.use(
    http.get(RUN_URL, () =>
      HttpResponse.json({
        ...getGetV1GetExecutionDetailsResponseMock(),
        ...RUN,
        organization_id: "org-acme",
        inputs: {},
        outputs: {},
        node_executions: [],
        credential_inputs: { exa: key },
      }),
    ),
    // The key is gone, so Rerun opens the form to pick another.
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
    http.post("*/api/graphs/graph-1/execute/1", () =>
      HttpResponse.json(
        {
          detail: {
            type: "validation_error",
            message: "Invalid",
            node_errors: { "node-1": { exa: "Unknown credentials #key-1" } },
          },
        },
        { status: 400 },
      ),
    ),
  );
  const queryClient = open("runs", "run-1");
  fireEvent.click(await screen.findByRole("button", { name: "Rerun task" }));
  const form = await screen.findByRole("dialog", { name: "Rerun task" });

  servePlan("ended");
  await act(() => queryClient.invalidateQueries());
  await waitFor(() => expect(screen.getAllByText(LINE)).toHaveLength(2));
  await passTheWait();
  expect(screen.getAllByText(LINE)).toHaveLength(2);

  fireEvent.keyDown(form, { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await passTheWait();
  expect(placeOfLine()).toBe("in the view");
});

test("a template that fails to load leaves no button that is off", async () => {
  server.use(http.get(`${PRESETS_URL}/template-1`, fails(400)));
  open("templates", "template-1");
  await screen.findByText("Something went wrong");
  expect(
    screen.queryByRole("button", { name: "New workflow task" }),
  ).toBeNull();
});
