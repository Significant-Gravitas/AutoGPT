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
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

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
const fails = (status: number) => () =>
  HttpResponse.json({ detail: "no" }, { status });
const neverAnswers = () => new Promise<Response>(() => undefined);

beforeEach(() => {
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

afterEach(leaveCompany);

function open(tab: string, item?: string) {
  const search = `activeTab=${tab}${item ? `&activeItem=${item}` : ""}`;
  render(
    <NuqsTestingAdapter searchParams={`?${search}`} hasMemory>
      <NewAgentLibraryView />
    </NuqsTestingAdapter>,
    {
      queryClient: new QueryClient({
        defaultOptions: { queries: { retry: false } },
      }),
    },
  );
}

/** The one line on the page stands under the button, in the list's column. */
async function expectLineByButton() {
  await waitFor(() => expect(screen.getAllByText(LINE)).toHaveLength(1));
  const button = screen.getByRole("button", { name: "New workflow task" });
  expect(button).toHaveProperty("disabled", true);
  const column = button.closest(
    '[data-testid="read-only-reason"]',
  )!.parentElement!;
  expect(column.contains(screen.getByText(LINE))).toBe(true);
}

test.each([
  ["a task", "runs", "run-1"],
  ["a schedule", "scheduled", "schedule-1"],
  ["a template", "templates", "template-1"],
  ["a trigger", "triggers", "trigger-1"],
])("%s that is shown has the line itself", async (_, tab, item) => {
  open(tab, item);

  await waitFor(() => expect(screen.getAllByText(LINE)).toHaveLength(1));
  // Longer than the page waits for a view that has none.
  await new Promise((resolve) => setTimeout(resolve, 1_200));
  expect(screen.getAllByText(LINE)).toHaveLength(1);
  const button = screen.getByRole("button", { name: "New workflow task" });
  expect(
    button
      .closest('[data-testid="read-only-reason"]')!
      .parentElement!.contains(screen.getByText(LINE)),
  ).toBe(false);
});

test.each([
  ["a task that fails to load", "runs", "run-1", RUN_URL, fails(500)],
  ["a task that is gone", "runs", "run-1", RUN_URL, fails(404)],
  ["a task that loads and loads", "runs", "run-1", RUN_URL, neverAnswers],
  [
    "schedules that fail to load",
    "scheduled",
    "schedule-1",
    SCHEDULES_URL,
    fails(500),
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
    fails(500),
  ],
  [
    "triggers that fail to load",
    "triggers",
    "trigger-1",
    PRESETS_URL,
    fails(500),
  ],
])(
  "the line stands by the button for %s",
  async (_, tab, item, url, answer) => {
    server.use(http.get(url, answer));
    open(tab, item);
    await expectLineByButton();
  },
);

test("a template that fails to load leaves no button that is off", async () => {
  server.use(http.get(`${PRESETS_URL}/template-1`, fails(500)));
  open("templates", "template-1");
  await screen.findByText("Something went wrong");
  expect(
    screen.queryByRole("button", { name: "New workflow task" }),
  ).toBeNull();
});
