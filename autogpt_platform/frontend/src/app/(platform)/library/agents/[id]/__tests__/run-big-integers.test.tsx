import { getGetV2GetSpecificBlocksMockHandler } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListGraphExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { expect, test, vi } from "vitest";
import AgentLibraryPage from "../page";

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

const GRAPH_ID = "graph-1";

// Integers as the backend writes them: bare JSON numbers. Above 2^53 a
// JavaScript number can't hold them, so JSON.parse would round them.
const OUTPUTS: Record<string, string> = {
  out: "9007199254740993",
  int64_max: "9223372036854775807",
  negative: "-9007199254740993",
  max_safe: "9007199254740991",
  decimal: "1.5",
};

const run: GraphExecutionMeta = {
  id: "run-a",
  user_id: "user-1",
  graph_id: GRAPH_ID,
  graph_version: 1,
  inputs: {},
  credential_inputs: {},
  nodes_input_masks: {},
  preset_id: null,
  status: AgentExecutionStatus.COMPLETED,
  started_at: new Date(Date.now() - 60_000),
  ended_at: new Date(Date.now() - 60_000),
  stats: { node_exec_count: 1, node_error_count: 0 },
};

// The run as the backend sends it, with each number written out as its own
// digits. A JavaScript object can't carry them: a literal would already be
// rounded before the response is written.
function runResponseText() {
  const numbers = (text: string) => `@number:${text}`;
  const body = JSON.stringify({
    ...run,
    inputs: { n: numbers(OUTPUTS.out) },
    outputs: Object.fromEntries(
      Object.entries(OUTPUTS).map(([name, text]) => [name, [numbers(text)]]),
    ),
    node_executions: [],
  });
  return body.replace(/"@number:([^"]+)"/g, "$1");
}

function mockRun() {
  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: GRAPH_ID,
        graph_version: 1,
        name: "Order lookup",
        input_schema: {
          type: "object",
          properties: { n: { title: "n", type: "integer" } },
        },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    getGetV1ListGraphExecutionsMockHandler({
      executions: [run],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    }),
    http.get(
      "/api/proxy/api/internal/graphs/:graphId/executions/:graphExecId",
      () =>
        new HttpResponse(runResponseText(), {
          headers: { "Content-Type": "application/json" },
        }),
    ),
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
    getGetV2GetSpecificBlocksMockHandler([]),
  );
}

function renderRunView() {
  render(
    <NuqsTestingAdapter
      hasMemory
      searchParams={`activeTab=runs&activeItem=${run.id}`}
    >
      <AgentLibraryPage />
    </NuqsTestingAdapter>,
  );
}

// What the run view shows for an output: the value beside its label.
async function shownOutput(name: string) {
  const label = await screen.findByText(name, {
    selector: '[data-testid="output-item-label"]',
  });
  const value = label.parentElement?.querySelector<HTMLElement>(
    '[data-testid="output-item-value"]',
  );
  if (!value) throw new Error(`the run view shows no value for ${name}`);
  return value.textContent;
}

test("the run view shows every digit of an integer output beyond 2^53, and other numbers as before", async () => {
  mockRun();

  renderRunView();

  const shown: Record<string, string | null> = {};
  for (const name of Object.keys(OUTPUTS)) {
    shown[name] = await shownOutput(name);
  }
  expect(shown).toEqual(OUTPUTS);
});

test("the run view's Your input shows every digit of an integer input beyond 2^53", async () => {
  mockRun();

  renderRunView();

  const input = await screen.findByRole<HTMLInputElement>("spinbutton", {
    name: "n",
  });
  expect(input.value).toBe(OUTPUTS.out);
});
