import {
  getGetV1ListGraphExecutionsMockHandler,
  getPostV1ExecuteGraphAgentMockHandler,
  getPostV1ExecuteGraphAgentResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentResponseMock,
  getGetV2ListTriggerAgentsMockHandler,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2GetASpecificPresetMockHandler,
  getGetV2ListPresetsMockHandler,
  getPatchV2UpdateAnExistingPresetMockHandler,
  getPostV2ExecuteAPresetMockHandler,
  getPostV2ExecuteAPresetResponseMock,
  getPostV2SetupTriggerMockHandler,
  getPostV2SetupTriggerResponseMock,
} from "@/app/api/__generated__/endpoints/presets/presets.msw";
import {
  getGetV1ListExecutionSchedulesForAGraphMockHandler,
  getPostV1CreateExecutionScheduleMockHandler,
  getPostV1CreateExecutionScheduleResponseMock,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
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
// A triggered preset keeps the trigger node's config under a key like this.
const TRIGGER_MASK = "_node_input_mask_trigger";
// 2^53 + 1: a JavaScript number can't hold it, so the run must get its digits.
const BIG = "9007199254740993";
// Marks a number the agent's JSON writes out digit for digit, as the backend
// does: a JavaScript literal would already be rounded.
const DIGITS = "@digits:";

// AgentNumberInputBlock's input as the graph's input schema has it: an
// optional integer, with the default beside the anyOf.
function numberInput(title: string, settings: Record<string, unknown> = {}) {
  return {
    anyOf: [{ type: "integer" }, { type: "null" }],
    title,
    secret: false,
    advanced: false,
    ...settings,
  };
}

const DEFAULTED_INPUTS = {
  count: numberInput("count", { default: 10 }),
  big: numberInput("big", { default: `${DIGITS}${BIG}` }),
};

const EMPTY_PAGE = {
  total_items: 0,
  total_pages: 0,
  current_page: 1,
  page_size: 20,
};

function mockLibrary({
  inputs = DEFAULTED_INPUTS,
  required = [],
  triggerConfig,
  triggerRequired = [],
  presets = [],
}: {
  inputs?: Record<string, unknown>;
  required?: string[];
  // The trigger block's own config fields, for a workflow a webhook starts.
  triggerConfig?: Record<string, unknown>;
  triggerRequired?: string[];
  presets?: LibraryAgentPreset[];
} = {}) {
  const sent = {
    task: vi.fn(),
    schedule: vi.fn(),
    trigger: vi.fn(),
    templateTask: vi.fn(),
    savedPreset: vi.fn(),
  };
  const agent = getGetV2GetLibraryAgentResponseMock({
    id: "library-agent",
    graph_id: GRAPH_ID,
    graph_version: 1,
    name: "Order counter",
    input_schema: { type: "object", properties: inputs, required },
    credentials_input_schema: { type: "object", properties: {} },
    has_external_trigger: Boolean(triggerConfig),
    trigger_setup_info: triggerConfig
      ? {
          provider: "generic_webhook",
          config_schema: {
            type: "object",
            properties: triggerConfig,
            required: triggerRequired,
          },
          credentials_input_name: null,
        }
      : null,
    has_sensitive_action: false,
    has_human_in_the_loop: false,
    recommended_schedule_cron: null,
  });
  server.use(
    http.get(
      "/api/proxy/api/internal/library/agents/:libraryAgentId",
      () =>
        new HttpResponse(
          JSON.stringify(agent).replace(
            new RegExp(`"${DIGITS}(-?\\d+)"`, "g"),
            "$1",
          ),
          { headers: { "Content-Type": "application/json" } },
        ),
    ),
    getGetV1ListGraphExecutionsMockHandler({
      executions: [],
      pagination: EMPTY_PAGE,
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListPresetsMockHandler({
      presets,
      pagination: {
        ...EMPTY_PAGE,
        total_items: presets.length,
        total_pages: 1,
        page_size: 100,
      },
    }),
    getGetV2GetASpecificPresetMockHandler(({ params }) => {
      const preset = presets.find(({ id }) => id === params.presetId);
      if (!preset) {
        throw HttpResponse.json({ detail: "Not found" }, { status: 404 });
      }
      return preset;
    }),
    getGetV2ListTriggerAgentsMockHandler([]),
    getPostV1ExecuteGraphAgentMockHandler(async ({ request }) => {
      sent.task(((await request.json()) as { inputs?: unknown }).inputs);
      return getPostV1ExecuteGraphAgentResponseMock({ id: "new-run" });
    }),
    getPostV1CreateExecutionScheduleMockHandler(async ({ request }) => {
      sent.schedule(((await request.json()) as { inputs?: unknown }).inputs);
      return getPostV1CreateExecutionScheduleResponseMock({
        id: "new-schedule",
        graph_id: GRAPH_ID,
      });
    }),
    getPostV2SetupTriggerMockHandler(async ({ request }) => {
      sent.trigger(
        ((await request.json()) as { trigger_config?: unknown }).trigger_config,
      );
      return getPostV2SetupTriggerResponseMock({
        id: "new-trigger",
        graph_id: GRAPH_ID,
      });
    }),
    getPostV2ExecuteAPresetMockHandler(async ({ request }) => {
      sent.templateTask(
        ((await request.json()) as { inputs?: unknown }).inputs,
      );
      return getPostV2ExecuteAPresetResponseMock({ id: "new-run" });
    }),
    getPatchV2UpdateAnExistingPresetMockHandler(async ({ request }) => {
      sent.savedPreset(((await request.json()) as { inputs?: unknown }).inputs);
      return presets[0];
    }),
  );
  return sent;
}

function makePreset(
  inputs: Record<string, unknown>,
  { webhook = false }: { webhook?: boolean } = {},
): LibraryAgentPreset {
  const at = new Date("2026-03-01T12:00:00Z");
  return {
    id: webhook ? "trg-1" : "tpl-1",
    name: webhook ? "Order hook" : "Order template",
    description: "",
    graph_id: GRAPH_ID,
    graph_version: 1,
    inputs,
    credentials: {},
    is_active: true,
    user_id: "user-1",
    created_at: at,
    updated_at: at,
    webhook_id: webhook ? "webhook-1" : null,
    webhook: null,
  };
}

function renderPage(searchParams = "") {
  const user = userEvent.setup();
  render(
    <>
      <NuqsTestingAdapter hasMemory searchParams={searchParams}>
        <AgentLibraryPage />
      </NuqsTestingAdapter>
      <Toaster />
    </>,
    {
      // A read stays fresh for a minute, as in the app's own QueryClient, so
      // the page reads a template once as it opens. Read again, the template
      // would land over what a test had typed: the view puts a template's
      // stored inputs back each time it is read.
      queryClient: new QueryClient({
        defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
      }),
    },
  );
  return user;
}

async function openNewTaskForm(user: ReturnType<typeof userEvent.setup>) {
  await user.click(
    await screen.findByRole("button", { name: "Setup your task" }),
  );
  return screen.findByRole("dialog");
}

// Until the form has handled the run's answer and closed, so the test leaves
// nothing open.
async function formCloses() {
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
}

// A number field as select all and Backspace leave it.
function empty(field: HTMLInputElement) {
  fireEvent.change(field, { target: { value: "" } });
  expect(field.value, "an emptied field should stay empty").toBe("");
}

test.each([
  { name: "count", shown: "10", typed: "25", got: 25 },
  { name: "count", shown: "10", typed: "-5", got: -5 },
  { name: "big", shown: BIG, typed: `-${BIG}`, got: `-${BIG}` },
])(
  "emptying $name's default $shown and typing $typed starts the task with exactly $typed",
  async ({ name, shown, typed, got }) => {
    const sent = mockLibrary();
    const user = renderPage();
    const dialog = await openNewTaskForm(user);
    const field = await within(dialog).findByTestId<HTMLInputElement>(
      `agent-input-${name}`,
    );
    expect(field.value, "the default fills the field as the form opens").toBe(
      shown,
    );

    empty(field);
    await expectTypingKept(field, typed);
    await user.click(
      within(dialog).getByRole("button", { name: "Start Task" }),
    );

    await waitFor(() =>
      expect(sent.task).toHaveBeenCalledWith({ [name]: got }),
    );
    await formCloses();
  },
);

test.each([
  { name: "count", got: 10 },
  { name: "big", got: BIG },
])(
  "a task started with $name emptied gets its default, $got, which the field shows",
  async ({ name, got }) => {
    const sent = mockLibrary();
    const user = renderPage();
    const dialog = await openNewTaskForm(user);
    const field = await within(dialog).findByTestId<HTMLInputElement>(
      `agent-input-${name}`,
    );

    empty(field);
    expect(field.placeholder, "the field should show what it sends").toBe(
      String(got),
    );
    await user.click(
      within(dialog).getByRole("button", { name: "Start Task" }),
    );

    await waitFor(() =>
      expect(sent.task).toHaveBeenCalledWith({ [name]: got }),
    );
    await formCloses();
  },
);

test("emptying a required number input disables Start Task and Schedule Task again", async () => {
  mockLibrary({
    inputs: { needed: numberInput("needed") },
    required: ["needed"],
  });
  const user = renderPage();
  const dialog = await openNewTaskForm(user);
  const button = (name: string) => within(dialog).getByRole("button", { name });
  const field =
    await within(dialog).findByTestId<HTMLInputElement>("agent-input-needed");
  expect(button("Start Task")).toHaveProperty("disabled", true);

  await expectTypingKept(field, "7");
  await waitFor(() =>
    expect(button("Start Task")).toHaveProperty("disabled", false),
  );
  empty(field);

  await waitFor(() =>
    expect(button("Start Task")).toHaveProperty("disabled", true),
  );
  expect(button("Schedule Task")).toHaveProperty("disabled", true);
});

// A number input reads such text as a number, but no JavaScript number holds
// it: sent, it would become the field's default, or nothing.
test.each([
  { label: "1e309", text: "1e309" },
  { label: "a decimal of 310 digits", text: `${"9".repeat(310)}.5` },
])(
  "a required number holding $label, which reads as no number, keeps Start Task and Schedule Task disabled",
  async ({ text }) => {
    const sent = mockLibrary({
      inputs: { needed: numberInput("needed") },
      required: ["needed"],
    });
    const user = renderPage();
    const dialog = await openNewTaskForm(user);
    const button = (name: string) =>
      within(dialog).getByRole("button", { name });
    const field =
      await within(dialog).findByTestId<HTMLInputElement>("agent-input-needed");
    await expectTypingKept(field, "7");
    await waitFor(() =>
      expect(button("Start Task")).toHaveProperty("disabled", false),
    );

    fireEvent.change(field, { target: { value: text } });

    expect(field.value).toBe(text);
    await waitFor(() =>
      expect(button("Start Task")).toHaveProperty("disabled", true),
    );
    expect(button("Schedule Task")).toHaveProperty("disabled", true);
    expect(sent.task).not.toHaveBeenCalled();
  },
);

test("a schedule made from the run form gets the number typed over a default", async () => {
  const sent = mockLibrary();
  const user = renderPage();
  const dialog = await openNewTaskForm(user);
  const field =
    await within(dialog).findByTestId<HTMLInputElement>("agent-input-count");
  empty(field);
  await expectTypingKept(field, "25");

  await user.click(
    within(dialog).getByRole("button", { name: "Schedule Task" }),
  );
  const scheduleDialog = await screen.findByRole("dialog", {
    name: "Schedule Run",
  });
  await user.click(
    within(scheduleDialog).getByRole("button", { name: "Schedule" }),
  );

  await waitFor(() =>
    expect(sent.schedule).toHaveBeenCalledWith({ count: 25 }),
  );
  // Until the create's answer is handled, so the test leaves nothing open.
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name: "Schedule Run" })).toBeNull(),
  );
});

test("setting up a trigger sends the number typed over a default in its config", async () => {
  const sent = mockLibrary({
    inputs: {},
    triggerConfig: {
      threshold: { type: "integer", title: "threshold", default: 10 },
    },
  });
  const user = renderPage();
  const dialog = await openNewTaskForm(user);
  await user.type(
    within(dialog).getByRole("textbox", { name: "Trigger Name" }),
    "Large orders",
  );
  const field = await within(dialog).findByTestId<HTMLInputElement>(
    "trigger-config-threshold",
  );
  expect(field.value).toBe("10");

  empty(field);
  await expectTypingKept(field, "-5");
  await user.click(
    within(dialog).getByRole("button", { name: "Set up Trigger" }),
  );

  await waitFor(() =>
    expect(sent.trigger).toHaveBeenCalledWith({ threshold: -5 }),
  );
  // Until the setup's answer is handled, so the test leaves nothing open.
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
});

test("setting up a trigger sends an emptied number with no default as null where its schema takes null, and leaves it out where it doesn't", async () => {
  const sent = mockLibrary({
    inputs: {},
    triggerConfig: {
      maybe: numberInput("maybe"),
      plain: { type: "integer", title: "plain" },
    },
  });
  const user = renderPage();
  const dialog = await openNewTaskForm(user);
  await user.type(
    within(dialog).getByRole("textbox", { name: "Trigger Name" }),
    "Large orders",
  );
  for (const name of ["maybe", "plain"]) {
    const field = await within(dialog).findByTestId<HTMLInputElement>(
      `trigger-config-${name}`,
    );
    await expectTypingKept(field, "4");
    empty(field);
  }
  await user.click(
    within(dialog).getByRole("button", { name: "Set up Trigger" }),
  );

  await waitFor(() =>
    expect(sent.trigger).toHaveBeenCalledWith({ maybe: null }),
  );
  await formCloses();
});

test("a task started from a template with its number emptied gets the workflow's default, not the number the template stores", async () => {
  const sent = mockLibrary({ presets: [makePreset({ count: 3 })] });
  const user = renderPage("activeTab=templates&activeItem=tpl-1");
  await screen.findByDisplayValue("Order template");
  const field = screen.getByRole<HTMLInputElement>("spinbutton", {
    name: "count",
  });
  expect(field.value).toBe("3");

  empty(field);
  await user.click(
    screen.getByRole("button", { name: "Start task from template" }),
  );

  await waitFor(() =>
    expect(sent.templateTask).toHaveBeenCalledWith({ count: 10 }),
  );
  expect(await screen.findByText("Task started")).toBeDefined();
});

// A plain number field takes no null, and a template's are no different: an
// emptied one is left out when the template is saved, which replaces every
// stored input, and sent as null when a task starts from it, which merges
// what it sends over what the template stores.
test.each([
  {
    action: "Save changes",
    call: "savedPreset",
    sent: {},
    toast: "Template updated",
  },
  {
    action: "Start task from template",
    call: "templateTask",
    sent: { limit: null },
    toast: "Task started",
  },
] as const)(
  "$action on a template whose plain number with no default was emptied sends $sent",
  async ({ action, call, sent: inputs, toast }) => {
    const sent = mockLibrary({
      inputs: { limit: { type: "integer", title: "limit" } },
      presets: [makePreset({ limit: 3 })],
    });
    const user = renderPage("activeTab=templates&activeItem=tpl-1");
    await screen.findByDisplayValue("Order template");

    empty(screen.getByRole<HTMLInputElement>("spinbutton", { name: "limit" }));
    await user.click(screen.getByRole("button", { name: action }));

    await waitFor(() => expect(sent[call]).toHaveBeenCalledWith(inputs));
    expect(await screen.findByText(toast)).toBeDefined();
  },
);

test("a template saved with -5 typed over its number stores -5", async () => {
  const sent = mockLibrary({ presets: [makePreset({ count: 3 })] });
  const user = renderPage("activeTab=templates&activeItem=tpl-1");
  await screen.findByDisplayValue("Order template");
  const field = screen.getByRole<HTMLInputElement>("spinbutton", {
    name: "count",
  });

  empty(field);
  await expectTypingKept(field, "-5");
  await user.click(screen.getByRole("button", { name: "Save changes" }));

  await waitFor(() =>
    expect(sent.savedPreset).toHaveBeenCalledWith({ count: -5 }),
  );
  expect(await screen.findByText("Template updated")).toBeDefined();
});

test("a template whose required number was emptied asks for it, and starts no task until it is filled", async () => {
  const sent = mockLibrary({
    inputs: { needed: numberInput("needed") },
    required: ["needed"],
    presets: [makePreset({ needed: 3 })],
  });
  const user = renderPage("activeTab=templates&activeItem=tpl-1");
  await screen.findByDisplayValue("Order template");
  const field = screen.getByRole<HTMLInputElement>("spinbutton", {
    name: "needed",
  });
  const start = screen.getByRole("button", {
    name: "Start task from template",
  });

  empty(field);
  await user.click(start);
  expect(await screen.findByText('Please provide: "needed"')).toBeDefined();

  // The task started now is the only one: the click above started none.
  await expectTypingKept(field, "4");
  await user.click(start);
  await waitFor(() =>
    expect(sent.templateTask).toHaveBeenCalledWith({ needed: 4 }),
  );
  expect(sent.templateTask).toHaveBeenCalledTimes(1);
  expect(await screen.findByText("Task started")).toBeDefined();
});

test("a trigger saved with -5 typed over a number in its config stores -5", async () => {
  const sent = mockLibrary({
    inputs: {},
    triggerConfig: {
      threshold: { type: "integer", title: "threshold", default: 10 },
    },
    presets: [
      makePreset({ [TRIGGER_MASK]: { threshold: 3 } }, { webhook: true }),
    ],
  });
  const user = renderPage("activeTab=triggers&activeItem=preset:trg-1");
  await screen.findByDisplayValue("Order hook");
  const field = screen.getByRole<HTMLInputElement>("spinbutton", {
    name: "threshold",
  });
  expect(field.value).toBe("3");

  empty(field);
  await expectTypingKept(field, "-5");
  await user.click(screen.getByRole("button", { name: "Save changes" }));

  await waitFor(() =>
    expect(sent.savedPreset).toHaveBeenCalledWith({
      [TRIGGER_MASK]: { threshold: -5 },
    }),
  );
  expect(await screen.findByText("Trigger updated")).toBeDefined();
});

test("a trigger whose required number in its config was emptied asks for it, and saves nothing until it is filled", async () => {
  const sent = mockLibrary({
    inputs: {},
    triggerConfig: { needed: { type: "integer", title: "needed" } },
    triggerRequired: ["needed"],
    presets: [makePreset({ [TRIGGER_MASK]: { needed: 3 } }, { webhook: true })],
  });
  const user = renderPage("activeTab=triggers&activeItem=preset:trg-1");
  await screen.findByDisplayValue("Order hook");
  const field = screen.getByRole<HTMLInputElement>("spinbutton", {
    name: "needed",
  });
  const save = screen.getByRole("button", { name: "Save changes" });

  empty(field);
  await user.click(save);
  expect(await screen.findByText('Please provide: "needed"')).toBeDefined();

  // The trigger saved now is the only save: the click above saved nothing.
  await expectTypingKept(field, "4");
  await user.click(save);
  await waitFor(() =>
    expect(sent.savedPreset).toHaveBeenCalledWith({
      [TRIGGER_MASK]: { needed: 4 },
    }),
  );
  expect(sent.savedPreset).toHaveBeenCalledTimes(1);
  expect(await screen.findByText("Trigger updated")).toBeDefined();
});
