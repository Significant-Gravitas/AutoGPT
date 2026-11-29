import { getGetV1ListGraphExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import {
  getGetV1ListExecutionSchedulesForAGraphMockHandler,
  getPatchV1UpdateExecutionScheduleMockHandler,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { CredentialsMetaInputType } from "@/app/api/__generated__/models/credentialsMetaInputType";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { ScheduleUpdateRequest } from "@/app/api/__generated__/models/scheduleUpdateRequest";
import { server } from "@/mocks/mock-server";
import CredentialsProvider, {
  CredentialsProvidersContext,
} from "@/providers/agent-credentials/credentials-provider";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { useContext } from "react";
import { expect, test, vi } from "vitest";
import { NewAgentLibraryView } from "../components/NewAgentLibraryView/NewAgentLibraryView";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "library-agent" }),
  usePathname: () => "/library/agents/library-agent",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

// CredentialsProvider only loads credentials for a signed-in user.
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

const FIELD = "firecrawl_api_key_credentials";
const PICKER = "Select Firecrawl credential";
const SCHEDULE_ID = "schedule-1";
const SCHEDULE_NAME = "Morning scrape";
const SCHEDULE_CRON = "0 9 * * *";
// The workflow version the schedule runs
const SCHEDULE_VERSION = 1;

type Key = { id: string; provider: string; title: string };

// The platform's own Firecrawl key, as /integrations/credentials lists it.
const PLATFORM_KEY = {
  id: "firecrawl-default",
  provider: "firecrawl",
  type: "api_key",
  title: "Firecrawl API Key",
  is_system: true,
};
// The key the schedule runs with
const SCHEDULE_KEY = {
  id: "user-firecrawl-key",
  provider: "firecrawl",
  type: "api_key",
  title: "My Firecrawl key",
  is_system: false,
};
const NEW_KEY = {
  id: "new-firecrawl-key",
  provider: "firecrawl",
  type: "api_key",
  title: "New Firecrawl key",
  is_system: false,
};

// A second field, of a provider with no platform key
const TAVILY_FIELD = "tavily_api_key_credentials";
const TAVILY_PICKER = "Select Tavily credential";
const TAVILY_KEY = {
  id: "user-tavily-key",
  provider: "tavily",
  type: "api_key",
  title: "My Tavily key",
  is_system: false,
};
const OTHER_TAVILY_KEY = {
  id: "other-tavily-key",
  provider: "tavily",
  type: "api_key",
  title: "Other Tavily key",
  is_system: false,
};

function apiKeyFieldSchema(provider: string) {
  return {
    credentials_provider: [provider],
    credentials_types: ["api_key"],
    title: "Credentials",
    type: "object",
    properties: {
      id: { title: "Id", type: "string" },
      provider: { const: provider, type: "string" },
      type: { const: "api_key", type: "string" },
    },
    required: ["id", "provider", "type"],
  };
}

const INPUTS_SCHEMA = {
  type: "object",
  properties: { topic: { title: "Topic", type: "string" } },
  required: ["topic"],
};

// The schedule's version takes a Firecrawl key, and a Tavily one in the
// workflow that has both. A later version may take none.
function credentialsSchemaAt(version: number, withTavily = false) {
  if (version !== SCHEDULE_VERSION) {
    return { type: "object", properties: {}, required: [] };
  }
  const fields = withTavily ? [FIELD, TAVILY_FIELD] : [FIELD];
  return {
    type: "object",
    properties: Object.fromEntries(
      fields.map((field) => [
        field,
        apiKeyFieldSchema(field === FIELD ? "firecrawl" : "tavily"),
      ]),
    ),
    required: fields,
  };
}

// The workflow at a version, as GET /graphs/{id}?version= answers
function graphAt(version: number) {
  return {
    id: "graph-1",
    version,
    name: "Scrape agent",
    description: "",
    user_id: "user-1",
    created_at: "2026-11-01T10:00:00Z",
    nodes: [],
    links: [],
    sub_graphs: [],
    input_schema: INPUTS_SCHEMA,
    output_schema: { type: "object", properties: {} },
    credentials_input_schema: credentialsSchemaAt(version),
    has_external_trigger: false,
    has_human_in_the_loop: false,
    has_sensitive_action: false,
    trigger_setup_info: null,
  };
}

// What a schedule's input_credentials hold for a key
function usedBy(key: Key) {
  return {
    id: key.id,
    provider: key.provider,
    type: CredentialsMetaInputType.api_key,
    title: key.title,
  };
}

interface Setup {
  // The keys /integrations/credentials lists, read again on every request
  savedCredentials?: () => Array<Record<string, unknown>>;
  // The workflow's version in the library
  libraryVersion?: number;
  // The workflow also takes a Tavily key, which the schedule runs with
  withTavily?: boolean;
}

function setup({
  savedCredentials = () => [PLATFORM_KEY, SCHEDULE_KEY, NEW_KEY],
  libraryVersion = SCHEDULE_VERSION,
  withTavily = false,
}: Setup = {}) {
  const schedules: GraphExecutionJobInfo[] = [
    {
      id: SCHEDULE_ID,
      name: SCHEDULE_NAME,
      user_id: "user-1",
      graph_id: "graph-1",
      graph_version: SCHEDULE_VERSION,
      cron: SCHEDULE_CRON,
      timezone: "UTC",
      next_run_time: "2030-01-15T09:00:00Z",
      input_data: { topic: "news" },
      input_credentials: {
        [FIELD]: usedBy(SCHEDULE_KEY),
        ...(withTavily ? { [TAVILY_FIELD]: usedBy(TAVILY_KEY) } : {}),
      },
    },
  ];
  const patchBodies: ScheduleUpdateRequest[] = [];
  // The version each read of the workflow asked for
  const graphReads: Array<string | null> = [];

  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: "graph-1",
        graph_version: libraryVersion,
        name: "Scrape agent",
        can_access_graph: true,
        input_schema: INPUTS_SCHEMA,
        credentials_input_schema: credentialsSchemaAt(
          libraryVersion,
          withTavily,
        ),
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([
        { name: "firecrawl", description: "firecrawl provider" },
        { name: "tavily", description: "tavily provider" },
      ]),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json(["firecrawl"]),
    ),
    http.get("*/api/integrations/credentials", () =>
      HttpResponse.json(savedCredentials()),
    ),
    http.get("*/api/graphs/:graphId", ({ request }) => {
      const version = new URL(request.url).searchParams.get("version");
      graphReads.push(version);
      return HttpResponse.json(graphAt(Number(version ?? libraryVersion)));
    }),
    getGetV1ListGraphExecutionsMockHandler({
      executions: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 20,
      },
    }),
    getGetV2ListPresetsMockHandler({
      presets: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 100,
      },
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler(() => schedules),
    // Saves the edit the way the server does: a field left out keeps its
    // value, and sent keys replace the schedule's keys as a whole
    getPatchV1UpdateExecutionScheduleMockHandler(async ({ request }) => {
      const body = (await request.json()) as ScheduleUpdateRequest;
      patchBodies.push(body);
      const [stored] = schedules;
      schedules[0] = {
        ...stored,
        name: body.name ?? stored.name,
        cron: body.cron ?? stored.cron,
        input_credentials: body.credentials ?? stored.input_credentials,
      };
      return schedules[0];
    }),
  );

  render(
    <CredentialsProvider>
      <SavedKeysLoaded />
      <NuqsTestingAdapter
        hasMemory
        searchParams={`activeTab=scheduled&activeItem=${SCHEDULE_ID}`}
      >
        <NewAgentLibraryView />
      </NuqsTestingAdapter>
    </CredentialsProvider>,
  );

  return { patchBodies, graphReads };
}

// Shows once the user's saved keys, which the dialog checks, have loaded
function SavedKeysLoaded() {
  const providers = useContext(CredentialsProvidersContext);
  return providers ? <span>Saved keys loaded</span> : null;
}

// The schedule's "Your input" card, where the keys it runs with are listed
async function inputCard() {
  return (await screen.findByText("Your input")).parentElement as HTMLElement;
}

async function openEditSchedule() {
  expect(await screen.findByText("Saved keys loaded")).toBeDefined();
  const [editButton] = await screen.findAllByRole("button", {
    name: "Edit schedule",
  });
  await userEvent.click(editButton);
  return screen.findByRole("dialog", { name: "Edit Schedule" });
}

function pickerValue(picker: HTMLElement) {
  return (picker as HTMLSelectElement).value;
}

test("switching a schedule's key saves the new key with the schedule, which then shows it", async () => {
  const { patchBodies } = setup();
  expect(
    await within(await inputCard()).findByText(SCHEDULE_KEY.title),
  ).toBeDefined();

  const dialog = await openEditSchedule();
  const picker = await within(dialog).findByRole("combobox", { name: PICKER });
  expect(pickerValue(picker)).toBe(SCHEDULE_KEY.id);

  await userEvent.selectOptions(picker, NEW_KEY.id);
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: SCHEDULE_NAME,
    cron: SCHEDULE_CRON,
    credentials: { [FIELD]: usedBy(NEW_KEY) },
  });
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name: "Edit Schedule" })).toBeNull(),
  );
  const card = await inputCard();
  expect(await within(card).findByText(NEW_KEY.title)).toBeDefined();
  expect(within(card).queryByText(SCHEDULE_KEY.title)).toBeNull();
});

test("saving without touching the keys sends none", async () => {
  const { patchBodies } = setup();

  const dialog = await openEditSchedule();
  expect(
    pickerValue(await within(dialog).findByRole("combobox", { name: PICKER })),
  ).toBe(SCHEDULE_KEY.id);
  const name = within(dialog).getByLabelText("Name");
  await userEvent.clear(name);
  await userEvent.type(name, "Evening scrape");
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: "Evening scrape",
    cron: SCHEDULE_CRON,
  });
});

test("a deleted key shows as missing with nothing picked in its place, and saving another key fixes the schedule", async () => {
  // The schedule's key is gone; the user's only other key is the one a
  // picker would take by itself
  const { patchBodies } = setup({
    savedCredentials: () => [PLATFORM_KEY, NEW_KEY],
  });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(
      `A key this schedule uses was deleted: ${SCHEDULE_KEY.title}. Choose another key for it below.`,
    ),
  ).toBeDefined();
  // Shown outside the collapsed system credentials, on no key: neither the
  // platform's nor the user's only one
  const picker = await within(dialog).findByRole("combobox", { name: PICKER });
  expect(pickerValue(picker)).toBe("__none__");
  expect(
    within(dialog).queryByRole("button", { name: /^System credentials/ }),
  ).toBeNull();

  await userEvent.selectOptions(picker, NEW_KEY.id);
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: SCHEDULE_NAME,
    cron: SCHEDULE_CRON,
    credentials: { [FIELD]: usedBy(NEW_KEY) },
  });
  expect(
    await within(await inputCard()).findByText(NEW_KEY.title),
  ).toBeDefined();
});

test("renaming a schedule whose key was deleted leaves its keys alone", async () => {
  const { patchBodies } = setup({
    savedCredentials: () => [PLATFORM_KEY, NEW_KEY],
  });

  const dialog = await openEditSchedule();
  await within(dialog).findByRole("combobox", { name: PICKER });
  const name = within(dialog).getByLabelText("Name");
  await userEvent.clear(name);
  await userEvent.type(name, "Evening scrape");
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: "Evening scrape",
    cron: SCHEDULE_CRON,
  });
});

test("a key change saves only once every required deleted key has a replacement, and then sends all the keys", async () => {
  const { patchBodies } = setup({
    withTavily: true,
    savedCredentials: () => [
      PLATFORM_KEY,
      NEW_KEY,
      TAVILY_KEY,
      OTHER_TAVILY_KEY,
    ],
  });

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: TAVILY_PICKER }),
    OTHER_TAVILY_KEY.id,
  );
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  expect(
    await within(dialog).findByText(
      `Choose a key in place of ${SCHEDULE_KEY.title}.`,
    ),
  ).toBeDefined();
  expect(patchBodies).toHaveLength(0);

  await userEvent.selectOptions(
    within(dialog).getByRole("combobox", { name: PICKER }),
    NEW_KEY.id,
  );
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0].credentials).toEqual({
    [FIELD]: usedBy(NEW_KEY),
    [TAVILY_FIELD]: usedBy(OTHER_TAVILY_KEY),
  });
});

test("the dialog shows the key fields of the version the schedule runs, not the library's", async () => {
  // The library moved on to a version that takes no key
  const { patchBodies, graphReads } = setup({ libraryVersion: 2 });

  const dialog = await openEditSchedule();
  const picker = await within(dialog).findByRole("combobox", { name: PICKER });
  expect(pickerValue(picker)).toBe(SCHEDULE_KEY.id);
  expect(graphReads).toContain(String(SCHEDULE_VERSION));

  await userEvent.selectOptions(picker, NEW_KEY.id);
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0].credentials).toEqual({ [FIELD]: usedBy(NEW_KEY) });
});
