import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import { getGetV1ListGraphExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphQueryKey } from "@/app/api/__generated__/endpoints/schedules/schedules";
import {
  getGetV1ListExecutionSchedulesForAGraphMockHandler,
  getPatchV1UpdateExecutionScheduleMockHandler,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { CredentialsMetaInputType } from "@/app/api/__generated__/models/credentialsMetaInputType";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { ScheduleUpdateRequest } from "@/app/api/__generated__/models/scheduleUpdateRequest";
import { server } from "@/mocks/mock-server";
import CredentialsProvider, {
  CredentialsActionsContext,
  CredentialsProvidersContext,
} from "@/providers/agent-credentials/credentials-provider";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { useContext, useEffect } from "react";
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

const SCHEDULE_ID = "schedule-1";
const SCHEDULE_NAME = "Morning scrape";
const SCHEDULE_CRON = "0 9 * * *";
// The workflow version the schedule runs
const SCHEDULE_VERSION = 1;
const RENAMED = "Evening scrape";
const PENDING_NOTICE =
  "Some fields below show a different key from the one this schedule runs with:";

type Key = { id: string; provider: string; title: string };

function savedKey(
  id: string,
  provider: string,
  title: string,
  isSystem = false,
) {
  return { id, provider, type: "api_key", title, is_system: isSystem };
}

// The platform's own Firecrawl key, as /integrations/credentials lists it.
const PLATFORM_KEY = savedKey(
  "firecrawl-default",
  "firecrawl",
  "Firecrawl API Key",
  true,
);
// The key the schedule runs with
const SCHEDULE_KEY = savedKey(
  "user-firecrawl-key",
  "firecrawl",
  "My Firecrawl key",
);
const NEW_KEY = savedKey("new-firecrawl-key", "firecrawl", "New Firecrawl key");
const TAVILY_KEY = savedKey("user-tavily-key", "tavily", "My Tavily key");
const OTHER_TAVILY_KEY = savedKey(
  "other-tavily-key",
  "tavily",
  "Other Tavily key",
);
const EXA_PLATFORM_KEY = savedKey("exa-default", "exa", "Exa API Key", true);
const MY_EXA_KEY = savedKey("user-exa-key", "exa", "My Exa key");

interface Field {
  name: string;
  provider: string;
  required?: boolean;
  // Its steps keep what they create in the vendor's account (#17381)
  refusesPlatformKeys?: boolean;
}

const FIRECRAWL: Field = {
  name: "firecrawl_api_key_credentials",
  provider: "firecrawl",
};
const TAVILY: Field = {
  name: "tavily_api_key_credentials",
  provider: "tavily",
};
const EXA: Field = {
  name: "exa_api_key_credentials",
  provider: "exa",
  refusesPlatformKeys: true,
};

function picker(provider: string) {
  return `Select ${provider} credential`;
}

function fieldSchema(field: Field) {
  return {
    credentials_provider: [field.provider],
    credentials_types: ["api_key"],
    ...(field.refusesPlatformKeys
      ? { refuses_platform_credentials: true }
      : {}),
    title: "Credentials",
    type: "object",
    properties: {
      id: { title: "Id", type: "string" },
      provider: { const: field.provider, type: "string" },
      type: { const: "api_key", type: "string" },
    },
    required: ["id", "provider", "type"],
  };
}

function credentialsSchema(fields: Field[]) {
  return {
    type: "object",
    properties: Object.fromEntries(
      fields.map((field) => [field.name, fieldSchema(field)]),
    ),
    required: fields
      .filter(({ required }) => required !== false)
      .map(({ name }) => name),
  };
}

const NO_FIELDS = { type: "object", properties: {}, required: [] };

const INPUTS_SCHEMA = {
  type: "object",
  properties: { topic: { title: "Topic", type: "string" } },
  required: ["topic"],
};

// The workflow at a version, as GET /graphs/{id}?version= answers
function graphAt(version: number, fields: Field[]) {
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
    credentials_input_schema:
      version === SCHEDULE_VERSION ? credentialsSchema(fields) : NO_FIELDS,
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
  // The keys /integrations/credentials lists, by how many times it was read,
  // or how it fails, once it answers
  savedCredentials?: (
    read: number,
  ) =>
    | Array<Record<string, unknown>>
    | Response
    | Promise<Array<Record<string, unknown>> | Response>;
  // The key fields of the version the schedule runs
  fields?: Field[];
  // The keys the schedule runs with, by field
  scheduleKeys?: Record<string, Key>;
  // The providers the platform has a key of its own for
  systemProviders?: string[];
  // The workflow's version in the library; a later one takes no key
  libraryVersion?: number;
  // How the server answers a read of a version the library isn't on, as the
  // one the schedule runs
  answerVersionRead?: () => Response;
  // The expert the schedule runs for
  expertId?: string;
  // What the server waits on before it answers a read of the workflow's runs
  answerRunsRead?: () => Promise<void> | void;
}

function setup({
  savedCredentials = () => [PLATFORM_KEY, SCHEDULE_KEY, NEW_KEY],
  fields = [FIRECRAWL],
  scheduleKeys = { [FIRECRAWL.name]: SCHEDULE_KEY },
  systemProviders = ["firecrawl"],
  libraryVersion = SCHEDULE_VERSION,
  answerVersionRead = () =>
    HttpResponse.json(graphAt(SCHEDULE_VERSION, fields)),
  expertId,
  answerRunsRead,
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
      expert_id: expertId ?? null,
      input_credentials: Object.fromEntries(
        Object.entries(scheduleKeys).map(([field, key]) => [
          field,
          usedBy(key),
        ]),
      ),
    },
  ];
  const patchBodies: ScheduleUpdateRequest[] = [];
  // The version each read of the workflow asked for
  const graphReads: Array<string | null> = [];
  let credentialReads = 0;
  let scheduleReads = 0;
  // The provider's reload, for a test to read the user's keys again
  let reloadSavedKeys: (() => void) | undefined;
  const providers = [...new Set(fields.map(({ provider }) => provider))];

  server.use(
    // Next runs read in UTC
    getGetV1GetUserTimezoneMockHandler({ timezone: "UTC" }),
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: "graph-1",
        graph_version: libraryVersion,
        name: "Scrape agent",
        can_access_graph: true,
        input_schema: INPUTS_SCHEMA,
        credentials_input_schema:
          libraryVersion === SCHEDULE_VERSION
            ? credentialsSchema(fields)
            : NO_FIELDS,
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    http.get("*/api/internal/integrations/providers", () =>
      HttpResponse.json(
        providers.map((name) => ({ name, description: `${name} provider` })),
      ),
    ),
    http.get("*/api/internal/integrations/providers/system", () =>
      HttpResponse.json(systemProviders),
    ),
    http.get("*/api/internal/integrations/credentials", async () => {
      const answer = await savedCredentials(++credentialReads);
      return answer instanceof Response ? answer : HttpResponse.json(answer);
    }),
    http.get("*/api/internal/graphs/:graphId", ({ request }) => {
      const version = new URL(request.url).searchParams.get("version");
      graphReads.push(version);
      return version === null || version === String(libraryVersion)
        ? HttpResponse.json(graphAt(libraryVersion, fields))
        : answerVersionRead();
    }),
    getGetV1ListGraphExecutionsMockHandler(async () => {
      await answerRunsRead?.();
      return {
        executions: [],
        pagination: {
          total_items: 0,
          total_pages: 0,
          current_page: 1,
          page_size: 20,
        },
      };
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
    getGetV1ListExecutionSchedulesForAGraphMockHandler(() => {
      scheduleReads += 1;
      return schedules;
    }),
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

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <CredentialsProvider>
      <SavedKeysLoaded
        onReload={(reload) => {
          reloadSavedKeys = reload;
        }}
      />
      <NuqsTestingAdapter
        hasMemory
        searchParams={`activeTab=scheduled&activeItem=${SCHEDULE_ID}`}
      >
        <NewAgentLibraryView />
      </NuqsTestingAdapter>
    </CredentialsProvider>,
    { queryClient },
  );

  return {
    patchBodies,
    graphReads,
    schedules,
    queryClient,
    credentialReads: () => credentialReads,
    scheduleReads: () => scheduleReads,
    // Reads the user's keys again, as the page does after a change elsewhere
    reloadSavedKeys: () => act(() => reloadSavedKeys?.()),
  };
}

// Shows once the user's saved keys, which the dialog checks, have loaded, and
// hands the test the provider's reload
function SavedKeysLoaded({
  onReload,
}: {
  onReload: (reload: (() => void) | undefined) => void;
}) {
  const providers = useContext(CredentialsProvidersContext);
  const actions = useContext(CredentialsActionsContext);
  useEffect(() => {
    onReload(actions?.reload);
  }, [actions, onReload]);
  return providers ? <span>Saved keys loaded</span> : null;
}

// The schedule's "Your input" card, where the keys it runs with are listed
async function inputCard() {
  return (await screen.findByText("Your input")).parentElement as HTMLElement;
}

async function openEditSchedule({ afterSavedKeys = true } = {}) {
  if (afterSavedKeys) {
    expect(await screen.findByText("Saved keys loaded")).toBeDefined();
  }
  const [editButton] = await screen.findAllByRole("button", {
    name: "Edit schedule",
  });
  await userEvent.click(editButton);
  return screen.findByRole("dialog", { name: "Edit Schedule" });
}

function pickerValue(element: HTMLElement) {
  return (element as HTMLSelectElement).value;
}

async function rename(dialog: HTMLElement) {
  const name = within(dialog).getByLabelText("Name");
  await userEvent.clear(name);
  await userEvent.type(name, RENAMED);
}

async function save(dialog: HTMLElement) {
  await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));
}

function pickerIn(dialog: HTMLElement, provider: string) {
  return within(dialog).getByRole("combobox", { name: picker(provider) });
}

// The schedule's keys change elsewhere, as in another tab, and the page reads
// the schedule again, as it does when its window regains focus
async function changeKeysElsewhere(
  { schedules, queryClient }: ReturnType<typeof setup>,
  keys: Record<string, Key>,
) {
  schedules[0] = {
    ...schedules[0],
    input_credentials: Object.fromEntries(
      Object.entries(keys).map(([field, key]) => [field, usedBy(key)]),
    ),
  };
  await act(() =>
    queryClient.invalidateQueries({
      queryKey: getGetV1ListExecutionSchedulesForAGraphQueryKey("graph-1"),
    }),
  );
}

test("switching a schedule's key saves the new key with the schedule, which then shows it", async () => {
  const { patchBodies } = setup();
  expect(
    await within(await inputCard()).findByText(SCHEDULE_KEY.title),
  ).toBeDefined();

  const dialog = await openEditSchedule();
  const firecrawl = await within(dialog).findByRole("combobox", {
    name: picker("Firecrawl"),
  });
  expect(pickerValue(firecrawl)).toBe(SCHEDULE_KEY.id);

  await userEvent.selectOptions(firecrawl, NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: SCHEDULE_NAME,
    cron: SCHEDULE_CRON,
    credentials: { [FIRECRAWL.name]: usedBy(NEW_KEY) },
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
    pickerValue(
      await within(dialog).findByRole("combobox", {
        name: picker("Firecrawl"),
      }),
    ),
  ).toBe(SCHEDULE_KEY.id);
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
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
      `A key this schedule uses was deleted: ${SCHEDULE_KEY.title}. Choose another key for Firecrawl credentials below.`,
    ),
  ).toBeDefined();
  // Shown outside the collapsed system credentials, on no key: neither the
  // platform's nor the user's only one, and no picker moved it by itself
  const firecrawl = await within(dialog).findByRole("combobox", {
    name: picker("Firecrawl"),
  });
  await waitFor(() => expect(pickerValue(firecrawl)).toBe("__none__"));
  expect(within(dialog).queryByText(PENDING_NOTICE)).toBeNull();
  expect(
    within(dialog).queryByRole("button", { name: /^System credentials/ }),
  ).toBeNull();

  await userEvent.selectOptions(firecrawl, NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: SCHEDULE_NAME,
    cron: SCHEDULE_CRON,
    credentials: { [FIRECRAWL.name]: usedBy(NEW_KEY) },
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
  await within(dialog).findByRole("combobox", { name: picker("Firecrawl") });
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("a key that the page didn't list but the server still has isn't taken for deleted", async () => {
  // The schedule's key was saved after the page loaded its list
  const { patchBodies, credentialReads } = setup({
    savedCredentials: (read) =>
      read === 1
        ? [PLATFORM_KEY, NEW_KEY]
        : [PLATFORM_KEY, SCHEDULE_KEY, NEW_KEY],
  });

  const dialog = await openEditSchedule();
  const firecrawl = await within(dialog).findByRole("combobox", {
    name: picker("Firecrawl"),
  });
  expect(pickerValue(firecrawl)).toBe(SCHEDULE_KEY.id);
  expect(within(dialog).queryByText(/was deleted/)).toBeNull();
  expect(within(dialog).queryByText(PENDING_NOTICE)).toBeNull();

  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
  // The page's read and the dialog's: the key that read found joined the
  // page's list without another read
  expect(credentialReads()).toBe(2);
});

test("a key change goes out with an optional field's deleted key left off", async () => {
  const { patchBodies } = setup({
    fields: [{ ...FIRECRAWL, required: false }, TAVILY],
    scheduleKeys: { [FIRECRAWL.name]: SCHEDULE_KEY, [TAVILY.name]: TAVILY_KEY },
    savedCredentials: () => [
      PLATFORM_KEY,
      NEW_KEY,
      TAVILY_KEY,
      OTHER_TAVILY_KEY,
    ],
  });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(/^A key this schedule uses was deleted/),
  ).toBeDefined();
  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", {
        name: picker("Firecrawl"),
      }),
    ),
  ).toBe("__none__");
  await userEvent.selectOptions(
    within(dialog).getByRole("combobox", { name: picker("Tavily") }),
    OTHER_TAVILY_KEY.id,
  );
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: SCHEDULE_NAME,
    cron: SCHEDULE_CRON,
    credentials: { [TAVILY.name]: usedBy(OTHER_TAVILY_KEY) },
  });
});

test("a key change waits for a key on every required field, a deleted one's included, then sends all the keys", async () => {
  const { patchBodies } = setup({
    fields: [FIRECRAWL, TAVILY],
    scheduleKeys: { [FIRECRAWL.name]: SCHEDULE_KEY, [TAVILY.name]: TAVILY_KEY },
    savedCredentials: () => [
      PLATFORM_KEY,
      NEW_KEY,
      TAVILY_KEY,
      OTHER_TAVILY_KEY,
    ],
  });

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: picker("Tavily") }),
    OTHER_TAVILY_KEY.id,
  );
  await save(dialog);

  const alerts = await within(dialog).findAllByRole("alert");
  expect(alerts.map(({ textContent }) => textContent)).toContain(
    "Choose a key for Firecrawl credentials.",
  );
  expect(patchBodies).toHaveLength(0);

  await userEvent.selectOptions(
    within(dialog).getByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(OTHER_TAVILY_KEY),
  });
});

test("a key change waits for a key on a required field the schedule never had one for", async () => {
  const { patchBodies } = setup({
    fields: [FIRECRAWL, TAVILY],
    scheduleKeys: { [FIRECRAWL.name]: SCHEDULE_KEY },
    savedCredentials: () => [
      PLATFORM_KEY,
      SCHEDULE_KEY,
      NEW_KEY,
      TAVILY_KEY,
      OTHER_TAVILY_KEY,
    ],
  });

  const dialog = await openEditSchedule();
  const tavily = await within(dialog).findByRole("combobox", {
    name: picker("Tavily"),
  });
  expect(pickerValue(tavily)).toBe("__none__");
  await userEvent.selectOptions(
    within(dialog).getByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  await save(dialog);

  expect(
    await within(dialog).findByText("Choose a key for Tavily credentials."),
  ).toBeDefined();
  expect(patchBodies).toHaveLength(0);

  await userEvent.selectOptions(tavily, TAVILY_KEY.id);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(TAVILY_KEY),
  });
});

test("renaming a schedule on the platform's key, for steps that refuse it, sends no keys", async () => {
  // The picker moves such a field to the user's only key by itself (#17381)
  const { patchBodies } = setup({
    fields: [EXA],
    scheduleKeys: { [EXA.name]: EXA_PLATFORM_KEY },
    systemProviders: ["exa"],
    savedCredentials: () => [EXA_PLATFORM_KEY, MY_EXA_KEY],
  });

  const dialog = await openEditSchedule();
  expect(await within(dialog).findByText(PENDING_NOTICE)).toBeDefined();
  expect(
    within(dialog).getByText(
      "Exa credentials: My Exa key instead of the platform's key",
    ),
  ).toBeDefined();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("the key a picker moved to by itself is saved once the user takes it", async () => {
  const { patchBodies } = setup({
    fields: [EXA],
    scheduleKeys: { [EXA.name]: EXA_PLATFORM_KEY },
    systemProviders: ["exa"],
    savedCredentials: () => [EXA_PLATFORM_KEY, MY_EXA_KEY],
  });

  const dialog = await openEditSchedule();
  await userEvent.click(
    await within(dialog).findByRole("button", { name: "Use the keys shown" }),
  );
  expect(within(dialog).queryByText(PENDING_NOTICE)).toBeNull();
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({
    name: SCHEDULE_NAME,
    cron: SCHEDULE_CRON,
    credentials: { [EXA.name]: usedBy(MY_EXA_KEY) },
  });
});

test("renaming a schedule on a platform key the user's list doesn't have sends no keys", async () => {
  // The platform has no Firecrawl key now, so its picker lets go of it
  const { patchBodies } = setup({
    scheduleKeys: { [FIRECRAWL.name]: PLATFORM_KEY },
    systemProviders: [],
    savedCredentials: () => [SCHEDULE_KEY, NEW_KEY],
  });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(
      "Firecrawl credentials: no key instead of the platform's key",
    ),
  ).toBeDefined();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("the dialog shows the key fields of the version the schedule runs, not the library's", async () => {
  // The library moved on to a version that takes no key
  const { patchBodies, graphReads } = setup({ libraryVersion: 2 });

  const dialog = await openEditSchedule();
  const firecrawl = await within(dialog).findByRole("combobox", {
    name: picker("Firecrawl"),
  });
  expect(pickerValue(firecrawl)).toBe(SCHEDULE_KEY.id);
  expect(graphReads).toContain(String(SCHEDULE_VERSION));

  await userEvent.selectOptions(firecrawl, NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
  });
});

test("when the schedule's version can't be read, the dialog says so and a rename keeps the keys", async () => {
  const { patchBodies } = setup({
    libraryVersion: 2,
    answerVersionRead: () =>
      HttpResponse.json({ detail: "Not found" }, { status: 404 }),
  });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(
      "Couldn't load this schedule's keys. Saving keeps them as they are.",
    ),
  ).toBeDefined();
  expect(
    within(dialog).getByRole("button", { name: "Try again" }),
  ).toBeDefined();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("a key deleted while the dialog is open goes by its own name, not as the platform's key", async () => {
  // Deleted elsewhere: the page's next read of the user's keys lacks it
  const { patchBodies, reloadSavedKeys } = setup({
    fields: [TAVILY],
    scheduleKeys: { [TAVILY.name]: TAVILY_KEY },
    systemProviders: [],
    savedCredentials: (read) =>
      read === 1 ? [TAVILY_KEY, OTHER_TAVILY_KEY] : [OTHER_TAVILY_KEY],
  });

  const dialog = await openEditSchedule();
  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", { name: picker("Tavily") }),
    ),
  ).toBe(TAVILY_KEY.id);

  reloadSavedKeys();

  expect(
    await within(dialog).findByText(
      `Tavily credentials: no key instead of ${TAVILY_KEY.title}`,
    ),
  ).toBeDefined();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("when the user's saved keys can't be read, the dialog says so and a rename still saves", async () => {
  const { patchBodies } = setup({
    savedCredentials: () =>
      HttpResponse.json({ detail: "Unavailable" }, { status: 500 }),
  });

  const dialog = await openEditSchedule({ afterSavedKeys: false });
  expect(
    await within(dialog).findByText(
      "Couldn't load your saved keys. Saving keeps this schedule's keys as they are.",
    ),
  ).toBeDefined();
  expect(
    within(dialog).queryByRole("status", { name: "Loading keys" }),
  ).toBeNull();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("Try again reads the user's saved keys again, and the schedule's key shows", async () => {
  setup({
    savedCredentials: (read) =>
      read === 1
        ? HttpResponse.json({ detail: "Unavailable" }, { status: 500 })
        : [PLATFORM_KEY, SCHEDULE_KEY, NEW_KEY],
  });

  const dialog = await openEditSchedule({ afterSavedKeys: false });
  await userEvent.click(
    await within(dialog).findByRole("button", { name: "Try again" }),
  );

  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", {
        name: picker("Firecrawl"),
      }),
    ),
  ).toBe(SCHEDULE_KEY.id);
  expect(
    within(dialog).queryByText(/^Couldn't load your saved keys/),
  ).toBeNull();
});

test("reopening the dialog starts its keys again from the schedule", async () => {
  const { patchBodies } = setup();

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name: "Edit Schedule" })).toBeNull(),
  );

  const reopened = await openEditSchedule();
  expect(
    pickerValue(
      await within(reopened).findByRole("combobox", {
        name: picker("Firecrawl"),
      }),
    ),
  ).toBe(SCHEDULE_KEY.id);
  await rename(reopened);
  await save(reopened);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("a schedule that runs for an expert keeps its keys: the dialog says why and offers none", async () => {
  const { patchBodies } = setup({ expertId: "expert-1" });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(
      "This schedule runs for an expert, so it can only use keys you've given that expert. Its keys can't be changed here.",
    ),
  ).toBeDefined();
  expect(
    within(dialog).queryByRole("combobox", { name: picker("Firecrawl") }),
  ).toBeNull();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("when the dialog can't read the user's keys again, it changes none, and a rename keeps them all", async () => {
  // The page's list lacks the schedule's Firecrawl key, which the server may
  // still hold, and reading the keys again fails
  const { patchBodies } = setup({
    fields: [{ ...FIRECRAWL, required: false }, TAVILY],
    scheduleKeys: { [FIRECRAWL.name]: SCHEDULE_KEY, [TAVILY.name]: TAVILY_KEY },
    savedCredentials: (read) =>
      read === 1
        ? [PLATFORM_KEY, NEW_KEY, TAVILY_KEY, OTHER_TAVILY_KEY]
        : HttpResponse.json({ detail: "Unavailable" }, { status: 500 }),
  });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(
      "Couldn't load your saved keys. Saving keeps this schedule's keys as they are.",
    ),
  ).toBeDefined();
  // Another key can't change either, so no save can send a map without the
  // key the page didn't list
  expect(
    within(dialog).queryByRole("combobox", { name: picker("Tavily") }),
  ).toBeNull();
  expect(within(dialog).queryByText(/was deleted/)).toBeNull();
  await rename(dialog);
  await save(dialog);

  await waitFor(() => expect(patchBodies).toHaveLength(1));
  expect(patchBodies[0]).toEqual({ name: RENAMED, cron: SCHEDULE_CRON });
});

test("Try again reads the user's keys again after the dialog's own read failed", async () => {
  setup({
    savedCredentials: (read) => {
      if (read === 1) return [PLATFORM_KEY, NEW_KEY];
      if (read === 2) {
        return HttpResponse.json({ detail: "Unavailable" }, { status: 500 });
      }
      return [PLATFORM_KEY, SCHEDULE_KEY, NEW_KEY];
    },
  });

  const dialog = await openEditSchedule();
  await userEvent.click(
    await within(dialog).findByRole("button", { name: "Try again" }),
  );

  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", {
        name: picker("Firecrawl"),
      }),
    ),
  ).toBe(SCHEDULE_KEY.id);
  expect(within(dialog).queryByText(/was deleted/)).toBeNull();
});

test("a key change waits while a picker's own change on another field is pending", async () => {
  // The picker moves the Exa field off the platform's key by itself (#17381)
  const { patchBodies } = setup({
    fields: [EXA, FIRECRAWL],
    scheduleKeys: {
      [EXA.name]: EXA_PLATFORM_KEY,
      [FIRECRAWL.name]: SCHEDULE_KEY,
    },
    systemProviders: ["exa", "firecrawl"],
    savedCredentials: () => [
      EXA_PLATFORM_KEY,
      MY_EXA_KEY,
      PLATFORM_KEY,
      SCHEDULE_KEY,
      NEW_KEY,
    ],
  });

  const dialog = await openEditSchedule();
  expect(
    await within(dialog).findByText(
      "Exa credentials: My Exa key instead of the platform's key",
    ),
  ).toBeDefined();
  await userEvent.selectOptions(
    within(dialog).getByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  await save(dialog);

  const alerts = await within(dialog).findAllByRole("alert");
  expect(alerts.map(({ textContent }) => textContent)).toContain(
    "To save a key change, use the keys shown above or pick other keys.",
  );
  expect(patchBodies).toHaveLength(0);
});

test("a schedules refetch that leaves the keys as they were doesn't check them again", async () => {
  // The dialog's read of the user's keys waits until the test lets it answer
  let answerRead: () => void = () => {};
  const readHeld = new Promise<void>((resolve) => {
    answerRead = resolve;
  });
  const { schedules, queryClient, credentialReads, scheduleReads } = setup({
    savedCredentials: async (read) => {
      if (read === 1) return [PLATFORM_KEY, NEW_KEY];
      await readHeld;
      return [PLATFORM_KEY, SCHEDULE_KEY, NEW_KEY];
    },
  });

  try {
    const dialog = await openEditSchedule();
    await waitFor(() => expect(credentialReads()).toBe(2));

    // The schedule's next run moves while the keys are checked
    const readsBefore = scheduleReads();
    schedules[0] = { ...schedules[0], next_run_time: "2030-01-16T09:00:00Z" };
    await act(() =>
      queryClient.invalidateQueries({
        queryKey: getGetV1ListExecutionSchedulesForAGraphQueryKey("graph-1"),
      }),
    );
    expect(scheduleReads()).toBeGreaterThan(readsBefore);
    // The refetched schedule reaches the page, and the dialog, before the
    // read answers
    expect(
      (await screen.findAllByText(/January 16, 2030/)).length,
    ).toBeGreaterThan(0);
    answerRead();

    expect(
      pickerValue(
        await within(dialog).findByRole("combobox", {
          name: picker("Firecrawl"),
        }),
      ),
    ).toBe(SCHEDULE_KEY.id);
    // Counted once the dialog is done: a check that ran again later, as on a
    // save's own refetch, would read the keys a third time
    await rename(dialog);
    await save(dialog);
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "Edit Schedule" }),
      ).toBeNull(),
    );
    expect(credentialReads()).toBe(2);
  } finally {
    answerRead();
  }
});

// The keys the page lists, and a Tavily key another tab saves after the page
// read them
const LISTED_KEYS = [
  PLATFORM_KEY,
  SCHEDULE_KEY,
  NEW_KEY,
  TAVILY_KEY,
  OTHER_TAVILY_KEY,
];
const LATE_TAVILY_KEY = savedKey(
  "late-tavily-key",
  "tavily",
  "Late Tavily key",
);
const KEYS_SAVED_SINCE = [...LISTED_KEYS, LATE_TAVILY_KEY];
// The schedule's keys once another tab moves its Tavily key, to a key the page
// lists or to the one it saved
const MOVED_TAVILY = {
  [FIRECRAWL.name]: SCHEDULE_KEY,
  [TAVILY.name]: OTHER_TAVILY_KEY,
};
const MOVED_TO_LATE_KEY = {
  [FIRECRAWL.name]: SCHEDULE_KEY,
  [TAVILY.name]: LATE_TAVILY_KEY,
};
const KEYS_MOVED_ERROR =
  "This schedule's keys just changed. Check them above, then save again.";

// A schedule on a Firecrawl key and a Tavily key
function setupOnTwoKeys(overrides: Setup = {}) {
  return setup({
    fields: [FIRECRAWL, TAVILY],
    scheduleKeys: { [FIRECRAWL.name]: SCHEDULE_KEY, [TAVILY.name]: TAVILY_KEY },
    savedCredentials: () => LISTED_KEYS,
    ...overrides,
  });
}

test("a key the schedule moved to elsewhere is the one a key change sends, not the one the dialog opened on", async () => {
  const page = setupOnTwoKeys();

  const dialog = await openEditSchedule();
  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", { name: picker("Tavily") }),
    ),
  ).toBe(TAVILY_KEY.id);
  await changeKeysElsewhere(page, MOVED_TAVILY);

  await waitFor(() =>
    expect(pickerValue(pickerIn(dialog, "Tavily"))).toBe(OTHER_TAVILY_KEY.id),
  );
  await userEvent.selectOptions(pickerIn(dialog, "Firecrawl"), NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(page.patchBodies).toHaveLength(1));
  expect(page.patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(OTHER_TAVILY_KEY),
  });
});

test("the user's pick stays when the schedule's keys move elsewhere, the picked field's included", async () => {
  const page = setupOnTwoKeys();

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  await changeKeysElsewhere(page, {
    [FIRECRAWL.name]: PLATFORM_KEY,
    [TAVILY.name]: OTHER_TAVILY_KEY,
  });

  await waitFor(() =>
    expect(pickerValue(pickerIn(dialog, "Tavily"))).toBe(OTHER_TAVILY_KEY.id),
  );
  expect(pickerValue(pickerIn(dialog, "Firecrawl"))).toBe(NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(page.patchBodies).toHaveLength(1));
  expect(page.patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(OTHER_TAVILY_KEY),
  });
});

test("a schedules refetch that leaves the keys as they were keeps the user's pick", async () => {
  const page = setupOnTwoKeys();

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  // The schedule's next run moves; its keys don't
  page.schedules[0] = {
    ...page.schedules[0],
    next_run_time: "2030-01-16T09:00:00Z",
  };
  await act(() =>
    page.queryClient.invalidateQueries({
      queryKey: getGetV1ListExecutionSchedulesForAGraphQueryKey("graph-1"),
    }),
  );
  expect(
    (await screen.findAllByText(/January 16, 2030/)).length,
  ).toBeGreaterThan(0);

  expect(pickerValue(pickerIn(dialog, "Firecrawl"))).toBe(NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(page.patchBodies).toHaveLength(1));
  expect(page.patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(TAVILY_KEY),
  });
});

test("the dialog's own save, read back while the dialog closes, leaves its fields as they were", async () => {
  // The save reads the runs again before the dialog closes, and that read
  // waits until the test lets it answer
  let holdsRuns = false;
  let answerRuns: () => void = () => {};
  const runsHeld = new Promise<void>((resolve) => {
    answerRuns = resolve;
  });
  const page = setupOnTwoKeys({
    answerRunsRead: () => (holdsRuns ? runsHeld : undefined),
  });

  try {
    const dialog = await openEditSchedule();
    const firecrawl = await within(dialog).findByRole("combobox", {
      name: picker("Firecrawl"),
    });
    await userEvent.selectOptions(firecrawl, NEW_KEY.id);
    holdsRuns = true;
    await save(dialog);

    // The saved schedule comes back while the dialog waits on the runs
    await waitFor(() => expect(page.patchBodies).toHaveLength(1));
    expect(
      await within(await inputCard()).findByText(NEW_KEY.title),
    ).toBeDefined();
    // The dialog's follow-up of that refetch is queued before a second one
    // starts, so once the second has rendered, the first is followed up
    page.schedules[0] = {
      ...page.schedules[0],
      next_run_time: "2030-01-16T09:00:00Z",
    };
    await act(() =>
      page.queryClient.invalidateQueries({
        queryKey: getGetV1ListExecutionSchedulesForAGraphQueryKey("graph-1"),
      }),
    );
    expect(
      (await screen.findAllByText(/January 16, 2030/)).length,
    ).toBeGreaterThan(0);

    expect(screen.getByRole("dialog", { name: "Edit Schedule" })).toBe(dialog);
    // The same field as before, never swapped for a loading state
    expect(pickerIn(dialog, "Firecrawl")).toBe(firecrawl);
    expect(pickerValue(firecrawl)).toBe(NEW_KEY.id);
    expect(pickerValue(pickerIn(dialog, "Tavily"))).toBe(TAVILY_KEY.id);
    expect(within(dialog).queryByText(PENDING_NOTICE)).toBeNull();
    expect(within(dialog).queryByRole("alert")).toBeNull();
  } finally {
    answerRuns();
  }
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name: "Edit Schedule" })).toBeNull(),
  );
});

test("a key the schedule moved to elsewhere that the page doesn't list is read and shown, not called deleted", async () => {
  // Another tab saved the key after the page read the user's keys
  const page = setupOnTwoKeys({
    savedCredentials: (read) => (read === 1 ? LISTED_KEYS : KEYS_SAVED_SINCE),
  });

  const dialog = await openEditSchedule();
  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", { name: picker("Tavily") }),
    ),
  ).toBe(TAVILY_KEY.id);
  expect(page.credentialReads()).toBe(1);
  await changeKeysElsewhere(page, MOVED_TO_LATE_KEY);

  await waitFor(() =>
    expect(pickerValue(pickerIn(dialog, "Tavily"))).toBe(LATE_TAVILY_KEY.id),
  );
  expect(page.credentialReads()).toBe(2);
  expect(within(dialog).queryByText(/was deleted/)).toBeNull();
  expect(within(dialog).queryByText(PENDING_NOTICE)).toBeNull();
  await userEvent.selectOptions(pickerIn(dialog, "Firecrawl"), NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(page.patchBodies).toHaveLength(1));
  expect(page.patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(LATE_TAVILY_KEY),
  });
});

test("a key change saved while the dialog checks the schedule's new keys waits for them, then goes with them", async () => {
  // Another tab saved the key after the page read the user's keys, and the
  // dialog's read waits until the test lets it answer
  let answerRead: () => void = () => {};
  const readHeld = new Promise<void>((resolve) => {
    answerRead = resolve;
  });
  const page = setupOnTwoKeys({
    savedCredentials: async (read) => {
      if (read === 1) return LISTED_KEYS;
      await readHeld;
      return KEYS_SAVED_SINCE;
    },
  });

  try {
    const dialog = await openEditSchedule();
    await within(dialog).findByRole("combobox", { name: picker("Tavily") });
    await changeKeysElsewhere(page, MOVED_TO_LATE_KEY);
    await waitFor(() => expect(page.credentialReads()).toBe(2));

    // The user picks and saves while the dialog's read is out
    await userEvent.selectOptions(pickerIn(dialog, "Firecrawl"), NEW_KEY.id);
    await save(dialog);
    expect(await within(dialog).findByText(KEYS_MOVED_ERROR)).toBeDefined();
    expect(page.patchBodies).toHaveLength(0);

    answerRead();
    await waitFor(() =>
      expect(pickerValue(pickerIn(dialog, "Tavily"))).toBe(LATE_TAVILY_KEY.id),
    );
    expect(pickerValue(pickerIn(dialog, "Firecrawl"))).toBe(NEW_KEY.id);
    await save(dialog);

    await waitFor(() => expect(page.patchBodies).toHaveLength(1));
    expect(page.patchBodies[0].credentials).toEqual({
      [FIRECRAWL.name]: usedBy(NEW_KEY),
      [TAVILY.name]: usedBy(LATE_TAVILY_KEY),
    });
  } finally {
    answerRead();
  }
});

test("when the dialog can't read the keys a schedule moved to, a key change waits for Try again, which keeps it", async () => {
  const page = setupOnTwoKeys({
    savedCredentials: (read) => {
      if (read === 1) return LISTED_KEYS;
      if (read === 2) {
        return HttpResponse.json({ detail: "Unavailable" }, { status: 500 });
      }
      return KEYS_SAVED_SINCE;
    },
  });

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  await changeKeysElsewhere(page, MOVED_TO_LATE_KEY);
  expect(
    await within(dialog).findByText(
      "Couldn't load your saved keys, so your key change can't be saved yet.",
    ),
  ).toBeDefined();
  await save(dialog);
  expect(
    await within(dialog).findByText(
      "Try again above to save your key change, or cancel to leave the keys as they are.",
    ),
  ).toBeDefined();
  expect(page.patchBodies).toHaveLength(0);

  await userEvent.click(
    within(dialog).getByRole("button", { name: "Try again" }),
  );
  await waitFor(() =>
    expect(pickerValue(pickerIn(dialog, "Tavily"))).toBe(LATE_TAVILY_KEY.id),
  );
  expect(pickerValue(pickerIn(dialog, "Firecrawl"))).toBe(NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(page.patchBodies).toHaveLength(1));
  expect(page.patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(LATE_TAVILY_KEY),
  });
});

test("two deleted keys that share a title count as two, and the notice names the fields to fix", async () => {
  // Both keys were deleted elsewhere; neither read of the user's keys has them
  setupOnTwoKeys({
    scheduleKeys: {
      [FIRECRAWL.name]: savedKey("personal-firecrawl", "firecrawl", "Personal"),
      [TAVILY.name]: savedKey("personal-tavily", "tavily", "Personal"),
    },
  });

  const dialog = await openEditSchedule();

  expect(
    await within(dialog).findByText(
      "Keys this schedule uses were deleted: Personal. Choose other keys for Firecrawl credentials and Tavily credentials below.",
    ),
  ).toBeDefined();
});

test("a key change waits while the version the schedule moved to can't be read, and goes once its fields show", async () => {
  // Another tab moves the schedule to another version of the workflow, which
  // can't be read until the test says
  let canReadVersion = false;
  const page = setupOnTwoKeys({
    answerVersionRead: () =>
      canReadVersion
        ? HttpResponse.json(graphAt(SCHEDULE_VERSION, [FIRECRAWL, TAVILY]))
        : HttpResponse.json({ detail: "Not found" }, { status: 404 }),
  });

  const dialog = await openEditSchedule();
  await userEvent.selectOptions(
    await within(dialog).findByRole("combobox", { name: picker("Firecrawl") }),
    NEW_KEY.id,
  );
  page.schedules[0] = { ...page.schedules[0], graph_version: 3 };
  await act(() =>
    page.queryClient.invalidateQueries({
      queryKey: getGetV1ListExecutionSchedulesForAGraphQueryKey("graph-1"),
    }),
  );

  expect(
    await within(dialog).findByText(
      "Couldn't load this schedule's keys, so your key change can't be saved yet.",
    ),
  ).toBeDefined();
  await save(dialog);
  expect(
    await within(dialog).findByText(
      "Your key change can't be saved until this schedule's keys load. Save again once they show, or cancel to leave the keys as they are.",
    ),
  ).toBeDefined();
  expect(page.patchBodies).toHaveLength(0);

  canReadVersion = true;
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Try again" }),
  );
  expect(
    pickerValue(
      await within(dialog).findByRole("combobox", {
        name: picker("Firecrawl"),
      }),
    ),
  ).toBe(NEW_KEY.id);
  await save(dialog);

  await waitFor(() => expect(page.patchBodies).toHaveLength(1));
  expect(page.patchBodies[0].credentials).toEqual({
    [FIRECRAWL.name]: usedBy(NEW_KEY),
    [TAVILY.name]: usedBy(TAVILY_KEY),
  });
});
