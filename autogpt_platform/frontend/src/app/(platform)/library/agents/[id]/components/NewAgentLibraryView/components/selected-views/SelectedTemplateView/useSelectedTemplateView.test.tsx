import { getGetV1GetSpecificGraphQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { server } from "@/mocks/mock-server";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { CredentialsInput } from "@/components/contextual/CredentialsInput/CredentialsInput";
import userEvent from "@testing-library/user-event";
import {
  act,
  render as renderField,
  screen,
  renderHook,
  waitFor,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { useSelectedTemplateView } from "./useSelectedTemplateView";
import { SelectedTemplateView } from "./SelectedTemplateView";
import { PRESET_CREDENTIALS_CHANGED } from "./useTemplateMutations";

vi.mock("../SelectedViewLayout", () => ({
  SelectedViewLayout: ({ children }: { children: ReactNode }) => children,
}));

// Keep the provider selector real. The nested key picker needs no accounts.
vi.mock("@/components/contextual/CredentialsInput/CredentialsInput", () => ({
  CredentialsInput: vi.fn(() => null),
}));

const { toastMock } = vi.hoisted(() => ({ toastMock: vi.fn() }));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: toastMock, toasts: [], dismiss: vi.fn() }),
  toast: toastMock,
  useToastOnFail: () => vi.fn(),
}));

vi.mock("@/lib/autogpt-server-api/context", () => ({
  useBackendAPI: () => ({}),
}));

beforeEach(() => {
  toastMock.mockClear();
  vi.mocked(CredentialsInput).mockReset();
});

const PRESET_PATH = "/api/proxy/api/library/presets/:presetId";

// A triggered preset whose webhook was detached (credential removal) is filed
// under Templates, so this view receives the nested trigger-config shape too.
const STORED_INPUTS = {
  topic: "weather",
  _node_input_mask_abc123: { repo: "owner/repo" },
};

// A personal library entry: its views read the graph and scope from it.
const AGENT = getGetV2GetLibraryAgentResponseMock({
  graph_id: "graph-1",
  organization_id: null,
  team_id: null,
});

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

function renderTemplateView() {
  return renderHook(
    () => useSelectedTemplateView({ templateId: "preset-1", agent: AGENT }),
    { wrapper },
  );
}

function respondWithPreset() {
  return http.get(PRESET_PATH, () =>
    HttpResponse.json({
      id: "preset-1",
      name: "Watcher",
      description: "",
      inputs: STORED_INPUTS,
      credentials: {},
    }),
  );
}

test("splits a detached trigger's config out of its graph inputs", async () => {
  server.use(respondWithPreset());
  const { result } = renderTemplateView();

  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  // Unsplit, the mask key sat in `inputs` with no schema to render it, so the
  // stored config disappeared from the page.
  expect(result.current.inputs).toEqual({ topic: "weather" });
  expect(result.current.triggerConfig).toEqual({ repo: "owner/repo" });
  expect(result.current.hasTriggerConfig).toBe(true);
});

test("re-nests an edited trigger config under its mask key on save", async () => {
  let patched: Record<string, any> | null = null;
  server.use(
    respondWithPreset(),
    http.patch(PRESET_PATH, async (info) => {
      patched = (await info.request.json()) as Record<string, any>;
      return HttpResponse.json({
        id: "preset-1",
        name: "Watcher",
        description: "",
        inputs: STORED_INPUTS,
        credentials: {},
      });
    }),
  );

  const { result } = renderTemplateView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  act(() => result.current.setTriggerConfigValue("repo", "owner/other"));
  act(() => result.current.setInputValue("topic", "sports"));
  act(() => result.current.handleSaveChanges());

  await waitFor(() => expect(patched).not.toBeNull());
  // Saving re-registers the webhook from the mask key, so a config edited here
  // has to go back under the same one.
  expect(patched!.inputs).toEqual({
    topic: "sports",
    _node_input_mask_abc123: { repo: "owner/other" },
  });
});

test("does not send inputs when only the name changed", async () => {
  let patched: Record<string, any> | null = null;
  server.use(
    respondWithPreset(),
    http.patch(PRESET_PATH, async (info) => {
      patched = (await info.request.json()) as Record<string, any>;
      return HttpResponse.json({
        id: "preset-1",
        name: "Renamed",
        description: "",
        inputs: STORED_INPUTS,
        credentials: {},
      });
    }),
  );

  const { result } = renderTemplateView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  act(() => result.current.setName("Renamed"));
  act(() => result.current.handleSaveChanges());

  await waitFor(() => expect(patched).not.toBeNull());
  // The split/merge must round-trip exactly, or an untouched preset would look
  // edited and needlessly re-register its webhook.
  expect(patched!.name).toBe("Renamed");
  expect(patched).not.toHaveProperty("inputs");
});

test("starts a task with the trigger config re-nested, not flattened", async () => {
  let executed: Record<string, any> | null = null;
  server.use(
    respondWithPreset(),
    http.post(`${PRESET_PATH}/execute`, async (info) => {
      executed = (await info.request.json()) as Record<string, any>;
      return HttpResponse.json({ id: "exec-1", status: "QUEUED" });
    }),
  );

  const { result } = renderTemplateView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  act(() => result.current.setInputValue("topic", "sports"));
  act(() => result.current.handleStartTask());

  await waitFor(() => expect(executed).not.toBeNull());
  expect(executed!.inputs).toEqual({
    topic: "sports",
    _node_input_mask_abc123: { repo: "owner/repo" },
  });
});

test("leaves a plain run-template preset untouched", async () => {
  server.use(
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        id: "preset-1",
        name: "Daily digest",
        description: "",
        inputs: { topic: "weather" },
        credentials: {},
      }),
    ),
  );

  const { result } = renderTemplateView();
  await waitFor(() => expect(result.current.name).toBe("Daily digest"));

  expect(result.current.inputs).toEqual({ topic: "weather" });
  expect(result.current.triggerConfig).toEqual({});
  expect(result.current.hasTriggerConfig).toBe(false);
});

test("a template requires a matching key after a provider switch", async () => {
  const calls: unknown[] = [];
  const key = { id: "stored", provider: "openai", type: "api_key" } as const;
  server.use(
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        id: "preset-1",
        name: "Watcher",
        graph_version: 2,
        inputs: {},
        credentials: { llm: key },
      }),
    ),
    http.post(`${PRESET_PATH}/execute`, async ({ request }) => {
      calls.push(await request.json());
      return HttpResponse.json({ id: "exec-1", status: "QUEUED" });
    }),
  );
  const { result } = renderHook(
    () =>
      useSelectedTemplateView({
        templateId: "preset-1",
        agent: getGetV2GetLibraryAgentResponseMock({
          graph_id: "graph-1",
          organization_id: null,
          team_id: null,
          graph_version: 2,
          credentials_input_schema: {
            required: ["llm"],
            properties: {
              llm: { credentials_provider: ["openai", "anthropic"] },
              optional: { credentials_provider: ["other"] },
            },
          },
        }),
      }),
    { wrapper },
  );
  await waitFor(() => expect(result.current.name).toBe("Watcher"));
  expect(result.current.canStart).toBe(true);
  act(() => result.current.setCredentialValue("llm", undefined));
  expect(result.current.canStart).toBe(false);
  act(() => result.current.handleStartTask());
  act(() =>
    result.current.setCredentialValue("llm", { ...key, provider: "other" }),
  );
  expect(result.current.canStart).toBe(false);
  const replacement = { ...key, id: "new", provider: "anthropic" };
  act(() => result.current.setCredentialValue("llm", replacement));
  expect(result.current.canStart).toBe(true);
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(calls).toEqual([{ credential_inputs: { llm: replacement } }]),
  );
});

test.each([
  { required: true, providers: ["openai", "anthropic"] },
  { required: false, providers: ["openai", "anthropic"] },
  { required: false, providers: ["openai"] },
])(
  "uses the preset's credential schema with required = $required and providers = $providers",
  async ({ required, providers }) => {
    const stored = {
      id: "stored",
      provider: "openai",
      type: "api_key",
    } as const;
    let credentials: Record<string, typeof stored> = { llm: stored };
    const schema = {
      required: required ? ["llm"] : [],
      properties: { llm: { credentials_provider: providers } },
    };
    const agent = getGetV2GetLibraryAgentResponseMock({
      graph_id: "graph-1",
      graph_version: 2,
      credentials_input_schema: {
        required: ["new"],
        properties: { new: { credentials_provider: ["other"] } },
      },
    });
    server.use(
      http.get(PRESET_PATH, () =>
        HttpResponse.json({
          id: "preset-1",
          name: "Pinned",
          graph_id: "graph-1",
          graph_version: 1,
          inputs: {},
          credentials,
        }),
      ),
      http.get("*/api/graphs/graph-1", ({ request }) =>
        new URL(request.url).searchParams.get("version") === "1"
          ? HttpResponse.json({ version: 1, credentials_input_schema: schema })
          : new HttpResponse(null, { status: 404 }),
      ),
      http.patch(PRESET_PATH, async ({ request }) => {
        const body = (await request.json()) as {
          credentials: typeof credentials;
        };
        credentials = body.credentials;
        return HttpResponse.json({
          id: "preset-1",
          name: "Saved",
          graph_id: "graph-1",
          graph_version: 1,
          inputs: {},
          credentials,
        });
      }),
    );
    const { result } = renderHook(
      () =>
        useSelectedTemplateView({
          templateId: "preset-1",
          agent: { ...agent, organization_id: null, team_id: null },
        }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.name).toBe("Pinned"));
    await waitFor(() =>
      expect(result.current.versionAgent?.credentials_input_schema).toEqual(
        schema,
      ),
    );
    expect(result.current.needsCredentialSave).toBe(false);
    expect(result.current.canStart).toBe(true);
    act(() => result.current.setCredentialValue("llm", undefined));
    expect(result.current.needsCredentialSave).toBe(!required);
    expect(result.current.canStart).toBe(false);
    act(() => result.current.handleSaveChanges());
    await waitFor(() => expect(result.current.name).toBe("Saved"));
    expect(credentials).toEqual({});
    expect(result.current.credentials).toStrictEqual({ llm: undefined });
    expect(result.current.needsCredentialSave).toBe(false);
    expect(result.current.canStart).toBe(!required);
  },
);

test("leaves a missing single-provider key to the existing server validation", async () => {
  const agent = getGetV2GetLibraryAgentResponseMock({
    graph_id: "graph-1",
    graph_version: 1,
    credentials_input_schema: {
      required: ["scrape"],
      properties: { scrape: { credentials_provider: ["firecrawl"] } },
    },
  });
  server.use(
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        id: "preset-1",
        name: "Removed",
        graph_id: "graph-1",
        graph_version: 1,
        inputs: {},
        credentials: {},
      }),
    ),
  );
  const { result } = renderHook(
    () =>
      useSelectedTemplateView({
        templateId: "preset-1",
        agent: { ...agent, organization_id: null, team_id: null },
      }),
    { wrapper },
  );
  await waitFor(() => expect(result.current.name).toBe("Removed"));
  expect(result.current.canStart).toBe(true);
});

function setupStepTemplate({ withOpenAI = false, storedOpenAI = false } = {}) {
  const executions: unknown[] = [];
  const saves: unknown[] = [];
  const key = {
    id: "step",
    type: "api_key",
    provider: "anthropic",
    title: "My key",
  } as const;
  const providers = {
    anthropic: { savedCredentials: [key] },
    openai: withOpenAI
      ? { savedCredentials: [{ ...key, provider: "openai", id: "personal" }] }
      : undefined,
  } as unknown as CredentialsProvidersContextType;
  const agent = getGetV2GetLibraryAgentResponseMock({
    graph_id: "graph-1",
    graph_version: 1,
    credentials_input_schema: {
      required: ["llm"],
      properties: {
        llm: {
          credentials_provider: ["openai", "anthropic"],
          credentials_types: ["api_key"],
        },
      },
    },
  });
  server.use(
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        id: "preset-1",
        name: "With step",
        graph_id: "graph-1",
        graph_version: 1,
        inputs: {},
        credentials: storedOpenAI
          ? { llm: { ...key, provider: "openai", id: "stored" } }
          : {},
      }),
    ),
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        nodes: [
          { id: "0", input_default: { model_credentials: key } },
          { id: "not-a-credential-step", input_default: {} },
        ],
        credentials_input_schema: stepSchema(true),
      }),
    ),
    http.post(`${PRESET_PATH}/execute`, async ({ request }) => {
      executions.push(await request.json());
      return HttpResponse.json({ id: "exec", status: "QUEUED" });
    }),
    http.patch(PRESET_PATH, async ({ request }) => {
      saves.push(await request.json());
      return HttpResponse.json({
        id: "preset-1",
        graph_id: "graph-1",
        graph_version: 1,
        inputs: { note: "hello" },
        credentials: {},
        name: "With step",
      });
    }),
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const render = () =>
    renderHook(
      () =>
        useSelectedTemplateView({
          templateId: "preset-1",
          agent: { ...agent, organization_id: null, team_id: null },
        }),
      {
        wrapper: ({ children }) => (
          <QueryClientProvider client={client}>
            <CredentialsProvidersContext.Provider value={providers}>
              {children}
            </CredentialsProvidersContext.Provider>
          </QueryClientProvider>
        ),
      },
    );
  return { render, executions, saves, key, client, agent, providers };
}

function renderStepTemplate({
  pinned,
  pending,
  credentialsSchema,
  storedOpenAI,
  removedOpenAI,
}: {
  pinned?: boolean;
  pending?: Promise<void>;
  credentialsSchema?: LibraryAgent["credentials_input_schema"];
  storedOpenAI?: boolean;
  removedOpenAI?: boolean;
} = {}) {
  const { agent, providers, saves, client, key, executions } =
    setupStepTemplate({
      withOpenAI: !!pending,
      storedOpenAI,
    });
  if (removedOpenAI) {
    Object.assign(providers, {
      openai: {
        provider: "openai",
        providerName: "OpenAI",
        savedCredentials: [],
      },
    });
  }
  server.use(
    http.get("*/api/graphs/graph-1", async () => {
      await pending;
      if (pinned) return new HttpResponse(null, { status: 404 });
      const nodes = pending
        ? [{ id: "0", input_default: { model_credentials: key } }]
        : [];
      return HttpResponse.json({
        version: 1,
        nodes,
        credentials_input_schema: stepSchema(true),
      });
    }),
  );
  renderField(
    <QueryClientProvider client={client}>
      <CredentialsProvidersContext.Provider value={providers}>
        <TooltipProvider>
          <SelectedTemplateView
            agent={{
              ...agent,
              graph_version: pinned ? 2 : 1,
              credentials_input_schema:
                credentialsSchema ?? agent.credentials_input_schema,
              input_schema: { properties: {} },
              trigger_setup_info: null,
            }}
            templateId="preset-1"
          />
        </TooltipProvider>
      </CredentialsProvidersContext.Provider>
    </QueryClientProvider>,
  );
  return { saves, client, key, executions };
}

test("only the credentials section waits for a pinned workflow version", async () => {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  renderStepTemplate({ pinned: true, pending });
  try {
    const name = await screen.findByDisplayValue("With step");
    await userEvent.type(name, " edited");
    expect(
      screen
        .getByRole("button", { name: "Start task from template" })
        .hasAttribute("disabled"),
    ).toBe(true);
    expect(screen.getByText("Loading task credentials…")).toBeDefined();
  } finally {
    release();
  }
  await screen.findByText("Failed to load the template’s workflow version");
  expect(screen.getByDisplayValue("With step edited")).toBeDefined();
});

test("an unavailable pinned version keeps template edits and deletion available", async () => {
  const { saves } = renderStepTemplate({ pinned: true });
  expect(await screen.findByText("Task Credentials")).toBeDefined();
  expect(
    await screen.findByText("Failed to load the template’s workflow version"),
  ).toBeDefined();
  const name = await screen.findByDisplayValue("With step");
  await userEvent.type(name, " edited");
  expect(
    screen
      .getByRole("button", { name: "Delete template" })
      .hasAttribute("disabled"),
  ).toBe(false);
  expect(
    screen
      .getByRole("button", { name: "Start task from template" })
      .hasAttribute("disabled"),
  ).toBe(true);
  await userEvent.click(screen.getByRole("button", { name: "Save changes" }));
  await waitFor(() =>
    expect(saves).toEqual([
      expect.objectContaining({ name: "With step edited" }),
    ]),
  );
});

test("an empty template field starts on a provider with a personal key", async () => {
  renderStepTemplate();
  const provider = await screen.findByRole("combobox", { name: "Provider" });
  await waitFor(() => expect(provider.textContent).toBe("Anthropic"));
});

const modelField = {
  credentials_provider: ["openai", "ollama"],
  credentials_types: ["api_key"],
  title: "Research",
};

test("switching an empty field to a provider with one key selects it for the run", async () => {
  const actual = await vi.importActual<
    typeof import("@/components/contextual/CredentialsInput/CredentialsInput")
  >("@/components/contextual/CredentialsInput/CredentialsInput");
  vi.mocked(CredentialsInput).mockImplementation(actual.CredentialsInput);
  const { executions, key } = renderStepTemplate();
  const provider = await screen.findByRole("combobox", { name: "Provider" });
  const start = screen.getByRole("button", {
    name: "Start task from template",
  });
  await waitFor(() => expect(start.hasAttribute("disabled")).toBe(false));
  await userEvent.click(provider);
  await userEvent.click(
    await screen.findByRole("option", { name: /^openai$/i }),
  );
  expect(start.hasAttribute("disabled")).toBe(true);
  await userEvent.click(provider);
  await userEvent.click(
    await screen.findByRole("option", { name: "Anthropic" }),
  );
  await waitFor(() => expect(start.hasAttribute("disabled")).toBe(false));
  await userEvent.click(start);
  await waitFor(() =>
    expect(executions).toEqual([{ credential_inputs: { llm: key } }]),
  );
});

test("a removed single-provider key still reaches server validation", async () => {
  const actual = await vi.importActual<
    typeof import("@/components/contextual/CredentialsInput/CredentialsInput")
  >("@/components/contextual/CredentialsInput/CredentialsInput");
  vi.mocked(CredentialsInput).mockImplementation(actual.CredentialsInput);
  renderStepTemplate({
    storedOpenAI: true,
    removedOpenAI: true,
    credentialsSchema: {
      required: ["llm"],
      properties: { llm: { ...modelField, credentials_provider: ["openai"] } },
    },
  });
  server.use(
    http.post(`${PRESET_PATH}/execute`, () =>
      HttpResponse.json({ detail: "Credential unavailable" }, { status: 400 }),
    ),
  );
  // The picker asks for a replacement instead of showing the deleted key as
  // still in use, while Start still sends it for the server to refuse.
  await screen.findByText(
    "My key was removed. Choose a connection to keep this workflow running.",
  );
  const start = screen.getByRole("button", {
    name: "Start task from template",
  });
  expect(start.hasAttribute("disabled")).toBe(false);
  await userEvent.click(start);
  await waitFor(() =>
    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Failed to start task",
        description: "Credential unavailable",
      }),
    ),
  );
});

test("deliberately clearing the same required key still blocks Start", async () => {
  renderStepTemplate({
    storedOpenAI: true,
    credentialsSchema: {
      required: ["llm"],
      properties: { llm: { ...modelField, credentials_provider: ["openai"] } },
    },
  });
  const start = await screen.findByRole("button", {
    name: "Start task from template",
  });
  const picker = () => vi.mocked(CredentialsInput).mock.calls.at(-1)![0];
  await waitFor(() => expect(picker().selectedCredentials?.id).toBe("stored"));
  act(() => picker().onSelectCredentials(undefined));
  expect(start.hasAttribute("disabled")).toBe(true);
});

test("clearing a stored key prevents the fallback provider from picking its only key", async () => {
  renderStepTemplate({
    storedOpenAI: true,
    credentialsSchema: {
      required: [],
      properties: {
        llm: { ...modelField, credentials_provider: ["openai", "anthropic"] },
      },
    },
  });
  const provider = await screen.findByRole("combobox", { name: "Provider" });
  const picker = () => vi.mocked(CredentialsInput).mock.calls.at(-1)![0];
  await waitFor(() => expect(picker().selectedCredentials?.id).toBe("stored"));
  act(() => picker().onSelectCredentials(undefined));
  await waitFor(() => expect(provider.textContent).toBe("Anthropic"));
  expect(picker().selectedCredentials).toBeUndefined();
  expect(picker().autoSelect).toBe(false);
});

test("offers distinct choices for Codex and OpenAI", async () => {
  renderStepTemplate({
    credentialsSchema: {
      required: [],
      properties: {
        model: { ...modelField, credentials_provider: ["codex", "openai"] },
      },
    },
  });
  await userEvent.click(
    await screen.findByRole("combobox", { name: "Provider" }),
  );
  expect(
    await screen.findByRole("option", { name: "OpenAI Codex" }),
  ).toBeDefined();
  expect(screen.getByRole("option", { name: "OpenAI" })).toBeDefined();
});

test("marks optional and required template keys separately", async () => {
  renderStepTemplate({
    credentialsSchema: {
      required: ["research"],
      properties: {
        research: modelField,
        summary: { ...modelField, title: "Summary" },
      },
    },
  });
  expect(await screen.findByText("(optional)")).toBeDefined();
  expect(screen.getByText("required")).toBeDefined();
});

test("distinguishes provider selectors even when the fields have the same title", async () => {
  renderStepTemplate({
    credentialsSchema: {
      required: [],
      properties: { first: modelField, second: modelField },
    },
  });
  expect(
    await screen.findByRole("combobox", { name: "Provider 1 of 2 (Research)" }),
  ).toBeDefined();
  expect(
    screen.getByRole("combobox", { name: "Provider 2 of 2 (Research)" }),
  ).toBeDefined();
});

test("waits for the step's provider before offering a personal fallback", async () => {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  renderStepTemplate({ pending });
  try {
    const picker = await screen.findByRole("combobox", { name: "Provider" });
    expect(picker.textContent).toBe("Choose a provider");
  } finally {
    release();
  }
  await waitFor(() =>
    expect(screen.getByRole("combobox", { name: "Provider" }).textContent).toBe(
      "Anthropic",
    ),
  );
});

function stepSchema(...required: boolean[]) {
  return {
    properties: {
      llm: {
        credential_bindings: required.map((needed, i) => ({
          node_id: String(i),
          field_name: "model_credentials",
          required: needed,
        })),
      },
    },
  };
}

test("two saved keys cannot cover a third required step without a key", async () => {
  const { render, key, client } = setupStepTemplate({ withOpenAI: true });
  server.use(
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        credentials_input_schema: stepSchema(true, true, true),
        nodes: [
          { id: "0", input_default: { model_credentials: key } },
          {
            id: "1",
            input_default: {
              model_credentials: { ...key, provider: "openai", id: "personal" },
            },
          },
          { id: "2", input_default: { unrelated_credentials: key } },
        ],
      }),
    ),
  );
  const { result } = render();
  await waitFor(() => expect(result.current.name).toBe("With step"));
  await waitFor(() =>
    expect(result.current.isLoadingNodeCredentials).toBe(false),
  );
  expect(result.current.usesStepKeys.has("llm")).toBe(false);
  expect(result.current.canStart).toBe(false);
  act(() => result.current.handleStartTask());
  expect(client.getMutationCache().getAll()).toHaveLength(0);
  act(() => result.current.setCredentialValue("llm", key));
  expect(result.current.canStart).toBe(true);
});

test("a key on one step never fills an optional step in a sub-workflow", async () => {
  const { render, key, executions } = setupStepTemplate();
  server.use(
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        credentials_input_schema: stepSchema(true, false),
        nodes: [{ id: "0", input_default: { model_credentials: key } }],
        sub_graphs: [{ nodes: [{ id: "1", input_default: {} }] }],
      }),
    ),
  );
  const { result } = render();
  await waitFor(() => expect(result.current.canStart).toBe(true));
  expect(result.current.usesStepKeys.has("llm")).toBe(true);
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([{ step_credential_fields: ["llm"] }]),
  );
});

test("an expert pause keeps the chosen key and allows saving after a 409", async () => {
  const { render, key, saves } = setupStepTemplate({ storedOpenAI: true });
  const message = "The expert has reached its weekly budget.";
  server.use(
    http.post(`${PRESET_PATH}/execute`, () =>
      HttpResponse.json({ detail: message }, { status: 409 }),
    ),
  );
  const { result } = render();
  await waitFor(() =>
    expect(result.current.credentials.llm?.id).toBe("stored"),
  );
  act(() => result.current.setCredentialValue("llm", key));
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({ description: message, variant: "destructive" }),
    ),
  );
  await waitFor(() => expect(result.current.isStarting).toBe(false));
  expect(result.current.credentialsOutdated).toBe(false);
  expect(result.current.credentials.llm).toEqual(key);
  expect(result.current.canStart).toBe(true);
  act(() => result.current.handleSaveChanges());
  await waitFor(() =>
    expect(saves).toEqual([
      expect.objectContaining({ credentials: { llm: key } }),
    ]),
  );
});

test("reloading keys keeps local edits without reverting remote edits on Save", async () => {
  const { render, key, client, saves } = setupStepTemplate();
  const preset = {
    id: "preset-1",
    name: "Before",
    description: "Initial",
    graph_id: "graph-1",
    graph_version: 1,
    inputs: { ...STORED_INPUTS, removed: 1 },
    credentials: {},
  };
  server.use(http.get(PRESET_PATH, () => HttpResponse.json(preset)));
  const { result } = render();
  await waitFor(() => expect(result.current.name).toBe("Before"));
  act(() => {
    result.current.setDescription("Local description");
    result.current.setInputValue("note", "keep this");
    result.current.setTriggerConfigValue("repo", "local/repo");
  });
  const inputs = {
    topic: "updates",
    _node_input_mask_abc123: { repo: "owner/repo", branch: "main" },
  };
  server.use(
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        ...preset,
        name: "Updated elsewhere",
        inputs,
        credentials: { llm: key },
      }),
    ),
  );
  await act(async () => {
    await client.refetchQueries();
  });
  await waitFor(() => expect(result.current.credentialsOutdated).toBe(true));
  act(() => result.current.reloadCredentials());
  expect(result.current.name).toBe("Updated elsewhere");
  act(() => result.current.handleSaveChanges());
  await waitFor(() =>
    expect(saves).toEqual([
      {
        description: "Local description",
        credentials: { llm: key },
        inputs: {
          topic: "updates",
          note: "keep this",
          _node_input_mask_abc123: { repo: "local/repo", branch: "main" },
        },
      },
    ]),
  );
});

test.each(["refetch", "409", "409 with failed refresh"])(
  "a newly stored key cannot silently override separate step keys after %s",
  async (refresh) => {
    const { render, key, client } = setupStepTemplate({
      withOpenAI: true,
    });
    server.use(
      http.get("*/api/graphs/graph-1", () =>
        HttpResponse.json({
          version: 1,
          credentials_input_schema: stepSchema(true, true),
          nodes: [
            { id: "0", input_default: { model_credentials: key } },
            {
              id: "1",
              input_default: {
                model_credentials: {
                  ...key,
                  provider: "openai",
                  id: "personal",
                },
              },
            },
          ],
        }),
      ),
    );
    const { result } = render();
    await waitFor(() =>
      expect(result.current.usesStepKeys.has("llm")).toBe(true),
    );
    let release!: () => void;
    const pending = new Promise<void>((resolve) => {
      release = resolve;
    });
    let failRefresh = refresh === "409 with failed refresh";
    server.use(
      http.get(PRESET_PATH, async () => {
        if (refresh !== "refetch") await pending;
        if (failRefresh) return new HttpResponse(null, { status: 503 });
        return HttpResponse.json({
          id: "preset-1",
          name: "With step",
          graph_id: "graph-1",
          graph_version: 1,
          inputs: {},
          credentials: { llm: key },
        });
      }),
    );
    act(() => result.current.setInputValue("note", "keep this"));
    if (refresh !== "refetch") {
      server.use(
        http.post(`${PRESET_PATH}/execute`, () =>
          HttpResponse.json(
            {
              detail: {
                code: PRESET_CREDENTIALS_CHANGED,
                message: "Template credentials changed",
              },
            },
            { status: 409 },
          ),
        ),
      );
      act(() => result.current.handleStartTask());
      try {
        await waitFor(() => expect(client.isFetching()).toBeGreaterThan(0));
        act(() => result.current.handleSaveChanges());
        expect(client.getMutationCache().getAll()).toHaveLength(1);
        expect(result.current.canStart).toBe(false);
      } finally {
        release();
      }
      if (failRefresh) {
        await waitFor(() => expect(result.current.refreshFailed).toBe(true));
        expect(result.current.error).toBeUndefined();
        expect(result.current.canStart).toBe(false);
        act(() => result.current.handleSaveChanges());
        act(() => result.current.handleStartTask());
        expect(client.getMutationCache().getAll()).toHaveLength(1);
        failRefresh = false;
        act(() => result.current.reloadCredentials());
      }
    } else {
      await act(async () => {
        await client.refetchQueries();
      });
    }
    await waitFor(() =>
      expect(result.current.template?.credentials.llm).toEqual(key),
    );
    expect(result.current.canStart).toBe(false);
    act(() => result.current.handleStartTask());
    expect(result.current.inputs.note).toBe("keep this");
    act(() => result.current.handleSaveChanges());
    expect(client.getMutationCache().getAll()).toHaveLength(
      refresh === "refetch" ? 0 : 1,
    );
    act(() => result.current.reloadCredentials());
    expect(result.current.inputs.note).toBe("keep this");
    expect(result.current.credentials.llm).toEqual(key);
    expect(result.current.canStart).toBe(true);
  },
);

test("starting after a saved optional clear names the field as left to the step keys", async () => {
  const { render, agent, executions, saves } = setupStepTemplate({
    storedOpenAI: true,
  });
  agent.credentials_input_schema = {
    ...agent.credentials_input_schema,
    required: [],
  };
  const { result } = render();
  await waitFor(() =>
    expect(result.current.credentials.llm?.id).toBe("stored"),
  );
  act(() => result.current.setCredentialValue("llm", undefined));
  expect(result.current.canStart).toBe(false);
  server.use(
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        id: "preset-1",
        graph_id: "graph-1",
        graph_version: 1,
        inputs: { note: "hello" },
        credentials: {},
        name: "With step",
      }),
    ),
  );
  act(() => result.current.handleSaveChanges());
  await waitFor(() =>
    expect(saves).toEqual([expect.objectContaining({ credentials: {} })]),
  );
  await waitFor(() => expect(result.current.canStart).toBe(true));
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([
      expect.objectContaining({ step_credential_fields: ["llm"] }),
    ]),
  );
});

test("a single provider with distinct step accounts keeps both assignments", async () => {
  const { agent, render, key, providers, executions } = setupStepTemplate();
  const other = { ...key, id: "second" };
  const field = {
    ...stepSchema(true, true).properties.llm,
    credentials_provider: ["anthropic"],
    credentials_types: ["api_key"],
  };
  agent.credentials_input_schema = {
    required: ["llm"],
    properties: { llm: field },
  };
  Object.assign(providers, { anthropic: { savedCredentials: [key, other] } });
  server.use(
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        credentials_input_schema: agent.credentials_input_schema,
        nodes: [key, other].map((credential, id) => ({
          id: String(id),
          input_default: { model_credentials: credential },
        })),
      }),
    ),
  );
  const { result } = render();
  await waitFor(() => expect(result.current.name).toBe("With step"));
  await waitFor(() =>
    expect(result.current.isLoadingNodeCredentials).toBe(false),
  );
  expect(result.current.usesStepKeys.has("llm")).toBe(true);
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([{ step_credential_fields: ["llm"] }]),
  );
});

test("starting with distinct step keys sends no shared override until the user picks one", async () => {
  const { render, key, executions } = setupStepTemplate({ withOpenAI: true });
  server.use(
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        credentials_input_schema: stepSchema(true, true),
        nodes: [
          { id: "0", input_default: { model_credentials: key } },
          {
            id: "1",
            input_default: {
              model_credentials: { ...key, provider: "openai", id: "personal" },
            },
          },
        ],
      }),
    ),
  );
  const { result } = render();
  await waitFor(() => expect(result.current.name).toBe("With step"));
  await waitFor(() =>
    expect(result.current.isLoadingNodeCredentials).toBe(false),
  );
  expect(result.current.canStart).toBe(true);
  expect(result.current.fallbackProviderFor("llm")).toBeUndefined();
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([{ step_credential_fields: ["llm"] }]),
  );
  act(() => result.current.setCredentialValue("llm", undefined));
  expect(result.current.canStart).toBe(false);
  act(() => result.current.setCredentialValue("llm", key));
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([
      { step_credential_fields: ["llm"] },
      { credential_inputs: { llm: key } },
    ]),
  );
  expect(result.current.restorableStepKeys.has("llm")).toBe(true);
  act(() => result.current.restoreStepKeys("llm"));
  expect(result.current.usesStepKeys.has("llm")).toBe(true);
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions[2]).toEqual({ step_credential_fields: ["llm"] }),
  );
});

test("a manual provider choice still allows retrying a failed step lookup", async () => {
  const { render } = setupStepTemplate();
  server.use(
    http.get(
      "*/api/graphs/graph-1",
      () => new HttpResponse(null, { status: 404 }),
      { once: true },
    ),
  );
  const { result } = render();
  await waitFor(() =>
    expect(result.current.hasNodeCredentialsError).toBe(true),
  );
  act(() => result.current.setCredentialValue("llm", { provider: "openai" }));
  expect(result.current.hasNodeCredentialsError).toBe(true);
  act(() => result.current.retryNodeCredentials());
  await waitFor(() =>
    expect(result.current.hasNodeCredentialsError).toBe(false),
  );
  expect(result.current.fallbackProviderFor("llm")).toBe("openai");
  expect(result.current.credentials.llm).toBeUndefined();
  expect(result.current.canStart).toBe(false);
});

test("a late save cannot undo a provider change in the same template", async () => {
  const { render, key } = setupStepTemplate({ storedOpenAI: true });
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  server.use(
    http.patch(PRESET_PATH, async () => {
      await pending;
      return HttpResponse.json({
        id: "preset-1",
        graph_id: "graph-1",
        graph_version: 1,
        name: "Saved",
        inputs: {},
        credentials: { llm: { ...key, provider: "openai", id: "stored" } },
      });
    }),
  );
  const { result } = render();
  await waitFor(() =>
    expect(result.current.credentials.llm?.id).toBe("stored"),
  );
  act(() => result.current.setName("Saved"));
  act(() => result.current.handleSaveChanges());
  try {
    await waitFor(() => expect(result.current.isSaving).toBe(true));
    act(() => result.current.setCredentialValue("llm", undefined));
  } finally {
    release();
  }
  await waitFor(() => expect(result.current.isSaving).toBe(false));
  expect(result.current.credentials).toStrictEqual({ llm: undefined });
  expect(result.current.canStart).toBe(false);
});

test("saving a provider choice without a key keeps the choice local", async () => {
  const { render, saves } = setupStepTemplate({ storedOpenAI: true });
  const { result } = render();
  await waitFor(() =>
    expect(result.current.credentials.llm?.id).toBe("stored"),
  );
  act(() =>
    result.current.setCredentialValue("llm", { provider: "anthropic" }),
  );
  act(() => result.current.handleSaveChanges());
  await waitFor(() =>
    expect(saves).toEqual([expect.objectContaining({ credentials: {} })]),
  );
  await waitFor(() => expect(result.current.isSaving).toBe(false));
  expect(result.current.fallbackProviderFor("llm")).toBe("anthropic");
  expect(result.current.clearedFields.has("llm")).toBe(false);
  expect(result.current.canStart).toBe(false);
});

test("a step key covers the run but stays out of preset saves", async () => {
  const { render, executions, saves, key } = setupStepTemplate();
  const { result } = render();
  await waitFor(() => expect(result.current.name).toBe("With step"));
  await waitFor(() => expect(result.current.canStart).toBe(true));
  expect(result.current.credentials.llm).toEqual(key);
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([{ credential_inputs: { llm: key } }]),
  );
  act(() => result.current.setInputValue("note", "hello"));
  act(() => result.current.handleSaveChanges());
  await waitFor(() =>
    expect(saves).toEqual([expect.objectContaining({ credentials: {} })]),
  );
  await waitFor(() => expect(result.current.isSaving).toBe(false));
  act(() => result.current.setCredentialValue("llm", undefined));
  expect(result.current.credentials.llm).toBeUndefined();
  expect(result.current.canStart).toBe(false);
});

test("a failed step lookup can be retried and an empty response is not an error", async () => {
  const { render } = setupStepTemplate();
  server.use(
    http.get(
      "*/api/graphs/graph-1",
      () => new HttpResponse(null, { status: 404 }),
    ),
  );
  const { result } = render();
  await waitFor(() =>
    expect(result.current.hasNodeCredentialsError).toBe(true),
  );
  server.use(
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({ version: 1, nodes: [] }),
    ),
  );
  act(() => result.current.retryNodeCredentials());
  await waitFor(() =>
    expect(result.current.hasNodeCredentialsError).toBe(false),
  );
  expect(result.current.canStart).toBe(false);
});

test("a late step key cannot replace a provider chosen while loading", async () => {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  const { client, key } = renderStepTemplate({ pending });
  const graphKey = getGetV1GetSpecificGraphQueryKey("graph-1", { version: 1 });
  try {
    const provider = await screen.findByRole("combobox", { name: "Provider" });
    expect(provider.textContent).toBe("Choose a provider");
    await userEvent.click(provider);
    await userEvent.click(
      await screen.findByRole("option", { name: /^openai$/i }),
    );
  } finally {
    release();
  }
  await waitFor(() =>
    expect(client.getQueryData(graphKey)).toMatchObject({
      data: { nodes: [{ input_default: { model_credentials: key } }] },
    }),
  );
  // Re-render the view with the late result in the query cache.
  await userEvent.type(screen.getByDisplayValue("With step"), "!");
  const picker = vi.mocked(CredentialsInput).mock.calls.at(-1)![0];
  expect(picker.schema.credentials_provider).toEqual(["openai"]);
  expect(picker.selectedCredentials).toBeUndefined();
  expect(picker.autoSelect).toBe(true);
  expect(
    screen
      .getByRole("button", { name: "Start task from template" })
      .hasAttribute("disabled"),
  ).toBe(true);
});
