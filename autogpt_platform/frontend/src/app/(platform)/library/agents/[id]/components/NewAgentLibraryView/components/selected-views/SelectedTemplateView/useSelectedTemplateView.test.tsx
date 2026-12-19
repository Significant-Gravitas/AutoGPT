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

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

function renderTemplateView() {
  return renderHook(
    () =>
      useSelectedTemplateView({ templateId: "preset-1", graphId: "graph-1" }),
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
        graphId: "graph-1",
        agent: getGetV2GetLibraryAgentResponseMock({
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
          graphId: "graph-1",
          agent,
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
        graphId: "graph-1",
        agent,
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
          { input_default: { model_credentials: key } },
          { input_default: {} },
        ],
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
          graphId: "graph-1",
          agent,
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
}: {
  pinned?: boolean;
  pending?: Promise<void>;
  credentialsSchema?: LibraryAgent["credentials_input_schema"];
  storedOpenAI?: boolean;
} = {}) {
  const { agent, providers, saves, client, key, executions } =
    setupStepTemplate({
      withOpenAI: !!pending,
      storedOpenAI,
    });
  server.use(
    http.get("*/api/graphs/graph-1", async () => {
      if (pinned) return new HttpResponse(null, { status: 404 });
      await pending;
      const nodes = pending
        ? [{ input_default: { model_credentials: key } }]
        : [];
      return HttpResponse.json({ version: 1, nodes });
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

test("an unavailable pinned version keeps template edits and deletion available", async () => {
  const { saves } = renderStepTemplate({ pinned: true });
  expect(await screen.findByText("Task Credentials")).toBeDefined();
  expect(
    screen.getByText("Failed to load the template’s workflow version"),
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

test("starting with distinct step keys sends no shared override until the user picks one", async () => {
  const { render, key, executions } = setupStepTemplate({ withOpenAI: true });
  server.use(
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        nodes: [
          { input_default: { model_credentials: key } },
          {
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
  await waitFor(() => expect(executions).toEqual([{}]));
  act(() => result.current.setCredentialValue("llm", undefined));
  expect(result.current.canStart).toBe(false);
  act(() => result.current.setCredentialValue("llm", key));
  act(() => result.current.handleStartTask());
  await waitFor(() =>
    expect(executions).toEqual([{}, { credential_inputs: { llm: key } }]),
  );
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
  const provider = await screen.findByRole("combobox", { name: "Provider" });
  try {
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
