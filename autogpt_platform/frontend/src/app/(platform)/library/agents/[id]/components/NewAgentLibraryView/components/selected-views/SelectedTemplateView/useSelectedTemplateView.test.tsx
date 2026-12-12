import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { server } from "@/mocks/mock-server";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { useSelectedTemplateView } from "./useSelectedTemplateView";

const { toastMock } = vi.hoisted(() => ({ toastMock: vi.fn() }));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: toastMock, toasts: [], dismiss: vi.fn() }),
  toast: toastMock,
  useToastOnFail: () => vi.fn(),
}));

beforeEach(() => toastMock.mockClear());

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

test.each([true, false])(
  "uses the preset's credential schema with required = %s",
  async (required) => {
    const stored = {
      id: "stored",
      provider: "openai",
      type: "api_key",
    } as const;
    const schema = {
      required: required ? ["llm"] : [],
      properties: { llm: { credentials_provider: ["openai", "anthropic"] } },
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
          credentials: { llm: stored },
        }),
      ),
      http.get("*/api/graphs/graph-1", ({ request }) =>
        new URL(request.url).searchParams.get("version") === "1"
          ? HttpResponse.json({ version: 1, credentials_input_schema: schema })
          : new HttpResponse(null, { status: 404 }),
      ),
      http.patch(PRESET_PATH, () =>
        HttpResponse.json({
          id: "preset-1",
          name: "Saved",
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
    await waitFor(() => expect(result.current.name).toBe("Pinned"));
    await waitFor(() =>
      expect(result.current.versionAgent?.credentials_input_schema).toEqual(
        schema,
      ),
    );
    expect(result.current.canStart).toBe(true);
    act(() => result.current.setCredentialValue("llm", undefined));
    expect(result.current.canStart).toBe(false);
    act(() => result.current.handleSaveChanges());
    await waitFor(() => expect(result.current.name).toBe("Saved"));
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

test("a saved step key allows an untouched template to run but never fills an explicit clear", async () => {
  const key = {
    id: "step",
    type: "api_key",
    provider: "anthropic",
    title: "My key",
  } as const;
  const providers = {
    anthropic: { savedCredentials: [key] },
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
        credentials: {},
      }),
    ),
    http.get("*/api/graphs/graph-1", () =>
      HttpResponse.json({
        version: 1,
        nodes: [{ input_default: { model_credentials: key } }],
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
    {
      wrapper: ({ children }) =>
        wrapper({
          children: (
            <CredentialsProvidersContext.Provider value={providers}>
              {children}
            </CredentialsProvidersContext.Provider>
          ),
        }),
    },
  );
  await waitFor(() => expect(result.current.name).toBe("With step"));
  await waitFor(() => expect(result.current.canStart).toBe(true));
  expect(result.current.credentials.llm).toEqual(key);
  act(() => result.current.setCredentialValue("llm", undefined));
  expect(result.current.credentials.llm).toBeUndefined();
  expect(result.current.canStart).toBe(false);
});
