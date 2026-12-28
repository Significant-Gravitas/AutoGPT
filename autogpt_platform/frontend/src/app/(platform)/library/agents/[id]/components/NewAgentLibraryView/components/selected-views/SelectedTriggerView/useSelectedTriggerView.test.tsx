import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { server } from "@/mocks/mock-server";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { useSelectedTriggerView } from "./useSelectedTriggerView";

const { toastMock } = vi.hoisted(() => ({ toastMock: vi.fn() }));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: toastMock, toasts: [], dismiss: vi.fn() }),
  toast: toastMock,
  useToastOnFail: () => vi.fn(),
}));

beforeEach(() => toastMock.mockClear());

const PRESET_PATH = "/api/proxy/api/library/presets/:presetId";

// Stored shape for a triggered preset that also has a regular input node.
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

function renderTriggerView() {
  return renderHook(
    () => useSelectedTriggerView({ triggerId: "preset-1", agent: AGENT }),
    { wrapper },
  );
}

function respondWithPreset() {
  return http.get(PRESET_PATH, () =>
    HttpResponse.json({
      id: "preset-1",
      name: "Watcher",
      description: "",
      webhook_id: "webhook-1",
      inputs: STORED_INPUTS,
      credentials: {},
    }),
  );
}

test("shows the stored trigger config and graph inputs as separate groups", async () => {
  server.use(respondWithPreset());
  const { result } = renderTriggerView();

  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  // Previously the trigger config stayed nested, so these fields rendered empty.
  expect(result.current.triggerConfig).toEqual({ repo: "owner/repo" });
  expect(result.current.inputs).toEqual({ topic: "weather" });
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

  const { result } = renderTriggerView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  act(() => result.current.setTriggerConfigValue("repo", "owner/other"));
  act(() => result.current.setInputValue("topic", "sports"));
  act(() => result.current.handleSaveChanges());

  await waitFor(() => expect(patched).not.toBeNull());
  // Both edits survive, and the trigger config goes back under its mask key —
  // update_triggered_preset reads it from there to re-register the webhook.
  expect(patched!.inputs).toEqual({
    topic: "sports",
    _node_input_mask_abc123: { repo: "owner/other" },
  });
});

test("does not send inputs when nothing changed", async () => {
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

  const { result } = renderTriggerView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  act(() => result.current.setName("Renamed"));
  act(() => result.current.handleSaveChanges());

  await waitFor(() => expect(patched).not.toBeNull());
  // The split/merge must be lossless, or an untouched preset would look edited
  // and needlessly re-register its webhook.
  expect(patched!.name).toBe("Renamed");
  expect(patched).not.toHaveProperty("inputs");
});

// An attached preset the boot backfill has not nested yet: every stored input is
// trigger config, which is how the backend reads it.
const FLAT_INPUTS = { repo: "owner/repo" };

function respondWithFlatPreset(onPatch: (body: Record<string, any>) => void) {
  return [
    http.get(PRESET_PATH, () =>
      HttpResponse.json({
        id: "preset-1",
        name: "Watcher",
        description: "",
        webhook_id: "webhook-1",
        inputs: FLAT_INPUTS,
        credentials: {},
      }),
    ),
    http.patch(PRESET_PATH, async (info) => {
      onPatch((await info.request.json()) as Record<string, any>);
      return HttpResponse.json({
        id: "preset-1",
        name: "Watcher",
        description: "",
        inputs: { _node_input_mask_abc123: { repo: "owner/other" } },
        credentials: {},
      });
    }),
  ];
}

test("edits a preset with no mask key as trigger config", async () => {
  let patched: Record<string, any> | null = null;
  server.use(...respondWithFlatPreset((body) => (patched = body)));

  const { result } = renderTriggerView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));
  expect(result.current.triggerConfig).toEqual({ repo: "owner/repo" });
  expect(result.current.inputs).toEqual({});

  act(() => result.current.setTriggerConfigValue("repo", "owner/other"));
  act(() => result.current.handleSaveChanges());

  // Sent flat, as stored: update_triggered_preset nests it.
  await waitFor(() => expect(patched).not.toBeNull());
  expect(patched!.inputs).toEqual({ repo: "owner/other" });
  expect(toastMock).not.toHaveBeenCalledWith(
    expect.objectContaining({ variant: "destructive" }),
  );
});

test("refuses a graph input on a preset with no mask key", async () => {
  let patched = false;
  server.use(...respondWithFlatPreset(() => (patched = true)));

  const { result } = renderTriggerView();
  await waitFor(() => expect(result.current.name).toBe("Watcher"));

  act(() => result.current.setInputValue("topic", "sports"));
  act(() => result.current.handleSaveChanges());

  // The backend would read a flat graph input as trigger config.
  await waitFor(() =>
    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    ),
  );
  expect(patched).toBe(false);
});
