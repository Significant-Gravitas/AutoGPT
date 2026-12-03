import { server } from "@/mocks/mock-server";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { useSelectedTemplateView } from "../SelectedTemplateView/useSelectedTemplateView";
import { useSelectedTriggerView } from "../SelectedTriggerView/useSelectedTriggerView";

const { toastMock } = vi.hoisted(() => ({ toastMock: vi.fn() }));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: toastMock, toasts: [], dismiss: vi.fn() }),
  toast: toastMock,
  useToastOnFail: () => vi.fn(),
}));

beforeEach(() => toastMock.mockClear());

const PRESET_PATH = "/api/proxy/api/library/presets/:presetId";

const STORED_INPUTS = {
  topic: "weather",
  _node_input_mask_abc123: { repo: "owner/repo" },
};

const INPUT_SCHEMA = {
  type: "object",
  properties: { topic: { type: "string", title: "Topic" } },
};

type Props = { presetId: string; inputSchema?: Record<string, unknown> };

// Both views copy a stored preset into their form the same way.
const VIEWS = [
  {
    name: "template",
    useView: ({ presetId, inputSchema }: Props) =>
      useSelectedTemplateView({
        templateId: presetId,
        graphId: "graph-1",
        inputSchema: inputSchema as never,
      }),
  },
  {
    name: "trigger",
    useView: ({ presetId, inputSchema }: Props) =>
      useSelectedTriggerView({
        triggerId: presetId,
        graphId: "graph-1",
        inputSchema: inputSchema as never,
      }),
  },
];

function preset(id: string, overrides: Record<string, unknown> = {}) {
  return {
    id,
    name: `Watcher ${id}`,
    description: "",
    inputs: STORED_INPUTS,
    credentials: {},
    updated_at: "2026-12-01T00:00:00Z",
    ...overrides,
  };
}

// Each read answers with a new `updated_at`, as a real re-read does, so the
// query hands the view a new object holding the same stored inputs.
function respondWithPresets(
  stored: () => Record<string, unknown> = () => ({}),
) {
  let reads = 0;
  server.use(
    http.get(PRESET_PATH, ({ params }) => {
      reads += 1;
      return HttpResponse.json(
        preset(String(params.presetId), {
          updated_at: `2026-12-01T00:00:${String(reads).padStart(2, "0")}Z`,
          ...stored(),
        }),
      );
    }),
  );
  return () => reads;
}

// When the stored preset the view last read was updated, whichever view it
// is. The client reads `updated_at` as a Date.
function readUpdatedAt(view: unknown) {
  const { template, trigger } = view as {
    template?: { updated_at?: Date };
    trigger?: { updated_at?: Date };
  };
  return (template ?? trigger)?.updated_at?.toISOString();
}

function renderView(useView: (props: Props) => unknown, props: Props) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  function wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
  }
  const rendered = renderHook(
    (p: Props) => useView(p) as ReturnType<typeof useSelectedTriggerView>,
    { wrapper, initialProps: props },
  );
  return { ...rendered, client };
}

describe.each(VIEWS)("the $name view", ({ useView }) => {
  test("keeps an unsaved edit when the preset is read again", async () => {
    const reads = respondWithPresets();
    const { result, client } = renderView(useView, { presetId: "preset-1" });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

    act(() => result.current.setName("Renamed"));
    act(() => result.current.setTriggerConfigValue("repo", "owner/other"));

    // A background refetch, as when the window regains focus.
    await act(() => client.refetchQueries());
    await waitFor(() =>
      expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:02.000Z"),
    );
    expect(reads()).toBe(2);

    expect(result.current.name).toBe("Renamed");
    expect(result.current.triggerConfig).toEqual({ repo: "owner/other" });
  });

  test("keeps an unsaved edit when the page passes an equal schema again", async () => {
    respondWithPresets();
    const { result, rerender } = renderView(useView, {
      presetId: "preset-1",
      inputSchema: INPUT_SCHEMA,
    });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

    act(() => result.current.setInputValue("topic", "sports"));
    rerender({ presetId: "preset-1", inputSchema: { ...INPUT_SCHEMA } });

    expect(result.current.inputs).toEqual({ topic: "sports" });
  });

  test("takes the stored inputs when it opens a different preset", async () => {
    respondWithPresets();
    const { result, rerender } = renderView(useView, { presetId: "preset-1" });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

    act(() => result.current.setName("Renamed"));
    rerender({ presetId: "preset-2" });

    await waitFor(() => expect(result.current.name).toBe("Watcher preset-2"));
    expect(result.current.triggerConfig).toEqual({ repo: "owner/repo" });
  });

  test("takes what was stored after a save, then keeps later edits", async () => {
    let stored: Record<string, unknown> = {};
    const reads = respondWithPresets(() => stored);
    server.use(
      http.patch(PRESET_PATH, () => {
        // The stored name differs from what was typed, as a backend that
        // trims it would store.
        stored = { name: "Saved" };
        return HttpResponse.json(preset("preset-1", stored));
      }),
    );
    const { result, client } = renderView(useView, { presetId: "preset-1" });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

    act(() => result.current.setName("  Saved  "));
    act(() => result.current.handleSaveChanges());
    await waitFor(() => expect(result.current.name).toBe("Saved"));
    await waitFor(() => expect(reads()).toBe(2));

    // Before, a finished save made every later read rewrite the form.
    act(() => result.current.setName("Edited after saving"));
    await act(() => client.refetchQueries());
    await waitFor(() =>
      expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:03.000Z"),
    );

    expect(result.current.name).toBe("Edited after saving");
  });
});
