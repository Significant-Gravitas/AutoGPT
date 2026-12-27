import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { renderHook } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { useSelectedTemplateView } from "../../SelectedTemplateView/useSelectedTemplateView";
import { useSelectedTriggerView } from "../../SelectedTriggerView/useSelectedTriggerView";

export const PRESET_PATH = "/api/proxy/api/library/presets/:presetId";

const STORED_INPUTS = {
  topic: "weather",
  _node_input_mask_abc123: { repo: "owner/repo" },
};

export const INPUT_SCHEMA = {
  type: "object",
  properties: { topic: { type: "string", title: "Topic" } },
};

export type Props = { presetId: string; inputSchema?: Record<string, unknown> };

// Both views copy a stored preset into their form the same way.
export const VIEWS = [
  {
    name: "template",
    useView: ({ presetId, inputSchema }: Props) =>
      useSelectedTemplateView({
        templateId: presetId,
        agent: {
          graph_id: "graph-1",
          organization_id: "org-a",
          team_id: "team-a",
          input_schema: inputSchema,
        } as LibraryAgent,
      }),
  },
  {
    name: "trigger",
    useView: ({ presetId, inputSchema }: Props) =>
      useSelectedTriggerView({
        triggerId: presetId,
        agent: {
          graph_id: "graph-1",
          organization_id: "org-a",
          team_id: "team-a",
          input_schema: inputSchema,
        } as LibraryAgent,
      }),
  },
];

export function preset(id: string, overrides: Record<string, unknown> = {}) {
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

// Each read returns a new object with a new `updated_at`, as a real re-read
// does. Reads after the first `answered` wait until `release` is called.
export function respondWithPresets({
  stored = () => ({}),
  answered = Infinity,
}: { stored?: () => Record<string, unknown>; answered?: number } = {}) {
  let reads = 0;
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  server.use(
    http.get(PRESET_PATH, async ({ params }) => {
      reads += 1;
      if (reads > answered) await held;
      return HttpResponse.json(
        preset(String(params.presetId), {
          updated_at: `2026-12-01T00:00:${String(reads).padStart(2, "0")}Z`,
          ...stored(),
        }),
      );
    }),
  );
  return { reads: () => reads, release: () => release() };
}

// When the stored preset the view last read was updated, whichever view it
// is. The client reads `updated_at` as a Date.
export function readUpdatedAt(view: unknown) {
  const { template, trigger } = view as {
    template?: { updated_at?: Date };
    trigger?: { updated_at?: Date };
  };
  return (template ?? trigger)?.updated_at?.toISOString();
}

export function renderView(useView: (props: Props) => unknown, props: Props) {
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
