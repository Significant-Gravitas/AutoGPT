import { server } from "@/mocks/mock-server";
import { act, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, test, vi } from "vitest";
import {
  INPUT_SCHEMA,
  PRESET_PATH,
  VIEWS,
  preset,
  readUpdatedAt,
  renderView,
  respondWithPresets,
} from "./presetViewHarness";

const { toastMock } = vi.hoisted(() => ({ toastMock: vi.fn() }));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: toastMock, toasts: [], dismiss: vi.fn() }),
  toast: toastMock,
  useToastOnFail: () => vi.fn(),
}));

beforeEach(() => toastMock.mockClear());

// Each save stores the name it is sent, trimmed, as a backend could.
function storeSavedNames() {
  const sent: Record<string, unknown>[] = [];
  let stored: Record<string, unknown> = {};
  server.use(
    http.patch(PRESET_PATH, async ({ request, params }) => {
      const body = (await request.json()) as Record<string, unknown>;
      sent.push(body);
      if (typeof body.name === "string") stored = { name: body.name.trim() };
      return HttpResponse.json(preset(String(params.presetId), stored));
    }),
  );
  return { sent, stored: () => stored };
}

function saveFinished() {
  return waitFor(() =>
    expect(toastMock).toHaveBeenCalledWith(
      expect.objectContaining({ title: expect.stringMatching(/updated$/) }),
    ),
  );
}

describe.each(VIEWS)("the $name view", ({ name, useView }) => {
  test("takes what was stored after a save, then keeps later edits", async () => {
    const { stored } = storeSavedNames();
    const { reads } = respondWithPresets({ stored });
    const { result, client } = renderView(useView, { presetId: "preset-1" });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

    act(() => result.current.setName("  Saved  "));
    act(() => result.current.handleSaveChanges());
    await waitFor(() => expect(result.current.name).toBe("Saved"));
    await waitFor(() => expect(reads()).toBe(2));

    // A re-read after a save must not rewrite later edits.
    act(() => result.current.setName("Edited after saving"));
    await act(() => client.refetchQueries());
    await waitFor(() =>
      expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:03.000Z"),
    );

    expect(result.current.name).toBe("Edited after saving");
  });

  test("ignores a save that finishes after another preset was opened", async () => {
    let finish = () => {};
    const held = new Promise<void>((resolve) => (finish = resolve));
    server.use(
      http.patch(PRESET_PATH, async ({ params }) => {
        await held;
        return HttpResponse.json(
          preset(String(params.presetId), { name: "Saved" }),
        );
      }),
    );
    respondWithPresets();
    // A failed step must not leave the save waiting through teardown.
    try {
      const { result, rerender } = renderView(useView, {
        presetId: "preset-1",
      });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

      act(() => result.current.setName("Saved"));
      act(() => result.current.handleSaveChanges());
      rerender({ presetId: "preset-2" });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-2"));

      finish();
      await saveFinished();

      expect(result.current.name).toBe("Watcher preset-2");
    } finally {
      finish();
    }
  });

  test("does not retry a failed save on a different preset", async () => {
    const { promise, resolve } = Promise.withResolvers<void>();
    const sent: Record<string, unknown>[] = [];
    server.use(
      http.patch(PRESET_PATH, async ({ request, params }) => {
        if (params.presetId === "preset-1") {
          await promise;
          return HttpResponse.error();
        }
        const body = (await request.json()) as Record<string, unknown>;
        sent.push(body);
        return HttpResponse.json(preset(String(params.presetId), body));
      }),
    );
    respondWithPresets({ stored: () => ({ webhook_id: "hook-1" }) });
    const { result, rerender } = renderView(useView, { presetId: "preset-1" });
    try {
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));
      act(() => result.current.setName("Only for preset-1"));
      act(() => result.current.handleSaveChanges());
      rerender({ presetId: "preset-2" });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-2"));
    } finally {
      resolve();
    }

    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({ variant: "destructive" }),
      ),
    );
    act(() => result.current.setDescription("New description"));
    act(() => result.current.handleSaveChanges());
    await saveFinished();
    expect(sent).toEqual([{ description: "New description" }]);
  });

  test("keeps the saved values when a schema arrives before the refetch", async () => {
    storeSavedNames();
    const { release } = respondWithPresets({ answered: 1 });
    try {
      const { result, rerender } = renderView(useView, {
        presetId: "preset-1",
      });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

      act(() => result.current.setName("Saved"));
      act(() => result.current.handleSaveChanges());
      await saveFinished();
      rerender({ presetId: "preset-1", inputSchema: INPUT_SCHEMA });

      expect(result.current.name).toBe("Saved");
    } finally {
      release();
    }
  });

  test("leaves out fields changed elsewhere after the form was filled", async () => {
    const { sent } = storeSavedNames();
    // A stopped trigger also sends its settings to restart the webhook.
    let stored: Record<string, unknown> = { webhook_id: "hook-1" };
    respondWithPresets({ stored: () => stored });
    const { result, client } = renderView(useView, { presetId: "preset-1" });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

    // The backend replaces inputs and credentials whole, so sending the
    // form's unchanged ones would undo these.
    stored = {
      ...stored,
      description: "Changed elsewhere",
      inputs: { topic: "news" },
      // Templates require an explicit reload when credentials change.
      credentials:
        name === "trigger"
          ? { github: { id: "cred-2", provider: "github", type: "api_key" } }
          : {},
    };
    await act(() => client.refetchQueries());
    await waitFor(() =>
      expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:02.000Z"),
    );

    act(() => result.current.setName("Renamed"));
    act(() => result.current.handleSaveChanges());
    await waitFor(() => expect(sent).toHaveLength(1));

    expect(sent[0]).toEqual({ name: "Renamed" });
  });

  test.each([true, false])(
    "reconciles a lost save response (committed: %s)",
    async (committed) => {
      let stored: Record<string, unknown> = { webhook_id: "hook-1" };
      const sent: Record<string, unknown>[] = [];
      respondWithPresets({ stored: () => stored });
      server.use(
        http.patch(PRESET_PATH, async ({ request, params }) => {
          const body = (await request.json()) as Record<string, unknown>;
          sent.push(body);
          if (sent.length === 1) {
            if (committed) stored = { ...stored, ...body };
            return HttpResponse.error();
          }
          return HttpResponse.json(preset(String(params.presetId), stored));
        }),
      );

      const { result, client } = renderView(useView, { presetId: "preset-1" });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));
      act(() => {
        result.current.setDescription("Saved remotely");
        result.current.setInputValue("topic", "news");
      });
      act(() => result.current.handleSaveChanges());
      await waitFor(() =>
        expect(toastMock).toHaveBeenCalledWith(
          expect.objectContaining({ variant: "destructive" }),
        ),
      );

      // Another tab renamed the preset. The retry must leave that alone.
      const saved = stored;
      // A stale read includes the rename but predates the save.
      stored = { webhook_id: "hook-1", name: "Remote rename" };
      await act(() => client.refetchQueries());
      await waitFor(() =>
        expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:02.000Z"),
      );
      stored = { ...saved, name: "Remote rename" };
      await act(() => client.refetchQueries());
      await waitFor(() =>
        expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:03.000Z"),
      );
      act(() => result.current.setDescription(""));
      act(() => result.current.handleSaveChanges());
      await waitFor(() => expect(sent).toHaveLength(2));
      // The reads cannot establish which write committed. Retry only the
      // submitted fields (inputs and credentials are stored as a pair).
      expect(sent[1]).toEqual({
        description: "",
        inputs: sent[0].inputs,
        credentials: {},
      });
    },
  );

  test.each(["immediate undo", "early read", "failed retry", "repeat undo"])(
    "sends an undo after a lost save response (%s)",
    async (scenario) => {
      let stored: Record<string, unknown> = { webhook_id: "hook-1" };
      const sent: Record<string, unknown>[] = [];
      let release = () => {};
      const held = new Promise<void>((resolve) => (release = resolve));
      respondWithPresets({ stored: () => stored });
      server.use(
        http.patch(PRESET_PATH, async ({ request }) => {
          const body = (await request.json()) as Record<string, unknown>;
          sent.push(body);
          if (sent.length === 1) {
            stored = { ...stored, ...body };
            await held;
          }
          return HttpResponse.error();
        }),
      );

      const { result, client } = renderView(useView, { presetId: "preset-1" });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));
      async function readStored() {
        await act(() => client.refetchQueries());
        await waitFor(() =>
          expect(readUpdatedAt(result.current)).toBe(
            "2026-12-01T00:00:02.000Z",
          ),
        );
      }
      function saveDescription(value: string) {
        act(() => result.current.setDescription(value));
        act(() => result.current.handleSaveChanges());
      }
      async function waitForFailure() {
        await waitFor(() =>
          expect(toastMock).toHaveBeenCalledWith(
            expect.objectContaining({ variant: "destructive" }),
          ),
        );
        toastMock.mockClear();
      }

      try {
        saveDescription("First");
        await waitFor(() => expect(sent).toHaveLength(1));
        if (scenario === "early read") await readStored();
      } finally {
        release();
      }
      await waitForFailure();
      if (scenario === "failed retry") {
        // Only the first write reached the server.
        saveDescription("Second");
        await waitForFailure();
        await readStored();
      }
      saveDescription("");
      await waitForFailure();
      expect(sent.at(-1)).toEqual({ description: "" });
      if (scenario === "repeat undo") {
        // The old read still matches the form, but the undo also failed.
        saveDescription("");
        await waitForFailure();
        expect(sent.at(-1)).toEqual({ description: "" });
      }
    },
  );

  test("does not retry a rejected edit when another tab saves the same value", async () => {
    let stored: Record<string, unknown> = { webhook_id: "hook-1" };
    const sent: Record<string, unknown>[] = [];
    respondWithPresets({ stored: () => stored });
    server.use(
      http.patch(PRESET_PATH, async ({ request }) => {
        sent.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ detail: "Invalid preset" }, { status: 422 });
      }),
    );
    const { result, client } = renderView(useView, { presetId: "preset-1" });
    await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));
    act(() => result.current.setDescription("Rejected"));
    act(() => result.current.handleSaveChanges());
    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith(
        expect.objectContaining({ variant: "destructive" }),
      ),
    );
    stored = { ...stored, description: "Rejected" };
    await act(() => client.refetchQueries());
    await waitFor(() =>
      expect(readUpdatedAt(result.current)).toBe("2026-12-01T00:00:02.000Z"),
    );
    act(() => {
      result.current.setDescription("");
      result.current.setName("Renamed");
    });
    act(() => result.current.handleSaveChanges());
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toEqual({ name: "Renamed" });
  });

  test("sends a name changed back before the refetch on the next save", async () => {
    const { sent } = storeSavedNames();
    const { release } = respondWithPresets({ answered: 1 });
    try {
      const { result } = renderView(useView, { presetId: "preset-1" });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

      act(() => result.current.setName("Saved"));
      act(() => result.current.handleSaveChanges());
      await saveFinished();

      act(() => result.current.setName("Watcher preset-1"));
      act(() => result.current.handleSaveChanges());
      await waitFor(() => expect(sent).toHaveLength(2));

      expect(sent[1].name).toBe("Watcher preset-1");
    } finally {
      release();
    }
  });
});
