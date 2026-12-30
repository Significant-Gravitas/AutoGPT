import { act, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, test, vi } from "vitest";
import {
  INPUT_SCHEMA,
  VIEWS,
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

describe.each(VIEWS)("the $name view", ({ useView }) => {
  test("keeps an unsaved edit when the preset is read again", async () => {
    const { reads } = respondWithPresets();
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

  test("takes the stored inputs when it returns before another preset loads", async () => {
    const { reads, release } = respondWithPresets({ answered: 1 });
    try {
      const { result, rerender } = renderView(useView, {
        presetId: "preset-1",
      });
      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));

      act(() => result.current.setName("Renamed"));
      rerender({ presetId: "preset-2" });
      await waitFor(() => expect(reads()).toBe(2));
      rerender({ presetId: "preset-1" });

      await waitFor(() => expect(result.current.name).toBe("Watcher preset-1"));
    } finally {
      release();
    }
  });
});
