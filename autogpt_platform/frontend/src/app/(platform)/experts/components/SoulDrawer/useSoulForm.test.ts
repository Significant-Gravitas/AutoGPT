import { forgetKeptSouls } from "@/services/experts/kept-souls";
import { act, renderHook } from "@testing-library/react";
import type { FormEvent } from "react";
import { beforeEach, expect, it, vi } from "vitest";
import { useSoulForm } from "./useSoulForm";

const { toast } = vi.hoisted(() => ({ toast: vi.fn() }));
vi.mock("@/components/molecules/Toast/use-toast", () => ({ toast }));

const MARIA = {
  id: "maria",
  name: "Maria",
  identity: "You help.",
  voice_preferences: "",
  boundaries: "",
};

beforeEach(() => {
  forgetKeptSouls();
  toast.mockClear();
});

it("says that it is saved, also when it can't be read again", async () => {
  const onClose = vi.fn();
  const { result } = renderHook(() =>
    useSoulForm({
      expert: MARIA,
      read: { expert: MARIA, at: 1 },
      // The server takes the spaces off, and this one can't be read after that.
      send: (soul) =>
        Promise.resolve({
          ...soul,
          voice_preferences: soul.voice_preferences.trim(),
        }),
      dropReads: () => Promise.resolve(),
      readAgain: () => Promise.reject(new Error("Down")),
      onClose,
    }),
  );
  act(() => result.current.updateField("voice_preferences", "Crisp. "));
  await act(() =>
    result.current.save({
      preventDefault: () => {},
    } as FormEvent<HTMLFormElement>),
  );
  expect(toast.mock.calls).toEqual([
    [{ title: "Soul saved", variant: "success" }],
  ]);
  expect(onClose).toHaveBeenCalledTimes(1);
  expect(result.current.soul.voice_preferences).toBe("Crisp.");
});
