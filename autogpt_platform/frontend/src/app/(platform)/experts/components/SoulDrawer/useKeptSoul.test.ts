import { forgetKeptSouls } from "@/services/experts/kept-souls";
import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { useIsSoulWaiting, useKeptSoul } from "./useKeptSoul";

const MARIA = {
  id: "maria",
  name: "Maria",
  identity: "You help.",
  voice_preferences: "",
  boundaries: "",
};

afterEach(() => forgetKeptSouls());

describe("useIsSoulWaiting", () => {
  it("changes with the first letter and the last, not with each", () => {
    const answers: boolean[] = [];
    renderHook(() => answers.push(useIsSoulWaiting(MARIA)));
    const { result } = renderHook(() => useKeptSoul(MARIA));
    for (const text of ["C", "Cr", "Cri", "Crisp."]) {
      act(() => result.current.type("voice_preferences", text));
    }
    expect(answers).toEqual([false, true]);

    act(() => result.current.type("voice_preferences", ""));
    expect(answers).toEqual([false, true, false]);
  });

  it("ends once the server has the text, whoever saved it", () => {
    const { result: soul } = renderHook(() => useKeptSoul(MARIA));
    act(() => soul.current.type("voice_preferences", "Crisp. "));
    const { result, rerender } = renderHook(
      (expert) => useIsSoulWaiting(expert),
      {
        initialProps: MARIA,
      },
    );
    expect(result.current).toBe(true);
    rerender({ ...MARIA, voice_preferences: "Crisp." });
    expect(result.current).toBe(false);
  });
});

describe("useKeptSoul", () => {
  it("has nothing left once the server saved the text without its spaces", () => {
    const { result } = renderHook(() => useKeptSoul(MARIA));
    act(() => result.current.type("voice_preferences", " Crisp. "));
    act(() =>
      result.current.endSave({ ...MARIA, voice_preferences: "Crisp." }),
    );
    expect(result.current.read()).toBeNull();
  });
});
