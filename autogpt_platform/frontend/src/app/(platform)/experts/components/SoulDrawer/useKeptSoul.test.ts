import { forgetKeptSouls, tellSoul } from "@/services/experts/kept-souls";
import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { useIsSoulWaiting, useKeptSoul, useReadSouls } from "./useKeptSoul";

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
    renderHook(() => useReadSouls([MARIA], 1));
    const { result } = renderHook(() => useKeptSoul(MARIA.id));
    const answers: boolean[] = [];
    renderHook(() => answers.push(useIsSoulWaiting(MARIA.id)));
    const type = (text: string) =>
      act(() =>
        tellSoul(result.current.key, {
          type: "typed",
          field: "voice_preferences",
          text,
        }),
      );
    for (const text of ["C", "Cr", "Cri", "Crisp."]) type(text);
    expect(answers).toEqual([false, true]);

    type("");
    expect(answers).toEqual([false, true, false]);
  });
});

describe("useReadSouls", () => {
  it("counts the newest read, whichever says so last", () => {
    renderHook(() => useReadSouls([{ ...MARIA, name: "Mara" }], 2));
    renderHook(() => useReadSouls([MARIA], 1));
    const { result } = renderHook(() => useKeptSoul(MARIA.id));
    expect(result.current.state.saved?.soul.name).toBe("Mara");
  });
});
