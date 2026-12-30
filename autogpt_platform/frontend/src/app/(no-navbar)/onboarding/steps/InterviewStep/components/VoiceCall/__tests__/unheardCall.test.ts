import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  forgetUnheardCall,
  isUnheardCall,
  rememberUnheardCall,
} from "../unheardCall";

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("the call that heard nothing, kept in the browser", () => {
  it("is remembered for the person it heard nothing from, and forgotten", () => {
    rememberUnheardCall("person-1");

    expect(isUnheardCall("person-1")).toBe(true);
    expect(isUnheardCall("person-2")).toBe(false);

    forgetUnheardCall();

    expect(isUnheardCall("person-1")).toBe(false);
  });

  it("keeps nothing for no one", () => {
    rememberUnheardCall(null);

    expect(isUnheardCall(null)).toBe(false);
    expect(localStorage.length).toBe(0);
  });

  it("acts as if nothing were kept when the browser's storage refuses", () => {
    vi.spyOn(window.localStorage, "setItem").mockImplementation(() => {
      throw new Error("Storage is off");
    });
    vi.spyOn(window.localStorage, "getItem").mockImplementation(() => {
      throw new Error("Storage is off");
    });
    vi.spyOn(window.localStorage, "removeItem").mockImplementation(() => {
      throw new Error("Storage is off");
    });

    expect(() => rememberUnheardCall("person-1")).not.toThrow();
    expect(isUnheardCall("person-1")).toBe(false);
    expect(() => forgetUnheardCall()).not.toThrow();
  });
});
