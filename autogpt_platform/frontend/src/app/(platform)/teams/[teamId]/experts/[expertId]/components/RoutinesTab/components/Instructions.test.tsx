import { act, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import { Instructions } from "./Instructions";

afterEach(() => {
  vi.unstubAllGlobals();
});

it("offers the rest once a narrower window cuts it", () => {
  const measures: (() => void)[] = [];
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(measure: () => void) {
        measures.push(measure);
      }
      observe() {}
      disconnect() {}
    },
  );
  let height = 80;
  const heights = { scrollHeight: () => 80, clientHeight: () => height };
  for (const [name, get] of Object.entries(heights)) {
    Object.defineProperty(HTMLElement.prototype, name, {
      configurable: true,
      get,
    });
    onTestFinished(() => {
      Reflect.deleteProperty(HTMLElement.prototype, name);
    });
  }
  render(<Instructions text="Follow every link on the site." />);
  expect(screen.queryByRole("button", { name: "Show all" })).toBeNull();

  height = 40;
  act(() => measures.forEach((measure) => measure()));
  expect(screen.getByRole("button", { name: "Show all" })).toBeDefined();
});
