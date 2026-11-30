import { describe, expect, it, vi } from "vitest";
import { stubLocationReload } from "../location-reload";

describe("stubLocationReload", () => {
  it("replaces reload until it's restored, then leaves the page's own", () => {
    const pagesOwn = window.location.reload;
    const reload = vi.fn();

    const restore = stubLocationReload(reload);
    window.location.reload();
    expect(reload).toHaveBeenCalledOnce();

    restore();
    expect(window.location.reload).toBe(pagesOwn);
    expect(Object.hasOwn(window.location, "reload")).toBe(false);
  });
});
