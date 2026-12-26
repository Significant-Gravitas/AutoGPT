import { describe, expect, it, vi } from "vitest";

// A module-level import keeps the page's transform time out of the test's timeout.
import "../CopilotPage";

const { preloadMessageResponse } = vi.hoisted(() => ({
  preloadMessageResponse: vi.fn(() => Promise.resolve()),
}));

vi.mock("@/components/organisms/Message/Message", async (importActual) => ({
  ...(await importActual<
    typeof import("@/components/organisms/Message/Message")
  >()),
  preloadMessageResponse,
}));

describe("the chat page's code", () => {
  // An open chat's messages arrive after hydration; the renderer they need
  // downloads during it rather than after them.
  it("starts loading the message renderer as soon as it runs", () => {
    expect(preloadMessageResponse).toHaveBeenCalledTimes(1);
  });
});
