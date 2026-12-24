import { composerPlaceholder } from "../composerPlaceholder";

describe("composerPlaceholder", () => {
  it("names who the chat is with", () => {
    expect(composerPlaceholder("Invoice Chaser")).toBe("Ask Invoice Chaser anything");
    expect(composerPlaceholder("Otto")).toBe("Ask Otto anything");
  });

  it("names nobody while the name is unknown", () => {
    expect(composerPlaceholder(null)).toBe("Ask anything");
  });
});
