import { afterEach, expect, it } from "vitest";
import { waitForStableTranscript } from "./drift-report";

afterEach(() => {
  document.body.innerHTML = "";
});

it("counts no runner stall as quiet time while the page's own update is due", async () => {
  document.body.innerHTML = '<div data-message-id="m">streamed</div>';
  setTimeout(() => {
    const end = Date.now() + 1200;
    while (Date.now() < end) {}
  }, 150);
  // Two steps, as a refetch takes more than one timer to reach the page.
  setTimeout(() => {
    setTimeout(() => {
      document.body.innerHTML = '<div data-message-id="m">hydrated</div>';
    }, 20);
  }, 400);

  expect(await waitForStableTranscript(1000)).toEqual([
    { role: "assistant", text: "hydrated" },
  ]);
});
