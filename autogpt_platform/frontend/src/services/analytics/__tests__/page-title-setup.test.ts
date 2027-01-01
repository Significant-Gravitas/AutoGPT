import "@/services/analytics";
import { expect, test } from "vitest";

// Nothing here renders a title: the analytics setup alone has to bring it.
test("a page that loads the analytics tags gives them its title without the names", () => {
  document.head.innerHTML =
    '<title data-plain-title="Workflows – AutoGPT Platform">Workflows · Acme – AutoGPT Platform</title>';

  expect(document.title).toBe("Workflows – AutoGPT Platform");
});
