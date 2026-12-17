import { render, screen } from "@/tests/integrations/test-utils";
import { expect, test } from "vitest";
import DesktopScreenOffPage from "../page";

test("says the screen is off and how to turn it back on", () => {
  render(<DesktopScreenOffPage />);
  expect(screen.getByText("The screen is off", { exact: true })).toBeDefined();
  expect(screen.getByText(/Computer panel to turn it back on/)).toBeDefined();
});
