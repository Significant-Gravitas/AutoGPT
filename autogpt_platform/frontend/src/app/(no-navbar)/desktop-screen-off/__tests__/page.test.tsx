import { render, screen } from "@/tests/integrations/test-utils";
import { expect, test } from "vitest";
import DesktopScreenOffPage from "../page";

test("says the view has ended and where to open the desktop again", () => {
  render(<DesktopScreenOffPage />);
  expect(
    screen.getByText("This view of the screen has ended", { exact: true }),
  ).toBeDefined();
  expect(
    screen.getByText(/Open the desktop from the Computer panel/),
  ).toBeDefined();
});
