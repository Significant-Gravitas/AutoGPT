import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";
import { TimeAt } from "../TimeAt";

describe("TimeAt", () => {
  it.each([
    ["00:00", ["12", "00", "AM"]],
    ["00:30", ["12", "30", "AM"]],
    ["09:05", ["9", "05", "AM"]],
    ["12:00", ["12", "00", "PM"]],
    ["23:55", ["11", "55", "PM"]],
    // Nothing that can be read.
    ["", ["9", "00", "AM"]],
  ])("shows %s as %s", (value, shown) => {
    render(<TimeAt value={value} onChange={() => {}} />);
    expect(
      screen.getAllByRole("combobox").map((select) => select.textContent),
    ).toEqual(shown);
  });
});
