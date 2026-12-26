import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { CustomInterval } from "../CustomInterval";

// jsdom does no layout, so these pin the structure that keeps the row inside
// the dialog: Input and Select fill their parent, so the size has to come from
// a box around each, not from a max-width on the field itself.
describe("CustomInterval", () => {
  function renderRow() {
    const onChange = vi.fn();
    const view = render(
      <CustomInterval
        value={{ value: "5", unit: "minutes" }}
        onChange={onChange}
        preserveSavedTiming={false}
      />,
    );
    return { ...view, onChange };
  }

  it("puts the Every box and the unit select side by side in one row", () => {
    const { container } = renderRow();
    const every = screen.getByLabelText("Every");
    const unit = container.querySelector("#custom-interval-unit");
    const row = container.firstElementChild as HTMLElement;

    expect(row.className).toContain("flex");
    expect(row.children).toHaveLength(2);
    expect(row.children[0].contains(every)).toBe(true);
    expect(row.children[1].contains(unit)).toBe(true);
  });

  it("sizes each field with a box around it, so neither can fill the row", () => {
    const { container } = renderRow();
    const [everyBox, unitBox] = Array.from(
      (container.firstElementChild as HTMLElement).children,
    ) as HTMLElement[];

    expect(everyBox.className).toContain("w-24");
    expect(everyBox.className).toContain("shrink-0");
    expect(unitBox.className).toContain("w-40");
    expect(unitBox.className).toContain("min-w-0");
  });

  it("still reports edits to the number", () => {
    const { onChange } = renderRow();
    fireEvent.change(screen.getByLabelText("Every"), {
      target: { value: "7" },
    });
    expect(onChange).toHaveBeenCalledWith({ value: "7", unit: "minutes" });
  });

  it("keeps a range error on one line under the narrow Every field", () => {
    const { container } = render(
      <CustomInterval
        value={{ value: "31", unit: "days" }}
        onChange={vi.fn()}
        preserveSavedTiming={false}
      />,
    );
    const error = container.querySelector("[data-slot=input-error]");
    expect(error?.textContent).toContain("Enter 1 to 30 days");
    const field = container.querySelector("[data-slot=input-field]");
    expect(field?.className).toContain(
      "[&_[data-slot=input-error]]:whitespace-nowrap",
    );
  });
});
