import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";
import { OverflowText } from "../OverflowText";

function labels(container: HTMLElement) {
  return Array.from(
    container.querySelectorAll('[data-slot="overflow-text-label"]'),
  ).map((node) => node.textContent);
}

describe("OverflowText overflow='middle'", () => {
  it("keeps the last characters and the extension apart from the part that may be cut", () => {
    const { container } = render(
      <OverflowText value="quarterly-report-final.png" overflow="middle" />,
    );

    expect(labels(container)).toEqual(["quarterly-report-fi", "nal.png"]);
  });

  it("keeps the end of a name that has no extension", () => {
    const { container } = render(
      <OverflowText value="LICENSE-AND-NOTICES" overflow="middle" />,
    );

    expect(labels(container)).toEqual(["LICENSE-AND-NOTI", "CES"]);
  });

  it("treats a long last segment as part of the name, not an extension", () => {
    const { container } = render(
      <OverflowText value="notes.from-the-offsite" overflow="middle" />,
    );

    expect(labels(container)).toEqual(["notes.from-the-offs", "ite"]);
  });

  it("renders a name too short to cut as one piece", () => {
    const { container } = render(
      <OverflowText value="a.png" overflow="middle" />,
    );

    expect(labels(container)).toEqual(["a.png"]);
    expect(screen.getByText("a.png")).toBeDefined();
  });

  it("keeps the whole name readable as one piece", () => {
    render(
      <OverflowText value="quarterly-report-final.png" overflow="middle" />,
    );

    expect(screen.getByText("quarterly-report-final.png")).toBeDefined();
  });

  it("shows no ellipsis while the name fits", () => {
    render(
      <OverflowText value="quarterly-report-final.png" overflow="middle" />,
    );

    expect(screen.queryByText("…")).toBeNull();
  });
});
