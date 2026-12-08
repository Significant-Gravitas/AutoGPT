import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";
import { splitForMiddle } from "../helpers";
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

  it("keeps a space that falls at the cut", () => {
    const { container } = render(
      <OverflowText value="report (1).pdf" overflow="middle" />,
    );

    const pieces = Array.from(
      container.querySelectorAll('[data-slot="overflow-text-label"]'),
    );
    expect(pieces.map((piece) => piece.textContent)).toEqual([
      "report ",
      "(1).pdf",
    ]);
    for (const piece of pieces) {
      expect(piece.parentElement?.className).toContain("whitespace-pre");
    }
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

describe("splitForMiddle", () => {
  it("never cuts inside an emoji", () => {
    expect(splitForMiddle("report😀ab.png")).toEqual({
      head: "report",
      tail: "😀ab.png",
    });
  });

  it("keeps a letter with its combining accent where there is no segmenter", () => {
    const original = Object.getOwnPropertyDescriptor(Intl, "Segmenter");
    Object.defineProperty(Intl, "Segmenter", {
      value: undefined,
      configurable: true,
    });
    try {
      expect(splitForMiddle("reporte\u0301ab.png")).toEqual({
        head: "report",
        tail: "e\u0301ab.png",
      });
    } finally {
      if (original) Object.defineProperty(Intl, "Segmenter", original);
    }
  });

  it("gives nothing to split for a stem of three characters or fewer", () => {
    expect(splitForMiddle("abc.sqlite")).toBeNull();
    expect(splitForMiddle("a.png")).toBeNull();
  });
});

describe("OverflowText overflow='middle', name too short to split", () => {
  it("still ends in an ellipsis when it is cut", () => {
    const { container } = render(
      <OverflowText value="abc.sqlite" overflow="middle" />,
    );

    expect(
      container.querySelector('[data-slot="overflow-text"]')?.className,
    ).toContain("text-ellipsis");
  });
});
