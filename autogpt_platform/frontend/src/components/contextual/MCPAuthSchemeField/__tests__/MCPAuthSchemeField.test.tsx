import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { MCPAuthSchemeField } from "../MCPAuthSchemeField";

describe("MCPAuthSchemeField", () => {
  it("gives the label the tone it is asked for", () => {
    render(
      <MCPAuthSchemeField
        value="bearer"
        onChange={vi.fn()}
        labelVariant="small"
        labelTone="body"
      />,
    );

    const label = screen.getByText("Authentication type");
    expect(label.className).toContain("text-caption");
    expect(label.className).toContain("text-foreground-body");
    expect(label.className).not.toContain("text-inherit");
  });

  it("labels the select, in the parent's colour by default", () => {
    const onChange = vi.fn();
    render(
      <MCPAuthSchemeField
        value="bearer"
        onChange={onChange}
        labelVariant="body"
        labelWeight="medium"
        labelLeading="5"
      />,
    );

    const label = screen.getByText("Authentication type");
    expect(label.tagName).toBe("LABEL");
    expect(label.getAttribute("data-slot")).toBe("text");
    expect(label.className).toContain("font-medium");
    expect(label.className).toContain("text-inherit");

    const select = screen.getByLabelText("Authentication type");
    fireEvent.change(select, { target: { value: "basic" } });
    expect(onChange).toHaveBeenCalledWith("basic");
  });
});
