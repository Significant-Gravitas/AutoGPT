import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import type { BlockIOSubSchema } from "@/lib/autogpt-server-api/types";
import { RunAgentInputs } from "../RunAgentInputs";

const integerSchema = { title: "N", type: "integer" } as BlockIOSubSchema;

function ControlledInput({ onChange }: { onChange: (value: unknown) => void }) {
  const [value, setValue] = useState<unknown>();
  return (
    <RunAgentInputs
      schema={integerSchema}
      value={value}
      onChange={(next) => {
        setValue(next);
        onChange(next);
      }}
    />
  );
}

describe("RunAgentInputs integer input", () => {
  it("keeps a decimal as typed and sends its text, which the form reads when it sends it", async () => {
    const onChange = vi.fn();
    render(<ControlledInput onChange={onChange} />);

    await expectTypingKept(
      screen.getByRole("spinbutton") as HTMLInputElement,
      "3.7",
    );

    expect(onChange).toHaveBeenLastCalledWith("3.7");
  });

  it("sends an emptied field as empty text, which a form keeps over a default", () => {
    const onChange = vi.fn();
    render(
      <RunAgentInputs schema={integerSchema} value={10} onChange={onChange} />,
    );

    fireEvent.change(screen.getByRole("spinbutton"), {
      target: { value: "" },
    });

    expect(onChange).toHaveBeenLastCalledWith("");
  });

  it.each([
    { schema: { ...integerSchema, default: 10 }, shown: "10" },
    { schema: integerSchema, shown: "How many" },
  ])(
    "shows $shown as its placeholder, the default an emptied field sends if it has one",
    ({ schema, shown }) => {
      render(
        <RunAgentInputs
          schema={schema as BlockIOSubSchema}
          value=""
          placeholder="How many"
          onChange={vi.fn()}
        />,
      );

      expect(screen.getByRole("spinbutton")).toHaveProperty(
        "placeholder",
        shown,
      );
    },
  );

  it("shows a stored digit string unchanged", () => {
    render(
      <RunAgentInputs
        schema={integerSchema}
        value="9007199254740993"
        onChange={vi.fn()}
      />,
    );
    expect(screen.getByRole("spinbutton")).toHaveProperty(
      "value",
      "9007199254740993",
    );
  });

  it("emits empty string instead of snapping back when clearing a date with a default", () => {
    const onChange = vi.fn();
    const dateWithDefaultSchema: BlockIOSubSchema = {
      type: "string",
      format: "date",
      title: "Due date",
      default: "2026-01-01",
    };

    render(
      <RunAgentInputs
        schema={dateWithDefaultSchema}
        value="2026-05-05"
        onChange={onChange}
      />,
    );

    const input = document.querySelector('input[type="date"]');
    expect(input).not.toBeNull();
    fireEvent.change(input!, { target: { value: "" } });
    expect(onChange).toHaveBeenCalledWith("");
  });
});
