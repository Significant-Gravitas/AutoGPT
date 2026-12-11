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
});

const dateSchema = {
  title: "Date",
  type: "string",
  format: "date",
  default: "2026-03-15",
} as BlockIOSubSchema;

describe("RunAgentInputs date input", () => {
  it("sends an emptied date field as empty text so forms do not snap back to a default", () => {
    const onChange = vi.fn();
    render(
      <RunAgentInputs
        schema={dateSchema}
        value="2026-03-15"
        onChange={onChange}
        data-testid="date-field"
      />,
    );

    fireEvent.change(screen.getByTestId("date-field"), {
      target: { value: "" },
    });

    expect(onChange).toHaveBeenLastCalledWith("");
  });
});
