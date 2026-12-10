import type { IChangeEvent } from "@rjsf/core";
import type { RJSFSchema } from "@rjsf/utils";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it } from "vitest";

import { BlockUIType } from "@/app/(platform)/build/components/types";
import { render } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import { FormRenderer } from "../FormRenderer";

interface ValueData {
  value?: unknown;
}

// `list[Any]`: an array whose items name no type.
const LIST_OF_ANY: RJSFSchema = { title: "Values", type: "array", items: {} };
// `Any`, such as Agent Output's Value.
const ANY: RJSFSchema = { title: "Value" };

function ValueForm({
  property,
  value,
}: {
  property: RJSFSchema;
  value: unknown;
}) {
  const [data, setData] = useState<ValueData>({ value });

  function handleChange(event: IChangeEvent<ValueData>) {
    if (event.formData) setData(event.formData);
  }

  return (
    <>
      <FormRenderer
        jsonSchema={{ type: "object", properties: { value: property } }}
        handleChange={handleChange}
        uiSchema={{}}
        initialValues={data}
        formContext={{
          nodeId: "untyped-node",
          uiType: BlockUIType.STANDARD,
          showHandles: false,
          size: "small",
        }}
      />
      <output aria-label="Stored value">{JSON.stringify(data.value)}</output>
    </>
  );
}

function storedValue() {
  return JSON.parse(
    screen.getByLabelText("Stored value").textContent || "null",
  ) as unknown;
}

function fieldValues() {
  return Array.from(
    document.querySelectorAll<HTMLInputElement>("input, textarea"),
  ).map((field) =>
    field.type === "checkbox" ? field.checked : `${field.type}:${field.value}`,
  );
}

describe("array items that name no type", () => {
  it("shows each item of a list[Any] as the type it holds", () => {
    const stored = [1, { a: 1 }, "s", true, null, [2, "x"]];
    render(<ValueForm property={LIST_OF_ANY} value={stored} />);

    expect(fieldValues()).toEqual([
      "number:1",
      'textarea:{\n  "a": 1\n}',
      "text:s",
      true,
      "text:",
      'textarea:[\n  2,\n  "x"\n]',
    ]);
    expect(storedValue()).toEqual(stored);
  });

  it("keeps an Any input's list of strings as one text row per item", () => {
    render(<ValueForm property={ANY} value={["a", "b"]} />);

    expect(
      screen.getByRole("combobox", { name: "Value — variant" }).textContent,
    ).toContain("array");
    expect(fieldValues()).toEqual(["text:a", "text:b"]);
  });

  it("adds a text row that keeps what is typed as a string", async () => {
    render(<ValueForm property={ANY} value={[1]} />);

    fireEvent.click(screen.getByRole("button", { name: /add item/i }));
    const added = await screen.findByRole<HTMLInputElement>("textbox");
    await expectTypingKept(added, "2");

    await waitFor(() => expect(storedValue()).toEqual([1, "2"]));
    expect(fieldValues()).toEqual(["number:1", "text:2"]);
  });

  it("keeps a cleared JSON item a JSON field and stores what is typed into it", async () => {
    render(<ValueForm property={LIST_OF_ANY} value={[{ a: 1 }]} />);
    const field = screen.getByRole<HTMLTextAreaElement>("textbox");

    fireEvent.change(field, { target: { value: "" } });
    await waitFor(() => expect(storedValue()).toEqual([null]));
    expect(screen.getByRole("textbox").tagName).toBe("TEXTAREA");

    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: '[1, {"b": false}]' },
    });
    await waitFor(() => expect(storedValue()).toEqual([[1, { b: false }]]));
  });
});
