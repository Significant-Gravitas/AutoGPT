import type { IChangeEvent } from "@rjsf/core";
import type { RJSFSchema } from "@rjsf/utils";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";

import { BlockUIType } from "@/app/(platform)/build/components/types";
import { render } from "@/tests/integrations/test-utils";

import { FormRenderer } from "../FormRenderer";

type Data = Record<string, unknown>;

// The Replicate Model block's `model_inputs: dict[str, str | int | float | bool]`.
const MIXED_VALUES: RJSFSchema = {
  anyOf: [
    { type: "string" },
    { type: "integer" },
    { type: "number" },
    { type: "boolean" },
  ],
};

function dictionary(values: RJSFSchema, extra: RJSFSchema = {}): RJSFSchema {
  return { type: "object", additionalProperties: values, ...extra };
}

function Form({
  properties,
  initial,
  definitions = {},
}: {
  properties: Record<string, RJSFSchema>;
  initial: Data;
  definitions?: Record<string, RJSFSchema>;
}) {
  const [data, setData] = useState<Data>(initial);

  function handleChange(event: IChangeEvent<Data>) {
    if (event.formData) setData(event.formData);
  }

  return (
    <>
      <FormRenderer
        jsonSchema={{ type: "object", properties, $defs: definitions }}
        handleChange={handleChange}
        uiSchema={{}}
        initialValues={data}
        formContext={{
          nodeId: "new-entry-node",
          uiType: BlockUIType.STANDARD,
          showHandles: false,
          size: "small",
        }}
      />
      <output aria-label="Stored data">{JSON.stringify(data)}</output>
    </>
  );
}

function DictionaryForm({
  values,
  entries = {},
}: {
  values: RJSFSchema;
  entries?: Data;
}) {
  return (
    <Form
      properties={{ model_inputs: dictionary(values) }}
      initial={{ model_inputs: entries }}
    />
  );
}

function stored(): Data {
  return JSON.parse(screen.getByLabelText("Stored data").textContent || "{}");
}

function addEntry() {
  fireEvent.click(screen.getByRole("button", { name: /^add item$/i }));
}

describe("A new entry in a dictionary of mixed values", () => {
  it("starts as text the way a text dictionary's does, not [object Object]", async () => {
    render(<DictionaryForm values={MIXED_VALUES} />);

    addEntry();

    expect(await screen.findByDisplayValue("New Value")).toBeDefined();
    expect(screen.queryByDisplayValue("[object Object]")).toBeNull();
    await waitFor(() => {
      expect(stored()).toEqual({ model_inputs: { newKey: "New Value" } });
    });
  });

  it("leaves the entries already there as they were", async () => {
    const entries = { prompt: "a cat", steps: 4, upscale: true };
    render(<DictionaryForm values={MIXED_VALUES} entries={entries} />);

    addEntry();

    await waitFor(() => {
      expect(stored()).toEqual({
        model_inputs: { ...entries, newKey: "New Value" },
      });
    });
    expect(screen.getByDisplayValue("a cat")).toBeDefined();
  });

  it("keeps the values the dictionary's own default gives", async () => {
    // A new builder node starts without the dictionary, and rjsf fills it in.
    render(
      <Form
        properties={{
          model_inputs: dictionary(MIXED_VALUES, {
            default: { preset: "keep" },
          }),
        }}
        initial={{}}
      />,
    );

    expect(await screen.findByDisplayValue("keep")).toBeDefined();
    expect(screen.queryByDisplayValue("New Value")).toBeNull();

    addEntry();

    await waitFor(() => {
      expect(stored()).toEqual({
        model_inputs: { preset: "keep", newKey: "New Value" },
      });
    });
  });

  it.each<[string, RJSFSchema, unknown]>([
    [
      "at 0 when it opens on a number",
      { anyOf: [{ type: "boolean" }, { type: "integer" }] },
      0,
    ],
    [
      "at false when it opens on true/false",
      {
        anyOf: [
          { type: "boolean" },
          { type: "array", items: { type: "string" } },
        ],
      },
      false,
    ],
    [
      "at [] when it opens on a list",
      {
        anyOf: [
          { type: "array", items: { type: "string" } },
          { type: "object" },
        ],
      },
      [],
    ],
    [
      "at the option's own default",
      { anyOf: [{ type: "string", default: "hi" }, { type: "integer" }] },
      "hi",
    ],
    [
      "at the option's const",
      { anyOf: [{ type: "string", const: "fixed" }, { type: "integer" }] },
      "fixed",
    ],
    [
      "as text for a oneOf that lists text second",
      { oneOf: [{ type: "integer" }, { type: "string" }] },
      "New Value",
    ],
    ["at the values' own default", { ...MIXED_VALUES, default: 1 }, 1],
    [
      "at the first choice when it opens on a list of choices",
      {
        anyOf: [{ type: "string", enum: ["low", "high"] }, { type: "integer" }],
      },
      "low",
    ],
    [
      "at the minimum when it is above 0",
      { anyOf: [{ type: "integer", minimum: 2 }, { type: "boolean" }] },
      2,
    ],
    [
      "above an exclusive minimum of 0",
      {
        anyOf: [{ type: "integer", exclusiveMinimum: 0 }, { type: "boolean" }],
      },
      1,
    ],
    [
      "at the maximum when it is below 0",
      { anyOf: [{ type: "number", maximum: -2 }, { type: "boolean" }] },
      -2,
    ],
    [
      "below an exclusive maximum of 0",
      { anyOf: [{ type: "number", exclusiveMaximum: 0 }, { type: "boolean" }] },
      -1,
    ],
    [
      "at a whole number above an integer's fractional minimum",
      { anyOf: [{ type: "integer", minimum: 0.5 }, { type: "boolean" }] },
      1,
    ],
    [
      "at a whole number below an integer's fractional maximum",
      { anyOf: [{ type: "integer", maximum: -1.5 }, { type: "boolean" }] },
      -2,
    ],
    [
      "at a number's own fractional minimum",
      { anyOf: [{ type: "number", minimum: 0.5 }, { type: "boolean" }] },
      0.5,
    ],
    [
      "inside two bounds that leave out 0 and 1",
      {
        anyOf: [
          { type: "number", exclusiveMinimum: 0, maximum: 0.5 },
          { type: "boolean" },
        ],
      },
      0.5,
    ],
    [
      "empty, as before, for object values",
      {
        anyOf: [
          { type: "object", additionalProperties: { type: "string" } },
          { type: "null" },
        ],
      },
      {},
    ],
  ])("starts %s", async (_, values, expected) => {
    render(<DictionaryForm values={values} />);

    addEntry();

    await waitFor(() => {
      expect(stored()).toEqual({ model_inputs: { newKey: expected } });
    });
    expect(screen.queryByDisplayValue("[object Object]")).toBeNull();
  });

  it.each<[string, RJSFSchema]>([
    ["a $ref to nothing", { $ref: "#/$defs/Missing" }],
    [
      "a null option",
      { anyOf: [null, { type: "string" }] } as unknown as RJSFSchema,
    ],
  ])("still renders a dictionary whose values have %s", (_, values) => {
    render(<DictionaryForm values={values} />);

    expect(screen.getByRole("button", { name: /^add item$/i })).toBeDefined();
  });

  it("starts as text in a dictionary that may also be left empty", async () => {
    render(
      <Form
        properties={{
          model_inputs: { anyOf: [dictionary(MIXED_VALUES), { type: "null" }] },
        }}
        initial={{ model_inputs: {} }}
      />,
    );

    addEntry();

    await waitFor(() => {
      expect(stored()).toEqual({ model_inputs: { newKey: "New Value" } });
    });
  });

  it("starts as text when the values are a $ref to a union", async () => {
    render(
      <Form
        definitions={{ MixedValue: MIXED_VALUES }}
        properties={{
          model_inputs: dictionary({ $ref: "#/$defs/MixedValue" }),
        }}
        initial={{ model_inputs: {} }}
      />,
    );

    addEntry();

    await waitFor(() => {
      expect(stored()).toEqual({ model_inputs: { newKey: "New Value" } });
    });
  });

  it("starts at the option a $ref names when the field opens on it", async () => {
    render(
      <Form
        definitions={{ Level: { type: "string", enum: ["low", "high"] } }}
        properties={{
          model_inputs: dictionary({
            anyOf: [{ $ref: "#/$defs/Level" }, { type: "integer" }],
          }),
        }}
        initial={{ model_inputs: {} }}
      />,
    );

    addEntry();

    await waitFor(() => {
      expect(stored()).toEqual({ model_inputs: { newKey: "low" } });
    });
  });

  it("keeps an optional dictionary's own default when it is chosen again", async () => {
    const user = userEvent.setup();
    render(
      <Form
        properties={{
          model_inputs: {
            anyOf: [
              dictionary(MIXED_VALUES, { default: { preset: "keep" } }),
              { type: "string" },
              { type: "null" },
            ],
          },
        }}
        initial={{ model_inputs: "some text" }}
      />,
    );

    await user.click(screen.getByRole("combobox"));
    await user.click(await screen.findByRole("option", { name: "object" }));

    expect(await screen.findByDisplayValue("keep")).toBeDefined();
    await waitFor(() => {
      expect(stored()).toEqual({ model_inputs: { preset: "keep" } });
    });
  });
});
