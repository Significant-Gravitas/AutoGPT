import type { IChangeEvent } from "@rjsf/core";
import type { RJSFSchema } from "@rjsf/utils";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it } from "vitest";

import { BlockUIType } from "@/app/(platform)/build/components/types";
import { render } from "@/tests/integrations/test-utils";

import { FormRenderer } from "../FormRenderer";

type Entries = Record<string, unknown>;
type FormData = { model_inputs: Entries };

// The Replicate Model block's `model_inputs: dict[str, str | int | float | bool]`.
const MIXED_VALUES: RJSFSchema = {
  anyOf: [
    { type: "string" },
    { type: "integer" },
    { type: "number" },
    { type: "boolean" },
  ],
};

function DictionaryForm({
  values,
  entries = {},
  declared,
}: {
  values: RJSFSchema;
  entries?: Entries;
  // The dictionary's own default. The form then starts without the
  // dictionary, as a new builder node does, and rjsf fills it in.
  declared?: Record<string, string>;
}) {
  const [data, setData] = useState<Partial<FormData>>(
    declared ? {} : { model_inputs: entries },
  );
  const schema: RJSFSchema = {
    type: "object",
    properties: {
      model_inputs: {
        title: "Model Inputs",
        type: "object",
        additionalProperties: values,
        ...(declared ? { default: declared } : {}),
      },
    },
  };

  function handleChange(event: IChangeEvent<Partial<FormData>>) {
    if (event.formData) setData(event.formData);
  }

  return (
    <>
      <FormRenderer
        jsonSchema={schema}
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
      <output aria-label="Stored entries">
        {JSON.stringify(data.model_inputs ?? {})}
      </output>
    </>
  );
}

function storedEntries(): Entries {
  return JSON.parse(
    screen.getByLabelText("Stored entries").textContent || "{}",
  );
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
      expect(storedEntries()).toEqual({ newKey: "New Value" });
    });
  });

  it("leaves the entries already there as they were", async () => {
    const entries = { prompt: "a cat", steps: 4, upscale: true };
    render(<DictionaryForm values={MIXED_VALUES} entries={entries} />);

    addEntry();

    await waitFor(() => {
      expect(storedEntries()).toEqual({ ...entries, newKey: "New Value" });
    });
    expect(screen.getByDisplayValue("a cat")).toBeDefined();
  });

  it("keeps the values the dictionary's own default gives", async () => {
    render(
      <DictionaryForm values={MIXED_VALUES} declared={{ preset: "keep" }} />,
    );

    expect(await screen.findByDisplayValue("keep")).toBeDefined();
    expect(screen.queryByDisplayValue("New Value")).toBeNull();

    addEntry();

    await waitFor(() => {
      expect(storedEntries()).toEqual({ preset: "keep", newKey: "New Value" });
    });
  });

  it("starts at 0 when the first option it shows is a number", async () => {
    render(
      <DictionaryForm
        values={{ anyOf: [{ type: "boolean" }, { type: "integer" }] }}
      />,
    );

    addEntry();

    await waitFor(() => {
      expect(storedEntries()).toEqual({ newKey: 0 });
    });
  });

  it("starts with the default the dictionary's values declare", async () => {
    render(<DictionaryForm values={{ ...MIXED_VALUES, default: 1 }} />);

    addEntry();

    await waitFor(() => {
      expect(storedEntries()).toEqual({ newKey: 1 });
    });
  });

  it("still starts empty when the values are objects", async () => {
    render(
      <DictionaryForm
        values={{
          anyOf: [
            { type: "object", additionalProperties: { type: "string" } },
            { type: "null" },
          ],
        }}
      />,
    );

    addEntry();

    await waitFor(() => {
      expect(storedEntries()).toEqual({ newKey: {} });
    });
  });
});
