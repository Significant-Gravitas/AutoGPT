import { BlockUIType } from "@/app/(platform)/build/components/types";
import { FormRenderer } from "@/components/renderers/InputRenderer/FormRenderer";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import type { RJSFSchema } from "@rjsf/utils";
import { useState } from "react";
import { expect, test, vi } from "vitest";

// A workflow input that takes several of a list. It shares MultiSelect with
// other pages, which may look different: this is how it looks and works here.

const SCHEMA: RJSFSchema = {
  type: "object",
  properties: {
    days: {
      type: "array",
      title: "Days",
      uniqueItems: true,
      items: { type: "string", enum: ["Monday", "Tuesday", "Friday"] },
    },
  },
};

function Form({ onChange }: { onChange: (days: unknown) => void }) {
  const [values, setValues] = useState({ days: ["Monday"] });
  return (
    <>
      <FormRenderer
        jsonSchema={SCHEMA}
        initialValues={values}
        uiSchema={{}}
        formContext={{
          nodeId: "node",
          uiType: BlockUIType.AGENT,
          showHandles: false,
        }}
        handleChange={({ formData }: { formData?: typeof values }) => {
          if (!formData) return;
          setValues(formData);
          onChange(formData.days);
        }}
      />
      <button type="button">Run</button>
    </>
  );
}

function looks(slot: string) {
  return document
    .querySelector(`[data-slot="multi-select-${slot}"]`)
    ?.getAttribute("class");
}

test("picks and drops choices by their label, and closes when left", async () => {
  const onChange = vi.fn();
  render(<Form onChange={onChange} />);
  const input = await screen.findByPlaceholderText("Select options...");
  expect(screen.queryByRole("listbox")).toBeNull();

  await userEvent.click(input);
  const list = screen.getByRole("listbox");
  expect(
    within(list)
      .getAllByRole("option")
      .map((row) => row.textContent),
  ).toEqual(["Monday", "Tuesday", "Friday"]);

  await userEvent.click(within(list).getByRole("option", { name: "Friday" }));
  expect(onChange).toHaveBeenLastCalledWith(["Monday", "Friday"]);
  // The list stays open for the next pick.
  expect(screen.getByRole("listbox")).toBeDefined();

  await userEvent.click(
    screen.getByRole("button", { name: "Remove Monday option" }),
  );
  expect(onChange).toHaveBeenLastCalledWith(["Friday"]);

  await userEvent.type(input, "tue");
  expect(screen.getAllByRole("option").map((row) => row.textContent)).toEqual([
    "Tuesday",
  ]);
  await userEvent.type(input, "x");
  expect(screen.getByText("No results found")).toBeDefined();

  await userEvent.click(screen.getByRole("button", { name: "Run" }));
  expect(screen.queryByRole("listbox")).toBeNull();
});

test("looks as it always has", async () => {
  render(<Form onChange={vi.fn()} />);
  await userEvent.click(
    await screen.findByPlaceholderText("Select options..."),
  );

  const chip = screen
    .getByRole("button", { name: "Remove Monday option" })
    .closest('[data-slot="badge"]');
  expect({
    trigger: looks("trigger"),
    chip: chip?.getAttribute("class"),
    remove: looks("remove-icon"),
    input: looks("input"),
    content: looks("content"),
    list: looks("list"),
    ticked: looks("item"),
    tick: looks("item-check"),
  }).toMatchInlineSnapshot(`
    {
      "chip": "cursor-default border py-0.5 text-caption font-semibold leading-4 transition-colors focus:outline-none focus:ring-2 focus:ring-focus focus:ring-offset-2 border-transparent bg-surface-hover text-foreground-strong flex items-center gap-1 rounded-xl px-1 pl-2",
      "content": "relative mt-2",
      "input": "ml-2 flex-1 bg-transparent outline-none placeholder:text-foreground-tertiary",
      "list": "max-h-[300px] overflow-x-hidden overflow-y-auto absolute top-0 z-raised scrollbar-thin flex w-full scrollbar-thumb-foreground-tertiary scrollbar-track-transparent flex-col gap-2 rounded-md border border-surface-hover bg-canvas p-2 shadow-md transition-colors scrollbar-thumb-rounded-lg",
      "remove": "h-4 w-4 hover:text-error",
      "tick": "h-4 w-4",
      "ticked": "relative items-center outline-none select-none data-[disabled=true]:pointer-events-none data-[disabled=true]:opacity-50 data-[selected=true]:bg-surface-hover data-[selected=true]:text-foreground-strong flex justify-between rounded-md px-2 py-1 transition-colors cursor-default opacity-50",
      "trigger": "agpt-border-input agpt-shadow-input flex flex-wrap gap-1 rounded-lg bg-canvas px-3 py-2 pl-1 text-body leading-5",
    }
  `);
});
