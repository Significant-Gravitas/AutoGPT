import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { expect, test } from "vitest";
import { HeldValue } from "../components/CollectionTable/components/HeldValue/HeldValue";
import { heldOf } from "../components/CollectionTable/components/HeldValue/helpers";

const HELD = {
  from: null,
  who: "Kickoff planner",
  theirs: "2026-12-04",
  mine: "2026-12-03",
  isShort: true,
  verbs: { wrote: "wrote", set: "after you set" },
};

// In the app the write's refetch clears the held value, and so removes the
// dot, before the write's promise resolves.
function Cell() {
  const [waiting, setWaiting] = useState(true);
  async function clearFirst() {
    setWaiting(false);
    await new Promise((resolve) => setTimeout(resolve, 0));
    return true;
  }
  return (
    <div>
      <input aria-label="Edit due of Kickoff" />
      {waiting ? (
        <HeldValue
          held={HELD}
          field="due"
          label="due of Kickoff"
          readOnly={false}
          onUse={clearFirst}
          onKeep={clearFirst}
          onChosen={() =>
            screen.getByRole("textbox", { name: "Edit due of Kickoff" }).focus()
          }
        />
      ) : null}
    </div>
  );
}

test.each(["Use 2026-12-04", "Keep 2026-12-03"])(
  "after %s, focus goes to the cell even when the dot is gone first",
  async (choice) => {
    render(<Cell />);

    await userEvent.click(
      screen.getByRole("button", {
        name: "Kickoff planner wrote a newer due of Kickoff",
      }),
    );
    await userEvent.click(await screen.findByRole("button", { name: choice }));

    await waitFor(() =>
      expect(document.activeElement?.getAttribute("aria-label")).toBe(
        "Edit due of Kickoff",
      ),
    );
  },
);

test("a field named like an object built-in holds nothing until a value is held", () => {
  const column = { field: "constructor", type: "text" as const };
  const row = {
    id: "r1",
    values: { constructor: "Brightline" },
    pending: {},
    pending_from: {},
    manual_fields: [],
    written_by: "user",
    revision: 1,
    created_at: new Date(),
    updated_at: new Date(),
  };

  expect(heldOf(column, row)).toBeNull();
  expect(heldOf(column, { ...row, pending: { constructor: "Oko" } })?.who).toBe(
    "Someone",
  );
});
