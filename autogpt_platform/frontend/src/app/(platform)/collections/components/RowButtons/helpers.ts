import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import type { TableRow } from "../CollectionTable/helpers";

/** The workflow's inputs, each taken from the row field the button names,
 *  or from a field of the row it links to ("company.domain"). */
export function runInputs(button: PageButton, row: TableRow) {
  return Object.fromEntries(
    Object.entries(button.inputs).map(([input, field]) => [
      input,
      row.values[field] ?? row.hops?.[field] ?? null,
    ]),
  );
}
