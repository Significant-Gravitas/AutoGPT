import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import {
  fileRefs,
  workflowInput,
} from "../CollectionTable/components/FileCell/helpers";
import {
  fieldValue,
  hopValue,
  type TableRow,
} from "../CollectionTable/helpers";

/** The workflow's inputs, each taken from the row field the button names,
 *  or from a field of the row it links to ("company.domain"); a file field
 *  passes its first file as a workspace:// reference. */
export function runInputs(button: PageButton, row: TableRow) {
  return Object.fromEntries(
    Object.entries(button.inputs).map(([input, field]) => {
      const value = fieldValue(row, field) ?? hopValue(row, field) ?? null;
      return [input, fileRefs(value).length ? workflowInput(value) : value];
    }),
  );
}

/** The inputs read one link away, which a searched or filtered table asks the
 *  rows route to fill in. */
export function hopPaths(buttons: PageButton[]) {
  const fields = buttons.flatMap((button) => Object.values(button.inputs));
  return [...new Set(fields.filter((field) => field.includes(".")))].sort();
}
