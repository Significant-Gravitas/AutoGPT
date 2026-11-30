import { useState } from "react";
import { getValueKind, ValueKind } from "./helpers";

/**
 * The kind of field an untyped item is shown in. It follows the item's value,
 * except that an item emptied while it is edited keeps its field: clearing a
 * number to type another must not swap the field under the cursor.
 */
export function useArraySchemaField(value: unknown) {
  const valueKind = getValueKind(value);
  const [shownKind, setShownKind] = useState<ValueKind>(valueKind ?? "string");
  if (valueKind && valueKind !== shownKind) setShownKind(valueKind);
  return { kind: valueKind ?? shownKind };
}
