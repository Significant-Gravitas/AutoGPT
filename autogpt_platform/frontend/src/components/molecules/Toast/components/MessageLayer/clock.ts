import type { FocusEvent } from "react";

import { getMessages } from "./helpers";

/**
 * A message that goes by itself waits while the focus is in it. Sonner stops
 * its clock for a mouse over it alone, so it is told of one.
 */
export const clockStoppedByFocus = {
  onFocus: () => tell("mousemove"),
  onBlur: (event: FocusEvent<HTMLElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget)) tell("mouseout");
  },
};

function tell(type: "mousemove" | "mouseout") {
  getMessages()?.dispatchEvent(
    new MouseEvent(type, { bubbles: true, relatedTarget: document.body }),
  );
}
