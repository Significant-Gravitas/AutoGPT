import type { FocusEvent } from "react";

/** Below 580 px the row scrolls sideways, and a cell just past its edge
 *  takes focus with only a sliver showing under the fade: bring it whole
 *  into view. Its scroll margin keeps it clear of the fade. */
export function revealCell(event: FocusEvent<HTMLElement>) {
  event.currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
}
