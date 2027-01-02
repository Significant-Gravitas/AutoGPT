import { createContext } from "react";

// Told by every plan's line below it whether it is on the page, for a page that
// says it elsewhere while none is. There can be several, so it counts them.
export const PlanLineShownContext = createContext<
  ((isShown: boolean) => void) | null
>(null);
