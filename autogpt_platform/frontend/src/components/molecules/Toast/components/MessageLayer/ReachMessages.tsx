import { useFocusScopeBranch } from "@radix-ui/react-focus-scope";

import { useEffect } from "react";

import { noteSurface, useMessageLayer } from "./helpers";

/** Inside whatever keeps the focus: messages over it can be reached too. */
export function ReachMessages() {
  useFocusScopeBranch(useMessageLayer());
  useEffect(noteSurface, []);
  return null;
}
