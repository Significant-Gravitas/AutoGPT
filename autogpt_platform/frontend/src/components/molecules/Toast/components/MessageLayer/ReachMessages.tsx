import { useFocusScopeBranch } from "@radix-ui/react-focus-scope";

import { useMessageLayer } from "./helpers";

/** Inside whatever keeps the focus: messages over it can be reached too. */
export function ReachMessages() {
  useFocusScopeBranch(useMessageLayer());
  return null;
}
