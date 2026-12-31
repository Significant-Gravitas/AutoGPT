import { DismissableLayerBranch } from "@radix-ui/react-dismissable-layer";
import type { ReactNode } from "react";

import { clockStoppedByFocus } from "./clock";
import { setMessageLayer } from "./helpers";
import { useMessageKeys } from "./useMessageKeys";

interface Props {
  children: ReactNode;
}

/**
 * Messages lie over whatever is open and belong to it: a press on one, or the
 * focus in it, isn't outside an open dialog, drawer or sheet, so it stays open
 * with what was typed in it. What is opened renders `ReachMessages`, which lets
 * the focus out to them.
 */
export function MessageLayer({ children }: Props) {
  useMessageKeys();
  return (
    <DismissableLayerBranch ref={setMessageLayer} {...clockStoppedByFocus}>
      {children}
    </DismissableLayerBranch>
  );
}
