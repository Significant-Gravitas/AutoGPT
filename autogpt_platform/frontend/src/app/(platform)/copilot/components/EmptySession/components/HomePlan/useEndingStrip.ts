import { useState } from "react";

import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { useNowMinute } from "@/hooks/useNowMinute";

import {
  canCloseStrip,
  closedNow,
  getEndingMessage,
  isStripClosed,
  readClosedStrip,
  rememberClosedStrip,
} from "./helpers";

export interface EndingStrip {
  organizationId: string;
  message: string;
  canRenew: boolean;
  /** Null in the last days, when it stays. */
  onClose: (() => void) | null;
}

/** The strip for a plan that ends within two weeks; null when there is
 *  nothing to say, or the person has closed it. */
export function useEndingStrip(
  status: OrgPlanStatus | null,
): EndingStrip | null {
  const isEnding = status?.state === "ending";
  const now = useNowMinute(isEnding);
  // Closing is written to the browser's storage, which React doesn't watch.
  const [closed, setClosed] = useState<{
    organizationId: string;
    strip: ReturnType<typeof readClosedStrip>;
  } | null>(null);
  if (!status || !isEnding) return null;

  const { org_id: organizationId, can_renew: canRenew } = status;
  const message = getEndingMessage(status, now);
  if (!message) return null;

  const isClosable = canCloseStrip(status, now);
  const closedStrip =
    closed?.organizationId === organizationId
      ? closed.strip
      : readClosedStrip(organizationId);
  if (isClosable && isStripClosed(status, closedStrip, now)) return null;

  function close() {
    if (!status) return;
    const strip = closedNow(status, Date.now());
    rememberClosedStrip(organizationId, strip);
    setClosed({ organizationId, strip });
  }

  return {
    organizationId,
    message,
    canRenew,
    onClose: isClosable ? close : null,
  };
}
