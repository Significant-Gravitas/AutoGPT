import { useState } from "react";

/**
 * Whether a message is on its way out: from the moment it leaves (its files
 * may still be uploading) until its turn shows as active, or the send ends
 * without one. The stream's own status turns active a few renders late.
 */
export function useDispatchTracking(isTurnActive: boolean) {
  const [dispatch, setDispatch] = useState<object | null>(null);
  if (dispatch && isTurnActive) setDispatch(null);

  function trackDispatch(send: () => Promise<void>) {
    const started = {};
    setDispatch(started);
    // A send resolves when its whole turn ends, by when a later one may be
    // on its way out.
    return send().finally(() =>
      setDispatch((current) => (current === started ? null : current)),
    );
  }

  return { isDispatching: dispatch !== null, trackDispatch };
}
