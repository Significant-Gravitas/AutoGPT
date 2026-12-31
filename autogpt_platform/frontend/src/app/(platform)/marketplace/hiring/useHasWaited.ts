import { useEffect, useState } from "react";

/** Whether *isWaiting* once held for that long without a break. */
export function useHasWaited(isWaiting: boolean, milliseconds: number) {
  const [hasWaited, setHasWaited] = useState(false);

  useEffect(() => {
    if (!isWaiting) return;
    const timer = setTimeout(() => setHasWaited(true), milliseconds);
    return () => clearTimeout(timer);
  }, [isWaiting, milliseconds]);

  return hasWaited;
}
