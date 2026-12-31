"use client";

import { useQueryState } from "nuqs";
import { useEffect, useState } from "react";

/** Whether this visit came with a marker in the address, such as `?new=1`. It
 *  is taken off the address at once, so a reload or Back doesn't repeat it. */
export function useArrivalMarker(key: string) {
  const [marker, setMarker] = useQueryState(key);
  const [isOn, setIsOn] = useState(marker !== null);

  useEffect(() => {
    if (marker === null) return;
    setIsOn(true);
    void setMarker(null);
  }, [marker, setMarker]);

  return [isOn, setIsOn] as const;
}
