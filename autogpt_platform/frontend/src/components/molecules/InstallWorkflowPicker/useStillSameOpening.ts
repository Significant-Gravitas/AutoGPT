import { useEffect, useRef } from "react";

/** For an answer that may come late: what this returns says, when asked then,
 *  whether the dialog is still the one that was open when it was made. */
export function useStillSameOpening(isOpen: boolean) {
  const opening = useRef(0);
  useEffect(() => {
    if (isOpen) opening.current += 1;
  }, [isOpen]);

  return function startAsking() {
    const mine = opening.current;
    return () => opening.current === mine;
  };
}
