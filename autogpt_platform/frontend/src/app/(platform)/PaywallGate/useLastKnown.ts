import { useState } from "react";

/** `value` while it is known, and the last one that was while it isn't. */
export function useLastKnown<T>(value: T, isKnown: boolean) {
  const [known, setKnown] = useState(value);
  if (isKnown && known !== value) setKnown(value);
  return isKnown ? value : known;
}
