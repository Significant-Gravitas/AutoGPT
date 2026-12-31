import { useState } from "react";

/**
 * Whether it has been known, since the component mounted, if somebody is
 * signed in. Unlike `isUserLoading` it doesn't go back: with nobody signed in,
 * each component that mounts `useAuth` later starts another check, and a form
 * that left the page for it would lose what was typed.
 */
export function useSessionChecked(isUserLoading: boolean) {
  const [isChecked, setIsChecked] = useState(!isUserLoading);
  if (!isUserLoading && !isChecked) setIsChecked(true);
  return isChecked;
}
