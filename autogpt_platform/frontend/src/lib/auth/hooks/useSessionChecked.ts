import { useEffect, useState } from "react";

/**
 * Whether it has been known, since the component mounted, if somebody is
 * signed in; never in its first render, which the server's HTML shares. Unlike
 * `isUserLoading` it doesn't go back: with nobody signed in, each component
 * that mounts `useAuth` later starts another check, and a form that left the
 * page for it would lose what was typed.
 */
export function useSessionChecked(isUserLoading: boolean) {
  const [isChecked, setIsChecked] = useState(false);
  useEffect(() => {
    if (!isUserLoading) setIsChecked(true);
  }, [isUserLoading]);
  return isChecked;
}
