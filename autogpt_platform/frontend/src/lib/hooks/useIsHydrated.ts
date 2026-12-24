import { useSyncExternalStore } from "react";

function subscribeToNothing() {
  return () => {};
}

// False while the server renders and while React hydrates, true afterwards
export function useIsHydrated() {
  return useSyncExternalStore(
    subscribeToNothing,
    () => true,
    () => false,
  );
}
