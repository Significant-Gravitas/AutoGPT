import type { Query, QueryClient } from "@tanstack/react-query";

/** Time enough to leave a page, also where the next one loads slowly. */
export const LEAVING_MS = 60_000;

/**
 * Takes out of the cache what was read of something that is deleted now: every
 * answer from `path`, its own address, and from below it. What a page still
 * shows stays until the page is left: taken out before, it would be asked for
 * again, and the page would say "not found" on the way out. What is still shown
 * after `LEAVING_MS`, as in a panel that stays open, is left to the cache.
 */
export function forgetDeleted(queryClient: QueryClient, path: string) {
  const cache = queryClient.getQueryCache();

  function isOwn({ queryKey: [address] }: Query) {
    return (
      address === path ||
      (typeof address === "string" && address.startsWith(`${path}/`))
    );
  }

  function removeWhatIsNotShown() {
    const own = cache.findAll({ predicate: isOwn });
    const shown = own.filter((query) => query.getObserversCount() > 0);
    own
      .filter((query) => !shown.includes(query))
      .forEach((query) => cache.remove(query));
    return shown.length > 0;
  }

  if (!removeWhatIsNotShown()) return;
  const stopListening = cache.subscribe(({ type, query }) => {
    if (type !== "observerRemoved" || !isOwn(query)) return;
    if (removeWhatIsNotShown()) return;
    clearTimeout(timer);
    stopListening();
  });
  const timer = setTimeout(stopListening, LEAVING_MS);
}
