import type { QueryClient } from "@tanstack/react-query";

/**
 * Takes out of the cache what was read of something that is deleted now: every
 * answer from `path`, its own address, and from below it. What a page still
 * shows stays until the page is left: taken out before, it would be asked for
 * again, and the page would say "not found" on the way out.
 */
export function forgetDeleted(queryClient: QueryClient, path: string) {
  const cache = queryClient.getQueryCache();

  function removeWhatIsNotShown() {
    const own = cache.findAll({
      predicate: ({ queryKey: [address] }) =>
        address === path ||
        (typeof address === "string" && address.startsWith(`${path}/`)),
    });
    const shown = own.filter((query) => query.getObserversCount() > 0);
    own
      .filter((query) => !shown.includes(query))
      .forEach((query) => cache.remove(query));
    return shown.length > 0;
  }

  if (!removeWhatIsNotShown()) return;
  const stop = cache.subscribe(({ type }) => {
    if (type === "observerRemoved" && !removeWhatIsNotShown()) stop();
  });
}
