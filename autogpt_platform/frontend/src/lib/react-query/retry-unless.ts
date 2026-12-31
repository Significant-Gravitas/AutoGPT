import type { QueryClient } from "@tanstack/react-query";

/** The app's usual retries, but none after an answer that will stay the same. */
export function retryUnless(
  queryClient: QueryClient,
  isFinal: (error: unknown) => boolean,
) {
  const usual = queryClient.getDefaultOptions().queries?.retry ?? 3;
  return (failures: number, error: Error) => {
    if (isFinal(error)) return false;
    if (typeof usual === "function") return usual(failures, error);
    return typeof usual === "number" ? failures < usual : usual;
  };
}
