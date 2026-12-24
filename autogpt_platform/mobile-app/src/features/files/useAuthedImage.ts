import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { authHeaders } from "@/lib/api/client";
import { workspaceKeys } from "@/lib/api/workspace";

/** An image from the backend, loaded with the session's token. Null loads nothing. */
export function useAuthedImage(uri: string | null) {
  // A failure may be a token that expired in the cached headers, so the
  // first one fetches fresh headers and tries once more; the second gives up.
  const [failures, setFailures] = useState(0);
  const wantsImage = uri !== null && failures < 2;
  // One header read serves every image on screen.
  const headers = useQuery({
    queryKey: workspaceKeys.thumbnailHeaders,
    queryFn: authHeaders,
    enabled: wantsImage,
  });
  const isRefreshing = failures === 1 && headers.isFetching;
  // No token at all (offline at sign-in time, say): nothing will load, so
  // stop showing a spinner. Headers already in the cache still get used.
  const hasNoHeaders = headers.isError && !headers.data;

  function handleError() {
    setFailures((count) => count + 1);
    if (failures === 0) void headers.refetch();
  }

  return {
    image:
      wantsImage && headers.data && !isRefreshing
        ? { uri, headers: headers.data }
        : null,
    // A new key loads the image again with the new headers.
    imageKey: `${failures}-${headers.dataUpdatedAt}`,
    isFailed: uri !== null && (failures >= 2 || hasNoHeaders),
    handleError,
  };
}
