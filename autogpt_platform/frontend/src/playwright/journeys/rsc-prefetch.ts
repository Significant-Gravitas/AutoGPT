import type { APIRequestContext } from "@playwright/test";

export async function requestPrefetch(
  request: Pick<APIRequestContext, "get">,
  requested: URL,
  headers: Record<string, string>,
) {
  const response = await request.get(requested.href, {
    headers,
    maxRedirects: 0,
  });
  const location = response.headers()["location"];
  if (response.status() === 307 && location) {
    const canonical = new URL(location, requested);
    // Next 16 canonicalizes RSC cache keys before serving the requested page.
    if (
      canonical.origin === requested.origin &&
      canonical.pathname === requested.pathname &&
      canonical.searchParams.size === 1 &&
      canonical.searchParams.get("_rsc")
    ) {
      return request.get(canonical.href, { headers, maxRedirects: 0 });
    }
  }
  return response;
}
