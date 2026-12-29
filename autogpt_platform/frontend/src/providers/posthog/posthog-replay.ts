import { maskRecordedRequest } from "@/services/analytics/posthog-replay-masking";
import type { CapturedNetworkRequest } from "posthog-js";

// Session replays record each request the page makes by its address alone,
// with the secrets that address and the request's headers carry masked: the
// query string, the fragment and the request and response bodies never
// reach PostHog.
export function maskCapturedNetworkRequest(
  request: CapturedNetworkRequest,
): CapturedNetworkRequest {
  const masked = maskRecordedRequest(request);
  return {
    ...masked,
    name: addressOf(masked.name),
    requestBody: undefined,
    responseBody: undefined,
  };
}

function addressOf(url: string) {
  const end = url.search(/[?#]/);
  return end === -1 ? url : url.slice(0, end);
}
