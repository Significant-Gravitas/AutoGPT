import { getGetPlatformConfigQueryKey } from "@/app/api/__generated__/endpoints/platform-config/platform-config";
import { Experiment } from "@/app/api/__generated__/models/experiment";
import { experimentQueryKey } from "@/services/experiments/useExperiment";
import { featureFlagsQueryKey } from "@/services/feature-flags/backends/server";
import { dehydrate, QueryClient, type QueryKey } from "@tanstack/react-query";
import type { OnboardingPrefill } from "../../prefill";
import { signInConnectionQueryKey } from "../../steps/AccessStep/useSignInConnection";
import { signInProvidersQueryKey } from "../../steps/AccessStep/useSignInProvider";
import { subscriptionStatusQueryKey } from "../../usePaidCheckoutStatus";

/**
 * The server's reads as React Query would have cached them had the browser
 * made them, under the same keys and response shapes, dated when the server
 * read them. `HydrationBoundary` takes them only where the cache holds
 * nothing newer.
 */
export function prefilledQueries(prefill: OnboardingPrefill) {
  const client = new QueryClient();
  const { userID } = prefill;

  function put(key: QueryKey, data: unknown) {
    client.setQueryData(key, data, { updatedAt: prefill.readAt });
  }

  if (prefill.platformConfig)
    put(getGetPlatformConfigQueryKey(), ok(prefill.platformConfig));
  // A signed-in account reads its flags without a visitor id.
  if (prefill.featureFlags)
    put(featureFlagsQueryKey(undefined, userID), ok(prefill.featureFlags));
  if (prefill.interviewAssignment)
    put(
      experimentQueryKey(Experiment.ONBOARDING_INTERVIEW, userID),
      ok(prefill.interviewAssignment.assignment),
    );
  if (prefill.signInProviders)
    put(signInProvidersQueryKey(userID), prefill.signInProviders);
  if (prefill.signInConnection)
    put(
      signInConnectionQueryKey(userID, prefill.signInConnection.provider),
      prefill.signInConnection.credentials,
    );
  if (prefill.subscription)
    put(subscriptionStatusQueryKey(userID), ok(prefill.subscription));

  const state = dehydrate(client);
  client.clear();
  return state;
}

// The generated client's success shape; no reader looks at the headers.
function ok(data: unknown) {
  return { status: 200, data, headers: new Headers() };
}
