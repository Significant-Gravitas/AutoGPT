import type { PublicLlmEndpoint } from "@/app/api/__generated__/models/publicLlmEndpoint";
import type { LlmEndpointChoice } from "../../../../llmEndpointStore";

/** Radio value for "no endpoint, use the platform default". */
export const DEFAULT_ENDPOINT_VALUE = "";

// Endpoint ids never contain "/", model names often do, so the first "/"
// is the split.
export function toEndpointValue(endpointId: string, model: string) {
  return `${endpointId}/${model}`;
}

export function fromEndpointValue(value: string): LlmEndpointChoice {
  const slash = value.indexOf("/");
  if (slash < 0) return { endpointId: null, model: null };
  return {
    endpointId: value.slice(0, slash),
    model: value.slice(slash + 1),
  };
}

interface Saved {
  endpointId: string | null | undefined;
  model: string | null | undefined;
}

/** The value the radio group shows: this tab's pick first, then what the
 *  chat has saved (a saved endpoint without a model runs its first one). */
export function currentEndpointValue(
  choice: LlmEndpointChoice | undefined,
  saved: Saved,
  endpoints: PublicLlmEndpoint[],
) {
  const endpointId = choice ? choice.endpointId : (saved.endpointId ?? null);
  if (!endpointId) return DEFAULT_ENDPOINT_VALUE;
  const requested = choice ? choice.model : saved.model;
  const known = endpoints.find((endpoint) => endpoint.id === endpointId);
  const model = requested ?? known?.models[0];
  return model ? toEndpointValue(endpointId, model) : DEFAULT_ENDPOINT_VALUE;
}

export function describeEndpointValue(
  value: string,
  endpoints: PublicLlmEndpoint[],
) {
  if (value === DEFAULT_ENDPOINT_VALUE) return "Default";
  const { endpointId, model } = fromEndpointValue(value);
  const name = endpoints.find((endpoint) => endpoint.id === endpointId)?.name;
  return `${name ?? endpointId} · ${model}`;
}
