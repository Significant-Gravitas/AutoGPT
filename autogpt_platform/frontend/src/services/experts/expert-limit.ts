import { ApiError } from "@/lib/autogpt-server-api/helpers";

/** Over the server's reason, when the plan refuses a hire. */
export const HIRING_NEEDS_A_PLAN = "Hiring an expert needs an active plan";

/** Said to somebody who can't hire another expert for themselves. */
export const OWN_LIMIT_SENTENCE =
  "You have as many experts as you can have. Fire one on the Experts page first.";

/** The code by which the server says that a limit on experts is reached. */
export function getExpertLimitCode(response: unknown) {
  const code = getDetail(response)?.code;
  return typeof code === "string" ? code : null;
}

/** Whoever the hire was for has as many experts as they can have: it is refused
 *  again each time. With how many that is, when the server says it. */
export function readActiveLimit(error: unknown) {
  if (!(error instanceof ApiError)) return null;
  if (getExpertLimitCode(error.response) !== "active_expert_limit") return null;
  const limit = getDetail(error.response)?.limit;
  return { limit: typeof limit === "number" ? limit : null };
}

function getDetail(response: unknown) {
  if (!response || typeof response !== "object" || !("detail" in response)) {
    return null;
  }
  const { detail } = response;
  return detail && typeof detail === "object"
    ? (detail as { code?: unknown; limit?: unknown })
    : null;
}
