import { ApiError } from "@/lib/autogpt-server-api/helpers";

/** The backend's `EXPERT_SPEND_LIMIT_CODE`. */
const EXPERT_SPEND_LIMIT_CODE = "expert_spend_limit";

/**
 * The reason a send was refused for an expert's own credit limit, or null for
 * any other failure. Read from the refusal's body, not its status: the AI SDK
 * hands on a bare Error that carries only the body.
 */
export function expertLimitMessage(error: Error) {
  const body =
    error instanceof ApiError ? error.response : parseJson(error.message);
  const detail = (body as { detail?: unknown } | null)?.detail;
  const { code, message } = (detail ?? {}) as {
    code?: unknown;
    message?: unknown;
  };
  if (code !== EXPERT_SPEND_LIMIT_CODE || typeof message !== "string")
    return null;
  return message;
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}
