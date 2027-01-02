import { ApiError } from "@/lib/autogpt-server-api/helpers";

const REFUSED_FOR_WHAT_WAS_TYPED = [400, 409, 422];

export function saveFailure(error: unknown) {
  if (
    error instanceof ApiError &&
    REFUSED_FOR_WHAT_WAS_TYPED.includes(error.status) &&
    error.message
  )
    // What the server's checks put before the reason.
    return error.message.replaceAll("Value error, ", "");
  return "We couldn't save that.";
}
