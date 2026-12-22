import { ApiError } from "@/lib/autogpt-server-api/helpers";

// The server's reason for refusing an answer to an invitation is written for
// the invitee, so it is shown as it comes.
export function invitationRefusal(error: unknown) {
  if (error instanceof ApiError && error.message) return error.message;
  return "Something went wrong. Please try again.";
}
