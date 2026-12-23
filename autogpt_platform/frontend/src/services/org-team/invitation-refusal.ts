import { ApiError } from "@/lib/autogpt-server-api/helpers";

// The server's reason for refusing an answer to an invitation is written for
// the invitee, so it is shown as it comes.
export function invitationRefusal(error: unknown) {
  if (error instanceof ApiError && error.message) return error.message;
  return "Something went wrong. Please try again.";
}

// Both of the server's refusals that a verified address answers start with
// this (ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL in orgs/invitation_routes.py and
// EMAIL_NOT_PROVEN in orgs/invitee_routes.py).
const VERIFY_EMAIL_REFUSAL = "Verify your email address";

export function needsVerifiedEmail(refusal: string | null | undefined) {
  return refusal?.startsWith(VERIFY_EMAIL_REFUSAL) ?? false;
}
