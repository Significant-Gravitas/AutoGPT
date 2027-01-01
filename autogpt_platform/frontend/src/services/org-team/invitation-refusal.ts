import type { InvitationRefusal } from "@/app/api/__generated__/models/invitationRefusal";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

interface Invitation {
  org_name: string;
  invited_by?: string | null;
}

/**
 * Why an answer to an invitation was refused. Two of the server's reasons are
 * written for whoever invites, so somebody who tries to join `invitation` reads
 * them in other words; every other one is shown as it comes.
 */
export function invitationRefusal(error: unknown, invitation?: Invitation) {
  if (!(error instanceof ApiError)) return FAILED;
  if (invitation) {
    const { org_name } = invitation;
    const sender = invitation.invited_by ?? "the person who invited you";
    switch ((error.response as Partial<InvitationRefusal> | null)?.code) {
      case "no_plan":
        return `${org_name} can't take new members right now. Ask ${sender}.`;
      case "no_free_seat":
        return `${org_name} has no free seat right now. Ask ${sender} to make room, then try again.`;
    }
  }
  return error.message || FAILED;
}

const FAILED = "Something went wrong. Please try again.";

// Both of the server's refusals that a verified address answers start with
// this (ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL in orgs/invitation_routes.py and
// EMAIL_NOT_PROVEN in orgs/invitee_routes.py).
const VERIFY_EMAIL_REFUSAL = "Verify your email address";

export function needsVerifiedEmail(refusal: string | null | undefined) {
  return refusal?.startsWith(VERIFY_EMAIL_REFUSAL) ?? false;
}
