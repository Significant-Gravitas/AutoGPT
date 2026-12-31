import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import type { InvitedRole } from "@/services/org-team/invitation-words";

interface Notice {
  title: string;
  message: string;
}

type NoticeView =
  | "invalid"
  | "revoked"
  | "used"
  | "not-found"
  | "closed"
  | "declined"
  | "error";

/** What the page says when the invitation can't be accepted, or is done. */
export function noticeFor(
  view: NoticeView,
  details: InvitationDetailsResponse | undefined,
  detail: string | null,
): Notice {
  const org = details?.org_name ?? "the organization";
  switch (view) {
    case "invalid":
      return {
        title: "This invitation link isn't complete",
        message:
          "Open the link from your invitation email again, or ask the person who invited you to send a new one.",
      };
    case "revoked":
      return {
        title: "This invitation is no longer valid",
        message: `The invitation to ${org} was withdrawn or declined. Ask ${theSender(details)} to send you a new one.`,
      };
    case "used":
      return {
        title: "This invitation has already been used",
        message: `An invitation can be accepted once. To join ${org}, ask for a new invitation.`,
      };
    case "not-found":
      return {
        title: "This invitation link doesn't work",
        message:
          "It may have been replaced by a newer invitation. Check your inbox for the latest one, or ask the person who invited you to send it again.",
      };
    case "closed":
      return {
        title: "You can't join this organization right now",
        message:
          detail ??
          "This organization can't take new members right now. Ask the person who invited you.",
      };
    case "declined":
      return {
        title: "Invitation declined",
        message: `You declined the invitation to ${org}. If you change your mind, ask for a new invitation.`,
      };
    case "error":
      return {
        title: "We couldn't load this invitation",
        message: "Check your connection and try again.",
      };
  }
}

/** The sender in the middle of a sentence. */
export function theSender(details: InvitationDetailsResponse | undefined) {
  return details?.invited_by ?? "the person who invited you";
}

/** Why someone with a role confirms their address before they join. */
export function whyConfirm(role: InvitedRole, email: string) {
  return `${whatTheyManage(role)}, so first we check that ${email} is yours.`;
}

function whatTheyManage({ is_admin, is_billing_manager }: InvitedRole) {
  if (is_admin && is_billing_manager) {
    return "Admins and billing managers manage people and money";
  }
  if (is_admin) return "Admins manage people and teams";
  return "Billing managers see the plan and spend";
}

/** What to send whoever sent an invitation that ran out. */
export function askForNewInvitation(details: InvitationDetailsResponse) {
  const greeting = details.invited_by ? `Hi ${details.invited_by},` : "Hi,";
  return `${greeting} my invitation to ${details.org_name} on AutoGPT ran out. Could you send a new one to ${details.email}?`;
}

const LONGEST_ADDRESS_ON_A_BUTTON = 28;

export function switchLabel(email: string) {
  return email.length > LONGEST_ADDRESS_ON_A_BUTTON
    ? "Switch account"
    : `Switch to ${email}`;
}
