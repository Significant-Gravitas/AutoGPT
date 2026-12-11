import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";

import type { InviteView } from "./helpers";

interface Notice {
  title: string;
  message: string;
}

type NoticeView = Exclude<
  InviteView,
  "loading" | "signed-out" | "ready" | "wrong-account" | "member"
>;

/** What the page says when the invitation can't be accepted, or is done. */
export function noticeFor(
  view: NoticeView,
  details: InvitationDetailsResponse | undefined,
  detail: string | null,
): Notice {
  const org = details?.org_name ?? "the organization";
  const askSender = details?.invited_by
    ? `Ask ${details.invited_by} to send you a new one.`
    : "Ask the person who invited you to send a new one.";
  switch (view) {
    case "invalid":
      return {
        title: "This invitation link isn't complete",
        message:
          "Open the link from your invitation email again, or ask the person who invited you to send a new one.",
      };
    case "expired":
      return {
        title: "This invitation has expired",
        message: `The invitation to ${org} ran out on ${formatDay(details?.expires_at)}. ${askSender}`,
      };
    case "revoked":
      return {
        title: "This invitation is no longer valid",
        message: `The invitation to ${org} was withdrawn or declined. ${askSender}`,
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
        message: "Check your connection and reload the page.",
      };
  }
}

/** What an account the invitation wasn't sent to can do about it. */
export function wrongAccountAdvice(details: InvitationDetailsResponse) {
  const sender = details.invited_by ?? "the person who invited you";
  switch (details.status) {
    case "expired":
      return `It has also expired, so ask ${sender} to send a new one to that address.`;
    case "revoked":
      return "It has also been withdrawn or declined, so it can no longer be accepted.";
    case "accepted":
      return "It has already been accepted. If that was you, sign in with that address to open the organization.";
    default:
      return "Sign in with the address the invitation was sent to, or create an account with it, to accept.";
  }
}

function formatDay(date: Date | string | undefined) {
  if (!date) return "its last day";
  return new Date(date).toLocaleDateString(undefined, {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}
