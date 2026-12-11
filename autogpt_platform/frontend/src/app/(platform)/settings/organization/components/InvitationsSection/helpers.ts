import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

export interface SentInvitation {
  email: string;
  link: string;
  expiresAt: Date;
  emailSent: boolean;
  isResend: boolean;
}

// The link exactly as the email carries it. A server that doesn't know its
// frontend's address sends no email and no link, so this app's own address
// stands in.
function invitationLink(response: InvitationCreateResponse) {
  return (
    response.join_url ??
    `${window.location.origin}/org/invite/${response.token}`
  );
}

export function sentInvitation(
  response: InvitationCreateResponse,
  isResend: boolean,
): SentInvitation {
  return {
    email: response.email,
    link: invitationLink(response),
    expiresAt: new Date(response.expires_at),
    emailSent: response.email_sent ?? false,
    isResend,
  };
}

// What happened, said plainly: the email may not have gone, and a resend
// always retires the earlier link.
export function sentToast({ email, emailSent, isResend }: SentInvitation) {
  const earlier = isResend ? " The earlier link no longer works." : "";
  if (emailSent) {
    return {
      title: isResend
        ? `New invitation emailed to ${email}`
        : `Invitation emailed to ${email}`,
      description: `You can also copy its link below.${earlier}`,
    };
  }
  return {
    title: isResend
      ? `New invitation link made for ${email}`
      : `Invitation made for ${email}`,
    description: `We couldn't email it, so copy its link below and send it yourself.${earlier}`,
  };
}

// The backend answers 409 when the organization has no free seat (or no team
// plan at all). Its message says which and what to do, so it is shown as is.
export function getSeatRefusal(error: unknown): string | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null;
  return error.message || null;
}

// Pill labels for the teams an invitee is pre-assigned to. Each resolved team
// name becomes its own label; ids that can't be resolved (a team the viewer
// can't see, or one deleted since the invite) collapse into a single "+N"
// label so the row never silently drops an assignment.
export function assignedTeamLabels(
  teamIds: string[],
  teamNameById: Map<string, string>,
): string[] {
  const labels: string[] = [];
  let unresolved = 0;
  for (const id of teamIds) {
    const name = teamNameById.get(id);
    if (name) labels.push(name);
    else unresolved += 1;
  }

  if (labels.length === 0 && unresolved > 0) {
    return [`${unresolved} ${unresolved === 1 ? "team" : "teams"}`];
  }
  if (unresolved > 0) {
    labels.push(`+${unresolved} ${unresolved === 1 ? "team" : "teams"}`);
  }
  return labels;
}
